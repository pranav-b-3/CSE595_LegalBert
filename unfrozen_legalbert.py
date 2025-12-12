"""
Unfrozen LEGAL-BERT fine-tuning.
Trains the entire model (BERT + classifier), starting from frozen checkpoint.
"""

import os
import pickle
import re
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
from transformers import AutoTokenizer, AutoModel
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import wandb


def remove_temporal_leakage(text, year_min=1990, year_max=2030):
    """Strip years and dates so model can't cheat."""
    # remove years
    for year in range(year_min, year_max + 1):
        text = re.sub(r'\b' + str(year) + r'\b', '[YEAR]', text)

    # 2-digit years
    text = re.sub(r"'\d{2}\b", "'[YY]", text)

    # dates
    text = re.sub(r'\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b', '[DATE]', text)

    # ISO dates
    text = re.sub(r'\b\[YEAR\]-\d{2}-\d{2}\b', '[DATE]', text)

    return text


class UnfrozenLegalBERTConfig:
    """Config for unfrozen BERT fine-tuning"""

    def __init__(self):
        # Data
        self.contracts_file = "contracts_sample.pkl"
        self.cleaned_texts_file = "X_texts_cleaned_2000.pkl"

        # Model
        self.bert_model_name = "nlpaueb/legal-bert-base-uncased"
        self.embedding_dim = 768

        # Document encoding
        self.doc_strategy = 'truncate'  # or 'mean_pool'
        self.max_chunks = 4
        self.chunk_size = 512

        # Classification
        self.temporal_bin_width = 3
        self.year_min = 2000
        self.year_max = 2023

        # Training
        self.batch_size = 16
        self.epochs = 5
        self.learning_rate = 2e-5
        self.weight_decay = 0.01

        # Regularization
        self.dropout = 0.3

        # System
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.num_workers = 1
        self.random_seed = 42

        # Splits
        self.test_split = 0.2
        self.val_split = 0.1

        # Output
        self.save_dir = "unfrozen_bert_models_2000"

        # Checkpoint to resume from
        self.pretrained_checkpoint = "frozen_bert_models_2000/checkpoint.pt"
        self.resume_from_checkpoint = True

        # Optimization
        self.use_torch_compile = True

    def get_num_classes(self):
        num_years = self.year_max - self.year_min + 1
        return (num_years + self.temporal_bin_width - 1) // self.temporal_bin_width

    def get_temporal_bin(self, year):
        return (year - self.year_min) // self.temporal_bin_width


class SimpleContractDataset(Dataset):
    """Dataset for training"""

    def __init__(self, contracts, texts, config, tokenizer):
        self.contracts = contracts
        self.texts = texts
        self.config = config
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.contracts)

    def _encode_truncate(self, text):
        # Ensure text is a valid string type
        if not isinstance(text, str):
            text = str(text)

        # Double-check it's actually a string and not empty
        text = str(text).strip()
        if not text:
            text = "[EMPTY]"

        try:
            encoding = self.tokenizer(
                text,
                max_length=self.config.chunk_size,
                truncation=True,
                padding='max_length',
                return_tensors='pt'
            )
            return encoding['input_ids'].squeeze(0), encoding['attention_mask'].squeeze(0)
        except Exception as e:
            # Debug: print the problematic text
            print(f"Error encoding text (type={type(text)}): {repr(text[:100])}")
            raise

    def _encode_mean_pool(self, text):
        tokens = self.tokenizer.tokenize(text)
        chunk_size = self.config.chunk_size - 2
        chunks = []

        for i in range(self.config.max_chunks):
            start = i * chunk_size
            end = start + chunk_size

            if start >= len(tokens):
                break

            chunk_tokens = tokens[start:end]
            chunk_text = self.tokenizer.convert_tokens_to_string(chunk_tokens)
            chunks.append(chunk_text)

        if len(chunks) == 0:
            chunks = [text[:500]]

        encodings = self.tokenizer(
            chunks,
            max_length=self.config.chunk_size,
            truncation=True,
            padding='max_length',
            return_tensors='pt'
        )

        input_ids = encodings['input_ids']
        attention_mask = encodings['attention_mask']

        if len(chunks) < self.config.max_chunks:
            pad_size = self.config.max_chunks - len(chunks)
            input_ids = torch.cat([
                input_ids,
                torch.zeros(pad_size, self.config.chunk_size, dtype=torch.long)
            ])
            attention_mask = torch.cat([
                attention_mask,
                torch.zeros(pad_size, self.config.chunk_size, dtype=torch.long)
            ])

        return input_ids, attention_mask

    def __getitem__(self, idx):
        contract = self.contracts[idx]
        text = self.texts[idx]

        # Handle non-string texts (convert to string or use placeholder)
        if not isinstance(text, str):
            if text is None:
                text = ""
            else:
                # Convert to string and ensure it's a clean text
                text = str(text)

        # Ensure text is actually a string and strip whitespace
        text = str(text).strip()

        # If text is empty after stripping, use a placeholder
        if not text:
            text = "[EMPTY]"

        # IMPORTANT: Remove years/dates to prevent temporal leakage
        # This prevents the model from "cheating" by finding "2020" in text
        text = remove_temporal_leakage(text)

        # CRITICAL FIX: Handle edge cases that break tokenization
        # 1. Truncate extremely long texts (tokenizer fails on 300k+ char strings)
        # 2. Remove null bytes and ensure valid UTF-8
        # 3. Remove surrogate pairs and invalid Unicode characters
        MAX_CHARS = 100000  # More than enough for 512 tokens
        if len(text) > MAX_CHARS:
            text = text[:MAX_CHARS]

        # Remove null bytes
        text = text.replace('\x00', '')

        # Remove surrogate pairs and invalid Unicode by encoding/decoding
        # This fixes the "\udb40\udd69" type characters that break tokenization
        text = text.encode('utf-8', errors='ignore').decode('utf-8', errors='ignore')

        # Ensure it's still not empty after cleaning
        if not text.strip():
            text = "[EMPTY]"

        year = contract['year']
        label = self.config.get_temporal_bin(year)

        if self.config.doc_strategy == 'truncate':
            input_ids, attention_mask = self._encode_truncate(text)
        else:
            input_ids, attention_mask = self._encode_mean_pool(text)

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'label': torch.tensor(label, dtype=torch.long)
        }


class UnfrozenLegalBERTClassifier(nn.Module):
    """LEGAL-BERT with all weights trainable"""

    def __init__(self, config):
        super(UnfrozenLegalBERTClassifier, self).__init__()

        self.config = config

        print("Loading pretrained LEGAL-BERT")
        self.bert = AutoModel.from_pretrained(config.bert_model_name)

        print("Unfreezing BERT weights")
        for param in self.bert.parameters():
            param.requires_grad = True

        # classifier head
        self.classifier = nn.Sequential(
            nn.Dropout(config.dropout),
            nn.Linear(config.embedding_dim, config.embedding_dim // 2),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.embedding_dim // 2, config.get_num_classes())
        )

        print(f"BERT unfrozen")
        print(f"Classifier: {self._count_classifier_params():,} params")

    def _count_classifier_params(self):
        return sum(p.numel() for p in self.classifier.parameters())

    def forward(self, input_ids, attention_mask):
        if self.config.doc_strategy == 'truncate':
            outputs = self.bert(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            pooled = outputs.last_hidden_state[:, 0, :]

        else:
            batch_size, num_chunks, seq_len = input_ids.shape

            input_ids_flat = input_ids.view(-1, seq_len)
            attention_mask_flat = attention_mask.view(-1, seq_len)

            outputs = self.bert(
                input_ids=input_ids_flat,
                attention_mask=attention_mask_flat
            )

            cls_embeddings = outputs.last_hidden_state[:, 0, :]
            cls_embeddings = cls_embeddings.view(batch_size, num_chunks, -1)

            chunk_mask = (attention_mask.sum(dim=2) > 0).float().unsqueeze(-1)
            pooled = (cls_embeddings * chunk_mask).sum(dim=1) / (chunk_mask.sum(dim=1) + 1e-8)

        logits = self.classifier(pooled)

        return logits


def train_epoch(model, dataloader, optimizer, device):
    model.train()

    total_loss = 0
    all_preds = []
    all_labels = []

    pbar = tqdm(dataloader, desc="Training")
    criterion = nn.CrossEntropyLoss()

    for batch in pbar:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['label'].to(device)

        optimizer.zero_grad()

        logits = model(input_ids, attention_mask)
        loss = criterion(logits, labels)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        all_labels.extend(labels.cpu().numpy())
        all_preds.extend(preds)

        pbar.set_postfix({'loss': f'{loss.item():.4f}'})

    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)

    return avg_loss, accuracy, macro_f1


def evaluate(model, dataloader, device):
    model.eval()

    total_loss = 0
    all_preds = []
    all_labels = []

    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)

            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)

            total_loss += loss.item()
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds)

    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)

    return avg_loss, accuracy, macro_f1, all_preds, all_labels


def save_checkpoint(model, optimizer, epoch, best_val_f1, history, config):
    """Save checkpoint"""
    checkpoint_path = os.path.join(config.save_dir, 'checkpoint.pt')
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_val_f1': best_val_f1,
        'history': history,
        'config_dict': {
            'temporal_bin_width': config.temporal_bin_width,
            'year_min': config.year_min,
            'year_max': config.year_max,
            'learning_rate': config.learning_rate,
            'batch_size': config.batch_size,
            'epochs': config.epochs,
        }
    }
    torch.save(checkpoint, checkpoint_path)
    print(f"  Checkpoint saved: epoch {epoch}")


def remove_orig_mod_prefix_recursive(d, prefix="_orig_mod."):
    """Remove _orig_mod prefix (torch.compile artifact)"""
    new_dict = {}
    for key, value in d.items():
        if type(key) == str:
            new_key = key[len(prefix):] if key.startswith(prefix) else key

            # recurse
            if isinstance(value, dict):
                new_dict[new_key] = remove_orig_mod_prefix_recursive(value, prefix)
            else:
                new_dict[new_key] = value

    return new_dict


def load_pretrained_checkpoint(model, config):
    """Load weights from frozen checkpoint"""
    checkpoint_path = config.pretrained_checkpoint

    if not os.path.exists(checkpoint_path):
        print(f"Pretrained checkpoint not found: {checkpoint_path}")
        print("Starting from HuggingFace weights")
        return 0, 0, {'train_loss': [], 'train_f1': [], 'val_loss': [], 'val_f1': []}

    print(f"Loading from {checkpoint_path}")

    try:
        # Load the checkpoint
        checkpoint = torch.load(checkpoint_path, map_location='cpu')

        # Check if it's a full checkpoint dict or just state_dict
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            # It's a full checkpoint (checkpoint.pt format)
            state_dict = checkpoint['model_state_dict']
            print(f"✓ Loaded from full checkpoint (epoch {checkpoint.get('epoch', 'unknown')})")
            if 'best_val_f1' in checkpoint:
                print(f"✓ Previous best val F1: {checkpoint['best_val_f1']:.4f}")
        else:
            # It's just a state_dict (best_model.pt format)
            state_dict = checkpoint
            print(f"✓ Loaded from model weights only")

        # Check if state_dict has _orig_mod. prefix (from torch.compile())
        if any(key.startswith('_orig_mod.') for key in state_dict.keys()):
            print(f"✓ Detected torch.compile() checkpoint, removing '_orig_mod.' prefix...")
            state_dict = remove_orig_mod_prefix_recursive(state_dict)
            print(f"✓ Prefix removed successfully")

        # Load model weights (ignore optimizer state since we're starting fresh)
        model.load_state_dict(state_dict, strict=True)

        print(f"✓ Successfully loaded pretrained weights from frozen training")
        print(f"✓ Starting unfrozen fine-tuning from epoch 1")
        print(f"✓ BERT weights will now be fine-tuned (not frozen)")

        # Verify BERT weights are unfrozen
        bert_trainable = sum(p.numel() for p in model.bert.parameters() if p.requires_grad)
        print(f"✓ BERT trainable parameters: {bert_trainable:,}")

    except Exception as e:
        print(f"Error loading pretrained checkpoint: {e}")
        print("Starting from scratch with HuggingFace pre-trained weights only")

    return 0, 0, {'train_loss': [], 'train_f1': [], 'val_loss': [], 'val_f1': []}


def load_checkpoint(model, optimizer, config):
    """Load training checkpoint if it exists (for resuming unfrozen training)"""
    checkpoint_path = os.path.join(config.save_dir, 'checkpoint.pt')
    best_model_path = os.path.join(config.save_dir, 'best_model.pt')

    # Try to load full checkpoint first (for resuming unfrozen training)
    if os.path.exists(checkpoint_path):
        print(f"Loading checkpoint from {checkpoint_path}...")
        checkpoint = torch.load(checkpoint_path)

        state_dict = checkpoint['model_state_dict']

        # Check if state_dict has _orig_mod. prefix (from torch.compile())
        if any(key.startswith('_orig_mod.') for key in state_dict.keys()):
            print(f"✓ Detected torch.compile() checkpoint, removing '_orig_mod.' prefix...")
            state_dict = remove_orig_mod_prefix_recursive(state_dict)
            print(f"✓ Prefix removed successfully")

        model.load_state_dict(state_dict)
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch']
        best_val_f1 = checkpoint['best_val_f1']
        history = checkpoint['history']

        print(f"✓ Resumed from epoch {start_epoch}")
        print(f"✓ Best val F1 so far: {best_val_f1:.4f}")
        print(f"✓ Training history loaded ({len(history['train_loss'])} epochs)")

        return start_epoch, best_val_f1, history

    # Fall back to best_model.pt if checkpoint doesn't exist
    elif os.path.exists(best_model_path):
        print(f"No checkpoint.pt found, loading weights from {best_model_path}...")
        print("Note: Optimizer state and training history will be reset")

        model_weights = torch.load(best_model_path)

        # Check if state_dict has _orig_mod. prefix (from torch.compile())
        if any(key.startswith('_orig_mod.') for key in model_weights.keys()):
            print(f"✓ Detected torch.compile() checkpoint, removing '_orig_mod.' prefix...")
            model_weights = remove_orig_mod_prefix_recursive(model_weights)
            print(f"✓ Prefix removed successfully")

        model.load_state_dict(model_weights)

        print(f"✓ Model weights loaded from best_model.pt")
        print(f"✓ Will continue training from epoch 1 (optimizer reinitialized)")
        print(f"⚠ Training history not available - starting fresh")

        return 0, 0, {'train_loss': [], 'train_f1': [], 'val_loss': [], 'val_f1': []}

    # No checkpoint or best model found - load from pretrained frozen checkpoint
    else:
        print("No unfrozen checkpoint found, loading from pretrained frozen model...")
        return load_pretrained_checkpoint(model, config)


def plot_history(history, config):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    epochs = range(1, len(history['train_loss']) + 1)

    ax1.plot(epochs, history['train_loss'], 'b-', label='Train')
    ax1.plot(epochs, history['val_loss'], 'r-', label='Val')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Loss Curves (Unfrozen BERT)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, history['train_f1'], 'b-', label='Train')
    ax2.plot(epochs, history['val_f1'], 'r-', label='Val')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Macro-F1')
    ax2.set_title('Macro-F1 Curves (Unfrozen BERT)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(config.save_dir, 'training_history.png'), dpi=300)
    print(f"Plot saved to {config.save_dir}/training_history.png")


def main():
    config = UnfrozenLegalBERTConfig()

    torch.manual_seed(config.random_seed)
    np.random.seed(config.random_seed)

    os.makedirs(config.save_dir, exist_ok=True)

    # Initialize wandb
    wandb.init(
        project=os.environ.get("WANDB_PROJECT", "legal-bert-training"),
        config={
            "bert_model": config.bert_model_name,
            "doc_strategy": config.doc_strategy,
            "max_chunks": config.max_chunks,
            "chunk_size": config.chunk_size,
            "temporal_bin_width": config.temporal_bin_width,
            "year_range": f"{config.year_min}-{config.year_max}",
            "batch_size": config.batch_size,
            "epochs": config.epochs,
            "learning_rate": config.learning_rate,
            "weight_decay": config.weight_decay,
            "dropout": config.dropout,
            "num_classes": config.get_num_classes(),
            "frozen_bert": False,
            "pretrained_from": config.pretrained_checkpoint,
        }
    )

    device = torch.device(config.device)
    print(f"\n{'='*70}")
    print(f"Unfrozen LEGAL-BERT Fine-tuning")
    print(f"{'='*70}")
    print(f"Device: {device}")
    print(f"Strategy: {config.doc_strategy}")
    print(f"Temporal bins: {config.get_num_classes()}")
    print(f"BERT: UNFROZEN (entire model will be fine-tuned)")
    print(f"Training: All BERT layers + Classifier head")
    print(f"Starting from: {config.pretrained_checkpoint}")
    print(f"{'='*70}\n")

    # Load data
    print("Loading data...")

    # Load contracts for year labels
    with open(config.contracts_file, 'rb') as f:
        contracts = pickle.load(f)

    # Load pre-cleaned texts (must exist - run 02_create_train_test.py first)
    if not os.path.exists(config.cleaned_texts_file):
        raise FileNotFoundError(
            f"{config.cleaned_texts_file} not found!\n"
            f"Please run: python 02_create_train_test.py"
        )

    with open(config.cleaned_texts_file, 'rb') as f:
        texts = pickle.load(f)

    print(f"Loaded {len(contracts)} contracts with years")
    print(f"Loaded {len(texts)} pre-cleaned texts")
    assert len(contracts) == len(texts), "Mismatch between contracts and texts!"

    # Split data
    print("Creating splits...")
    train_contracts, test_contracts, train_texts, test_texts = train_test_split(
        contracts, texts,
        test_size=config.test_split,
        random_state=config.random_seed,
        stratify=[c['year'] for c in contracts]
    )

    train_contracts, val_contracts, train_texts, val_texts = train_test_split(
        train_contracts, train_texts,
        test_size=config.val_split,
        random_state=config.random_seed,
        stratify=[c['year'] for c in train_contracts]
    )

    print(f"Train: {len(train_contracts)}, Val: {len(val_contracts)}, Test: {len(test_contracts)}")

    # Load tokenizer
    print("\nLoading LEGAL-BERT tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(config.bert_model_name)

    # Create datasets
    print("Creating datasets...")
    train_dataset = SimpleContractDataset(train_contracts, train_texts, config, tokenizer)
    val_dataset = SimpleContractDataset(val_contracts, val_texts, config, tokenizer)
    test_dataset = SimpleContractDataset(test_contracts, test_texts, config, tokenizer)

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset, batch_size=config.batch_size, shuffle=True,
        num_workers=config.num_workers, pin_memory=True if config.device == 'cuda' else False
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config.batch_size, shuffle=False,
        num_workers=config.num_workers, pin_memory=True if config.device == 'cuda' else False
    )
    test_loader = DataLoader(
        test_dataset, batch_size=config.batch_size, shuffle=False,
        num_workers=config.num_workers, pin_memory=True if config.device == 'cuda' else False
    )

    # Create model
    print("\nInitializing model...")
    model = UnfrozenLegalBERTClassifier(config).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,} ({trainable_params/total_params*100:.1f}%)")
    print(f"Frozen parameters: {total_params - trainable_params:,}")

    # Optimizer - for ALL model parameters (BERT + classifier)
    optimizer = torch.optim.AdamW(
        model.parameters(),  # All params are trainable
        lr=config.learning_rate,
        weight_decay=config.weight_decay
    )

    # Load checkpoint if resuming
    start_epoch = 0
    best_val_f1 = 0
    history = {'train_loss': [], 'train_f1': [], 'val_loss': [], 'val_f1': []}

    if config.resume_from_checkpoint:
        start_epoch, best_val_f1, history = load_checkpoint(model, optimizer, config)

    # Apply torch.compile() for faster training (PyTorch 2.0+)
    if config.use_torch_compile:
        try:
            print("\nApplying torch.compile() optimization...")
            model = torch.compile(model)
            print("✓ Model compiled successfully (expect speedup after warmup)")
        except Exception as e:
            print(f"⚠ torch.compile() failed (requires PyTorch 2.0+): {e}")
            print("  Continuing without compilation...")

    # Training loop
    print(f"\n{'='*70}")
    print("Starting Training (FULL MODEL FINE-TUNING)")
    if start_epoch > 0:
        print(f"Resuming from epoch {start_epoch + 1}/{config.epochs}")
    print(f"{'='*70}\n")

    for epoch in range(start_epoch + 1, config.epochs + 1):
        print(f"\nEpoch {epoch}/{config.epochs}")
        print("-" * 70)

        train_loss, train_acc, train_f1 = train_epoch(model, train_loader, optimizer, device)
        val_loss, val_acc, val_f1, _, _ = evaluate(model, val_loader, device)

        print(f"\nResults:")
        print(f"  Train - Loss: {train_loss:.4f}, Acc: {train_acc:.4f}, F1: {train_f1:.4f}")
        print(f"  Val   - Loss: {val_loss:.4f}, Acc: {val_acc:.4f}, F1: {val_f1:.4f}")

        history['train_loss'].append(train_loss)
        history['train_f1'].append(train_f1)
        history['val_loss'].append(val_loss)
        history['val_f1'].append(val_f1)

        # Log metrics to wandb
        wandb.log({
            "epoch": epoch,
            "train/loss": train_loss,
            "train/accuracy": train_acc,
            "train/f1": train_f1,
            "val/loss": val_loss,
            "val/accuracy": val_acc,
            "val/f1": val_f1,
        })

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), os.path.join(config.save_dir, 'best_model.pt'))
            print(f"  ✓ New best model! Val F1: {best_val_f1:.4f}")
            wandb.log({"best_val_f1": best_val_f1})

        # Save checkpoint after each epoch
        save_checkpoint(model, optimizer, epoch, best_val_f1, history, config)

    # Plot history
    plot_history(history, config)

    # Final test evaluation
    print(f"\n{'='*70}")
    print("Final Test Evaluation")
    print(f"{'='*70}\n")

    model.load_state_dict(torch.load(os.path.join(config.save_dir, 'best_model.pt')))
    test_loss, test_acc, test_f1, test_preds, test_labels = evaluate(model, test_loader, device)

    print(f"Test Results (Unfrozen BERT):")
    print(f"  Loss: {test_loss:.4f}")
    print(f"  Accuracy: {test_acc:.4f}")
    print(f"  Macro-F1: {test_f1:.4f}")
    print(f"\nClassification Report:")
    print(classification_report(test_labels, test_preds))

    # Compare with random baseline
    num_classes = config.get_num_classes()
    random_acc = 1.0 / num_classes
    print(f"\nBaseline Comparison:")
    print(f"  Random Baseline: {random_acc:.4f}")
    print(f"  Unfrozen LEGAL-BERT: {test_acc:.4f}")
    print(f"  Improvement: {(test_acc - random_acc) / random_acc * 100:.1f}%")

    # Log final test results to wandb
    wandb.log({
        "test/loss": test_loss,
        "test/accuracy": test_acc,
        "test/f1": test_f1,
        "test/random_baseline": random_acc,
        "test/improvement": (test_acc - random_acc) / random_acc * 100,
    })

    # Log training history plot to wandb
    wandb.log({"training_history": wandb.Image(os.path.join(config.save_dir, 'training_history.png'))})

    wandb.finish()

    print(f"\n{'='*70}")
    print("Training complete!")
    print(f"Model saved to: {config.save_dir}/best_model.pt")
    print(f"Note: Full BERT model was fine-tuned (not frozen)")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
