"""
Frozen LEGAL-BERT baseline.
Uses pretrained embeddings (frozen), only trains the classifier head.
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
    """Strip years and dates from text so model can't cheat by finding explicit dates."""
    # remove 4-digit years
    for year in range(year_min, year_max + 1):
        text = re.sub(r'\b' + str(year) + r'\b', '[YEAR]', text)

    # 2-digit years
    text = re.sub(r"'\d{2}\b", "'[YY]", text)

    # date patterns
    text = re.sub(r'\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b', '[DATE]', text)

    # ISO dates
    text = re.sub(r'\b\[YEAR\]-\d{2}-\d{2}\b', '[DATE]', text)

    return text


class FrozenLegalBERTConfig:
    """Config for frozen BERT training"""

    def __init__(self):
        # Data
        self.contracts_file = "contracts_sample.pkl"
        self.cleaned_texts_file = "X_texts_cleaned_2000.pkl"

        # Model
        self.bert_model_name = "nlpaueb/legal-bert-base-uncased"
        self.embedding_dim = 768

        # Document encoding
        self.doc_strategy = 'truncate'
        self.max_chunks = 4
        self.chunk_size = 512

        # Classification
        self.temporal_bin_width = 3 # 2
        self.year_min = 2000
        self.year_max = 2023

        # Training
        self.batch_size = 32
        self.epochs = 8
        self.learning_rate = 5e-4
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
        self.save_dir = "frozen_bert_models_2000"

        # Checkpoint resumption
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
        if not isinstance(text, str):
            text = str(text)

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

        if not isinstance(text, str):
            if text is None:
                text = ""
            else:
                text = str(text)

        text = str(text).strip()

        if not text:
            text = "[EMPTY]"

        text = remove_temporal_leakage(text)

        # handle edge cases that break tokenization
        MAX_CHARS = 100000
        if len(text) > MAX_CHARS:
            text = text[:MAX_CHARS]

        text = text.replace('\x00', '')
        text = text.encode('utf-8', errors='ignore').decode('utf-8', errors='ignore')

        # check still not empty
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


class FrozenLegalBERTClassifier(nn.Module):
    """LEGAL-BERT with frozen weights and trainable classifier"""

    def __init__(self, config):
        super(FrozenLegalBERTClassifier, self).__init__()

        self.config = config

        print("Loading pretrained LEGAL-BERT")
        self.bert = AutoModel.from_pretrained(config.bert_model_name)

        print("Freezing BERT weights")
        for param in self.bert.parameters():
            param.requires_grad = False

        # only the classifier head will be trained
        self.classifier = nn.Sequential(
            nn.Dropout(config.dropout),
            nn.Linear(config.embedding_dim, config.embedding_dim // 2),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.embedding_dim // 2, config.get_num_classes())
        )

        print(f"BERT frozen")
        print(f"Classifier trainable: {self._count_classifier_params():,} params")

    def _count_classifier_params(self):
        return sum(p.numel() for p in self.classifier.parameters())

    def forward(self, input_ids, attention_mask):
        if self.config.doc_strategy == 'truncate':
            with torch.no_grad():
                outputs = self.bert(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
            pooled = outputs.last_hidden_state[:, 0, :]

        else:
            batch_size, num_chunks, seq_len = input_ids.shape

            input_ids_flat = input_ids.view(-1, seq_len)
            attention_mask_flat = attention_mask.view(-1, seq_len)

            with torch.no_grad():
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


def load_checkpoint(model, optimizer, config):
    """Load checkpoint if exists"""
    checkpoint_path = os.path.join(config.save_dir, 'checkpoint.pt')
    best_model_path = os.path.join(config.save_dir, 'best_model.pt')

    if os.path.exists(checkpoint_path):
        print(f"Loading checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path)

        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch']
        best_val_f1 = checkpoint['best_val_f1']
        history = checkpoint['history']

        print(f"Resumed from epoch {start_epoch}, best val F1: {best_val_f1:.4f}")

        return start_epoch, best_val_f1, history

    elif os.path.exists(best_model_path):
        print(f"No checkpoint found, loading from {best_model_path}")

        model_weights = torch.load(best_model_path)
        model.load_state_dict(model_weights)

        print(f"Loaded weights, starting fresh training")

        return 0, 0, {'train_loss': [], 'train_f1': [], 'val_loss': [], 'val_f1': []}

    else:
        print("No checkpoint found, starting from scratch")
        return 0, 0, {'train_loss': [], 'train_f1': [], 'val_loss': [], 'val_f1': []}


def plot_history(history, config):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    epochs = range(1, len(history['train_loss']) + 1)

    ax1.plot(epochs, history['train_loss'], 'b-', label='Train')
    ax1.plot(epochs, history['val_loss'], 'r-', label='Val')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Loss Curves (Frozen BERT)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, history['train_f1'], 'b-', label='Train')
    ax2.plot(epochs, history['val_f1'], 'r-', label='Val')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Macro-F1')
    ax2.set_title('Macro-F1 Curves (Frozen BERT)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(config.save_dir, 'training_history.png'), dpi=300)
    print(f"Plot saved to {config.save_dir}/training_history.png")


def main():
    config = FrozenLegalBERTConfig()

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
            "frozen_bert": True,
        }
    )

    device = torch.device(config.device)
    print(f"\n{'='*70}")
    print(f"Frozen LEGAL-BERT Training")
    print(f"{'='*70}")
    print(f"Device: {device}")
    print(f"Strategy: {config.doc_strategy}")
    print(f"Temporal bins: {config.get_num_classes()}")
    print(f"BERT frozen, training classifier only")
    print(f"{'='*70}\n")

    print("Loading data")

    with open(config.contracts_file, 'rb') as f:
        contracts = pickle.load(f)

    if not os.path.exists(config.cleaned_texts_file):
        raise FileNotFoundError(f"{config.cleaned_texts_file} not found!")

    with open(config.cleaned_texts_file, 'rb') as f:
        texts = pickle.load(f)

    print(f"Loaded {len(contracts)} contracts")
    print(f"Loaded {len(texts)} texts")
    assert len(contracts) == len(texts)

    print("Creating splits")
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

    print("\nLoading tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(config.bert_model_name)

    print("Creating datasets")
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

    print("\nInitializing model")
    model = FrozenLegalBERTClassifier(config).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal params: {total_params:,}")
    print(f"Trainable: {trainable_params:,} ({trainable_params/total_params*100:.1f}%)")
    print(f"Frozen: {total_params - trainable_params:,}")

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config.learning_rate,
        weight_decay=config.weight_decay
    )

    start_epoch = 0
    best_val_f1 = 0
    history = {'train_loss': [], 'train_f1': [], 'val_loss': [], 'val_f1': []}

    if config.resume_from_checkpoint:
        start_epoch, best_val_f1, history = load_checkpoint(model, optimizer, config)

    if config.use_torch_compile:
        try:
            print("\nApplying torch.compile")
            model = torch.compile(model)
            print("Model compiled")
        except Exception as e:
            print(f"torch.compile failed: {e}")
            print("Continuing without compilation")

    print(f"\n{'='*70}")
    print("Starting Training")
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
            print(f"  New best! Val F1: {best_val_f1:.4f}")
            wandb.log({"best_val_f1": best_val_f1})

        save_checkpoint(model, optimizer, epoch, best_val_f1, history, config)

    plot_history(history, config)

    print(f"\n{'='*70}")
    print("Final Test Evaluation")
    print(f"{'='*70}\n")

    model.load_state_dict(torch.load(os.path.join(config.save_dir, 'best_model.pt')))
    test_loss, test_acc, test_f1, test_preds, test_labels = evaluate(model, test_loader, device)

    print(f"Test Results:")
    print(f"  Loss: {test_loss:.4f}")
    print(f"  Accuracy: {test_acc:.4f}")
    print(f"  Macro-F1: {test_f1:.4f}")
    print(f"\nClassification Report:")
    print(classification_report(test_labels, test_preds))

    num_classes = config.get_num_classes()
    random_acc = 1.0 / num_classes
    print(f"\nBaseline:")
    print(f"  Random: {random_acc:.4f}")
    print(f"  Model: {test_acc:.4f}")
    print(f"  Improvement: {(test_acc - random_acc) / random_acc * 100:.1f}%")
    wandb.log({
        "test/loss": test_loss,
        "test/accuracy": test_acc,
        "test/f1": test_f1,
        "test/random_baseline": random_acc,
        "test/improvement": (test_acc - random_acc) / random_acc * 100,
    })

    wandb.log({"training_history": wandb.Image(os.path.join(config.save_dir, 'training_history.png'))})

    wandb.finish()

    print(f"\n{'='*70}")
    print("Training complete")
    print(f"Model saved to: {config.save_dir}/best_model.pt")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
