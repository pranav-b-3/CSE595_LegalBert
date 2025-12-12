"""
Evaluate the trained model on test/val sets.
Generates confusion matrices, per-class metrics, off-by analysis.
"""

import os
import pickle
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report,
    confusion_matrix, precision_recall_fscore_support
)
from transformers import AutoTokenizer, AutoModel
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import re


def remove_temporal_leakage(text, year_min=1990, year_max=2030):
    """Strip out years and dates so the model can't cheat."""
    for year in range(year_min, year_max + 1):
        text = re.sub(r'\b' + str(year) + r'\b', '[YEAR]', text)
    text = re.sub(r"'\d{2}\b", "'[YY]", text)
    text = re.sub(r'\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b', '[DATE]', text)
    text = re.sub(r'\b\[YEAR\]-\d{2}-\d{2}\b', '[DATE]', text)
    return text


class EvalConfig:
    """Config settings for evaluation"""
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
        self.temporal_bin_width = 3
        self.year_min = 2000
        self.year_max = 2023

        # System
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.batch_size = 32
        self.num_workers = 1
        self.random_seed = 42

        # Splits (must match training)
        self.test_split = 0.2
        self.val_split = 0.1

        # Model path
        self.model_dir = "frozen_bert_models_2000"
        self.model_path = os.path.join(self.model_dir, "best_model.pt")

        # Output
        self.output_dir = os.path.join(self.model_dir, "evaluation")

        # Regularization
        self.dropout = 0.3

    def get_num_classes(self):
        num_years = self.year_max - self.year_min + 1
        return (num_years + self.temporal_bin_width - 1) // self.temporal_bin_width

    def get_temporal_bin(self, year):
        return (year - self.year_min) // self.temporal_bin_width

    def get_bin_year_range(self, bin_idx):
        """Get year range for a bin"""
        start_year = self.year_min + (bin_idx * self.temporal_bin_width)
        end_year = min(start_year + self.temporal_bin_width - 1, self.year_max)
        return start_year, end_year


class SimpleContractDataset(Dataset):
    """Dataset for evaluation"""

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

    def __getitem__(self, idx):
        contract = self.contracts[idx]
        text = self.texts[idx]

        if not isinstance(text, str):
            text = "" if text is None else str(text)

        text = str(text).strip()
        if not text:
            text = "[EMPTY]"

        text = remove_temporal_leakage(text)

        MAX_CHARS = 100000
        if len(text) > MAX_CHARS:
            text = text[:MAX_CHARS]

        text = text.replace('\x00', '')
        text = text.encode('utf-8', errors='ignore').decode('utf-8', errors='ignore')

        if not text.strip():
            text = "[EMPTY]"

        year = contract['year']
        label = self.config.get_temporal_bin(year)

        input_ids, attention_mask = self._encode_truncate(text)

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'label': torch.tensor(label, dtype=torch.long),
            'year': year
        }


class FrozenLegalBERTClassifier(nn.Module):
    """LEGAL-BERT with frozen weights and trainable classifier head"""

    def __init__(self, config):
        super(FrozenLegalBERTClassifier, self).__init__()
        self.config = config

        self.bert = AutoModel.from_pretrained(config.bert_model_name)

        for param in self.bert.parameters():
            param.requires_grad = False

        self.classifier = nn.Sequential(
            nn.Dropout(config.dropout),
            nn.Linear(config.embedding_dim, config.embedding_dim // 2),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.embedding_dim // 2, config.get_num_classes())
        )

    def forward(self, input_ids, attention_mask):
        with torch.no_grad():
            outputs = self.bert(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
        pooled = outputs.last_hidden_state[:, 0, :]
        logits = self.classifier(pooled)
        return logits


def evaluate_dataset(model, dataloader, device, config, dataset_name="Test"):
    """Run evaluation and get metrics"""
    model.eval()

    all_preds = []
    all_labels = []
    all_years = []
    all_probs = []

    print(f"\nEvaluating {dataset_name} set")
    with torch.no_grad():
        for batch in tqdm(dataloader, desc=f"Evaluating {dataset_name}"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)
            years = batch['year'].numpy()

            logits = model(input_ids, attention_mask)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(logits, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_years.extend(years)
            all_probs.extend(probs.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_years = np.array(all_years)
    all_probs = np.array(all_probs)

    accuracy = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)

    # how many bins off are the predictions?
    off_by = np.abs(all_preds - all_labels)

    results = {
        'predictions': all_preds,
        'labels': all_labels,
        'years': all_years,
        'probabilities': all_probs,
        'accuracy': accuracy,
        'macro_f1': macro_f1,
        'off_by': off_by,
    }

    return results


def plot_confusion_matrix(y_true, y_pred, config, output_path, dataset_name="Test"):
    """Plot confusion matrix"""
    num_classes = config.get_num_classes()
    cm = confusion_matrix(y_true, y_pred, labels=range(num_classes))

    # Create bin labels
    bin_labels = []
    for i in range(num_classes):
        start, end = config.get_bin_year_range(i)
        bin_labels.append(f"{start}-{end}")

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=bin_labels, yticklabels=bin_labels)
    plt.title(f'Confusion Matrix - {dataset_name} Set')
    plt.ylabel('True Bin')
    plt.xlabel('Predicted Bin')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved confusion matrix: {output_path}")


def plot_off_by_distribution(off_by, output_path, dataset_name="Test"):
    """Plot how far off predictions are"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Histogram of off-by values
    max_off = max(off_by)
    bins = range(0, max_off + 2)
    counts, _, _ = ax1.hist(off_by, bins=bins, edgecolor='black', alpha=0.7)
    ax1.set_xlabel('Bins Off (Absolute Error)')
    ax1.set_ylabel('Count')
    ax1.set_title(f'Prediction Error Distribution - {dataset_name} Set')
    ax1.grid(True, alpha=0.3)

    # Add percentage labels on bars
    total = len(off_by)
    for i, count in enumerate(counts):
        if count > 0:
            percentage = (count / total) * 100
            ax1.text(i, count, f'{percentage:.1f}%', ha='center', va='bottom')

    # Cumulative distribution
    sorted_off = np.sort(off_by)
    cumulative = np.arange(1, len(sorted_off) + 1) / len(sorted_off) * 100
    ax2.plot(sorted_off, cumulative, linewidth=2)
    ax2.set_xlabel('Bins Off (Absolute Error)')
    ax2.set_ylabel('Cumulative Percentage (%)')
    ax2.set_title(f'Cumulative Error Distribution - {dataset_name} Set')
    ax2.grid(True, alpha=0.3)
    ax2.axhline(y=50, color='r', linestyle='--', alpha=0.5, label='50th percentile')
    ax2.axhline(y=90, color='orange', linestyle='--', alpha=0.5, label='90th percentile')
    ax2.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved off-by distribution: {output_path}")


def plot_per_class_metrics(y_true, y_pred, config, output_path, dataset_name="Test"):
    """Plot precision/recall/F1 for each class"""
    num_classes = config.get_num_classes()
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=range(num_classes), zero_division=0
    )

    # Create bin labels
    bin_labels = []
    for i in range(num_classes):
        start, end = config.get_bin_year_range(i)
        bin_labels.append(f"{start}-{end}")

    x = np.arange(num_classes)
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(x - width, precision, width, label='Precision', alpha=0.8)
    ax.bar(x, recall, width, label='Recall', alpha=0.8)
    ax.bar(x + width, f1, width, label='F1-Score', alpha=0.8)

    ax.set_xlabel('Temporal Bin')
    ax.set_ylabel('Score')
    ax.set_title(f'Per-Class Metrics - {dataset_name} Set')
    ax.set_xticks(x)
    ax.set_xticklabels(bin_labels, rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim([0, 1])

    # Add support counts on top
    for i, sup in enumerate(support):
        ax.text(i, 1.02, f'n={sup}', ha='center', fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved per-class metrics: {output_path}")


def remove_orig_mod_prefix_recursive(d, prefix="_orig_mod."):
    """Remove _orig_mod prefix from dict keys (torch.compile artifact)"""
    new_dict = {}
    for key, value in d.items():
        if type(key) == str:
            new_key = key[len(prefix):] if key.startswith(prefix) else key

            # recurse on nested dicts
            if isinstance(value, dict):
                new_dict[new_key] = remove_orig_mod_prefix_recursive(value, prefix)
            else:
                new_dict[new_key] = value

    return new_dict


def print_detailed_metrics(results, config, dataset_name="Test"):
    """Print out the metrics"""
    print(f"\n{'='*70}")
    print(f"{dataset_name} Set - Detailed Metrics")
    print(f"{'='*70}")

    print(f"\nOverall Performance:")
    print(f"  Accuracy: {results['accuracy']:.4f}")
    print(f"  Macro-F1: {results['macro_f1']:.4f}")

    print(f"\nPrediction Errors (bins off):")
    off_by = results['off_by']
    print(f"  Mean: {np.mean(off_by):.3f} bins")
    print(f"  Median: {np.median(off_by):.1f} bins")
    print(f"  Max: {np.max(off_by)} bins")

    print(f"\n  Breakdown:")
    total = len(off_by)
    for i in range(int(np.max(off_by)) + 1):
        count = np.sum(off_by == i)
        pct = (count / total) * 100
        if i == 0:
            print(f"    Exact match (0 bins off): {count:4d} ({pct:5.1f}%)")
        else:
            print(f"    Off by {i} bin(s):          {count:4d} ({pct:5.1f}%)")

    within_1 = np.sum(off_by <= 1) / total * 100
    within_2 = np.sum(off_by <= 2) / total * 100
    print(f"\n  Within 1 bin: {within_1:.1f}%")
    print(f"  Within 2 bins: {within_2:.1f}%")

    print(f"\nPer-Class Breakdown:")
    num_classes = config.get_num_classes()
    precision, recall, f1, support = precision_recall_fscore_support(
        results['labels'], results['predictions'],
        labels=range(num_classes), zero_division=0
    )

    print(f"  {'Bin':<12} {'Years':<12} {'Samples':<8} {'Prec':<6} {'Rec':<6} {'F1':<6}")
    print(f"  {'-'*60}")
    for i in range(num_classes):
        start, end = config.get_bin_year_range(i)
        year_range = f"{start}-{end}"
        print(f"  Bin {i:<7} {year_range:<12} {support[i]:<8} "
              f"{precision[i]:<6.3f} {recall[i]:<6.3f} {f1[i]:<6.3f}")

    print(f"\n{'='*70}\n")


def main():
    config = EvalConfig()

    os.makedirs(config.output_dir, exist_ok=True)

    print(f"\n{'='*70}")
    print(f"Model Evaluation")
    print(f"{'='*70}")
    print(f"Model: {config.model_path}")
    print(f"Device: {config.device}")
    print(f"Output: {config.output_dir}")
    print(f"{'='*70}\n")

    if not os.path.exists(config.model_path):
        raise FileNotFoundError(f"Model not found: {config.model_path}")

    print("Loading data")
    with open(config.contracts_file, 'rb') as f:
        contracts = pickle.load(f)

    with open(config.cleaned_texts_file, 'rb') as f:
        texts = pickle.load(f)

    print(f"Loaded {len(contracts)} contracts")

    # splits must match training
    print("\nCreating splits (same as training)")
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

    print(f"Val: {len(val_contracts)}, Test: {len(test_contracts)}")

    print("\nLoading tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(config.bert_model_name)

    print("Creating datasets")
    val_dataset = SimpleContractDataset(val_contracts, val_texts, config, tokenizer)
    test_dataset = SimpleContractDataset(test_contracts, test_texts, config, tokenizer)

    val_loader = DataLoader(
        val_dataset, batch_size=config.batch_size, shuffle=False,
        num_workers=config.num_workers
    )
    test_loader = DataLoader(
        test_dataset, batch_size=config.batch_size, shuffle=False,
        num_workers=config.num_workers
    )

    print("\nLoading model")
    device = torch.device(config.device)
    model = FrozenLegalBERTClassifier(config).to(device)

    checkpoint = torch.load(config.model_path, map_location=device)

    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
        print(f"Loaded from checkpoint")
    else:
        state_dict = checkpoint
        print(f"Loaded model weights")

    # handle torch.compile prefix if present
    if any(key.startswith('_orig_mod.') for key in state_dict.keys()):
        print(f"Removing _orig_mod prefix from torch.compile")
        state_dict = remove_orig_mod_prefix_recursive(state_dict)

    model.load_state_dict(state_dict)
    print("Model loaded")

    val_results = evaluate_dataset(model, val_loader, device, config, "Validation")
    test_results = evaluate_dataset(model, test_loader, device, config, "Test")

    print_detailed_metrics(val_results, config, "Validation")
    print_detailed_metrics(test_results, config, "Test")

    print("\nGenerating visualizations")

    plot_confusion_matrix(
        val_results['labels'], val_results['predictions'], config,
        os.path.join(config.output_dir, 'confusion_matrix_val.png'),
        "Validation"
    )
    plot_confusion_matrix(
        test_results['labels'], test_results['predictions'], config,
        os.path.join(config.output_dir, 'confusion_matrix_test.png'),
        "Test"
    )

    plot_off_by_distribution(
        val_results['off_by'],
        os.path.join(config.output_dir, 'off_by_distribution_val.png'),
        "Validation"
    )
    plot_off_by_distribution(
        test_results['off_by'],
        os.path.join(config.output_dir, 'off_by_distribution_test.png'),
        "Test"
    )

    plot_per_class_metrics(
        val_results['labels'], val_results['predictions'], config,
        os.path.join(config.output_dir, 'per_class_metrics_val.png'),
        "Validation"
    )
    plot_per_class_metrics(
        test_results['labels'], test_results['predictions'], config,
        os.path.join(config.output_dir, 'per_class_metrics_test.png'),
        "Test"
    )

    print("\nSaving classification reports")
    with open(os.path.join(config.output_dir, 'classification_report_val.txt'), 'w') as f:
        f.write("Validation Set Classification Report\n")
        f.write("="*70 + "\n\n")
        f.write(classification_report(
            val_results['labels'], val_results['predictions'],
            target_names=[f"Bin {i} ({config.get_bin_year_range(i)[0]}-{config.get_bin_year_range(i)[1]})"
                         for i in range(config.get_num_classes())]
        ))

    with open(os.path.join(config.output_dir, 'classification_report_test.txt'), 'w') as f:
        f.write("Test Set Classification Report\n")
        f.write("="*70 + "\n\n")
        f.write(classification_report(
            test_results['labels'], test_results['predictions'],
            target_names=[f"Bin {i} ({config.get_bin_year_range(i)[0]}-{config.get_bin_year_range(i)[1]})"
                         for i in range(config.get_num_classes())]
        ))

    print(f"\n{'='*70}")
    print("Evaluation Complete!")
    print(f"All results saved to: {config.output_dir}/")
    print(f"{'='*70}\n")

    print("Summary:")
    print(f"  Validation - Acc: {val_results['accuracy']:.4f}, F1: {val_results['macro_f1']:.4f}, "
          f"Mean Off-by: {np.mean(val_results['off_by']):.3f}")
    print(f"  Test       - Acc: {test_results['accuracy']:.4f}, F1: {test_results['macro_f1']:.4f}, "
          f"Mean Off-by: {np.mean(test_results['off_by']):.3f}")
    print()


if __name__ == "__main__":
    main()
