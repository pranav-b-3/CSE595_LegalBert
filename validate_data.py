"""
Quick script to check the data before running training.
Validates pickle files, checks for missing fields, tests tokenization.
"""

import pickle
import sys
from transformers import AutoTokenizer
from tqdm import tqdm


def validate_pickle_files(contracts_file, texts_file):
    """Load and validate pickle files"""
    print(f"Loading {contracts_file}")
    try:
        with open(contracts_file, 'rb') as f:
            contracts = pickle.load(f)
        print(f"Got {len(contracts)} contracts")
    except Exception as e:
        print(f"Error loading contracts: {e}")
        return None, None

    print(f"\nLoading {texts_file}")
    try:
        with open(texts_file, 'rb') as f:
            texts = pickle.load(f)
        print(f"Got {len(texts)} texts")
    except Exception as e:
        print(f"Error loading texts: {e}")
        return contracts, None

    return contracts, texts


def validate_lengths(contracts, texts):
    """Check if contracts and texts have matching lengths"""
    print(f"\nChecking lengths")
    if len(contracts) != len(texts):
        print(f"Length mismatch: {len(contracts)} contracts vs {len(texts)} texts")
        return False
    else:
        print(f"Lengths match: {len(contracts)} items")
        return True


def validate_contracts(contracts):
    """Validate contract structure and year field"""
    print(f"\nChecking contracts structure")

    issues = []
    year_min, year_max = float('inf'), float('-inf')

    for idx, contract in enumerate(contracts):
        # Check if it's a dict
        if not isinstance(contract, dict):
            issues.append(f"Index {idx}: Not a dict (type: {type(contract)})")
            continue

        # Check for 'year' field
        if 'year' not in contract:
            issues.append(f"Index {idx}: Missing 'year' field")
            continue

        year = contract['year']
        if not isinstance(year, (int, float)):
            issues.append(f"Index {idx}: Invalid year type (type: {type(year)}, value: {year})")
            continue

        year_min = min(year_min, year)
        year_max = max(year_max, year)

    if issues:
        print(f"Found {len(issues)} issues:")
        for issue in issues[:10]:
            print(f"  {issue}")
        if len(issues) > 10:
            print(f"  ... and {len(issues) - 10} more")
        return False
    else:
        print(f"All contracts look good")
        print(f"  Year range: {year_min} - {year_max}")
        return True


def validate_texts(texts):
    """Validate text data types"""
    print(f"\nChecking text data types")

    type_counts = {}
    none_count = 0
    empty_count = 0
    problematic_indices = []

    for idx, text in enumerate(texts):
        text_type = type(text).__name__
        type_counts[text_type] = type_counts.get(text_type, 0) + 1

        if text is None:
            none_count += 1
            problematic_indices.append((idx, "None"))
        elif isinstance(text, str):
            if not text.strip():
                empty_count += 1
                problematic_indices.append((idx, "Empty string"))
        else:
            # Try to convert to string
            try:
                str_text = str(text)
                if not str_text.strip():
                    problematic_indices.append((idx, f"Empty after str() conversion from {text_type}"))
            except Exception as e:
                problematic_indices.append((idx, f"Cannot convert {text_type} to str: {e}"))

    print(f"\nText type distribution:")
    for text_type, count in sorted(type_counts.items(), key=lambda x: -x[1]):
        print(f"  {text_type}: {count} ({count/len(texts)*100:.1f}%)")

    if none_count > 0:
        print(f"\nFound {none_count} None values")
    if empty_count > 0:
        print(f"Found {empty_count} empty strings")

    if problematic_indices:
        print(f"\nFound {len(problematic_indices)} problematic texts:")
        for idx, issue in problematic_indices[:10]:
            print(f"  Index {idx}: {issue}")
        if len(problematic_indices) > 10:
            print(f"  ... and {len(problematic_indices) - 10} more")

    return len(problematic_indices) == 0


def validate_tokenization(texts, model_name="nlpaueb/legal-bert-base-uncased",
                         chunk_size=512, sample_size=100):
    """Test tokenization on a sample of texts"""
    print(f"\nTesting tokenization (sampling {sample_size} texts)")

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        print(f"Loaded tokenizer: {model_name}")
    except Exception as e:
        print(f"✗ Error loading tokenizer: {e}")
        return False

    # Sample indices evenly distributed
    if len(texts) <= sample_size:
        sample_indices = range(len(texts))
    else:
        step = len(texts) // sample_size
        sample_indices = range(0, len(texts), step)[:sample_size]

    failed_indices = []

    for idx in tqdm(sample_indices, desc="Tokenizing samples"):
        text = texts[idx]

        # Convert to string as the dataset would
        if not isinstance(text, str):
            if text is None:
                text = ""
            else:
                text = str(text)

        text = str(text).strip()
        if not text:
            text = "[EMPTY]"

        # Apply the fixes
        MAX_CHARS = 100000
        if len(text) > MAX_CHARS:
            text = text[:MAX_CHARS]

        text = text.replace('\x00', '')
        text = text.encode('utf-8', errors='ignore').decode('utf-8', errors='ignore')

        if not text.strip():
            text = "[EMPTY]"

        try:
            encoding = tokenizer(
                text,
                max_length=chunk_size,
                truncation=True,
                padding='max_length',
                return_tensors='pt'
            )
            # Verify output shape
            if encoding['input_ids'].shape != (1, chunk_size):
                failed_indices.append((idx, f"Wrong shape: {encoding['input_ids'].shape}"))
        except Exception as e:
            failed_indices.append((idx, f"Error: {str(e)[:100]}"))

    if failed_indices:
        print(f"\nTokenization failed for {len(failed_indices)} samples:")
        for idx, error in failed_indices[:5]:
            print(f"  Index {idx}: {error}")
        if len(failed_indices) > 5:
            print(f"  ... and {len(failed_indices) - 5} more")
        return False
    else:
        print(f"All {len(sample_indices)} samples tokenized OK")
        return True


def full_dataset_test(contracts, texts, model_name="nlpaueb/legal-bert-base-uncased",
                     chunk_size=512, year_min=2000, year_max=2023, temporal_bin_width=3):
    """Test full iteration through dataset as if training"""
    print(f"\nRunning full dataset test")

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
    except Exception as e:
        print(f"Error loading tokenizer: {e}")
        return False

    def get_temporal_bin(year):
        return (year - year_min) // temporal_bin_width

    failed_indices = []

    for idx in tqdm(range(len(contracts)), desc="Full dataset iteration"):
        try:
            contract = contracts[idx]
            text = texts[idx]

            # Process text exactly as dataset does
            if not isinstance(text, str):
                if text is None:
                    text = ""
                else:
                    text = str(text)

            text = str(text).strip()
            if not text:
                text = "[EMPTY]"

            # Apply the fixes from frozen_legalbert.py
            MAX_CHARS = 100000
            if len(text) > MAX_CHARS:
                text = text[:MAX_CHARS]

            text = text.replace('\x00', '')
            text = text.encode('utf-8', errors='ignore').decode('utf-8', errors='ignore')

            if not text.strip():
                text = "[EMPTY]"

            # Tokenize
            encoding = tokenizer(
                text,
                max_length=chunk_size,
                truncation=True,
                padding='max_length',
                return_tensors='pt'
            )

            # Get label
            year = contract['year']
            label = get_temporal_bin(year)

            # Verify outputs
            assert encoding['input_ids'].shape == (1, chunk_size)
            assert encoding['attention_mask'].shape == (1, chunk_size)
            assert isinstance(label, int)

        except Exception as e:
            failed_indices.append((idx, str(e)[:200]))
            if len(failed_indices) >= 10:
                print(f"\nStopping after 10 failures")
                break

    if failed_indices:
        print(f"\nDataset iteration failed for {len(failed_indices)} items:")
        for idx, error in failed_indices:
            print(f"  Index {idx}: {error}")
        return False
    else:
        print(f"Full dataset iteration successful ({len(contracts)} items)")
        return True


def main():
    contracts_file = "contracts_sample.pkl"
    texts_file = "X_texts_cleaned_2000.pkl"

    print("="*70)
    print("Data Validation")
    print("="*70)

    # Load files
    contracts, texts = validate_pickle_files(contracts_file, texts_file)
    if contracts is None or texts is None:
        print("\nFailed to load data files")
        sys.exit(1)

    # Validate lengths
    if not validate_lengths(contracts, texts):
        print("\nLength validation failed")
        sys.exit(1)

    # Validate contracts
    if not validate_contracts(contracts):
        print("\nContract validation failed")
        sys.exit(1)

    # Validate texts
    validate_texts(texts)

    # Test tokenization on sample
    if not validate_tokenization(texts, sample_size=100):
        print("\nTokenization validation failed")
        sys.exit(1)

    # Full dataset test
    if not full_dataset_test(contracts, texts):
        print("\nFull dataset test failed")
        sys.exit(1)

    print("\n" + "="*70)
    print("All validations passed")
    print("="*70)
    print("\nData looks good, ready for training")

if __name__ == "__main__":
    main()
