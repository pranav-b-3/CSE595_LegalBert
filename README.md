# Legal Contract Temporal Classification

Training LEGAL-BERT to predict the year a legal contract was written based on text content.

## Files

### Training Scripts

**frozen_legalbert.py**
Trains a LEGAL-BERT model with frozen pretrained weights. Only the classification head gets trained, which is faster and uses less memory. Good starting point for quick experiments.

**unfrozen_legalbert.py**
Fine-tunes the entire LEGAL-BERT model (unfreezes all layers). Starts from the frozen checkpoint and trains everything end-to-end. Takes longer but usually gets better performance.

**evaluate_model.py**
Evaluates a trained model on validation and test sets. Generates confusion matrices, per-class metrics, and "off-by" analysis showing how many temporal bins the predictions are off by. Saves plots and detailed reports.

### Data Validation

**validate_data.py**
Checks the pickle files before training. Validates that contracts and texts match up, tests tokenization on samples, and runs through the full dataset to catch any issues early.

### Shell Scripts

**run_frozen_legalbert.sh**
SLURM batch script to run frozen BERT training on GPU. Sets up the environment and launches frozen_legalbert.py.

**run_unfrozen_legalbert.sh**
SLURM batch script for unfrozen fine-tuning. Runs unfrozen_legalbert.py with GPU allocation.

**run_validate_data.sh**
SLURM batch script to validate the data. Doesn't need GPU so runs on standard partition.

## Data Files

- `contracts_sample.pkl` - Contract metadata with year labels
- `X_texts_cleaned_2000.pkl` - Cleaned contract text (2000 onwards)

## Output Directories

- `frozen_bert_models_2000/` - Checkpoints and models from frozen training
- `unfrozen_bert_models_2000/` - Checkpoints and models from unfrozen training
- `frozen_bert_models_2000/evaluation/` - Evaluation plots and reports

## Workflow

1. Run validation: `sbatch run_validate_data.sh`
2. Train frozen model: `sbatch run_frozen_legalbert.sh`
3. Fine-tune unfrozen: `sbatch run_unfrozen_legalbert.sh`
4. Evaluate: `python evaluate_model.py`

## Model Details

Uses nlpaueb/legal-bert-base-uncased as the base model. Temporal bins are 3 years wide (e.g., 2000-2002, 2003-2005). The model learns to classify contracts into these bins based on language patterns.

Key preprocessing: strips out explicit year references and dates to prevent the model from cheating by just finding "2020" in the text.
