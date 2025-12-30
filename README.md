# Antimicrobial Classification Model

This project reproduces the Random Forest classifier from the paper "Predicting Antimicrobial Class Specificity" using the author's real dataset.

## Overview

The paper trains a Random Forest model to classify compounds into pathogen targets (Gram-positive, Gram-negative, Fungi, Acid-fast, Inactive) using molecular fingerprints. The authors emphasize that SMOTE (oversampling) improves performance.

## Dataset

The dataset is available from:
- GitHub: https://github.com/IMI-COMBINE/broad_spectrum_prediction
- Zenodo: https://zenodo.org/record/13868088

### Dataset Structure

The main dataset file is located in `data/processed/combined_bioassay_data.tsv` and contains:
- SMILES strings for molecular structures
- Activity/Pathogen labels (Gram-positive, Gram-negative, Fungi, Acid-fast, Inactive)

## Installation

### Prerequisites

- Python 3.7 or higher
- pip package manager

### Install Dependencies

```bash
pip install pandas numpy rdkit scikit-learn imbalanced-learn tqdm
```

### RDKit Installation

RDKit may require special installation depending on your operating system:

**Windows:**
```bash
pip install rdkit
```

**Linux/Mac:**
```bash
conda install -c conda-forge rdkit
```

## Configuration

The project now uses a centralized configuration system. All parameters are stored in `config.py` and can be easily adjusted:

### Key Configuration Parameters

| Section | Parameter | Description | Default |
|---------|-----------|-------------|---------|
| **Dataset** | `file_path` | Path to dataset file | `data/processed/combined_bioassay_data.tsv` |
| **Dataset** | `sample_size` | Number of samples to use (None for all) | `None` |
| **Fingerprint** | `radius` | Morgan fingerprint radius | `3` |
| **Fingerprint** | `n_bits` | Number of bits in fingerprint | `2048` |
| **Fingerprint** | `batch_size` | Batch size for fingerprint generation | `1000` |
| **Model** | `n_estimators` | Number of decision trees | `100` |
| **Model** | `n_jobs` | Number of parallel jobs | `-1` (all cores) |
| **Split** | `test_size` | Test set size | `0.2` |
| **SMOTE** | `apply_smote` | Whether to apply SMOTE | `True` |
| **Output** | `save_model` | Whether to save trained model | `True` |
| **Output** | `save_results` | Whether to save results | `True` |

## Usage

### Step 1: Download the Dataset

1. **Option 1: Using the provided download script**
   ```bash
   python download_from_github.py
   ```

2. **Option 2: Manual download**
   - Clone the GitHub repository: `git clone https://github.com/IMI-COMBINE/broad_spectrum_prediction.git`
   - Or download from Zenodo: https://zenodo.org/record/13868088
   - Extract the dataset file to `data/processed/combined_bioassay_data.tsv`

### Step 2: Configure the Model

Edit `config.py` to adjust parameters as needed:

```python
# Example: Use only 1000 samples for quick testing
DATASET_CONFIG = {
    'sample_size': 1000
}

# Example: Reduce fingerprint size for faster processing
FINGERPRINT_CONFIG = {
    'n_bits': 1024
}
```

### Step 3: Run the Script

```bash
python antimicrobial_classification.py
```

## Script Workflow

The updated script follows these enhanced steps:

1. **Data Loading**: Load and validate the dataset
2. **Data Cleaning & Preprocessing**: 
   - Remove entries with missing SMILES
   - Encode labels to integers
   - Validate dataset structure
3. **Feature Engineering**: 
   - Generate Morgan Fingerprints in batches
   - Show progress bar with real-time status
   - Detailed error logging for invalid SMILES
4. **Stratified Splitting**: 
   - 80/20 train-test split with class preservation
   - Optional data sampling for quick testing
5. **Imbalance Handling (SMOTE)**: 
   - Apply SMOTE only on training set
   - Graceful fallback if SMOTE fails
6. **Model Training**: 
   - Random Forest with configurable parameters
   - Automatic model saving
7. **Evaluation & Reporting**: 
   - Cohen's Kappa Score (main metric)
   - Classification report with precision, recall, F1
   - Confusion matrix
   - Top feature importance
   - Automatic results saving

## Expected Output

The script will output:

1. **Configuration summary** at the beginning
2. **Step-by-step execution status** with progress bars
3. **Dataset information** (shape, columns, sample rows)
4. **Class distribution** before and after processing
5. **Fingerprint generation statistics** with success/failure counts
6. **Training and test set sizes** with class distributions
7. **SMOTE augmentation statistics**
8. **Model training confirmation**
9. **Cohen's Kappa Score** (main comparison metric)
10. **Full classification report** (Precision, Recall, F1 for each class)
11. **Confusion matrix**
12. **Top 20 important features**
13. **Execution summary** with performance comparison to paper

## Performance Benchmark

The paper reports:
- **Best Model**: Random Forest with MHFP6 fingerprint
- **Accuracy**: 75.9%
- **Cohen's Kappa Score**: 0.68

Your model's performance should be compared against these benchmarks.

## File Structure

```
broad-spectrum-prediction/
├── antimicrobial_classification.py    # Main classification script
├── config.py                           # Configuration file
├── utils.py                            # Utility functions
├── download_from_github.py             # Dataset download script
├── check_dataset.py                    # Dataset validation script
├── README.md                           # This file
├── data/                               # Dataset directory
│   └── processed/
│       └── combined_bioassay_data.tsv  # Main dataset file
├── models/                             # Saved models
├── results/                            # Generated results
└── logs/                               # Log files
```

## Troubleshooting

### Common Issues and Solutions

#### 1. Dataset Not Found Error

**Error Message**: `ERROR: Dataset file not found!`

**Solutions**:
- Ensure the dataset file exists in the specified location
- Run the download script: `python download_from_github.py`
- Verify the file path in `config.py` is correct
- Check if you have downloaded the dataset from the correct source

#### 2. RDKit Import Error

**Error Message**: `ImportError: No module named rdkit`

**Solutions**:
- Ensure RDKit is properly installed
- Try installing via conda: `conda install -c conda-forge rdkit`
- Check your Python environment
- Verify RDKit compatibility with your Python version

#### 3. Memory Issues

**Symptoms**: Script crashes with memory error or runs very slowly

**Solutions**:
- Reduce `n_bits` in fingerprint generation (e.g., from 2048 to 1024)
- Reduce `n_estimators` in Random Forest (e.g., from 100 to 50)
- Use `sample_size` in `config.py` to process fewer samples
- Increase `batch_size` for fingerprint generation
- Close other memory-intensive applications

#### 4. SSL Certificate Errors

**Error Message**: `SSLCertVerificationError: certificate verify failed`

**Solutions**:
- Ensure your system has up-to-date SSL certificates
- The download script automatically bypasses SSL verification
- For manual downloads, use a browser to download the dataset

#### 5. SMOTE Application Error

**Error Message**: `ValueError: Expected n_neighbors <= n_samples, but n_samples = X, n_neighbors = 6`

**Solutions**:
- The script will automatically continue without SMOTE if it fails
- This typically happens with very small datasets
- Increase the sample size or disable SMOTE in `config.py`

#### 6. Slow Execution

**Symptoms**: Script takes a long time to complete

**Solutions**:
- Ensure `n_jobs` is set to `-1` in `config.py` to use all cores
- Reduce `n_estimators` for faster training
- Use `sample_size` to process fewer samples for testing
- Reduce `n_bits` for faster fingerprint generation

## Performance Optimization Tips

### For Quick Testing

```python
# In config.py
DATASET_CONFIG['sample_size'] = 1000  # Use only 1000 samples
FINGERPRINT_CONFIG['n_bits'] = 1024    # Smaller fingerprints
MODEL_CONFIG['n_estimators'] = 50      # Fewer trees
```

### For Maximum Performance

```python
# In config.py
DATASET_CONFIG['sample_size'] = None   # Use all samples
FINGERPRINT_CONFIG['n_bits'] = 2048    # Full fingerprint size
MODEL_CONFIG['n_estimators'] = 200     # More trees for better accuracy
MODEL_CONFIG['n_jobs'] = -1            # Use all cores
```

## Logs

The script generates detailed logs in the `logs/` directory. These logs include:
- Execution steps and timestamps
- Error messages with tracebacks
- Dataset validation results
- SMILES parsing failures
- Model training and evaluation metrics

Logs can be very helpful for debugging issues.

## Results

The script saves results to the `results/` directory, including:
- Classification report (text file)
- Confusion matrix (numpy file)
- Metrics summary (CSV file)

## Model Saving

The trained model is saved to `models/antimicrobial_model.pkl` by default. You can load this model later for predictions without retraining.

## Citation

If you use this code or the original dataset, please cite the paper:

```
[Add proper citation when available]
```

## License

This project follows the license of the original repository: https://github.com/IMI-COMBINE/broad_spectrum_prediction

## Contact

For questions or issues, please refer to the original GitHub repository or Zenodo record.

## Changelog

### Version 2.0 (Latest)
- Centralized configuration system
- Enhanced error handling and logging
- Batch processing for fingerprint generation
- Progress bars and real-time status
- Automatic results and model saving
- Comprehensive dataset validation
- Graceful fallbacks for failures
- Detailed troubleshooting guide
- Performance optimization tips
- Sample dataset support for quick testing
