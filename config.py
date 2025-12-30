# Configuration file for the antimicrobial classification model

# Dataset configuration
DATASET_CONFIG = {
    'file_path': 'data/processed/combined_bioassay_data.tsv',
    'sep': '\t',
    'smiles_col': 'compound_smiles',
    'label_col': 'best_class',
    'sample_size': None,  # Set to integer to use only N samples for testing
    'random_seed': 42     # For reproducibility
}

# Fingerprint generation configuration
FINGERPRINT_CONFIG = {
    'radius': 3,
    'n_bits': 2048,
    'batch_size': 1000,   # Batch size for fingerprint generation
    'show_progress': True  # Show progress bar
}

# Model training configuration
MODEL_CONFIG = {
    'model_type': 'random_forest',  # Currently only random_forest supported
    'n_estimators': 100,
    'n_jobs': -1,  # Use all available cores
    'random_state': 42,
    'save_model': True,
    'model_path': 'models/antimicrobial_model.pkl'
}

# Data splitting configuration
SPLIT_CONFIG = {
    'test_size': 0.2,
    'stratify': True,
    'random_state': 42
}

# SMOTE configuration
SMOTE_CONFIG = {
    'apply_smote': True,
    'random_state': 42
}

# Output configuration
OUTPUT_CONFIG = {
    'save_results': True,
    'results_path': 'results/',
    'verbose': True,
    'show_feature_importance': True,
    'top_features': 20
}

# Logging configuration
LOGGING_CONFIG = {
    'level': 'INFO',
    'log_file': 'logs/antimicrobial_model.log',
    'format': '%(asctime)s - %(levelname)s - %(message)s'
}
