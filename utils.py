import logging
import os
import sys
import pickle
from datetime import datetime
from typing import Any, List, Dict, Optional

import numpy as np
import pandas as pd
from tqdm import tqdm


def setup_logging(log_config: Dict[str, Any]) -> logging.Logger:
    """
    Set up logging configuration.
    """
    # Create logs directory if it doesn't exist
    log_dir = os.path.dirname(log_config['log_file'])
    if log_dir and not os.path.exists(log_dir):
        os.makedirs(log_dir, exist_ok=True)
    
    # Configure logging
    logging.basicConfig(
        level=getattr(logging, log_config['level']),
        format=log_config['format'],
        handlers=[
            logging.FileHandler(log_config['log_file'], mode='w'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    return logging.getLogger(__name__)


class ProgressTracker:
    """
    Progress tracker with tqdm integration.
    """
    def __init__(self, total: int, desc: str = "Processing", show: bool = True):
        self.total = total
        self.desc = desc
        self.show = show
        self.pbar = None
        
    def __enter__(self):
        if self.show:
            self.pbar = tqdm(total=self.total, desc=self.desc, unit="samples")
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.pbar:
            self.pbar.close()
    
    def update(self, n: int = 1):
        """Update progress bar."""
        if self.pbar:
            self.pbar.update(n)
    
    def set_description(self, desc: str):
        """Update progress bar description."""
        if self.pbar:
            self.pbar.set_description(desc)


class BatchProcessor:
    """
    Batch processor for large datasets.
    """
    def __init__(self, batch_size: int = 1000):
        self.batch_size = batch_size
    
    def process(self, data: List[Any], func: callable, **kwargs) -> List[Any]:
        """
        Process data in batches using the provided function.
        """
        results = []
        total_batches = (len(data) + self.batch_size - 1) // self.batch_size
        
        for i in range(total_batches):
            start_idx = i * self.batch_size
            end_idx = min((i + 1) * self.batch_size, len(data))
            batch = data[start_idx:end_idx]
            
            batch_results = func(batch, **kwargs)
            results.extend(batch_results)
        
        return results


class ModelManager:
    """
    Manager for saving and loading models.
    """
    @staticmethod
    def save_model(model: Any, file_path: str) -> bool:
        """
        Save a model to disk.
        """
        try:
            # Create directory if it doesn't exist
            model_dir = os.path.dirname(file_path)
            if model_dir and not os.path.exists(model_dir):
                os.makedirs(model_dir, exist_ok=True)
            
            with open(file_path, 'wb') as f:
                pickle.dump(model, f)
            return True
        except Exception as e:
            logging.error(f"Failed to save model: {str(e)}")
            return False
    
    @staticmethod
    def load_model(file_path: str) -> Any:
        """
        Load a model from disk.
        """
        try:
            with open(file_path, 'rb') as f:
                return pickle.load(f)
        except Exception as e:
            logging.error(f"Failed to load model: {str(e)}")
            return None


class ResultsManager:
    """
    Manager for saving results.
    """
    @staticmethod
    def save_results(results: Dict[str, Any], config: Dict[str, Any]) -> bool:
        """
        Save results to disk.
        """
        try:
            # Create results directory if it doesn't exist
            if not os.path.exists(config['results_path']):
                os.makedirs(config['results_path'], exist_ok=True)
            
            # Generate timestamp for unique filenames
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # Save classification report
            if 'classification_report' in results:
                report_path = os.path.join(
                    config['results_path'], f"classification_report_{timestamp}.txt"
                )
                with open(report_path, 'w') as f:
                    f.write(results['classification_report'])
            
            # Save confusion matrix
            if 'confusion_matrix' in results:
                cm_path = os.path.join(
                    config['results_path'], f"confusion_matrix_{timestamp}.npy"
                )
                np.save(cm_path, results['confusion_matrix'])
            
            # Save metrics summary
            metrics = {
                'kappa': results.get('kappa', None),
                'accuracy': results.get('accuracy', None),
                'timestamp': timestamp
            }
            metrics_path = os.path.join(
                config['results_path'], f"metrics_summary_{timestamp}.csv"
            )
            pd.DataFrame([metrics]).to_csv(metrics_path, index=False)
            
            return True
        except Exception as e:
            logging.error(f"Failed to save results: {str(e)}")
            return False


class DataValidator:
    """
    Validator for antimicrobial dataset.
    """
    @staticmethod
    def validate_dataset(df: pd.DataFrame, smiles_col: str, label_col: str) -> bool:
        """
        Validate dataset structure.
        """
        try:
            # Check if required columns exist
            if smiles_col not in df.columns:
                logging.error(f"Required column '{smiles_col}' not found in dataset")
                return False
            
            if label_col not in df.columns:
                logging.error(f"Required column '{label_col}' not found in dataset")
                return False
            
            # Check for missing values
            smiles_missing = df[smiles_col].isnull().sum()
            label_missing = df[label_col].isnull().sum()
            
            if smiles_missing > 0:
                logging.warning(f"Found {smiles_missing} missing values in '{smiles_col}' column")
            
            if label_missing > 0:
                logging.warning(f"Found {label_missing} missing values in '{label_col}' column")
            
            # Check for invalid labels
            valid_labels = ['gram-positive', 'gram-negative', 'fungi', 'acid-fast', 'inactive']
            unique_labels = df[label_col].unique()
            invalid_labels = [lbl for lbl in unique_labels if lbl not in valid_labels]
            
            if invalid_labels:
                logging.warning(f"Found invalid labels: {invalid_labels}")
            
            logging.info(f"Dataset validation completed: {len(df)} rows, {smiles_missing} missing SMILES, {label_missing} missing labels")
            return True
            
        except Exception as e:
            logging.error(f"Dataset validation failed: {str(e)}")
            return False
    
    @staticmethod
    def validate_smiles(smiles: str) -> bool:
        """
        Validate SMILES string format.
        """
        try:
            if not smiles or not isinstance(smiles, str):
                return False
            
            # Basic SMILES validation (more permissive)
            return True  # RDKit will handle the actual validation
            
        except Exception as e:
            logging.error(f"SMILES validation failed: {str(e)}")
            return False


def create_directories(model_config: Dict[str, Any]) -> None:
    """
    Create necessary directories for the project.
    """
    # Create models directory
    model_dir = os.path.dirname(model_config['model_path'])
    if model_dir and not os.path.exists(model_dir):
        os.makedirs(model_dir, exist_ok=True)


def print_config(config: Dict[str, Any]) -> None:
    """
    Print configuration parameters.
    """
    print("=" * 80)
    print("CONFIGURATION")
    print("=" * 80)
    
    for section, params in config.items():
        print(f"\n{section.upper()}:")
        for key, value in params.items():
            print(f"  {key}: {value}")
    
    print("=" * 80)
