import os
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, cohen_kappa_score, accuracy_score
from imblearn.over_sampling import SMOTE
import logging

from config import (
    DATASET_CONFIG,
    FINGERPRINT_CONFIG,
    MODEL_CONFIG,
    SPLIT_CONFIG,
    SMOTE_CONFIG,
    OUTPUT_CONFIG,
    LOGGING_CONFIG
)
from utils import (
    setup_logging,
    ProgressTracker,
    ModelManager,
    ResultsManager,
    DataValidator,
    print_config
)


class AntimicrobialClassifier:
    """
    Antimicrobial Class Specificity Prediction Model
    Reproduces the Random Forest model from the paper
    """
    
    def __init__(self):
        # Set up logging (only called once)
        self.logger = setup_logging(LOGGING_CONFIG)
        
        # Create necessary directories
        from pathlib import Path
        
        # Create models directory
        model_dir = Path(MODEL_CONFIG['model_path']).parent
        model_dir.mkdir(parents=True, exist_ok=True)
        
        # Create results directory
        results_dir = Path(OUTPUT_CONFIG['results_path'])
        results_dir.mkdir(parents=True, exist_ok=True)
        
        # Log directory is created in setup_logging
        
        # Print configuration
        config = {
            'dataset': DATASET_CONFIG,
            'fingerprint': FINGERPRINT_CONFIG,
            'model': MODEL_CONFIG,
            'split': SPLIT_CONFIG,
            'smote': SMOTE_CONFIG,
            'output': OUTPUT_CONFIG
        }
        print_config(config)
        
        # Initialize attributes
        self.df = None
        self.X = None
        self.y = None
        self.label_mapping = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.X_train_res = None
        self.y_train_res = None
        self.model = None
        self.results = None
    
    def load_data(self):
        """
        Load and validate the dataset.
        """
        self.logger.info("STEP 1: DATA LOADING")
        print("\n" + "=" * 80)
        print("STEP 1: DATA LOADING")
        print("=" * 80)
        
        try:
            # Load dataset
            self.logger.info(f"Loading dataset from: {DATASET_CONFIG['file_path']}")
            self.df = pd.read_csv(
                DATASET_CONFIG['file_path'],
                sep=DATASET_CONFIG['sep']
            )
            
            print(f"Dataset loaded successfully!")
            print(f"Shape: {self.df.shape}")
            print(f"Columns: {self.df.columns.tolist()}")
            print(f"First 5 rows:")
            print(self.df.head())
            
            # Validate dataset
            self.logger.info("Validating dataset structure")
            if not DataValidator.validate_dataset(
                self.df,
                DATASET_CONFIG['smiles_col'],
                DATASET_CONFIG['label_col']
            ):
                self.logger.error("Dataset validation failed")
                raise ValueError("Dataset validation failed")
            
            # Sample dataset if requested
            if DATASET_CONFIG['sample_size'] and DATASET_CONFIG['sample_size'] < len(self.df):
                self.logger.info(f"Sampling {DATASET_CONFIG['sample_size']} rows from dataset")
                self.df = self.df.sample(
                    n=DATASET_CONFIG['sample_size'],
                    random_state=DATASET_CONFIG['random_seed']
                ).reset_index(drop=True)
                print(f"\nSampled {len(self.df)} rows for testing")
                print(f"⚠️  INFO: Using sampled dataset. For full results, set sample_size to None in config.py")
            else:
                print(f"\nUsing complete dataset with {len(self.df)} rows")
            
            return True
            
        except FileNotFoundError as e:
            self.logger.error(f"Dataset file not found: {e}")
            print(f"\nERROR: Dataset file not found!")
            print(f"Expected file: {DATASET_CONFIG['file_path']}")
            print(f"Please ensure you have downloaded the dataset.")
            return False
            
        except pd.errors.EmptyDataError as e:
            self.logger.error(f"Empty dataset: {e}")
            print(f"\nERROR: Dataset is empty!")
            return False
            
        except Exception as e:
            self.logger.error(f"Error loading data: {e}", exc_info=True)
            print(f"\nERROR: Unexpected error loading dataset: {e}")
            return False
    
    def preprocess_data(self):
        """
        Clean and preprocess the dataset.
        """
        self.logger.info("STEP 2: DATA CLEANING & PREPROCESSING")
        print("\n" + "=" * 80)
        print("STEP 2: DATA CLEANING & PREPROCESSING")
        print("=" * 80)
        
        try:
            initial_size = len(self.df)
            smiles_col = DATASET_CONFIG['smiles_col']
            label_col = DATASET_CONFIG['label_col']
            
            # Remove entries with missing SMILES
            smiles_missing = self.df[smiles_col].isnull().sum()
            self.df = self.df.dropna(subset=[smiles_col]).copy()
            print(f"Removed {initial_size - len(self.df)} rows with missing SMILES")
            print(f"Remaining samples: {len(self.df)}")
            
            # Remove entries with missing labels
            labels_missing = self.df[label_col].isnull().sum()
            self.df = self.df.dropna(subset=[label_col])
            print(f"Removed {initial_size - len(self.df)} rows with missing labels")
            print(f"Final samples: {len(self.df)}")
            
            # Get unique labels and create mapping
            unique_labels = sorted(self.df[label_col].unique())
            self.label_mapping = {label: idx for idx, label in enumerate(unique_labels)}
            
            print(f"\nUnique labels found: {unique_labels}")
            print(f"Label mapping:")
            for label, idx in self.label_mapping.items():
                print(f"  {label} -> {idx}")
            
            # Encode labels
            self.df['label_encoded'] = self.df[label_col].map(self.label_mapping)
            
            # Print class distribution
            print(f"\nClass distribution:")
            class_counts = self.df[label_col].value_counts()
            total_samples = len(self.df)
            
            # Check for class imbalance
            max_count = class_counts.max()
            min_count = class_counts.min()
            imbalance_ratio = max_count / min_count if min_count > 0 else float('inf')
            
            for label, count in class_counts.items():
                percentage = (count / total_samples) * 100
                print(f"  {label}: {count} ({percentage:.2f}%)")
            
            # Add imbalance warning
            if imbalance_ratio > 5:
                print(f"\n⚠️  WARNING: Dataset is highly imbalanced")
                print(f"   Max class count: {max_count}, Min class count: {min_count}")
                print(f"   Imbalance ratio: {imbalance_ratio:.2f} : 1")
                print(f"   SMOTE will be applied to balance the training set")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error preprocessing data: {e}", exc_info=True)
            print(f"\nERROR: Unexpected error during preprocessing: {e}")
            return False
    
    def generate_fingerprint(self, smiles):
        """
        Generate fingerprint for a single SMILES string.
        """
        try:
            # Generate molecule from SMILES
            mol = Chem.MolFromSmiles(smiles)
            if mol is not None:
                # Generate Morgan fingerprint using new API
                fp_gen = rdFingerprintGenerator.GetMorganGenerator(
                    radius=FINGERPRINT_CONFIG['radius'],
                    fpSize=FINGERPRINT_CONFIG['n_bits']
                )
                fp = np.array(fp_gen.GetFingerprint(mol))
                return fp
            else:
                return None
        except Exception as e:
            self.logger.warning(f"Error processing SMILES {smiles}: {e}")
            return None

    def generate_fingerprints(self):
        """
        Generate Morgan Fingerprints from SMILES strings.
        """
        self.logger.info("STEP 3: FEATURE ENGINEERING - MORGAN FINGERPRINTS")
        print("\n" + "=" * 80)
        print("STEP 3: FEATURE ENGINEERING - MORGAN FINGERPRINTS")
        print("=" * 80)
        
        try:
            smiles_list = self.df[DATASET_CONFIG['smiles_col']].tolist()
            fingerprints = []
            valid_indices = []
            invalid_count = 0
            total_compounds = len(smiles_list)
            
            print(f"\nGenerating Morgan Fingerprints (Radius={FINGERPRINT_CONFIG['radius']}, nBits={FINGERPRINT_CONFIG['n_bits']})")
            print(f"Total compounds: {total_compounds}")
            
            # Use progress tracker
            with ProgressTracker(total_compounds, show=FINGERPRINT_CONFIG['show_progress']) as tracker:
                # Process in batches
                batch_size = FINGERPRINT_CONFIG['batch_size']
                total_batches = (total_compounds + batch_size - 1) // batch_size
                
                for batch_idx in range(total_batches):
                    start_idx = batch_idx * batch_size
                    end_idx = min((batch_idx + 1) * batch_size, total_compounds)
                    batch = smiles_list[start_idx:end_idx]
                    
                    for idx_in_batch, smiles in enumerate(batch):
                        fp = self.generate_fingerprint(smiles)
                        if fp is not None:
                            fingerprints.append(fp)
                            valid_indices.append(start_idx + idx_in_batch)
                        else:
                            invalid_count += 1
                            self.logger.warning(f"Failed to parse SMILES: {smiles}")
                        
                        # Update progress
                        tracker.update(1)
            
            # Convert to numpy arrays
            self.X = np.array(fingerprints)
            self.y = self.df.iloc[valid_indices]['label_encoded'].values
            
            print(f"\nSuccessfully generated fingerprints for {len(fingerprints)} compounds")
            print(f"Failed to parse {invalid_count} SMILES strings")
            print(f"Final feature matrix shape: {self.X.shape}")
            
            # Add warning for SMILES parsing failures
            if invalid_count > 0:
                print(f"\n⚠️  WARNING: Failed to parse {invalid_count} SMILES strings ({invalid_count/total_compounds:.2%} of total)")
                print("   These compounds have been excluded from the analysis.")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error generating fingerprints: {e}", exc_info=True)
            print(f"\nERROR: Unexpected error during fingerprint generation: {e}")
            return False
    
    def split_data(self):
        """
        Split data into training and testing sets.
        """
        self.logger.info("STEP 4: STRATIFIED DATA SPLITTING")
        print("\n" + "=" * 80)
        print("STEP 4: STRATIFIED DATA SPLITTING")
        print("=" * 80)
        
        try:
            stratify_param = self.y if SPLIT_CONFIG['stratify'] else None
            
            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
                self.X,
                self.y,
                test_size=SPLIT_CONFIG['test_size'],
                random_state=SPLIT_CONFIG['random_state'],
                stratify=stratify_param
            )
            
            print(f"\nTraining set size: {len(self.X_train)}")
            print(f"Test set size: {len(self.X_test)}")
            
            # Print class distribution in train and test sets
            print(f"\nClass distribution in Training set:")
            unique, counts = np.unique(self.y_train, return_counts=True)
            for label, count in zip(unique, counts):
                percentage = (count / len(self.y_train)) * 100
                print(f"  Class {label}: {count} ({percentage:.2f}%)")
            
            print(f"\nClass distribution in Test set:")
            unique, counts = np.unique(self.y_test, return_counts=True)
            for label, count in zip(unique, counts):
                percentage = (count / len(self.y_test)) * 100
                print(f"  Class {label}: {count} ({percentage:.2f}%)")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error splitting data: {e}", exc_info=True)
            print(f"\nERROR: Unexpected error during data splitting: {e}")
            return False
    
    def apply_smote(self):
        """
        Apply SMOTE to balance the training set.
        """
        if not SMOTE_CONFIG['apply_smote']:
            self.logger.info("SMOTE disabled by configuration")
            self.X_train_res, self.y_train_res = self.X_train, self.y_train
            return True
            
        self.logger.info("STEP 5: IMBALANCE HANDLING - SMOTE")
        print("\n" + "=" * 80)
        print("STEP 5: IMBALANCE HANDLING - SMOTE")
        print("=" * 80)
        
        try:
            print(f"\nOriginal training set shape: {self.X_train.shape}")
            print(f"Original class distribution:")
            unique, counts = np.unique(self.y_train, return_counts=True)
            for label, count in zip(unique, counts):
                print(f"  Class {label}: {count}")
            
            # Apply SMOTE
            smote = SMOTE(random_state=SMOTE_CONFIG['random_state'])
            self.X_train_res, self.y_train_res = smote.fit_resample(self.X_train, self.y_train)
            
            print(f"\nAfter SMOTE training set shape: {self.X_train_res.shape}")
            print(f"Resampled class distribution:")
            unique, counts = np.unique(self.y_train_res, return_counts=True)
            for label, count in zip(unique, counts):
                print(f"  Class {label}: {count}")
            
            print(f"\nSMOTE augmented {len(self.X_train_res) - len(self.X_train)} samples")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error applying SMOTE: {e}", exc_info=True)
            print(f"\nERROR: Unexpected error during SMOTE application: {e}")
            # Continue without SMOTE if it fails
            print("\nContinuing without SMOTE...")
            self.X_train_res, self.y_train_res = self.X_train, self.y_train
            return True
    
    def train_model(self):
        """
        Train the Random Forest model.
        """
        self.logger.info("STEP 6: MODEL TRAINING - RANDOM FOREST")
        print("\n" + "=" * 80)
        print("STEP 6: MODEL TRAINING - RANDOM FOREST")
        print("=" * 80)
        
        try:
            import time
            
            print(f"\nInitializing RandomForestClassifier...")
            print(f"  n_estimators: {MODEL_CONFIG['n_estimators']}")
            print(f"  n_jobs: {MODEL_CONFIG['n_jobs']}")
            print(f"  random_state: {MODEL_CONFIG['random_state']}")
            print(f"  Model type: {MODEL_CONFIG['model_type']}")
            
            self.model = RandomForestClassifier(
                n_estimators=MODEL_CONFIG['n_estimators'],
                n_jobs=MODEL_CONFIG['n_jobs'],
                random_state=MODEL_CONFIG['random_state']
            )
            
            print(f"\nTraining model on {len(self.X_train_res)} samples...")
            start_time = time.time()
            
            # Train the model
            self.model.fit(self.X_train_res, self.y_train_res)
            
            training_time = time.time() - start_time
            print(f"Training completed in {training_time:.2f} seconds!")
            
            # Save model if configured
            if MODEL_CONFIG['save_model']:
                if ModelManager.save_model(self.model, MODEL_CONFIG['model_path']):
                    print(f"\nModel saved to: {MODEL_CONFIG['model_path']}")
                else:
                    print(f"\n⚠️  WARNING: Failed to save model")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error training model: {e}", exc_info=True)
            print(f"\nERROR: Unexpected error during model training: {e}")
            return False

    def evaluate_model(self):
        """
        Evaluate the trained model.
        """
        self.logger.info("STEP 7: MODEL EVALUATION")
        print("\n" + "=" * 80)
        print("STEP 7: MODEL EVALUATION")
        print("=" * 80)
        
        try:
            import time
            
            # Predictions
            print(f"\nMaking predictions on test set...")
            start_time = time.time()
            y_pred = self.model.predict(self.X_test)
            prediction_time = time.time() - start_time
            print(f"Predictions completed in {prediction_time:.2f} seconds!")
            
            # Calculate metrics
            kappa = cohen_kappa_score(self.y_test, y_pred)
            accuracy = accuracy_score(self.y_test, y_pred)
            
            # Get label names for classification report
            target_names = [label for label, idx in sorted(self.label_mapping.items(), key=lambda x: x[1])]
            report = classification_report(self.y_test, y_pred, target_names=target_names)
            cm = confusion_matrix(self.y_test, y_pred)
            
            # Store results
            self.results = {
                'kappa': kappa,
                'accuracy': accuracy,
                'classification_report': report,
                'confusion_matrix': cm,
                'y_test': self.y_test,
                'y_pred': y_pred
            }
            
            # Print results
            print(f"\n{'='*80}")
            print(f"COHEN'S KAPPA SCORE: {kappa:.4f}")
            print(f"{'='*80}")
            print(f"Accuracy: {accuracy:.4f}")
            print(f"Paper's reported best score: ~0.68")
            
            if kappa >= 0.68:
                print(f"✅ SUCCESS: Your model matches or exceeds the paper's performance!")
            else:
                print(f"⚠️  WARNING: Your model is below the paper's performance")
                print(f"   To improve performance, consider:")
                print(f"   - Using the complete dataset")
                print(f"   - Increasing n_estimators in config.py")
                print(f"   - Adjusting fingerprint parameters (radius, n_bits)")
                print(f"   - Using different feature generation methods")
            
            print(f"\n{'='*80}")
            print("CLASSIFICATION REPORT")
            print(f"{'='*80}")
            print(report)
            
            print(f"\n{'='*80}")
            print("CONFUSION MATRIX")
            print(f"{'='*80}")
            print(cm)
            
            # Print feature importance if configured
            if OUTPUT_CONFIG['show_feature_importance'] and hasattr(self.model, 'feature_importances_'):
                print(f"\n{'='*80}")
                print(f"TOP {OUTPUT_CONFIG['top_features']} IMPORTANT FEATURES")
                print(f"{'='*80}")
                
                feature_importance = self.model.feature_importances_
                top_indices = np.argsort(feature_importance)[-OUTPUT_CONFIG['top_features']:][::-1]
                for i, idx in enumerate(top_indices):
                    print(f"{i+1:2d}. Feature {idx:4d}: {feature_importance[idx]:.6f}")
            
            # Save results if configured
            if OUTPUT_CONFIG['save_results']:
                if ResultsManager.save_results(self.results, OUTPUT_CONFIG):
                    print(f"\nResults saved to: {OUTPUT_CONFIG['results_path']}")
                else:
                    print(f"\n⚠️  WARNING: Failed to save results")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error evaluating model: {e}", exc_info=True)
            print(f"\nERROR: Unexpected error during model evaluation: {e}")
            return False
    
    def run(self):
        """
        Run the complete workflow.
        """
        print("\n" + "=" * 80)
        print("ANTIMICROBIAL CLASS SPECIFICITY PREDICTION")
        print("Reproducing the Random Forest model from the paper")
        print("=" * 80)
        
        try:
            # Run workflow steps
            steps = [
                self.load_data,
                self.preprocess_data,
                self.generate_fingerprints,
                self.split_data,
                self.apply_smote,
                self.train_model,
                self.evaluate_model
            ]
            
            # Execute each step
            for step in steps:
                if not step():
                    self.logger.error(f"Workflow failed at step: {step.__name__}")
                    return False
            
            # Final summary
            print("\n" + "=" * 80)
            print("EXECUTION SUMMARY")
            print("=" * 80)
            print(f"Total samples processed: {len(self.df)}")
            print(f"Training samples (after SMOTE): {len(self.X_train_res)}")
            print(f"Test samples: {len(self.X_test)}")
            print(f"\nCohen's Kappa Score: {self.results['kappa']:.4f}")
            print(f"Accuracy: {self.results['accuracy']:.4f}")
            print(f"Paper's reported score: ~0.68")
            
            if self.results['kappa'] >= 0.68:
                print("\nSUCCESS: Model performance matches or exceeds the paper!")
            else:
                print("\nWARNING: Model performance below the paper's benchmark")
            
            print("=" * 80)
            
            return True
            
        except Exception as e:
            self.logger.error(f"Unexpected error in workflow: {e}", exc_info=True)
            print(f"\nERROR: Unexpected error in workflow: {e}")
            return False


if __name__ == "__main__":
    # Create and run the classifier
    classifier = AntimicrobialClassifier()
    classifier.run()
