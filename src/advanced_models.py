"""
Advanced Models: LightGBM, XGBoost, CatBoost with hyperparameter optimization.
"""

import numpy as np
import pickle
import os
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from sklearn.model_selection import cross_val_score


class AdvancedModelTrainer:
    """Train and optimize advanced tree-based models."""
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.models = {}
    
    def train_lightgbm_optimized(self, X_train, y_train, X_val, y_val, 
                                n_trials=20, verbose=True):
        """
        Train LightGBM with hyperparameter optimization using Optuna.
        
        Args:
            X_train, y_train: Training data
            X_val, y_val: Validation data
            n_trials: Number of optimization trials
            verbose: Print progress
        
        Returns:
            dict: {
                'model': Trained model,
                'best_params': Best parameters,
                'best_score': Best validation score
            }
        """
        print(f"\n[LightGBM] Starting hyperparameter optimization with {n_trials} trials...")
        
        def objective(trial):
            params = {
                'num_leaves': trial.suggest_int('num_leaves', 20, 150),
                'max_depth': trial.suggest_int('max_depth', 5, 15),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
                'feature_fraction': trial.suggest_float('feature_fraction', 0.5, 1.0),
                'bagging_fraction': trial.suggest_float('bagging_fraction', 0.5, 1.0),
                'bagging_freq': trial.suggest_int('bagging_freq', 1, 10),
                'min_child_samples': trial.suggest_int('min_child_samples', 5, 50),
                'lambda_l1': trial.suggest_float('lambda_l1', 0, 1),
                'lambda_l2': trial.suggest_float('lambda_l2', 0, 1),
            }
            
            model = LGBMClassifier(
                n_estimators=200,
                random_state=self.random_state,
                verbose=-1,
                **params
            )
            
            model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                callbacks=[early_stopping(10), log_evaluation(period=0)]
            )
            
            y_pred = model.predict(X_val)
            score = np.mean(y_pred == y_val)
            
            return score
        
        sampler = TPESampler(seed=self.random_state)
        study = optuna.create_study(
            sampler=sampler,
            pruner=MedianPruner(),
            direction='maximize'
        )
        study.optimize(objective, n_trials=n_trials, show_progress_bar=verbose)
        
        best_params = study.best_params
        best_params['n_estimators'] = 200
        
        if verbose:
            print(f"[LightGBM] Best params: {best_params}")
            print(f"[LightGBM] Best CV score: {study.best_value:.4f}")
        
        # Train final model with best params
        final_model = LGBMClassifier(
            random_state=self.random_state,
            verbose=-1,
            **best_params
        )
        final_model.fit(X_train, y_train)
        
        self.models['lightgbm'] = final_model
        
        return {
            'model': final_model,
            'best_params': best_params,
            'best_score': study.best_value
        }
    
    def train_xgboost(self, X_train, y_train, X_val=None, y_val=None,
                     n_estimators=100, max_depth=6, learning_rate=0.1):
        """
        Train XGBoost model (used for Stacking).
        
        Args:
            X_train, y_train: Training data
            X_val, y_val: Validation data (optional)
            n_estimators: Number of estimators
            max_depth: Maximum depth
            learning_rate: Learning rate
        
        Returns:
            XGBClassifier: Trained model
        """
        print("\n[XGBoost] Training...")
        
        eval_set = [(X_val, y_val)] if X_val is not None else None
        
        model = XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=self.random_state,
            eval_metric='logloss',
            verbose=0
        )
        
        model.fit(X_train, y_train, eval_set=eval_set, verbose=False)
        
        self.models['xgboost'] = model
        print("[XGBoost] Training completed")
        
        return model
    
    def train_catboost(self, X_train, y_train, X_val=None, y_val=None,
                      iterations=200, learning_rate=0.1, max_depth=6):
        """
        Train CatBoost model (used for Stacking).
        
        Args:
            X_train, y_train: Training data
            X_val, y_val: Validation data (optional)
            iterations: Number of iterations
            learning_rate: Learning rate
            max_depth: Maximum depth
        
        Returns:
            CatBoostClassifier: Trained model
        """
        print("\n[CatBoost] Training...")
        
        eval_set = [(X_val, y_val)] if X_val is not None else None
        
        model = CatBoostClassifier(
            iterations=iterations,
            learning_rate=learning_rate,
            max_depth=max_depth,
            random_state=self.random_state,
            verbose=False
        )
        
        model.fit(X_train, y_train, eval_set=eval_set)
        
        self.models['catboost'] = model
        print("[CatBoost] Training completed")
        
        return model
    
    def save_model(self, model, model_name, filepath):
        """Save model to file."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(model, f)
        print(f"Model {model_name} saved to {filepath}")
    
    def load_model(self, filepath):
        """Load model from file."""
        with open(filepath, 'rb') as f:
            model = pickle.load(f)
        return model


class ModelComparison:
    """Compare performance of different models."""
    
    @staticmethod
    def compare_models_on_clean_data(models_dict, X_test, y_test, metric_func):
        """
        Compare multiple models on clean test data.
        
        Args:
            models_dict: {model_name: model_instance}
            X_test, y_test: Test data
            metric_func: Function to compute metrics
        
        Returns:
            pd.DataFrame: Comparison results
        """
        import pandas as pd
        
        results = []
        
        for model_name, model in models_dict.items():
            print(f"\n[Comparison] Evaluating {model_name}...")
            
            if hasattr(model, 'predict'):
                y_pred = model.predict(X_test)
            else:
                y_pred = model.predict(X_test)
            
            # Get probabilities
            if hasattr(model, 'predict_proba'):
                y_proba = model.predict_proba(X_test)[:, 1]
            else:
                y_proba = model.predict_proba(X_test)
            
            metrics = metric_func(y_test, y_pred, y_proba)
            metrics['model'] = model_name
            
            results.append(metrics)
        
        df = pd.DataFrame(results)
        return df[['model', 'precision', 'recall', 'f1', 'accuracy', 'roc_auc']]
    
    @staticmethod
    def compare_training_time(models_dict, X_train, y_train):
        """
        Compare training times for different models.
        
        Args:
            models_dict: {model_name: model_instance}
            X_train, y_train: Training data
        
        Returns:
            pd.DataFrame: Training time comparison
        """
        import time
        import pandas as pd
        
        results = []
        
        for model_name, model in models_dict.items():
            print(f"[Timing] {model_name}...")
            
            start = time.time()
            model.fit(X_train, y_train)
            elapsed = time.time() - start
            
            results.append({
                'model': model_name,
                'training_time_seconds': elapsed
            })
        
        df = pd.DataFrame(results)
        return df.sort_values('training_time_seconds')


def create_stratified_validation_split(X_train, y_train, val_size=0.1, random_state=42):
    """
    Create stratified train/validation split.
    
    Args:
        X_train, y_train: Training data
        val_size: Validation set size ratio
        random_state: Random state
    
    Returns:
        dict: {
            'X_train': Training features,
            'y_train': Training labels,
            'X_val': Validation features,
            'y_val': Validation labels
        }
    """
    from sklearn.model_selection import train_test_split
    
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train,
        test_size=val_size,
        stratify=y_train,
        random_state=random_state
    )
    
    print(f"\n[Split] Stratified train/val split:")
    print(f"  - Train: {len(X_tr)} samples")
    print(f"  - Val: {len(X_val)} samples")
    print(f"  - Malware ratio (train): {np.sum(y_tr==1)/len(y_tr)*100:.1f}%")
    print(f"  - Malware ratio (val): {np.sum(y_val==1)/len(y_val)*100:.1f}%")
    
    return {
        'X_train': X_tr,
        'y_train': y_tr,
        'X_val': X_val,
        'y_val': y_val
    }
