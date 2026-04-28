"""
Feature Engineering: Feature selection and dimensionality reduction.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif, chi2
from sklearn.decomposition import PCA
import xgboost as xgb
import pickle
import os
from pathlib import Path


class FeatureSelector:
    """Feature selection and dimensionality reduction strategies."""
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.feature_importance = None
        self.selected_features_idx = None
        self.pca_model = None
    
    def standardize_features(self, X_train, X_test):
        """
        Standardize features using StandardScaler.
        
        Args:
            X_train: Training features (n_samples, n_features)
            X_test: Test features (n_samples, n_features)
        
        Returns:
            tuple: (X_train_scaled, X_test_scaled)
        """
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        return X_train_scaled, X_test_scaled
    
    def xgboost_feature_selection(self, X_train, y_train, n_features=384):
        """
        Select features using XGBoost feature importance.
        
        Args:
            X_train: Training features
            y_train: Training labels
            n_features: Number of features to select
        
        Returns:
            dict: {
                'X_train_selected': Selected training features,
                'feature_indices': Indices of selected features,
                'importance_scores': Feature importance values,
                'original_features': n_features retained percentage
            }
        """
        print(f"\n[Feature Selection] XGBoost selection for top {n_features} features...")
        
        # 处理标签类别
        unique_classes = np.unique(y_train)
        n_classes = len(unique_classes)
        print(f"  检测到 {n_classes} 个类别: {unique_classes}")
        
        # Train XGBoost for feature importance
        if n_classes == 2:
            objective = 'binary:logistic'
        else:
            objective = 'multi:softmax'
        
        xgb_model = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=self.random_state,
            objective=objective,
            num_class=n_classes if n_classes > 2 else None,
            verbosity=0
        )
        xgb_model.fit(X_train, y_train, verbose=False)
        
        # Get feature importances
        importance = xgb_model.feature_importances_
        feature_indices = np.argsort(importance)[::-1][:n_features]
        feature_indices = np.sort(feature_indices)  # Sort by original feature order
        
        self.selected_features_idx = feature_indices
        self.feature_importance = importance
        
        retained_pct = n_features / X_train.shape[1] * 100
        print(f"Retained {n_features}/{X_train.shape[1]} features ({retained_pct:.1f}%)")
        print(f"Top 10 important features: {np.argsort(importance)[::-1][:10]}")
        
        return {
            'X_train_selected': X_train[:, feature_indices],
            'feature_indices': feature_indices,
            'importance_scores': importance,
            'retention_percentage': retained_pct
        }
    
    def selectkbest_feature_selection(self, X_train, y_train, k=500):
        """
        Select features using SelectKBest with f_classif.
        
        Args:
            X_train: Training features
            y_train: Training labels
            k: Number of features to select
        
        Returns:
            dict: Results dictionary
        """
        print(f"\n[Feature Selection] SelectKBest selection for top {k} features...")
        
        # Ensure non-negative features for chi2
        X_train_nonneg = X_train - X_train.min() + 1e-10
        
        selector = SelectKBest(score_func=f_classif, k=min(k, X_train.shape[1]))
        X_train_selected = selector.fit_transform(X_train, y_train)
        
        selected_indices = selector.get_support(indices=True)
        scores = selector.scores_
        
        retained_pct = k / X_train.shape[1] * 100
        print(f"Retained {len(selected_indices)}/{X_train.shape[1]} features ({retained_pct:.1f}%)")
        
        return {
            'X_train_selected': X_train_selected,
            'feature_indices': selected_indices,
            'scores': scores,
            'retention_percentage': retained_pct
        }
    
    def pca_feature_reduction(self, X_train, y_train, n_components=100):
        """
        Reduce dimensions using PCA.
        
        Args:
            X_train: Training features
            y_train: Training labels (for info only)
            n_components: Number of PCA components
        
        Returns:
            dict: Results dictionary
        """
        print(f"\n[Feature Selection] PCA reduction to {n_components} components...")
        
        self.pca_model = PCA(n_components=n_components, random_state=self.random_state)
        X_train_pca = self.pca_model.fit_transform(X_train)
        
        explained_var = np.sum(self.pca_model.explained_variance_ratio_)
        print(f"Explained variance: {explained_var*100:.1f}%")
        print(f"Cumulative explained variance ratio: {self.pca_model.explained_variance_ratio_[:5]}")
        
        return {
            'X_train_selected': X_train_pca,
            'n_components': n_components,
            'explained_variance': explained_var,
            'explained_variance_ratio': self.pca_model.explained_variance_ratio_
        }
    
    def apply_selection_to_test(self, X_test, selection_method='xgboost'):
        """
        Apply feature selection to test set.
        
        Args:
            X_test: Test features
            selection_method: 'xgboost', 'pca', or 'selectkbest'
        
        Returns:
            ndarray: Selected test features
        """
        if selection_method == 'xgboost' and self.selected_features_idx is not None:
            return X_test[:, self.selected_features_idx]
        elif selection_method == 'pca' and self.pca_model is not None:
            return self.pca_model.transform(X_test)
        else:
            print("[Warning] No selection model found or invalid method")
            return X_test
    
    def save_feature_mapping(self, filepath, mapping_dict):
        """Save feature selection mapping."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(mapping_dict, f)
        print(f"Feature mapping saved to {filepath}")
    
    def load_feature_mapping(self, filepath):
        """Load feature selection mapping."""
        with open(filepath, 'rb') as f:
            mapping = pickle.load(f)
        return mapping


class EmbedDataLoader:
    """Load and preprocess EMBER dataset."""
    
    @staticmethod
    def load_ember_features(data_path, feature_version=2):
        """
        Load EMBER features using ember library.
        
        Args:
            data_path: Path to EMBER dataset (e.g., '/data/ember2018/')
            feature_version: EMBER feature version (1 or 2)
        
        Returns:
            tuple: (X_train, y_train, X_test, y_test)
        """
        print(f"\n[EMBER] Loading EMBER features from {data_path}...")
        
        try:
            import ember
            X_train, y_train, X_test, y_test = ember.read_vectorized_features(
                data_path, feature_version=feature_version
            )
            print(f"[EMBER] Successfully loaded EMBER features")
            print(f"  - Training set: {X_train.shape}")
            print(f"  - Test set: {X_test.shape}")
            print(f"  - Feature dimension: {X_train.shape[1]}")
            
            return X_train, y_train, X_test, y_test
        
        except Exception as e:
            print(f"[ERROR] Failed to load EMBER: {e}")
            print("Please ensure EMBER is installed: pip install ember")
            raise
    
    @staticmethod
    def verify_dataset_integrity(X_train, y_train, X_test, y_test):
        """
        Verify dataset integrity.
        
        Args:
            X_train, y_train, X_test, y_test: Dataset components
        """
        print("\n[Dataset Verification]")
        print(f"  - Training samples: {len(X_train)}, benign: {np.sum(y_train==0)}, malware: {np.sum(y_train==1)}")
        print(f"  - Test samples: {len(X_test)}, benign: {np.sum(y_test==0)}, malware: {np.sum(y_test==1)}")
        print(f"  - No NaN values: {not (np.isnan(X_train).any() or np.isnan(X_test).any())}")
        print(f"  - Label balance (train): {np.sum(y_train==1)/len(y_train)*100:.1f}% malware")
        print(f"  - Label balance (test):  {np.sum(y_test==1)/len(y_test)*100:.1f}% malware")


class FeatureComparison:
    """Compare different feature selection strategies."""
    
    @staticmethod
    def compare_feature_dimensions(X_train, y_train, X_test, y_test, 
                                   dimensions=[384, 500, 1000], 
                                   metric_func=None):
        """
        Compare model performance across different feature dimensions.
        
        Args:
            X_train, y_train, X_test, y_test: Dataset
            dimensions: List of feature dimensions to test
            metric_func: Function to evaluate performance on given features
        
        Returns:
            pd.DataFrame: Comparison results
        """
        original_dim = X_train.shape[1]
        results = []
        
        selector = FeatureSelector()
        
        for dim in dimensions:
            if dim >= original_dim:
                results.append({
                    'dimension': original_dim,
                    'retention_pct': 100.0,
                    'note': 'Original (all features)'
                })
            else:
                selection_result = selector.xgboost_feature_selection(
                    X_train, y_train, n_features=dim
                )
                
                X_train_sel = selection_result['X_train_selected']
                X_test_sel = selector.apply_selection_to_test(X_test)
                
                result = {
                    'dimension': dim,
                    'retention_pct': selection_result['retention_percentage'],
                }
                
                if metric_func:
                    metric_result = metric_func(X_train_sel, y_train, X_test_sel, y_test)
                    result.update(metric_result)
                
                results.append(result)
        
        return pd.DataFrame(results)
