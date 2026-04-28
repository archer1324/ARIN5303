"""
Ensemble Strategies: Voting and Stacking with anomaly detection.
"""

import numpy as np
import pickle
import os
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import classification_report


class VotingEnsemble:
    """Voting ensemble combining multiple models."""
    
    def __init__(self, base_models, voting_mode='soft'):
        """
        Initialize voting ensemble.
        
        Args:
            base_models: List of (name, model) tuples
            voting_mode: 'soft' or 'hard'
        """
        self.voting_mode = voting_mode
        self.ensemble = VotingClassifier(
            estimators=base_models,
            voting=voting_mode
        )
    
    def fit(self, X_train, y_train):
        """Fit ensemble."""
        print(f"\n[VotingEnsemble] Fitting {self.voting_mode} voting ensemble...")
        self.ensemble.fit(X_train, y_train)
        print("[VotingEnsemble] Fitting completed")
    
    def predict(self, X):
        """Make predictions."""
        return self.ensemble.predict(X)
    
    def predict_proba(self, X):
        """Predict probabilities."""
        return self.ensemble.predict_proba(X)[:, 1]
    
    def save(self, filepath):
        """Save ensemble."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(self.ensemble, f)
        print(f"Ensemble saved to {filepath}")
    
    def load(self, filepath):
        """Load ensemble."""
        with open(filepath, 'rb') as f:
            self.ensemble = pickle.load(f)
        print(f"Ensemble loaded from {filepath}")


class VotingWithAnomalyDetection:
    """Voting ensemble combined with autoencoder anomaly detection."""
    
    def __init__(self, base_models, autoencoder=None, voting_mode='soft',
                 anomaly_weight=0.1):
        """
        Initialize voting ensemble with anomaly detection.
        
        Args:
            base_models: List of (name, model) tuples
            autoencoder: Trained autoencoder model
            voting_mode: 'soft' or 'hard'
            anomaly_weight: Weight for anomaly score in final decision
        """
        self.voting_ensemble = VotingClassifier(
            estimators=base_models,
            voting=voting_mode
        )
        self.autoencoder = autoencoder
        self.anomaly_weight = anomaly_weight
        self.reconstruction_threshold = None
    
    def fit(self, X_train, y_train):
        """Fit ensemble."""
        print("\n[VotingWithAnomalyDetection] Fitting ensemble...")
        self.voting_ensemble.fit(X_train, y_train)
        print("[VotingWithAnomalyDetection] Fitting completed")
    
    def calibrate_anomaly_threshold(self, X_clean):
        """
        Calibrate reconstruction error threshold on clean data.
        
        Args:
            X_clean: Clean samples for threshold calibration
        """
        if self.autoencoder is None:
            print("[Warning] No autoencoder loaded")
            return
        
        print("\n[VotingWithAnomalyDetection] Calibrating anomaly threshold...")
        
        import torch
        self.autoencoder.eval()
        X_tensor = torch.FloatTensor(X_clean)
        
        with torch.no_grad():
            reconstructed = self.autoencoder(X_tensor)
        
        reconstruction_errors = np.mean((X_tensor.numpy() - reconstructed.numpy())**2, axis=1)
        self.reconstruction_threshold = np.percentile(reconstruction_errors, 95)
        
        print(f"[VotingWithAnomalyDetection] Threshold set to {self.reconstruction_threshold:.6f}")
    
    def predict_with_anomaly(self, X):
        """
        Predict with anomaly detection boost.
        
        Args:
            X: Input features
        
        Returns:
            ndarray: Adjusted predictions (0/1)
        """
        # Get voting prediction
        voting_prob = self.voting_ensemble.predict_proba(X)[:, 1]
        
        # Get anomaly scores if autoencoder available
        if self.autoencoder is not None and self.reconstruction_threshold is not None:
            import torch
            
            self.autoencoder.eval()
            X_tensor = torch.FloatTensor(X)
            
            with torch.no_grad():
                reconstructed = self.autoencoder(X_tensor)
            
            reconstruction_errors = np.mean((X_tensor.numpy() - reconstructed.numpy())**2, axis=1)
            
            # Normalize anomaly score to [0, 1]
            anomaly_scores = np.minimum(
                reconstruction_errors / (self.reconstruction_threshold * 2),
                1.0
            )
            
            # Boost probability for anomalous samples
            adjusted_prob = voting_prob + anomaly_scores * self.anomaly_weight
            adjusted_prob = np.minimum(adjusted_prob, 1.0)
        else:
            adjusted_prob = voting_prob
        
        return (adjusted_prob > 0.5).astype(int)
    
    def predict_proba_with_anomaly(self, X):
        """Return adjusted probabilities."""
        voting_prob = self.voting_ensemble.predict_proba(X)[:, 1]
        
        if self.autoencoder is not None and self.reconstruction_threshold is not None:
            import torch
            
            self.autoencoder.eval()
            X_tensor = torch.FloatTensor(X)
            
            with torch.no_grad():
                reconstructed = self.autoencoder(X_tensor)
            
            reconstruction_errors = np.mean((X_tensor.numpy() - reconstructed.numpy())**2, axis=1)
            anomaly_scores = np.minimum(
                reconstruction_errors / (self.reconstruction_threshold * 2),
                1.0
            )
            
            adjusted_prob = voting_prob + anomaly_scores * self.anomaly_weight
            adjusted_prob = np.minimum(adjusted_prob, 1.0)
        else:
            adjusted_prob = voting_prob
        
        return adjusted_prob


class StackingEnsemble:
    """Stacking ensemble using meta-learner."""
    
    def __init__(self, base_models, meta_learner=None, cv_folds=5):
        """
        Initialize stacking ensemble.
        
        Args:
            base_models: List of (name, model) tuples
            meta_learner: Meta-learner model (default: LogisticRegression)
            cv_folds: Number of CV folds for meta-feature generation
        """
        self.base_models = base_models
        self.meta_learner = meta_learner or LogisticRegression(random_state=42, max_iter=1000)
        self.cv_folds = cv_folds
        self.base_model_dict = dict(base_models)
    
    def fit(self, X_train, y_train):
        """
        Fit stacking ensemble using cross-validation.
        
        Args:
            X_train, y_train: Training data
        """
        print(f"\n[StackingEnsemble] Fitting with {self.cv_folds}-fold CV...")
        
        # Train base models
        for name, model in self.base_models:
            print(f"  Training base model: {name}")
            model.fit(X_train, y_train)
        
        # Generate meta-features using cross-validation
        meta_features = np.zeros((X_train.shape[0], len(self.base_models)))
        
        for i, (name, model) in enumerate(self.base_models):
            print(f"  Generating meta-features for: {name}")
            if hasattr(model, 'predict_proba'):
                meta_features[:, i] = cross_val_predict(
                    model, X_train, y_train,
                    cv=self.cv_folds,
                    method='predict_proba'
                )[:, 1]
            else:
                meta_features[:, i] = cross_val_predict(
                    model, X_train, y_train,
                    cv=self.cv_folds
                )
        
        # Fit meta-learner
        print("  Fitting meta-learner...")
        self.meta_learner.fit(meta_features, y_train)
        
        print("[StackingEnsemble] Fitting completed")
    
    def predict(self, X_test):
        """
        Make predictions.
        
        Args:
            X_test: Test data
        
        Returns:
            ndarray: Predicted labels
        """
        meta_features = self._generate_meta_features(X_test)
        return self.meta_learner.predict(meta_features)
    
    def predict_proba(self, X_test):
        """
        Predict probabilities.
        
        Args:
            X_test: Test data
        
        Returns:
            ndarray: Predicted probabilities
        """
        meta_features = self._generate_meta_features(X_test)
        if hasattr(self.meta_learner, 'predict_proba'):
            return self.meta_learner.predict_proba(meta_features)[:, 1]
        else:
            return self.meta_learner.predict(meta_features)
    
    def _generate_meta_features(self, X_test):
        """
        Generate meta-features from base models.
        
        Args:
            X_test: Test data
        
        Returns:
            ndarray: Meta-features
        """
        meta_features = np.zeros((X_test.shape[0], len(self.base_models)))
        
        for i, (name, model) in enumerate(self.base_models):
            if hasattr(model, 'predict_proba'):
                meta_features[:, i] = model.predict_proba(X_test)[:, 1]
            else:
                meta_features[:, i] = model.predict(X_test)
        
        return meta_features
    
    def save(self, filepath):
        """Save stacking ensemble."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump({
                'base_models': self.base_model_dict,
                'meta_learner': self.meta_learner
            }, f)
        print(f"StackingEnsemble saved to {filepath}")
    
    def load(self, filepath):
        """Load stacking ensemble."""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        self.base_model_dict = data['base_models']
        self.meta_learner = data['meta_learner']
        self.base_models = list(self.base_model_dict.items())
        print(f"StackingEnsemble loaded from {filepath}")


def compare_ensemble_strategies(base_models, X_train, y_train, X_test, y_test,
                               metric_func=None):
    """
    Compare different ensemble strategies.
    
    Args:
        base_models: List of (name, model) tuples
        X_train, y_train, X_test, y_test: Data
        metric_func: Evaluation metric function
    
    Returns:
        dict: Comparison results
    """
    results = {}
    
    # Voting (Soft)
    print("\n[Comparison] Testing Soft Voting...")
    voting = VotingEnsemble(base_models, voting_mode='soft')
    voting.fit(X_train, y_train)
    y_pred_voting = voting.predict(X_test)
    y_proba_voting = voting.predict_proba(X_test)
    
    if metric_func:
        results['soft_voting'] = metric_func(y_test, y_pred_voting, y_proba_voting)
    else:
        results['soft_voting'] = {
            'predictions': y_pred_voting,
            'probabilities': y_proba_voting
        }
    
    # Stacking
    print("\n[Comparison] Testing Stacking...")
    stacking = StackingEnsemble(base_models)
    stacking.fit(X_train, y_train)
    y_pred_stacking = stacking.predict(X_test)
    y_proba_stacking = stacking.predict_proba(X_test)
    
    if metric_func:
        results['stacking'] = metric_func(y_test, y_pred_stacking, y_proba_stacking)
    else:
        results['stacking'] = {
            'predictions': y_pred_stacking,
            'probabilities': y_proba_stacking
        }
    
    return results
