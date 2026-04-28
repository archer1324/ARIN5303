"""
Adversarial Robustness Evaluation and Analysis Module
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, List
import json
from pathlib import Path
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, roc_curve
)


class RobustnessEvaluator:
    """Adversarial sample robustness evaluator"""
    
    def __init__(self):
        self.results = {}
        self.comparison_summary = None
    
    def evaluate_model_robustness(self, model_name: str,
                                 y_true_clean: np.ndarray,
                                 y_pred_proba_clean: np.ndarray,
                                 y_true_adv: np.ndarray,
                                 y_pred_proba_adv: np.ndarray,
                                 threshold: float = 0.5) -> Dict:
        """
        Evaluate a single model's robustness against adversarial samples
        
        Args:
            model_name: Model identifier
            y_true_clean: True labels for clean data
            y_pred_proba_clean: Prediction probabilities for clean data
            y_true_adv: True labels for adversarial data
            y_pred_proba_adv: Prediction probabilities for adversarial data
            threshold: Classification threshold
        
        Returns:
            Dictionary containing robustness metrics
        """
        y_pred_clean = (y_pred_proba_clean >= threshold).astype(int)
        y_pred_adv = (y_pred_proba_adv >= threshold).astype(int)
        
        # Calculate metrics for clean data
        metrics_clean = {
            'precision': precision_score(y_true_clean, y_pred_clean, zero_division=0),
            'recall': recall_score(y_true_clean, y_pred_clean, zero_division=0),
            'f1': f1_score(y_true_clean, y_pred_clean, zero_division=0),
            'roc_auc': roc_auc_score(y_true_clean, y_pred_proba_clean),
            'detection_rate': recall_score(y_true_clean, y_pred_clean, zero_division=0),
        }
        
        # Calculate metrics for adversarial data
        metrics_adv = {
            'precision': precision_score(y_true_adv, y_pred_adv, zero_division=0),
            'recall': recall_score(y_true_adv, y_pred_adv, zero_division=0),
            'f1': f1_score(y_true_adv, y_pred_adv, zero_division=0),
            'roc_auc': roc_auc_score(y_true_adv, y_pred_proba_adv),
            'detection_rate': recall_score(y_true_adv, y_pred_adv, zero_division=0),
        }
        
        # Calculate performance drop metrics
        drops = {}
        for key in metrics_clean.keys():
            baseline = metrics_clean[key]
            adversarial = metrics_adv[key]
            if baseline > 0:
                drop_pct = (baseline - adversarial) / baseline * 100
                drops[f'{key}_drop_pct'] = drop_pct
        
        result = {
            'model_name': model_name,
            'metrics_clean': metrics_clean,
            'metrics_adversarial': metrics_adv,
            'performance_drops': drops,
        }
        
        self.results[model_name] = result
        return result
    
    def compare_ensemble_vs_baseline(self, baseline_model: str,
                                    ensemble_models: List[str]) -> Dict:
        """
        Compare robustness between ensemble methods and baseline models
        
        Args:
            baseline_model: Baseline single model identifier
            ensemble_models: List of ensemble model identifiers
        
        Returns:
            Comparative analysis results
        """
        if baseline_model not in self.results or not ensemble_models[0] in self.results:
            raise ValueError("Model results not found. Please run evaluate_model_robustness first")
        
        baseline_drops = self.results[baseline_model]['performance_drops']
        
        comparison = {}
        for ensemble_name in ensemble_models:
            ensemble_drops = self.results[ensemble_name]['performance_drops']
            
            # Calculate robustness advantage of ensemble over baseline
            robustness_advantage = {}
            for key in baseline_drops.keys():
                baseline_drop = baseline_drops[key]
                ensemble_drop = ensemble_drops[key]
                advantage_pct = baseline_drop - ensemble_drop  # Smaller drop is better
                robustness_advantage[key] = advantage_pct
            
            comparison[ensemble_name] = {
                'ensemble_drops': ensemble_drops,
                'baseline_drops': baseline_drops,
                'robustness_advantage': robustness_advantage,
            }
        
        return comparison
    
    def generate_robustness_report(self, output_path: str = None) -> pd.DataFrame:
        """
        Generate comprehensive robustness report
        
        Args:
            output_path: Output JSON file path
        
        Returns:
            DataFrame containing all metrics
        """
        report_data = []
        
        for model_name, result in self.results.items():
            row = {
                'Model': model_name,
                'Baseline_F1': result['metrics_clean']['f1'],
                'Adversarial_F1': result['metrics_adversarial']['f1'],
                'F1_Drop_%': result['performance_drops']['f1_drop_pct'],
                'Baseline_Detection': result['metrics_clean']['detection_rate'],
                'Adversarial_Detection': result['metrics_adversarial']['detection_rate'],
                'Detection_Drop_%': result['performance_drops']['detection_rate_drop_pct'],
                'Baseline_ROC_AUC': result['metrics_clean']['roc_auc'],
                'Adversarial_ROC_AUC': result['metrics_adversarial']['roc_auc'],
                'ROC_AUC_Drop_%': result['performance_drops']['roc_auc_drop_pct'],
            }
            report_data.append(row)
        
        report_df = pd.DataFrame(report_data)
        
        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            report_df.to_csv(output_path, index=False)
            print(f"Report saved: {output_path}")
        
        return report_df
    
    def save_results(self, output_path: str):
        """Save all evaluation results to JSON file"""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        # Serialize numpy arrays for JSON compatibility
        serializable_results = {}
        for model_name, result in self.results.items():
            serializable_results[model_name] = {
                'model_name': result['model_name'],
                'metrics_clean': {k: float(v) for k, v in result['metrics_clean'].items()},
                'metrics_adversarial': {k: float(v) for k, v in result['metrics_adversarial'].items()},
                'performance_drops': {k: float(v) for k, v in result['performance_drops'].items()},
            }
        
        with open(output_path, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        print(f"Results saved: {output_path}")


class AdversaryAttackStrategies:
    """Adversarial attack strategies implementation"""
    
    @staticmethod
    def padding_attack(X_malware: np.ndarray,
                      benign_samples: np.ndarray,
                      padding_fraction=0.3) -> np.ndarray:
        """
        Padding attack: append benign bytes to malware samples
        
        Args:
            X_malware: Malware sample features (n_samples, n_features)
            benign_samples: Benign sample features
            padding_fraction: Ratio of appended data to original
        
        Returns:
            Adversarial sample features
        """
        n_samples, n_features = X_malware.shape
        X_adversarial = X_malware.copy()
        
        # Randomly select benign samples to blend with malware
        for i in range(n_samples):
            benign_idx = np.random.randint(0, len(benign_samples))
            # Simulate feature impact of appending benign bytes
            benign_contribution = benign_samples[benign_idx] * padding_fraction
            X_adversarial[i] = X_malware[i] * (1 - padding_fraction / 10) + benign_contribution
        
        return X_adversarial
    
    @staticmethod
    def feature_space_perturbation(X_malware: np.ndarray,
                                  perturbation_std=0.1,
                                  perturbation_fraction=0.1) -> np.ndarray:
        """
        Feature space perturbation: add bounded random noise
        
        Args:
            X_malware: Malware sample features
            perturbation_std: Standard deviation of perturbation
            perturbation_fraction: Fraction of feature dimensions to perturb
        
        Returns:
            Adversarial sample features
        """
        X_adversarial = X_malware.copy()
        n_samples, n_features = X_malware.shape
        
        for i in range(n_samples):
            # Randomly select feature dimensions to perturb
            n_perturbed = max(1, int(n_features * perturbation_fraction))
            perturbed_dims = np.random.choice(n_features, n_perturbed, replace=False)
            
            # Add Gaussian noise
            noise = np.random.normal(0, perturbation_std, n_perturbed)
            X_adversarial[i, perturbed_dims] += noise
            
            # Constrain feature values within reasonable range
            X_adversarial[i] = np.clip(X_adversarial[i], 
                                       X_malware[i] - 3*perturbation_std,
                                       X_malware[i] + 3*perturbation_std)
        
        return X_adversarial
    
    @staticmethod
    def compute_perturbation_magnitude(X_original: np.ndarray,
                                       X_adversarial: np.ndarray) -> Dict:
        """
        Compute distance between adversarial and original samples
        
        Args:
            X_original: Original samples
            X_adversarial: Adversarial samples
        
        Returns:
            Dictionary containing various distance metrics
        """
        differences = X_adversarial - X_original
        
        return {
            'l2_distance_mean': np.mean(np.linalg.norm(differences, axis=1)),
            'l2_distance_std': np.std(np.linalg.norm(differences, axis=1)),
            'l_inf_distance_mean': np.mean(np.abs(differences).max(axis=1)),
            'l_inf_distance_std': np.std(np.abs(differences).max(axis=1)),
            'feature_change_fraction': np.mean((np.abs(differences) > 1e-6).sum(axis=1) / X_original.shape[1]),
        }


def analyze_evasion_effectiveness(y_true: np.ndarray,
                                  y_pred_clean: np.ndarray,
                                  y_pred_adv: np.ndarray) -> Dict:
    """
    Analyze evasion effectiveness of adversarial samples
    
    Args:
        y_true: True labels (adversarial samples should have same label as originals)
        y_pred_clean: Predictions on clean data
        y_pred_adv: Predictions on adversarial data
    
    Returns:
        Evasion effectiveness analysis
    """
    # Misclassified clean samples
    misclassified_clean = np.sum(y_pred_clean != y_true)
    
    # Misclassified adversarial samples
    misclassified_adv = np.sum(y_pred_adv != y_true)
    
    # Successful attacks (correctly classified -> misclassified)
    successful_attacks = np.sum((y_pred_clean == y_true) & (y_pred_adv != y_true))
    
    # Total target samples (correctly classified in clean data)
    total_target = np.sum(y_pred_clean == y_true)
    
    return {
        'misclassified_clean': int(misclassified_clean),
        'misclassified_adv': int(misclassified_adv),
        'successful_attacks': int(successful_attacks),
        'evasion_success_rate': successful_attacks / total_target if total_target > 0 else 0,
        'total_target_samples': int(total_target),
    }
