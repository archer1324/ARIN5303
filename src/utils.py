"""
Utility functions for malware detection and evaluation.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score, 
    confusion_matrix, roc_curve, auc, classification_report
)
import json
import os
from pathlib import Path


class EvaluationMetrics:
    """Computes and stores evaluation metrics for binary classification."""
    
    @staticmethod
    def compute_metrics(y_true, y_pred, y_pred_proba=None):
        """
        Compute comprehensive evaluation metrics.
        
        Args:
            y_true: Ground truth labels (0/1)
            y_pred: Predicted labels (0/1)
            y_pred_proba: Predicted probabilities (for ROC-AUC)
        
        Returns:
            dict: Dictionary containing all metrics
        """
        metrics = {
            'precision': precision_score(y_true, y_pred),
            'recall': recall_score(y_true, y_pred),
            'f1': f1_score(y_true, y_pred),
            'accuracy': np.mean(y_pred == y_true),
        }
        
        if y_pred_proba is not None:
            metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba)
        
        metrics['cm'] = confusion_matrix(y_true, y_pred).tolist()
        
        return metrics
    
    @staticmethod
    def compute_detection_rate_drop(baseline_metrics, adversarial_metrics):
        """
        Compute detection rate drop percentage.
        
        Args:
            baseline_metrics: Metrics on clean data
            adversarial_metrics: Metrics on adversarial data
        
        Returns:
            float: Detection rate drop percentage
        """
        baseline_recall = baseline_metrics['recall']
        adversarial_recall = adversarial_metrics['recall']
        
        if baseline_recall == 0:
            return 0
        
        drop = (baseline_recall - adversarial_recall) / baseline_recall * 100
        return drop
    
    @staticmethod
    def metrics_to_json(metrics, filepath):
        """Save metrics to JSON file."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(metrics, f, indent=2)


class Visualization:
    """Visualization utilities for model comparison and evaluation."""
    
    @staticmethod
    def plot_roc_curves(y_true_dict, y_pred_proba_dict, save_path=None, title="ROC Curves"):
        """
        Plot ROC curves for multiple models.
        
        Args:
            y_true_dict: {model_name: y_true}
            y_pred_proba_dict: {model_name: y_pred_proba}
            save_path: Path to save figure
            title: Plot title
        """
        plt.figure(figsize=(10, 8))
        
        for model_name in y_true_dict.keys():
            y_true = y_true_dict[model_name]
            y_pred_proba = y_pred_proba_dict[model_name]
            
            fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
            roc_auc = auc(fpr, tpr)
            
            plt.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc:.3f})', lw=2)
        
        plt.plot([0, 1], [0, 1], 'k--', label='Random (AUC = 0.500)', lw=1)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title(title, fontsize=14, fontweight='bold')
        plt.legend(loc="lower right", fontsize=10)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    @staticmethod
    def plot_model_comparison(metrics_df, metric_name='f1', save_path=None):
        """
        Plot model comparison bar chart.
        
        Args:
            metrics_df: DataFrame with models and metrics
            metric_name: Column name to plot
            save_path: Path to save figure
        """
        plt.figure(figsize=(12, 6))
        
        models = metrics_df['model'].values
        values = metrics_df[metric_name].values
        colors = plt.cm.viridis(np.linspace(0, 1, len(models)))
        
        bars = plt.bar(models, values, color=colors, alpha=0.8, edgecolor='black')
        
        plt.ylabel(metric_name.upper(), fontsize=12)
        plt.title(f'Model Comparison: {metric_name.upper()}', fontsize=14, fontweight='bold')
        plt.ylim([0, 1.05])
        plt.xticks(rotation=45, ha='right')
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=10)
        
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    @staticmethod
    def plot_robustness_comparison(robustness_data, save_path=None):
        """
        Plot robustness comparison (detection rate drop).
        
        Args:
            robustness_data: {model: {strategy: drop_percentage}}
            save_path: Path to save figure
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        models = list(robustness_data.keys())
        
        for idx, (ax, strategy) in enumerate([(ax1, 'padding'), (ax2, 'feature_perturbation')]):
            drops = [robustness_data[m].get(strategy, 0) for m in models]
            colors = plt.cm.RdYlGn_r(np.array(drops) / 30)  # Normalize to 0-30%
            
            bars = ax.bar(models, drops, color=colors, alpha=0.8, edgecolor='black')
            ax.set_ylabel('Detection Rate Drop (%)', fontsize=11)
            ax.set_title(f'{strategy.replace("_", " ").title()} Attack', fontsize=12, fontweight='bold')
            ax.set_ylim([0, 30])
            ax.axhline(y=15, color='r', linestyle='--', alpha=0.5, label='Medium Risk')
            ax.grid(axis='y', alpha=0.3)
            ax.set_xticklabels(models, rotation=45, ha='right')
            
            # Add value labels
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.1f}%', ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    @staticmethod
    def plot_confusion_matrix(y_true, y_pred, model_name, save_path=None):
        """
        Plot confusion matrix heatmap.
        
        Args:
            y_true: Ground truth labels
            y_pred: Predicted labels
            model_name: Model name for title
            save_path: Path to save figure
        """
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
                   xticklabels=['Benign', 'Malware'],
                   yticklabels=['Benign', 'Malware'])
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.title(f'Confusion Matrix: {model_name}', fontsize=13, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()


class DataProcessor:
    """Data loading and preprocessing utilities."""
    
    @staticmethod
    def save_features(features, labels, filepath):
        """Save features and labels to pickle."""
        import pickle
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump({'features': features, 'labels': labels}, f)
    
    @staticmethod
    def load_features(filepath):
        """Load features and labels from pickle."""
        import pickle
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        return data['features'], data['labels']
    
    @staticmethod
    def train_test_summary(X_train, X_test, y_train, y_test):
        """Print dataset summary."""
        print("\n" + "="*60)
        print("Dataset Summary")
        print("="*60)
        print(f"Training set size: {X_train.shape[0]} samples, {X_train.shape[1]} features")
        print(f"Test set size: {X_test.shape[0]} samples, {X_test.shape[1]} features")
        print(f"Training: {np.sum(y_train == 0)} benign, {np.sum(y_train == 1)} malware")
        print(f"Test:     {np.sum(y_test == 0)} benign, {np.sum(y_test == 1)} malware")
        print(f"Malware ratio (train): {np.sum(y_train == 1) / len(y_train) * 100:.1f}%")
        print(f"Malware ratio (test):  {np.sum(y_test == 1) / len(y_test) * 100:.1f}%")
        print("="*60 + "\n")
