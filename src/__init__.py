"""
Malware Detection and Adversarial Evasion Project package.

This package intentionally avoids eager submodule imports so notebooks and tools
can import lightweight modules such as `src.official_ember_pipeline` without
pulling in optional heavy dependencies like `xgboost`.
"""

from __future__ import annotations

from importlib import import_module

__version__ = "1.0.0"

_EXPORT_MAP = {
    "EvaluationMetrics": ("src.utils", "EvaluationMetrics"),
    "Visualization": ("src.utils", "Visualization"),
    "DataProcessor": ("src.utils", "DataProcessor"),
    "FeatureSelector": ("src.feature_engineering", "FeatureSelector"),
    "EmbedDataLoader": ("src.feature_engineering", "EmbedDataLoader"),
    "FeatureComparison": ("src.feature_engineering", "FeatureComparison"),
    "RandomForestDetector": ("src.baseline_models", "RandomForestDetector"),
    "MalwareDetectorNN": ("src.baseline_models", "MalwareDetectorNN"),
    "NeuralNetworkTrainer": ("src.baseline_models", "NeuralNetworkTrainer"),
    "prepare_pytorch_data": ("src.baseline_models", "prepare_pytorch_data"),
    "AdvancedModelTrainer": ("src.advanced_models", "AdvancedModelTrainer"),
    "ModelComparison": ("src.advanced_models", "ModelComparison"),
    "create_stratified_validation_split": ("src.advanced_models", "create_stratified_validation_split"),
    "VotingEnsemble": ("src.ensemble_strategies", "VotingEnsemble"),
    "VotingWithAnomalyDetection": ("src.ensemble_strategies", "VotingWithAnomalyDetection"),
    "StackingEnsemble": ("src.ensemble_strategies", "StackingEnsemble"),
    "compare_ensemble_strategies": ("src.ensemble_strategies", "compare_ensemble_strategies"),
    "Autoencoder": ("src.autoencoder", "Autoencoder"),
    "AutoencoderTrainer": ("src.autoencoder", "AutoencoderTrainer"),
    "prepare_autoencoder_data": ("src.autoencoder", "prepare_autoencoder_data"),
    "AdversarialAttackGenerator": ("src.adversarial", "AdversarialAttackGenerator"),
    "AdversarialRobustnessEvaluator": ("src.adversarial", "AdversarialRobustnessEvaluator"),
    "compute_adversarial_perturbation_magnitude": ("src.adversarial", "compute_adversarial_perturbation_magnitude"),
    "AdversarialDefenseTrainer": ("src.adversarial_defense", "AdversarialDefenseTrainer"),
    "load_processed_feature_sets": ("src.research_robustness", "load_processed_feature_sets"),
    "load_feature_selection_mapping": ("src.research_robustness", "load_feature_selection_mapping"),
    "load_model_catalog": ("src.research_robustness", "load_model_catalog"),
    "evaluate_models_across_attacks": ("src.research_robustness", "evaluate_models_across_attacks"),
}

__all__ = list(_EXPORT_MAP)


def __getattr__(name: str):
    if name not in _EXPORT_MAP:
        raise AttributeError(f"module 'src' has no attribute {name!r}")

    module_name, attr_name = _EXPORT_MAP[name]
    module = import_module(module_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value
