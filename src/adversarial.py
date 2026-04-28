"""
Adversarial sample generation utilities for malware detection experiments.
"""

from __future__ import annotations

import json
import os
import pickle
from pathlib import Path
from typing import Callable, Dict, Iterable, Optional

import numpy as np


class AdversarialAttackGenerator:
    """Generate adversarial samples using simple and research-oriented attacks."""

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.rng = np.random.default_rng(random_state)

    @staticmethod
    def _to_2d_float_array(X) -> np.ndarray:
        array = np.asarray(X, dtype=np.float32)
        if array.ndim != 2:
            raise ValueError(f"Expected a 2D array, got shape {array.shape}")
        return array

    @staticmethod
    def _normalize_weights(weights: Optional[np.ndarray], n_features: int) -> np.ndarray:
        if weights is None:
            return np.ones(n_features, dtype=np.float32)
        weights = np.asarray(weights, dtype=np.float32).reshape(-1)
        if weights.shape[0] != n_features:
            raise ValueError(
                f"Feature weights length {weights.shape[0]} does not match feature dimension {n_features}"
            )
        weights = np.abs(weights)
        if float(weights.sum()) <= 0:
            return np.ones(n_features, dtype=np.float32)
        return weights / weights.sum()

    @staticmethod
    def _build_summary(X_original: np.ndarray, X_adversarial: np.ndarray, metadata: list[dict]) -> dict:
        perturbations = X_adversarial - X_original
        l2 = np.linalg.norm(perturbations, axis=1)
        linf = np.linalg.norm(perturbations, ord=np.inf, axis=1)
        changed_fraction = np.mean((np.abs(perturbations) > 1e-8).sum(axis=1) / X_original.shape[1])

        summary = {
            "sample_count": int(X_adversarial.shape[0]),
            "feature_dim": int(X_adversarial.shape[1]),
            "l2_mean": float(np.mean(l2)),
            "l2_std": float(np.std(l2)),
            "l2_max": float(np.max(l2)),
            "linf_mean": float(np.mean(linf)),
            "linf_std": float(np.std(linf)),
            "linf_max": float(np.max(linf)),
            "changed_fraction": float(changed_fraction),
        }

        if metadata:
            numeric_keys = {
                key
                for item in metadata
                for key, value in item.items()
                if isinstance(value, (int, float, np.integer, np.floating))
            }
            for key in sorted(numeric_keys):
                summary[f"{key}_mean"] = float(np.mean([item[key] for item in metadata if key in item]))

        return summary

    def padding_attack(
        self,
        X_malware,
        padding_ratio_range: tuple[float, float] = (0.1, 0.5),
        benign_samples=None,
        clip_range: tuple[float, float] = (0.0, 1.0),
    ) -> dict:
        """
        Feature-space padding attack: blend malware samples toward benign reference samples.
        """
        X_malware = self._to_2d_float_array(X_malware)
        benign_samples = None if benign_samples is None else self._to_2d_float_array(benign_samples)

        adversarial_samples = []
        padding_info = []

        for idx, sample in enumerate(X_malware):
            padding_ratio = float(self.rng.uniform(*padding_ratio_range))

            if benign_samples is not None and len(benign_samples) > 0:
                benign_idx = int(self.rng.integers(0, len(benign_samples)))
                benign_ref = benign_samples[benign_idx]
            else:
                benign_idx = -1
                benign_ref = self.rng.uniform(clip_range[0], clip_range[1], sample.shape[0]).astype(np.float32)

            padded_sample = sample + padding_ratio * (benign_ref - sample)
            padded_sample = np.clip(padded_sample, clip_range[0], clip_range[1]).astype(np.float32)

            adversarial_samples.append(padded_sample)
            padding_info.append(
                {
                    "sample_idx": int(idx),
                    "padding_ratio": padding_ratio,
                    "padding_size": int(sample.shape[0] * padding_ratio),
                    "benign_idx": benign_idx,
                }
            )

        X_adversarial = np.asarray(adversarial_samples, dtype=np.float32)
        return {
            "adversarial_samples": X_adversarial,
            "padding_info": padding_info,
            "metadata": padding_info,
            "summary": self._build_summary(X_malware, X_adversarial, padding_info),
            "attack_name": "padding",
        }

    def feature_perturbation_attack(
        self,
        X_malware,
        perturbation_std: float = 0.1,
        perturbation_ratio_range: tuple[float, float] = (0.05, 0.15),
        clip_range: tuple[float, float] = (0.0, 1.0),
    ) -> dict:
        """
        Feature perturbation attack: add random Gaussian noise to a random sparse subset.
        """
        X_malware = self._to_2d_float_array(X_malware)

        adversarial_samples = []
        perturbation_info = []

        for idx, sample in enumerate(X_malware):
            perturb_ratio = float(self.rng.uniform(*perturbation_ratio_range))
            n_features_to_perturb = max(1, int(sample.shape[0] * perturb_ratio))
            feature_indices = self.rng.choice(sample.shape[0], size=n_features_to_perturb, replace=False)

            perturbed_sample = sample.copy()
            noise = self.rng.normal(0, perturbation_std, size=n_features_to_perturb).astype(np.float32)
            perturbed_sample[feature_indices] = perturbed_sample[feature_indices] + noise
            perturbed_sample = np.clip(perturbed_sample, clip_range[0], clip_range[1]).astype(np.float32)

            adversarial_samples.append(perturbed_sample)
            perturbation_info.append(
                {
                    "sample_idx": int(idx),
                    "perturb_ratio": perturb_ratio,
                    "n_perturbed_features": int(n_features_to_perturb),
                    "perturbed_indices": feature_indices.tolist(),
                    "perturbation_std": float(perturbation_std),
                }
            )

        X_adversarial = np.asarray(adversarial_samples, dtype=np.float32)
        return {
            "adversarial_samples": X_adversarial,
            "perturbation_info": perturbation_info,
            "metadata": perturbation_info,
            "summary": self._build_summary(X_malware, X_adversarial, perturbation_info),
            "attack_name": "feature_perturbation",
        }

    def constrained_sparse_attack(
        self,
        X_malware,
        benign_reference=None,
        feature_importance=None,
        perturbation_budget: float = 0.15,
        max_features_fraction: float = 0.05,
        clip_range: tuple[float, float] = (0.0, 1.0),
    ) -> dict:
        """
        Research-oriented sparse attack:
        change only a small, importance-weighted subset of features and move them toward a benign target.
        """
        X_malware = self._to_2d_float_array(X_malware)
        n_features = X_malware.shape[1]
        weights = self._normalize_weights(feature_importance, n_features)

        if benign_reference is None:
            benign_target = np.zeros(n_features, dtype=np.float32)
        else:
            benign_reference = self._to_2d_float_array(benign_reference)
            benign_target = benign_reference.mean(axis=0).astype(np.float32)

        max_features = max(1, int(n_features * max_features_fraction))
        adversarial_samples = []
        metadata = []

        for idx, sample in enumerate(X_malware):
            direction = benign_target - sample
            ranking = np.abs(direction) * weights
            selected = np.argsort(ranking)[::-1][:max_features]

            if float(np.sum(ranking[selected])) > 0:
                allocation = ranking[selected] / np.sum(ranking[selected])
            else:
                allocation = np.full(len(selected), 1.0 / len(selected), dtype=np.float32)

            per_feature_budget = perturbation_budget * len(selected) * allocation
            delta = np.clip(direction[selected], -per_feature_budget, per_feature_budget)

            attacked = sample.copy()
            attacked[selected] = attacked[selected] + delta
            attacked = np.clip(attacked, clip_range[0], clip_range[1]).astype(np.float32)

            adversarial_samples.append(attacked)
            metadata.append(
                {
                    "sample_idx": int(idx),
                    "perturbation_budget": float(perturbation_budget),
                    "max_features_fraction": float(max_features_fraction),
                    "n_selected_features": int(len(selected)),
                    "selected_indices": selected.tolist(),
                    "mean_abs_delta": float(np.mean(np.abs(delta))),
                }
            )

        X_adversarial = np.asarray(adversarial_samples, dtype=np.float32)
        return {
            "adversarial_samples": X_adversarial,
            "metadata": metadata,
            "summary": self._build_summary(X_malware, X_adversarial, metadata),
            "attack_name": "constrained_sparse",
        }

    def benign_direction_attack(
        self,
        X_malware,
        benign_samples,
        step_size: float = 0.2,
        direction_fraction: float = 0.1,
        feature_importance=None,
        clip_range: tuple[float, float] = (0.0, 1.0),
    ) -> dict:
        """
        Move samples along a benign direction defined by the benign centroid.
        """
        X_malware = self._to_2d_float_array(X_malware)
        benign_samples = self._to_2d_float_array(benign_samples)
        n_features = X_malware.shape[1]
        weights = self._normalize_weights(feature_importance, n_features)
        benign_centroid = benign_samples.mean(axis=0).astype(np.float32)
        n_selected = max(1, int(n_features * direction_fraction))

        adversarial_samples = []
        metadata = []

        for idx, sample in enumerate(X_malware):
            direction = benign_centroid - sample
            ranking = np.abs(direction) * weights
            selected = np.argsort(ranking)[::-1][:n_selected]

            attacked = sample.copy()
            attacked[selected] = attacked[selected] + step_size * direction[selected]
            attacked = np.clip(attacked, clip_range[0], clip_range[1]).astype(np.float32)

            adversarial_samples.append(attacked)
            metadata.append(
                {
                    "sample_idx": int(idx),
                    "step_size": float(step_size),
                    "direction_fraction": float(direction_fraction),
                    "n_selected_features": int(len(selected)),
                    "selected_indices": selected.tolist(),
                    "mean_abs_delta": float(np.mean(np.abs(attacked[selected] - sample[selected]))),
                }
            )

        X_adversarial = np.asarray(adversarial_samples, dtype=np.float32)
        return {
            "adversarial_samples": X_adversarial,
            "metadata": metadata,
            "summary": self._build_summary(X_malware, X_adversarial, metadata),
            "attack_name": "benign_direction",
        }

    def attack_strength_sweep(
        self,
        X_malware,
        attack_name: str,
        parameter_name: str,
        parameter_values: Iterable[float],
        model=None,
        y_true=None,
        **attack_kwargs,
    ) -> dict:
        """
        Sweep an attack-strength parameter and optionally evaluate a model on each budget.
        """
        X_malware = self._to_2d_float_array(X_malware)
        if y_true is None:
            y_true = np.ones(X_malware.shape[0], dtype=int)
        else:
            y_true = np.asarray(y_true)

        attack_method = getattr(self, attack_name)
        clean_predictions = None
        if model is not None and hasattr(model, "predict"):
            clean_predictions = np.asarray(model.predict(X_malware))

        results_by_value = {}
        summary_records = []

        for value in parameter_values:
            kwargs = dict(attack_kwargs)
            kwargs[parameter_name] = value
            result = attack_method(X_malware, **kwargs)
            X_adv = result["adversarial_samples"]
            record = {
                "attack_name": attack_name,
                "parameter_name": parameter_name,
                "parameter_value": float(value),
                **result["summary"],
            }

            if model is not None and hasattr(model, "predict"):
                y_pred_adv = np.asarray(model.predict(X_adv))
                detection_rate = float(np.mean(y_pred_adv == y_true))
                record["detection_rate"] = detection_rate

                if clean_predictions is not None:
                    clean_detection_rate = float(np.mean(clean_predictions == y_true))
                    record["clean_detection_rate"] = clean_detection_rate
                    record["detection_drop_pct"] = (
                        (clean_detection_rate - detection_rate) / clean_detection_rate * 100
                        if clean_detection_rate > 0
                        else 0.0
                    )
                    successful = np.logical_and(clean_predictions == y_true, y_pred_adv != y_true)
                    total_target = np.sum(clean_predictions == y_true)
                    record["evasion_success_rate"] = (
                        float(successful.sum() / total_target) if total_target > 0 else 0.0
                    )

            results_by_value[str(value)] = result
            summary_records.append(record)

        return {
            "attack_name": attack_name,
            "parameter_name": parameter_name,
            "summary_records": summary_records,
            "results_by_value": results_by_value,
        }

    def combined_attack(self, X_malware, benign_samples=None):
        """Return both simple attack strategies for compatibility."""
        padding_result = self.padding_attack(X_malware, benign_samples=benign_samples)
        perturbation_result = self.feature_perturbation_attack(X_malware)
        return {"padding": padding_result, "perturbation": perturbation_result}

    @staticmethod
    def save_adversarial_samples(samples, strategy_name, output_dir):
        """Save adversarial samples to disk."""
        os.makedirs(output_dir, exist_ok=True)
        filepath = os.path.join(output_dir, f"adversarial_{strategy_name}.npy")
        np.save(filepath, np.asarray(samples, dtype=np.float32))
        print(f"Saved {len(samples)} adversarial samples to {filepath}")
        return filepath

    @staticmethod
    def save_attack_result(result: dict, filepath: str | Path):
        """Save attack result metadata with pickle for later notebooks."""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, "wb") as f:
            pickle.dump(result, f)
        print(f"Saved attack result to {filepath}")
        return filepath

    @staticmethod
    def save_summary_records(records: list[dict], filepath: str | Path):
        """Save attack summary records to CSV or JSON based on file extension."""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        if filepath.suffix.lower() == ".json":
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(records, f, indent=2, ensure_ascii=False)
        else:
            import pandas as pd

            pd.DataFrame(records).to_csv(filepath, index=False)
        print(f"Saved attack summary to {filepath}")
        return filepath

    @staticmethod
    def load_adversarial_samples(filepath):
        """Load adversarial samples."""
        samples = np.load(filepath)
        print(f"Loaded {len(samples)} adversarial samples from {filepath}")
        return samples


class AdversarialRobustnessEvaluator:
    """Evaluate model robustness against adversarial attacks."""

    @staticmethod
    def evaluate_robustness(model, X_clean, y_clean, X_adversarial, y_adversarial, model_name, strategy_name, metric_func=None):
        """
        Evaluate model robustness on adversarial samples.
        """
        y_pred_clean = model.predict(X_clean)
        y_pred_adv = model.predict(X_adversarial)

        if hasattr(model, "predict_proba"):
            y_proba_clean = model.predict_proba(X_clean)
            y_proba_adv = model.predict_proba(X_adversarial)
            if isinstance(y_proba_clean, np.ndarray) and y_proba_clean.ndim == 2:
                y_proba_clean = y_proba_clean[:, 1]
            if isinstance(y_proba_adv, np.ndarray) and y_proba_adv.ndim == 2:
                y_proba_adv = y_proba_adv[:, 1]
        else:
            y_proba_clean = y_pred_clean
            y_proba_adv = y_pred_adv

        result = {"model": model_name, "strategy": strategy_name}

        if metric_func:
            clean_metrics = metric_func(y_clean, y_pred_clean, y_proba_clean)
            adv_metrics = metric_func(y_adversarial, y_pred_adv, y_proba_adv)
            clean_recall = clean_metrics.get("recall", 0.0)
            adv_recall = adv_metrics.get("recall", 0.0)
            result["detection_rate_drop"] = (
                (clean_recall - adv_recall) / clean_recall * 100 if clean_recall > 0 else 0.0
            )
            result.update({"clean_metrics": clean_metrics, "adv_metrics": adv_metrics})

        return result

    @staticmethod
    def batch_evaluate_robustness(models_dict, X_clean, y_clean, adversarial_samples_dict, metric_func=None):
        """Evaluate multiple models on multiple adversarial strategies."""
        import pandas as pd

        results = []
        for model_name, model in models_dict.items():
            for strategy_name, X_adv in adversarial_samples_dict.items():
                print(f"\n[Robustness] Evaluating {model_name} on {strategy_name}...")
                y_adv = np.ones(len(X_adv), dtype=int)
                result = AdversarialRobustnessEvaluator.evaluate_robustness(
                    model, X_clean, y_clean, X_adv, y_adv, model_name, strategy_name, metric_func
                )
                results.append(result)
        return pd.DataFrame(results)


def compute_adversarial_perturbation_magnitude(X_original, X_adversarial):
    """Compute perturbation statistics between original and adversarial samples."""
    X_original = np.asarray(X_original, dtype=np.float32)
    X_adversarial = np.asarray(X_adversarial, dtype=np.float32)
    perturbations = X_adversarial - X_original

    l2_distances = np.linalg.norm(perturbations, axis=1)
    linf_distances = np.linalg.norm(perturbations, ord=np.inf, axis=1)

    return {
        "l2_mean": float(np.mean(l2_distances)),
        "l2_std": float(np.std(l2_distances)),
        "l2_max": float(np.max(l2_distances)),
        "linf_mean": float(np.mean(linf_distances)),
        "linf_std": float(np.std(linf_distances)),
        "linf_max": float(np.max(linf_distances)),
        "l2_distances": l2_distances,
        "linf_distances": linf_distances,
        "changed_fraction": float(np.mean((np.abs(perturbations) > 1e-8).sum(axis=1) / X_original.shape[1])),
    }


def analyze_evasion_effectiveness(y_true: np.ndarray, y_pred_clean: np.ndarray, y_pred_adv: np.ndarray) -> Dict:
    """Analyze evasion effectiveness of adversarial samples."""
    misclassified_clean = np.sum(y_pred_clean != y_true)
    misclassified_adv = np.sum(y_pred_adv != y_true)
    successful_attacks = np.sum((y_pred_clean == y_true) & (y_pred_adv != y_true))
    total_target = np.sum(y_pred_clean == y_true)

    return {
        "misclassified_clean": int(misclassified_clean),
        "misclassified_adv": int(misclassified_adv),
        "successful_attacks": int(successful_attacks),
        "evasion_success_rate": successful_attacks / total_target if total_target > 0 else 0.0,
        "total_target_samples": int(total_target),
    }
