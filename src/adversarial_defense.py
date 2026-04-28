"""
Adversarial training helpers for the malware robustness notebooks.
"""

from __future__ import annotations

import copy
import pickle
from pathlib import Path
from typing import Any, Optional

import numpy as np

from src.adversarial import AdversarialAttackGenerator


def _require_lightgbm():
    try:
        from lightgbm import LGBMClassifier
    except Exception as exc:  # pragma: no cover - depends on local environment
        raise RuntimeError(
            "lightgbm is required for adversarial defense training. Install project dependencies first."
        ) from exc
    return LGBMClassifier


class AdversarialDefenseTrainer:
    """Train LightGBM with adversarial augmentation and build defended stacking variants."""

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.attack_generator = AdversarialAttackGenerator(random_state=random_state)
        self.model = None
        self.training_summary: dict[str, Any] = {}

    def build_adversarially_augmented_dataset(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        *,
        benign_samples: Optional[np.ndarray] = None,
        feature_importance: Optional[np.ndarray] = None,
        malware_sample_fraction: float = 1.0,
        attack_plan: Optional[list[dict[str, Any]]] = None,
    ) -> dict[str, Any]:
        """Create a clean + adversarially augmented LightGBM training set."""
        if not (0 < malware_sample_fraction <= 1.0):
            raise ValueError(f"malware_sample_fraction must be in (0, 1], got {malware_sample_fraction}")

        X_train = np.asarray(X_train, dtype=np.float32)
        y_train = np.asarray(y_train).reshape(-1)
        malware_indices = np.where(y_train == 1)[0]
        if len(malware_indices) == 0:
            raise ValueError("Training labels do not contain malware samples for adversarial augmentation.")

        rng = np.random.default_rng(self.random_state)
        if malware_sample_fraction < 1.0:
            sample_size = max(1, int(len(malware_indices) * malware_sample_fraction))
            malware_indices = np.sort(rng.choice(malware_indices, size=sample_size, replace=False))

        X_malware = X_train[malware_indices]

        attack_plan = attack_plan or [
            {
                "attack_name": "constrained_sparse_attack",
                "params": {
                    "perturbation_budget": 0.15,
                    "max_features_fraction": 0.05,
                    "benign_reference": benign_samples,
                    "feature_importance": feature_importance,
                },
            },
            {
                "attack_name": "benign_direction_attack",
                "params": {
                    "step_size": 0.20,
                    "direction_fraction": 0.10,
                    "benign_samples": benign_samples if benign_samples is not None else X_train[y_train == 0],
                    "feature_importance": feature_importance,
                },
            },
        ]

        generated_samples = []
        attack_summaries = []
        for plan in attack_plan:
            attack_name = plan["attack_name"]
            params = dict(plan.get("params", {}))
            attack_method = getattr(self.attack_generator, attack_name)
            result = attack_method(X_malware, **params)
            generated_samples.append(result["adversarial_samples"])
            attack_summaries.append(
                {
                    "attack_name": attack_name,
                    "parameters": params,
                    "summary": result.get("summary", {}),
                    "sample_count": int(result["adversarial_samples"].shape[0]),
                }
            )

        X_augmented = np.vstack([X_train, *generated_samples]).astype(np.float32)
        y_augmented = np.concatenate(
            [y_train, np.ones(sum(sample.shape[0] for sample in generated_samples), dtype=y_train.dtype)]
        )

        return {
            "X_augmented": X_augmented,
            "y_augmented": y_augmented,
            "malware_indices": malware_indices,
            "attack_summaries": attack_summaries,
        }

    def fit_adversarially_augmented(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        *,
        benign_samples: Optional[np.ndarray] = None,
        feature_importance: Optional[np.ndarray] = None,
        malware_sample_fraction: float = 1.0,
        attack_plan: Optional[list[dict[str, Any]]] = None,
        base_model: Optional[Any] = None,
        model_params: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Fit a defended LightGBM model using adversarially augmented training data."""
        LGBMClassifier = _require_lightgbm()
        augmented = self.build_adversarially_augmented_dataset(
            X_train,
            y_train,
            benign_samples=benign_samples,
            feature_importance=feature_importance,
            malware_sample_fraction=malware_sample_fraction,
            attack_plan=attack_plan,
        )

        params = dict(model_params or {})
        if base_model is not None and hasattr(base_model, "get_params"):
            params = base_model.get_params()
        params.update({"random_state": self.random_state, "verbose": -1})

        defended_model = LGBMClassifier(**params)
        defended_model.fit(augmented["X_augmented"], augmented["y_augmented"])

        self.model = defended_model
        self.training_summary = {
            "clean_train_samples": int(len(X_train)),
            "augmented_train_samples": int(len(augmented["X_augmented"])),
            "attack_summaries": augmented["attack_summaries"],
            "malware_sample_fraction": float(malware_sample_fraction),
        }

        return {
            "model": defended_model,
            "training_summary": self.training_summary,
            "augmented_dataset": augmented,
        }

    @staticmethod
    def save_model(model: Any, filepath: str | Path) -> Path:
        """Persist a trained defended model to disk."""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, "wb") as file_obj:
            pickle.dump(model, file_obj)
        return filepath

    @staticmethod
    def load_model(filepath: str | Path) -> Any:
        """Load a previously saved defended model."""
        with open(filepath, "rb") as file_obj:
            return pickle.load(file_obj)

    @staticmethod
    def create_defended_stacking_variant(
        stacking_bundle_or_path: dict[str, Any] | str | Path,
        defended_lightgbm: Any,
        output_path: Optional[str | Path] = None,
    ) -> dict[str, Any]:
        """Replace the LightGBM base learner inside the stacking bundle."""
        if isinstance(stacking_bundle_or_path, (str, Path)):
            with open(stacking_bundle_or_path, "rb") as file_obj:
                bundle = pickle.load(file_obj)
        else:
            bundle = stacking_bundle_or_path

        if not isinstance(bundle, dict) or "base_models" not in bundle:
            raise ValueError("Stacking bundle must contain a 'base_models' dictionary.")
        if "lightgbm" not in bundle["base_models"]:
            raise KeyError("Stacking bundle does not contain a 'lightgbm' base model to replace.")

        defended_bundle = copy.deepcopy(bundle)
        defended_bundle["base_models"]["lightgbm"] = defended_lightgbm

        if output_path is not None:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "wb") as file_obj:
                pickle.dump(defended_bundle, file_obj)

        return defended_bundle
