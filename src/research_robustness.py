"""
Research-grade robustness helpers for the malware detection notebooks.
"""

from __future__ import annotations

import json
import pickle
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from src.autoencoder import AutoencoderTrainer
from src.baseline_models import NeuralNetworkTrainer
from src.official_ember_pipeline import resolve_project_root


DEFAULT_MODEL_SPECS = (
    {
        "name": "RandomForest",
        "filename": "01_baseline_rf.pkl",
        "kind": "pickle",
        "feature_space": "full",
        "group": "baseline",
    },
    {
        "name": "NeuralNetwork",
        "filename": "02_baseline_nn.pth",
        "kind": "nn",
        "feature_space": "full",
        "group": "baseline",
    },
    {
        "name": "LightGBM",
        "filename": "03_lightgbm_optimized.pkl",
        "kind": "pickle",
        "feature_space": "384",
        "group": "advanced",
    },
    {
        "name": "XGBoost",
        "filename": "04_xgboost_base.pkl",
        "kind": "pickle",
        "feature_space": "384",
        "group": "advanced",
    },
    {
        "name": "CatBoost",
        "filename": "05_catboost_base.pkl",
        "kind": "pickle",
        "feature_space": "384",
        "group": "advanced",
    },
    {
        "name": "Autoencoder",
        "filename": "06_autoencoder.pth",
        "kind": "autoencoder",
        "feature_space": "384",
        "group": "anomaly",
    },
    {
        "name": "Voting",
        "filename": "07_voting_ensemble.pkl",
        "kind": "pickle",
        "feature_space": "384",
        "group": "ensemble",
    },
    {
        "name": "Stacking",
        "filename": "08_stacking_ensemble.pkl",
        "kind": "stacking",
        "feature_space": "384",
        "group": "ensemble",
    },
    {
        "name": "LightGBM_adv_trained",
        "filename": "09_lightgbm_adv_trained.pkl",
        "kind": "pickle",
        "feature_space": "384",
        "group": "defended",
        "optional": True,
    },
    {
        "name": "Stacking_defended_variant",
        "filename": "10_stacking_defended_variant.pkl",
        "kind": "stacking",
        "feature_space": "384",
        "group": "defended",
        "optional": True,
    },
)

ATTACK_CATEGORY_MAP = {
    "padding": "simple",
    "feature_perturbation": "simple",
    "constrained_sparse": "advanced",
    "benign_direction": "advanced",
}


@dataclass
class LoadedModel:
    """Container for a loaded model and its metadata."""

    name: str
    feature_space: str
    group: str
    model: Any
    kind: str
    path: Path


class GenericModelWrapper:
    """Wrapper that normalizes predict/predict_proba behavior."""

    def __init__(self, model: Any):
        self.model = model

    def predict(self, X: np.ndarray) -> np.ndarray:
        prediction = self.model.predict(X)
        return np.asarray(prediction).reshape(-1)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if hasattr(self.model, "predict_proba"):
            probability = self.model.predict_proba(X)
            probability = np.asarray(probability)
            if probability.ndim == 2:
                if probability.shape[1] == 1:
                    return probability[:, 0]
                return probability[:, 1]
            return probability.reshape(-1)
        prediction = self.predict(X)
        return prediction.astype(np.float32)


class StackingBundleWrapper:
    """Wrapper for the project's serialized stacking ensemble bundle."""

    def __init__(self, bundle: dict[str, Any]):
        bundle = _configure_model_for_runtime(bundle)
        if not isinstance(bundle, dict) or "base_models" not in bundle or "meta_learner" not in bundle:
            raise ValueError("Stacking bundle must contain 'base_models' and 'meta_learner'.")
        self.bundle = bundle
        self.base_models = bundle["base_models"]
        self.meta_learner = bundle["meta_learner"]

    def _generate_meta_features(self, X: np.ndarray) -> np.ndarray:
        meta_features = np.zeros((X.shape[0], len(self.base_models)), dtype=np.float32)
        for idx, (_name, model) in enumerate(self.base_models.items()):
            if hasattr(model, "predict_proba"):
                scores = np.asarray(model.predict_proba(X))
                meta_features[:, idx] = scores[:, 1] if scores.ndim == 2 else scores.reshape(-1)
            else:
                meta_features[:, idx] = np.asarray(model.predict(X)).reshape(-1)
        return meta_features

    def predict(self, X: np.ndarray) -> np.ndarray:
        meta_features = self._generate_meta_features(X)
        return np.asarray(self.meta_learner.predict(meta_features)).reshape(-1)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        meta_features = self._generate_meta_features(X)
        if hasattr(self.meta_learner, "predict_proba"):
            scores = np.asarray(self.meta_learner.predict_proba(meta_features))
            return scores[:, 1] if scores.ndim == 2 else scores.reshape(-1)
        return np.asarray(self.meta_learner.predict(meta_features)).reshape(-1).astype(np.float32)


class AutoencoderModelWrapper:
    """Treat autoencoder reconstruction errors as malware scores."""

    def __init__(self, trainer: AutoencoderTrainer, threshold: float):
        self.trainer = trainer
        self.threshold = float(threshold)

    def predict(self, X: np.ndarray) -> np.ndarray:
        errors = self.trainer.compute_reconstruction_error(np.array(X, dtype=np.float32, copy=True))
        return (errors >= self.threshold).astype(int)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        errors = self.trainer.compute_reconstruction_error(np.array(X, dtype=np.float32, copy=True))
        scale = max(self.threshold * 2.0, 1e-8)
        return np.clip(errors / scale, 0.0, 1.0)


class LazyAttackPayload(Mapping[str, Any]):
    """Mapping wrapper that loads a saved attack payload only when accessed."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._payload: Optional[dict[str, Any]] = None

    def load(self) -> dict[str, Any]:
        if self._payload is None:
            with open(self.path, "rb") as file_obj:
                self._payload = pickle.load(file_obj)
        return self._payload

    def release(self) -> None:
        self._payload = None

    def __getitem__(self, key: str) -> Any:
        return self.load()[key]

    def __iter__(self):
        return iter(self.load())

    def __len__(self) -> int:
        return len(self.load())


def project_artifact_paths(project_root: Optional[Path] = None) -> dict[str, Path]:
    """Return canonical project directories for the research notebooks."""
    root = resolve_project_root(project_root)
    processed_dir = root / "data" / "processed"
    results_dir = root / "results"
    metrics_dir = results_dir / "metrics"
    models_dir = results_dir / "models"
    plots_dir = results_dir / "plots"
    attacks_dir = processed_dir / "adversarial_samples"
    return {
        "project_root": root,
        "processed_dir": processed_dir,
        "results_dir": results_dir,
        "metrics_dir": metrics_dir,
        "models_dir": models_dir,
        "plots_dir": plots_dir,
        "attacks_dir": attacks_dir,
    }


def load_processed_feature_sets(
    project_root: Optional[Path] = None,
    mmap_mode: Optional[str] = "r",
) -> dict[str, Any]:
    """Load the processed features used by the downstream notebooks.

    Large feature matrices are memory-mapped by default so robustness notebooks
    can inspect and slice the full EMBER feature space without loading several
    gigabytes into RAM at startup. Pass ``mmap_mode=None`` to force eager loads.
    """
    paths = project_artifact_paths(project_root)
    processed_dir = paths["processed_dir"]
    required = {
        "X_train_full": processed_dir / "X_train_scaled.npy",
        "X_test_full": processed_dir / "X_test_scaled.npy",
        "X_train_384": processed_dir / "X_train_xgboost_384.npy",
        "X_test_384": processed_dir / "X_test_xgboost_384.npy",
        "y_train": processed_dir / "y_train.npy",
        "y_test": processed_dir / "y_test.npy",
    }

    missing = [str(path) for path in required.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing processed artifacts required for robustness analysis:\n"
            + "\n".join(missing)
            + "\nRun 00_feature_selection.ipynb first."
        )

    X_train_full = np.load(required["X_train_full"], mmap_mode=mmap_mode)
    X_test_full = np.load(required["X_test_full"], mmap_mode=mmap_mode)
    X_train_384 = np.load(required["X_train_384"], mmap_mode=mmap_mode)
    X_test_384 = np.load(required["X_test_384"], mmap_mode=mmap_mode)
    y_train = np.load(required["y_train"])
    y_test = np.load(required["y_test"])

    return {
        "paths": paths,
        "X_train_scaled": X_train_full,
        "X_test_scaled": X_test_full,
        "X_train_384": X_train_384,
        "X_test_384": X_test_384,
        "y_train": y_train,
        "y_test": y_test,
        "spaces": {
            "full": {"X_train": X_train_full, "X_test": X_test_full},
            "384": {"X_train": X_train_384, "X_test": X_test_384},
        },
    }


def load_feature_selection_mapping(project_root: Optional[Path] = None) -> dict[str, Any]:
    """Load the feature-selection mapping generated in notebook 00."""
    metrics_dir = project_artifact_paths(project_root)["metrics_dir"]
    mapping_path = metrics_dir / "feature_selection.pkl"
    if not mapping_path.exists():
        raise FileNotFoundError(f"Missing feature selection mapping: {mapping_path}")
    with open(mapping_path, "rb") as file_obj:
        return pickle.load(file_obj)


def _load_pickle_model(path: Path) -> Any:
    with open(path, "rb") as file_obj:
        return pickle.load(file_obj)


def _configure_model_for_runtime(model: Any) -> Any:
    """Disable aggressive parallelism that fails in restricted notebook sandboxes."""
    if isinstance(model, dict):
        return {key: _configure_model_for_runtime(value) for key, value in model.items()}

    if hasattr(model, "get_params") and hasattr(model, "set_params"):
        try:
            params = model.get_params()
        except Exception:
            params = {}

        safe_updates = {}
        if "n_jobs" in params:
            safe_updates["n_jobs"] = 1
        if "nthread" in params:
            safe_updates["nthread"] = 1
        if "thread_count" in params:
            safe_updates["thread_count"] = 1
        if safe_updates:
            try:
                model.set_params(**safe_updates)
            except Exception:
                pass

    for attr_name in ("estimators_", "estimators"):
        estimators = getattr(model, attr_name, None)
        if estimators:
            for item in estimators:
                estimator = item[1] if isinstance(item, tuple) and len(item) == 2 else item
                _configure_model_for_runtime(estimator)

    base_models = getattr(model, "base_models", None)
    if isinstance(base_models, dict):
        for base_model in base_models.values():
            _configure_model_for_runtime(base_model)

    return model


def _load_nn_wrapper(path: Path, input_dim: int) -> GenericModelWrapper:
    trainer = NeuralNetworkTrainer(input_dim=input_dim, device="cpu")
    trainer.load(str(path))
    return GenericModelWrapper(trainer)


def _load_autoencoder_wrapper(
    path: Path,
    input_dim: int,
    calibration_samples: np.ndarray,
    threshold_quantile: float = 0.95,
) -> AutoencoderModelWrapper:
    trainer = AutoencoderTrainer(input_dim=input_dim, encoding_dim=64, device="cpu")
    trainer.load(str(path))
    errors = trainer.compute_reconstruction_error(calibration_samples)
    threshold = float(np.quantile(errors, threshold_quantile))
    return AutoencoderModelWrapper(trainer, threshold)


def load_model_catalog(
    feature_sets: Optional[dict[str, Any]] = None,
    project_root: Optional[Path] = None,
    include_optional: bool = True,
) -> dict[str, LoadedModel]:
    """Load all saved models and normalize their interfaces."""
    feature_sets = feature_sets or load_processed_feature_sets(project_root)
    paths = feature_sets["paths"]
    y_train = feature_sets["y_train"]

    benign_train_384 = feature_sets["X_train_384"][y_train == 0]
    calibration_samples = benign_train_384 if len(benign_train_384) > 0 else feature_sets["X_train_384"]

    loaded: dict[str, LoadedModel] = {}
    for spec in DEFAULT_MODEL_SPECS:
        if spec.get("optional") and not include_optional:
            continue
        model_path = paths["models_dir"] / spec["filename"]
        if not model_path.exists():
            if spec.get("optional"):
                continue
            raise FileNotFoundError(f"Missing model artifact: {model_path}")

        kind = spec["kind"]
        feature_space = spec["feature_space"]
        input_dim = feature_sets["spaces"][feature_space]["X_test"].shape[1]

        if kind == "pickle":
            wrapper = GenericModelWrapper(_configure_model_for_runtime(_load_pickle_model(model_path)))
        elif kind == "stacking":
            wrapper = StackingBundleWrapper(_configure_model_for_runtime(_load_pickle_model(model_path)))
        elif kind == "nn":
            wrapper = _load_nn_wrapper(model_path, input_dim=input_dim)
        elif kind == "autoencoder":
            wrapper = _load_autoencoder_wrapper(
                model_path,
                input_dim=input_dim,
                calibration_samples=calibration_samples,
            )
        else:
            raise ValueError(f"Unsupported model kind: {kind}")

        loaded[spec["name"]] = LoadedModel(
            name=spec["name"],
            feature_space=feature_space,
            group=spec["group"],
            model=wrapper,
            kind=kind,
            path=model_path,
        )
    return loaded


def _safe_scores(model: Any, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    predictions = np.asarray(model.predict(X)).reshape(-1)
    if hasattr(model, "predict_proba"):
        scores = np.asarray(model.predict_proba(X)).reshape(-1)
    else:
        scores = predictions.astype(np.float32)
    return predictions, scores


def _safe_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    unique_classes = np.unique(y_true)
    if len(unique_classes) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def compute_metrics_bundle(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    """Compute a consistent metrics bundle for clean and attacked evaluations."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": _safe_roc_auc(y_true, y_score),
    }


def compose_attacked_dataset(
    X_clean: np.ndarray,
    malware_indices: np.ndarray,
    X_adversarial_malware: np.ndarray,
) -> np.ndarray:
    """Reconstruct a full attacked test set from malware-only adversarial samples."""
    malware_indices = np.asarray(malware_indices, dtype=int)
    X_attacked = np.asarray(X_clean, dtype=np.float32).copy()
    X_attacked[malware_indices] = np.asarray(X_adversarial_malware, dtype=np.float32)
    return X_attacked


def attack_payload_path(
    feature_space: str,
    attack_name: str,
    project_root: Optional[Path] = None,
) -> Path:
    """Return the canonical pickle path for a saved attack payload."""
    base_dir = project_artifact_paths(project_root)["attacks_dir"] / feature_space
    return base_dir / f"{attack_name}.pkl"


def enrich_attack_payload(
    attack_result: dict[str, Any],
    *,
    attack_name: str,
    feature_space: str,
    malware_indices: np.ndarray,
    attack_category: Optional[str] = None,
    parameters: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Add experiment metadata to a raw attack-generation result."""
    payload = dict(attack_result)
    payload["attack_name"] = attack_name
    payload["feature_space"] = feature_space
    payload["attack_category"] = attack_category or ATTACK_CATEGORY_MAP.get(attack_name, "advanced")
    payload["malware_indices"] = np.asarray(malware_indices, dtype=int)
    payload["parameters"] = dict(parameters or {})
    return payload


def save_attack_payload(payload: dict[str, Any], project_root: Optional[Path] = None) -> Path:
    """Persist one attack payload to the canonical processed directory."""
    path = attack_payload_path(payload["feature_space"], payload["attack_name"], project_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as file_obj:
        pickle.dump(payload, file_obj)
    return path


def load_saved_attack_payloads(
    project_root: Optional[Path] = None,
    lazy: bool = True,
) -> dict[str, dict[str, Mapping[str, Any]]]:
    """Load saved attack payload references from disk.

    Payload pickle files can be large, especially for the full feature space.
    By default this returns lazy mapping objects that load one payload only when
    it is accessed. Pass ``lazy=False`` to eagerly load all payload dictionaries.
    """
    attacks_root = project_artifact_paths(project_root)["attacks_dir"]
    payloads: dict[str, dict[str, Mapping[str, Any]]] = {"full": {}, "384": {}}
    for feature_space in payloads:
        space_dir = attacks_root / feature_space
        if not space_dir.exists():
            continue
        for payload_path in sorted(space_dir.glob("*.pkl")):
            if lazy:
                payloads[feature_space][payload_path.stem] = LazyAttackPayload(payload_path)
            else:
                with open(payload_path, "rb") as file_obj:
                    payload = pickle.load(file_obj)
                payloads[feature_space][payload["attack_name"]] = payload
    return payloads


def _materialize_attack_payload(payload: Mapping[str, Any]) -> Mapping[str, Any]:
    if isinstance(payload, LazyAttackPayload):
        return payload.load()
    return payload


def _release_attack_payload(payload: Mapping[str, Any]) -> None:
    if isinstance(payload, LazyAttackPayload):
        payload.release()


def attack_payload_summary_records(
    payloads: dict[str, dict[str, Mapping[str, Any]]],
) -> list[dict[str, Any]]:
    """Flatten saved attack payloads into summary records."""
    records: list[dict[str, Any]] = []
    for feature_space, attacks in payloads.items():
        for attack_name, payload_ref in attacks.items():
            payload = _materialize_attack_payload(payload_ref)
            try:
                record = {
                    "feature_space": feature_space,
                    "attack_name": attack_name,
                    "attack_category": payload.get("attack_category", ATTACK_CATEGORY_MAP.get(attack_name, "advanced")),
                    "sample_count": int(payload["adversarial_samples"].shape[0]),
                }
                for key, value in payload.get("summary", {}).items():
                    record[key] = value
                parameters = payload.get("parameters", {})
                for key, value in parameters.items():
                    record[f"param_{key}"] = value
                records.append(record)
            finally:
                _release_attack_payload(payload_ref)
    return records


def evaluate_models_across_attacks(
    models: dict[str, LoadedModel],
    feature_sets: dict[str, Any],
    attack_payloads: dict[str, dict[str, Mapping[str, Any]]],
) -> pd.DataFrame:
    """Evaluate every saved model on clean, simple, and advanced attacks."""
    y_test = feature_sets["y_test"]
    records: list[dict[str, Any]] = []

    for model_name, loaded_model in models.items():
        X_clean = feature_sets["spaces"][loaded_model.feature_space]["X_test"]
        clean_pred, clean_score = _safe_scores(loaded_model.model, X_clean)
        clean_metrics = compute_metrics_bundle(y_test, clean_pred, clean_score)

        clean_record = {
            "model_name": model_name,
            "model_group": loaded_model.group,
            "feature_space": loaded_model.feature_space,
            "attack_name": "clean",
            "attack_category": "clean",
            "clean_accuracy": clean_metrics["accuracy"],
            "attack_accuracy": clean_metrics["accuracy"],
            "clean_precision": clean_metrics["precision"],
            "attack_precision": clean_metrics["precision"],
            "clean_recall": clean_metrics["recall"],
            "attack_recall": clean_metrics["recall"],
            "clean_f1": clean_metrics["f1"],
            "attack_f1": clean_metrics["f1"],
            "clean_roc_auc": clean_metrics["roc_auc"],
            "attack_roc_auc": clean_metrics["roc_auc"],
            "accuracy_drop_pct": 0.0,
            "precision_drop_pct": 0.0,
            "detection_drop_pct": 0.0,
            "f1_drop_pct": 0.0,
            "roc_auc_drop_pct": 0.0,
            "evasion_success_rate": 0.0,
            "sample_count": int(X_clean.shape[0]),
            "malware_count": int(np.sum(y_test == 1)),
        }
        records.append(clean_record)

        for attack_name, payload_ref in attack_payloads.get(loaded_model.feature_space, {}).items():
            payload = _materialize_attack_payload(payload_ref)
            try:
                malware_indices = np.asarray(payload["malware_indices"], dtype=int)
                X_attack = compose_attacked_dataset(X_clean, malware_indices, payload["adversarial_samples"])
                attack_pred, attack_score = _safe_scores(loaded_model.model, X_attack)
                attack_metrics = compute_metrics_bundle(y_test, attack_pred, attack_score)

                clean_detected = clean_pred[malware_indices] == 1
                attack_detected = attack_pred[malware_indices] == 1
                successful_evasion = np.logical_and(clean_detected, np.logical_not(attack_detected))
                denominator = max(int(clean_detected.sum()), 1)

                record = {
                    "model_name": model_name,
                    "model_group": loaded_model.group,
                    "feature_space": loaded_model.feature_space,
                    "attack_name": attack_name,
                    "attack_category": payload.get("attack_category", ATTACK_CATEGORY_MAP.get(attack_name, "advanced")),
                    "clean_accuracy": clean_metrics["accuracy"],
                    "attack_accuracy": attack_metrics["accuracy"],
                    "clean_precision": clean_metrics["precision"],
                    "attack_precision": attack_metrics["precision"],
                    "clean_recall": clean_metrics["recall"],
                    "attack_recall": attack_metrics["recall"],
                    "clean_f1": clean_metrics["f1"],
                    "attack_f1": attack_metrics["f1"],
                    "clean_roc_auc": clean_metrics["roc_auc"],
                    "attack_roc_auc": attack_metrics["roc_auc"],
                    "accuracy_drop_pct": (clean_metrics["accuracy"] - attack_metrics["accuracy"]) / max(clean_metrics["accuracy"], 1e-8) * 100,
                    "precision_drop_pct": (clean_metrics["precision"] - attack_metrics["precision"]) / max(clean_metrics["precision"], 1e-8) * 100 if clean_metrics["precision"] > 0 else 0.0,
                    "detection_drop_pct": (clean_metrics["recall"] - attack_metrics["recall"]) / max(clean_metrics["recall"], 1e-8) * 100 if clean_metrics["recall"] > 0 else 0.0,
                    "f1_drop_pct": (clean_metrics["f1"] - attack_metrics["f1"]) / max(clean_metrics["f1"], 1e-8) * 100 if clean_metrics["f1"] > 0 else 0.0,
                    "roc_auc_drop_pct": (clean_metrics["roc_auc"] - attack_metrics["roc_auc"]) / max(abs(clean_metrics["roc_auc"]), 1e-8) * 100 if not np.isnan(clean_metrics["roc_auc"]) and not np.isnan(attack_metrics["roc_auc"]) else float("nan"),
                    "evasion_success_rate": float(successful_evasion.sum() / denominator),
                    "sample_count": int(X_clean.shape[0]),
                    "malware_count": int(len(malware_indices)),
                }

                for key, value in payload.get("summary", {}).items():
                    record[f"attack_{key}"] = value
                for key, value in payload.get("parameters", {}).items():
                    record[f"param_{key}"] = value

                records.append(record)
            finally:
                _release_attack_payload(payload_ref)

    return pd.DataFrame(records)


def export_dataframe(df: pd.DataFrame, csv_path: Path, json_path: Optional[Path] = None) -> None:
    """Persist a DataFrame to CSV and optional JSON records."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    if json_path is not None:
        json_path.parent.mkdir(parents=True, exist_ok=True)
        with open(json_path, "w", encoding="utf-8") as file_obj:
            json.dump(df.to_dict(orient="records"), file_obj, indent=2, ensure_ascii=False)


def run_attack_sweep(
    model: Any,
    model_name: str,
    feature_space: str,
    generator: Any,
    X_malware: np.ndarray,
    attack_name: str,
    parameter_name: str,
    parameter_values: list[float],
    **attack_kwargs,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Execute an attack sweep for one model and return a normalized DataFrame."""
    sweep = generator.attack_strength_sweep(
        X_malware,
        attack_name=attack_name,
        parameter_name=parameter_name,
        parameter_values=parameter_values,
        model=model,
        y_true=np.ones(X_malware.shape[0], dtype=int),
        **attack_kwargs,
    )

    records = []
    for record in sweep["summary_records"]:
        enriched = {
            "model_name": model_name,
            "feature_space": feature_space,
            **record,
        }
        records.append(enriched)
    return pd.DataFrame(records), sweep


def sweep_result_to_payload(
    sweep_result: dict[str, Any],
    parameter_value: float,
    *,
    feature_space: str,
    malware_indices: np.ndarray,
    parameters: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Extract one payload from a sweep result and attach notebook metadata."""
    payload = sweep_result["results_by_value"][str(parameter_value)]
    merged_parameters = dict(parameters or {})
    merged_parameters[sweep_result["parameter_name"]] = parameter_value
    return enrich_attack_payload(
        payload,
        attack_name=payload["attack_name"],
        feature_space=feature_space,
        malware_indices=malware_indices,
        attack_category=ATTACK_CATEGORY_MAP.get(payload["attack_name"], "advanced"),
        parameters=merged_parameters,
    )


def compute_feature_shift_analysis(
    X_clean: np.ndarray,
    X_adversarial: np.ndarray,
    *,
    attack_name: str,
    feature_importance: Optional[np.ndarray] = None,
    top_k: int = 25,
) -> pd.DataFrame:
    """Summarize which features shift the most under a chosen attack."""
    differences = np.asarray(X_adversarial, dtype=np.float32) - np.asarray(X_clean, dtype=np.float32)
    mean_abs_shift = np.mean(np.abs(differences), axis=0)
    mean_signed_shift = np.mean(differences, axis=0)
    changed_fraction = np.mean(np.abs(differences) > 1e-8, axis=0)

    if feature_importance is None:
        importance = np.ones(X_clean.shape[1], dtype=np.float32)
    else:
        importance = np.asarray(feature_importance, dtype=np.float32).reshape(-1)
        if importance.shape[0] != X_clean.shape[1]:
            raise ValueError("Feature importance vector does not match feature dimension.")

    importance = np.abs(importance)
    if float(importance.sum()) <= 0:
        normalized_importance = np.ones_like(importance) / len(importance)
    else:
        normalized_importance = importance / importance.sum()

    df = pd.DataFrame(
        {
            "attack_name": attack_name,
            "feature_index": np.arange(X_clean.shape[1]),
            "mean_abs_shift": mean_abs_shift,
            "mean_signed_shift": mean_signed_shift,
            "changed_fraction": changed_fraction,
            "importance_weight": normalized_importance,
            "weighted_shift": mean_abs_shift * normalized_importance,
        }
    )
    return df.sort_values("weighted_shift", ascending=False).head(top_k).reset_index(drop=True)


def save_feature_shift_plot(shift_df: pd.DataFrame, output_path: Path, title: str) -> Path:
    """Save a compact bar chart of the most shifted features."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(
        shift_df["feature_index"].astype(str),
        shift_df["weighted_shift"],
        color="#52796f",
        edgecolor="black",
        alpha=0.85,
    )
    ax.set_title(title)
    ax.set_xlabel("Feature Index")
    ax.set_ylabel("Weighted Shift")
    ax.tick_params(axis="x", rotation=70)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def try_generate_shap_summary(
    model: Any,
    X_clean: np.ndarray,
    X_adversarial: np.ndarray,
    output_path: Path,
    *,
    max_samples: int = 400,
) -> dict[str, Any]:
    """Generate a SHAP comparison plot when the dependency is available."""
    try:
        import shap
    except Exception as exc:
        return {"generated": False, "reason": f"shap import failed: {exc}"}

    if not hasattr(model, "model"):
        wrapped_model = model
    else:
        wrapped_model = model.model

    if not hasattr(wrapped_model, "predict"):
        return {"generated": False, "reason": "model does not expose predict for SHAP"}

    clean_slice = np.asarray(X_clean[:max_samples], dtype=np.float32)
    adv_slice = np.asarray(X_adversarial[:max_samples], dtype=np.float32)

    try:
        explainer = shap.TreeExplainer(wrapped_model)
        shap_clean = explainer.shap_values(clean_slice)
        shap_adv = explainer.shap_values(adv_slice)
    except Exception as exc:
        return {"generated": False, "reason": f"SHAP explainer failed: {exc}"}

    def _normalize(values: Any) -> np.ndarray:
        if isinstance(values, list):
            values = values[-1]
        return np.asarray(values)

    shap_clean = _normalize(shap_clean)
    shap_adv = _normalize(shap_adv)

    clean_strength = np.mean(np.abs(shap_clean), axis=0)
    adv_strength = np.mean(np.abs(shap_adv), axis=0)
    top_indices = np.argsort(np.maximum(clean_strength, adv_strength))[::-1][:20]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 6))
    axis = np.arange(len(top_indices))
    width = 0.4
    ax.bar(axis - width / 2, clean_strength[top_indices], width, label="Clean", color="#2a9d8f")
    ax.bar(axis + width / 2, adv_strength[top_indices], width, label="Attacked", color="#e76f51")
    ax.set_xticks(axis)
    ax.set_xticklabels([str(idx) for idx in top_indices], rotation=70)
    ax.set_xlabel("Feature Index")
    ax.set_ylabel("Mean |SHAP value|")
    ax.set_title("LightGBM SHAP Comparison: Clean vs Attacked")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return {"generated": True, "path": str(output_path)}
