"""
Utilities for rebuilding and validating the official EMBER 2018 feature pipeline.
"""

from __future__ import annotations

import shutil
import tarfile
from concurrent.futures import ThreadPoolExecutor
from itertools import chain
import os
from pathlib import Path
from typing import Iterable, Optional, Tuple

import numpy as np


ARCHIVE_NAME = "ember_dataset_2018_2.tar.bz2"
OFFICIAL_REBUILD_DIRNAME = "official_rebuild_manual"
MIN_OFFICIAL_DIM = 2000


def resolve_project_root(start: Optional[Path] = None) -> Path:
    """Resolve the project root from an arbitrary starting location."""
    cursor = (start or Path.cwd()).resolve()
    for candidate in [cursor, *cursor.parents]:
        if (candidate / "src").exists() and (candidate / "notebooks").exists():
            return candidate
    raise FileNotFoundError(f"Could not locate project root from {cursor}")


def project_paths(project_root: Optional[Path] = None) -> dict[str, Path]:
    """Return canonical project data paths."""
    root = resolve_project_root(project_root)
    data_root = root / "data"
    ember_root = data_root / "ember2018"
    processed_root = data_root / "processed"
    results_root = root / "results"
    rebuild_root = ember_root / OFFICIAL_REBUILD_DIRNAME
    return {
        "project_root": root,
        "data_root": data_root,
        "ember_root": ember_root,
        "processed_root": processed_root,
        "results_root": results_root,
        "archive_path": ember_root / ARCHIVE_NAME,
        "rebuild_root": rebuild_root,
        "rebuild_dataset_dir": rebuild_root / "ember2018",
    }


def safe_exists(path: Path) -> bool:
    """Return False instead of raising for broken or inaccessible paths."""
    try:
        return path.exists()
    except OSError:
        return False


def safe_is_dir(path: Path) -> bool:
    """Return False instead of raising for broken or inaccessible paths."""
    try:
        return path.is_dir()
    except OSError:
        return False


def safe_glob(parent: Path, pattern: str) -> list[Path]:
    """Glob without propagating permission errors from broken filesystem entries."""
    try:
        return list(parent.glob(pattern))
    except OSError:
        return []


def _has_raw_jsonl_files(candidate: Path) -> bool:
    train_files = safe_glob(candidate, "train_features_*.jsonl")
    return bool(train_files) and safe_exists(candidate / "test_features.jsonl")


def _has_vectorized_files(candidate: Path) -> bool:
    required = ("X_train.dat", "y_train.dat", "X_test.dat", "y_test.dat")
    return all(safe_exists(candidate / filename) for filename in required)


def find_raw_ember_dir(project_root: Optional[Path] = None) -> Optional[Path]:
    """Find a directory containing raw EMBER JSONL files."""
    paths = project_paths(project_root)
    candidates = [
        paths["rebuild_dataset_dir"],
        paths["ember_root"] / "ember2018",
        paths["ember_root"],
    ]
    for candidate in candidates:
        if safe_is_dir(candidate) and _has_raw_jsonl_files(candidate):
            return candidate.resolve()
    return None


def find_vectorized_dir(project_root: Optional[Path] = None) -> Optional[Path]:
    """Find a directory containing official EMBER vectorized .dat files."""
    paths = project_paths(project_root)
    candidates = [
        paths["rebuild_dataset_dir"],
        paths["rebuild_root"],
        paths["ember_root"] / "ember2018",
        paths["ember_root"],
    ]
    for candidate in candidates:
        if safe_is_dir(candidate) and _has_vectorized_files(candidate):
            return candidate.resolve()
    return None


def feature_bundle_paths(project_root: Optional[Path] = None) -> dict[str, Path]:
    """Return canonical processed artifact paths."""
    processed_root = project_paths(project_root)["processed_root"]
    return {
        "X_train_full": processed_root / "X_train_full_2351.npy",
        "X_test_full": processed_root / "X_test_full_2351.npy",
        "y_train": processed_root / "y_train.npy",
        "y_test": processed_root / "y_test.npy",
    }


def validate_full_feature_bundle(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    *,
    min_dim: int = MIN_OFFICIAL_DIM,
) -> None:
    """Validate that a feature bundle is consistent with official full EMBER features."""
    if X_train.ndim != 2 or X_test.ndim != 2:
        raise ValueError("Full EMBER features must be 2D matrices.")
    if X_train.shape[1] != X_test.shape[1]:
        raise ValueError(
            f"Train/test feature dimensions differ: {X_train.shape[1]} vs {X_test.shape[1]}"
        )
    if X_train.shape[1] < min_dim:
        raise ValueError(
            f"Feature dimension {X_train.shape[1]} is below the official EMBER threshold ({min_dim})."
        )
    if len(y_train) != len(X_train):
        raise ValueError(
            f"Training labels do not match training samples: {len(y_train)} vs {len(X_train)}"
        )
    if len(y_test) != len(X_test):
        raise ValueError(f"Test labels do not match test samples: {len(y_test)} vs {len(X_test)}")


def load_valid_cached_full_features(
    project_root: Optional[Path] = None,
    *,
    min_dim: int = MIN_OFFICIAL_DIM,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Load processed full arrays only when they pass strict validation."""
    paths = feature_bundle_paths(project_root)
    if not all(path.exists() for path in paths.values()):
        return None

    X_train = np.load(paths["X_train_full"])
    X_test = np.load(paths["X_test_full"])
    y_train = np.load(paths["y_train"])
    y_test = np.load(paths["y_test"])

    try:
        validate_full_feature_bundle(X_train, y_train, X_test, y_test, min_dim=min_dim)
    except ValueError:
        return None
    return X_train, y_train, X_test, y_test


def save_full_feature_bundle(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    project_root: Optional[Path] = None,
) -> dict[str, Path]:
    """Persist a validated official feature bundle to the canonical processed paths."""
    validate_full_feature_bundle(X_train, y_train, X_test, y_test)
    paths = feature_bundle_paths(project_root)
    paths["X_train_full"].parent.mkdir(parents=True, exist_ok=True)
    np.save(paths["X_train_full"], X_train)
    np.save(paths["X_test_full"], X_test)
    np.save(paths["y_train"], y_train)
    np.save(paths["y_test"], y_test)
    return paths


def _ensure_safe_members(destination_root: Path, members: Iterable[tarfile.TarInfo]) -> None:
    root = destination_root.resolve()
    for member in members:
        target = (destination_root / member.name).resolve()
        if not str(target).startswith(str(root)):
            raise RuntimeError(f"Archive member escapes extraction root: {member.name}")


def _manual_extract_ember_dataset(archive_path: Path, rebuild_dataset_dir: Path) -> None:
    """
    Extract only the required EMBER raw files with normal file writes.

    This avoids Windows permission issues observed with tarfile.extractall().
    """
    required_names = {
        "test_features.jsonl",
        "train_features_0.jsonl",
        "train_features_1.jsonl",
        "train_features_2.jsonl",
        "train_features_3.jsonl",
        "train_features_4.jsonl",
        "train_features_5.jsonl",
        "ember_model_2018.txt",
    }

    rebuild_dataset_dir.mkdir(parents=True, exist_ok=True)
    found_names: set[str] = set()

    with tarfile.open(archive_path, "r:bz2") as archive:
        for member in archive:
            if not member.isfile():
                continue

            member_path = Path(member.name)
            if len(member_path.parts) < 2:
                continue

            filename = member_path.name
            if filename not in required_names:
                continue

            target_path = rebuild_dataset_dir / filename
            source = archive.extractfile(member)
            if source is None:
                continue

            with source, open(target_path, "wb") as destination:
                shutil.copyfileobj(source, destination)

            found_names.add(filename)

    missing = sorted(required_names - found_names - {"ember_model_2018.txt"})
    if missing:
        raise FileNotFoundError(
            "Archive extraction did not produce the expected EMBER raw files: "
            + ", ".join(missing)
        )


def extract_archive_to_rebuild_root(
    project_root: Optional[Path] = None,
    *,
    force_reextract: bool = False,
) -> Path:
    """Extract the local EMBER archive into a clean rebuild directory."""
    paths = project_paths(project_root)
    archive_path = paths["archive_path"]
    rebuild_root = paths["rebuild_root"]
    rebuild_dataset_dir = paths["rebuild_dataset_dir"]

    if not archive_path.exists():
        raise FileNotFoundError(f"Missing EMBER archive: {archive_path}")

    if force_reextract and rebuild_root.exists():
        try:
            shutil.rmtree(rebuild_root)
        except PermissionError as exc:
            if _has_raw_jsonl_files(rebuild_dataset_dir):
                force_reextract = False
            else:
                raise PermissionError(
                    f"Unable to remove existing rebuild directory: {rebuild_root}. "
                    "Close any process using it, or delete it manually and rerun preprocessing."
                ) from exc

    if not rebuild_dataset_dir.exists():
        rebuild_root.mkdir(parents=True, exist_ok=True)
        _manual_extract_ember_dataset(archive_path, rebuild_dataset_dir)

    if not _has_raw_jsonl_files(rebuild_dataset_dir):
        raise FileNotFoundError(
            f"Extracted archive does not contain the expected EMBER JSONL files under {rebuild_dataset_dir}"
        )
    return rebuild_dataset_dir.resolve()


def require_ember_package() -> object:
    """Import the official EMBER package with a clear error if unavailable."""
    try:
        import ember  # type: ignore
    except Exception as exc:  # pragma: no cover - import depends on local environment
        raise RuntimeError(
            "The official 'ember' package is required. Install it before running preprocessing."
        ) from exc
    patch_sklearn_feature_hasher_for_ember()
    patch_ember_vectorize_subset(ember)
    return ember


def patch_sklearn_feature_hasher_for_ember() -> bool:
    """
    Patch sklearn's FeatureHasher string handling for older EMBER codepaths.

    EMBER's feature extraction sometimes passes `['some_string']` where newer
    sklearn expects `[['some_string']]` for `input_type='string'`. We wrap those
    single-string samples automatically so preprocessing can run without editing
    site-packages.
    """
    try:
        from sklearn.feature_extraction._hash import FeatureHasher
    except Exception:
        return False

    original_transform = FeatureHasher.transform
    if getattr(original_transform, "_ember_string_compat", False):
        return False

    def patched_transform(self, raw_X):
        if self.input_type != "string":
            return original_transform(self, raw_X)

        iterator = iter(raw_X)
        try:
            first_item = next(iterator)
        except StopIteration:
            return original_transform(self, [])

        if isinstance(first_item, str):
            raw_X = chain([[first_item]], iterator)
        else:
            raw_X = chain([first_item], iterator)
        return original_transform(self, raw_X)

    patched_transform._ember_string_compat = True  # type: ignore[attr-defined]
    FeatureHasher.transform = patched_transform
    return True


def patch_ember_vectorize_subset(ember_module: object) -> bool:
    """
    Replace EMBER's multiprocessing-based vectorization with a thread-based fallback.
    """
    current = getattr(ember_module, "vectorize_subset", None)
    if current is None or getattr(current, "_ember_threaded_vectorize", False):
        return False

    def threaded_vectorize_subset(X_path, y_path, raw_feature_paths, extractor, nrows):
        X = np.memmap(X_path, dtype=np.float32, mode="w+", shape=(nrows, extractor.dim))
        y = np.memmap(y_path, dtype=np.float32, mode="w+", shape=nrows)
        del X, y

        argument_iterator = (
            (irow, raw_features_string, X_path, y_path, extractor, nrows)
            for irow, raw_features_string in enumerate(ember_module.raw_feature_iterator(raw_feature_paths))
        )

        max_workers = min(8, (os.cpu_count() or 1))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            for _ in ember_module.tqdm.tqdm(executor.map(ember_module.vectorize_unpack, argument_iterator), total=nrows):
                pass

    threaded_vectorize_subset._ember_threaded_vectorize = True  # type: ignore[attr-defined]
    ember_module.vectorize_subset = threaded_vectorize_subset
    return True


def ensure_official_vectorized_features(
    project_root: Optional[Path] = None,
    *,
    feature_version: int = 2,
    force_reextract: bool = False,
    force_revectorize: bool = False,
) -> Tuple[Path, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract raw data if needed, vectorize with the official EMBER package, and load arrays."""
    ember = require_ember_package()
    raw_dir = extract_archive_to_rebuild_root(project_root, force_reextract=force_reextract)

    if force_revectorize or not _has_vectorized_files(raw_dir):
        ember.create_vectorized_features(str(raw_dir), feature_version=feature_version)

    X_train, y_train, X_test, y_test = ember.read_vectorized_features(
        str(raw_dir), feature_version=feature_version
    )
    validate_full_feature_bundle(X_train, y_train, X_test, y_test)
    return raw_dir, X_train, y_train, X_test, y_test


def load_verified_full_arrays_or_raise(project_root: Optional[Path] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load only validated processed official full arrays."""
    bundle = load_valid_cached_full_features(project_root)
    if bundle is None:
        paths = feature_bundle_paths(project_root)
        raise FileNotFoundError(
            "Validated official EMBER full arrays were not found. "
            f"Expected {paths['X_train_full']} and related files. "
            "Run preprocess_ember.py first."
        )
    return bundle
