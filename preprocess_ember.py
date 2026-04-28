#!/usr/bin/env python3
"""
Rebuild the official EMBER 2018 2351D feature bundle from the local archive.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from src.official_ember_pipeline import (
    extract_archive_to_rebuild_root,
    feature_bundle_paths,
    project_paths,
    save_full_feature_bundle,
    ensure_official_vectorized_features,
)


def _print_header(paths: dict[str, Path]) -> None:
    print("\n" + "=" * 80)
    print("OFFICIAL EMBER 2018 PREPROCESSING")
    print("=" * 80)
    print(f"Project root        : {paths['project_root']}")
    print(f"Archive path        : {paths['archive_path']}")
    print(f"Official rebuild dir: {paths['rebuild_dataset_dir']}")
    print(f"Processed output dir: {paths['processed_root']}")
    print("=" * 80 + "\n")


def preprocess_ember_dataset(
    *,
    force_reextract: bool = False,
    force_revectorize: bool = False,
) -> dict[str, Path]:
    """Rebuild raw files, vectorize them, validate the bundle, and save canonical arrays."""
    paths = project_paths()
    paths["processed_root"].mkdir(parents=True, exist_ok=True)

    _print_header(paths)

    print("Step 1: Extract official EMBER raw files from the local archive")
    raw_dir = extract_archive_to_rebuild_root(force_reextract=force_reextract)
    train_files = sorted(raw_dir.glob("train_features_*.jsonl"))
    print(f"  Raw dataset dir : {raw_dir}")
    print(f"  Train JSONL files: {len(train_files)}")
    print(f"  Test JSONL exists: {(raw_dir / 'test_features.jsonl').exists()}")

    print("\nStep 2: Vectorize raw files with the official EMBER package")
    raw_dir, X_train, y_train, X_test, y_test = ensure_official_vectorized_features(
        feature_version=2,
        force_reextract=False,
        force_revectorize=force_revectorize,
    )
    print(f"  Vectorized data dir: {raw_dir}")
    print(f"  X_train shape      : {X_train.shape}")
    print(f"  X_test shape       : {X_test.shape}")
    print(f"  Feature dimension  : {X_train.shape[1]}")

    print("\nStep 3: Save canonical processed arrays")
    bundle_paths = save_full_feature_bundle(X_train, y_train, X_test, y_test)
    for label, output_path in bundle_paths.items():
        print(f"  Saved {label}: {output_path}")

    print("\nStep 4: Final validation summary")
    print(f"  Training labels : {np.unique(y_train, return_counts=True)}")
    print(f"  Test labels     : {np.unique(y_test, return_counts=True)}")
    print(f"  Official full dim confirmed: {X_train.shape[1]}")
    print("\nPreprocessing complete.")
    return bundle_paths


def main() -> int:
    try:
        preprocess_ember_dataset()
    except Exception as exc:
        print(f"\n[ERROR] {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
