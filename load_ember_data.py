#!/usr/bin/env python3
"""
Load the validated official EMBER 2018 2351D arrays from data/processed.
"""

from __future__ import annotations

import sys

from src.official_ember_pipeline import load_verified_full_arrays_or_raise, project_paths


def load_ember_dataset():
    """Return the validated official EMBER full feature bundle."""
    paths = project_paths()
    X_train, y_train, X_test, y_test = load_verified_full_arrays_or_raise()

    print("=" * 70)
    print("Loading validated official EMBER bundle")
    print("=" * 70)
    print(f"Project root: {paths['project_root']}")
    print(f"Processed dir: {paths['processed_root']}")
    print(f"X_train: {X_train.shape}")
    print(f"y_train: {y_train.shape}")
    print(f"X_test: {X_test.shape}")
    print(f"y_test: {y_test.shape}")

    return X_train, y_train, X_test, y_test


def main() -> int:
    try:
        load_ember_dataset()
    except Exception as exc:
        print(f"[ERROR] {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
