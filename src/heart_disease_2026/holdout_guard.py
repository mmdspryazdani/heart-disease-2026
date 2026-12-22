"""Holdout isolation and split-manifest integrity guardrails (Protocol v3.0).

Enforces:
- Routine development entry points cannot load raw train.csv or data/restricted/*.
- Frozen split manifests and dev_folds.parquet must exist and pass SHA-256 verification.
- Valid fold numbers, zero duplicate/missing IDs, zero holdout/test overlap.
- Development pipelines cannot evaluate the final holdout.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from heart_disease_2026.config import sha256_canonical_json, sha256_file

FORBIDDEN_DEV_PATH_PARTS = {"raw", "restricted"}


class HoldoutViolationError(RuntimeError):
    """Raised when an operation violates Protocol v3.0 holdout or split rules."""


def compute_split_checksum(dev_folds: dict[str, int], holdout_ids: list[int]) -> str:
    """Compute a deterministic SHA-256 checksum over frozen split assignments."""
    canonical = {
        "dev_folds": [[int(k), int(v)] for k, v in sorted(dev_folds.items(), key=lambda kv: int(kv[0]))],
        "holdout_ids": sorted(int(x) for x in holdout_ids),
    }
    return sha256_canonical_json(canonical)


def load_and_verify_split_manifest(manifest_path: str | Path) -> dict[str, Any]:
    """Load a frozen split manifest (Phase 0 dict format OR Phase 2 parquet-backed format)."""
    path = Path(manifest_path)
    if not path.exists():
        raise HoldoutViolationError(f"Missing frozen split manifest: {path}")

    with path.open("r", encoding="utf-8") as fh:
        manifest = json.load(fh)

    # Support Phase 2 parquet-backed manifest
    if "dev_folds_parquet_sha256" in manifest:
        required = {
            "n_dev",
            "n_holdout",
            "cv_n_splits",
            "holdout_seed",
            "cv_seed",
            "dev_folds_parquet",
            "dev_folds_parquet_sha256",
            "dev_ids_sha256",
            "holdout_ids_sha256",
            "combined_split_checksum",
        }
        missing = required - set(manifest.keys())
        if missing:
            raise HoldoutViolationError(f"Phase 2 split manifest missing required keys: {sorted(missing)}")
        expected_combined = sha256_canonical_json(
            {
                "dev_folds_parquet_sha256": manifest["dev_folds_parquet_sha256"],
                "dev_ids_sha256": manifest["dev_ids_sha256"],
                "holdout_ids_sha256": manifest["holdout_ids_sha256"],
                "holdout_seed": manifest["holdout_seed"],
                "cv_seed": manifest["cv_seed"],
                "cv_n_splits": manifest["cv_n_splits"],
            }
        )
        if manifest["combined_split_checksum"] != expected_combined:
            raise HoldoutViolationError(
                f"Invalid combined_split_checksum: manifest has {manifest['combined_split_checksum']}, "
                f"computed {expected_combined}."
            )
        return manifest

    # Legacy Phase 0 inline-dict manifest (used in synthetic unit tests)
    required_keys = {"dev_folds", "holdout_ids", "split_checksum"}
    missing = required_keys - set(manifest.keys())
    if missing:
        raise HoldoutViolationError(f"Split manifest missing required keys: {sorted(missing)}")

    dev_folds = manifest["dev_folds"]
    holdout_ids_raw = manifest["holdout_ids"]

    if not isinstance(dev_folds, dict) or not isinstance(holdout_ids_raw, list):
        raise HoldoutViolationError("Invalid types in split manifest.")

    if len(holdout_ids_raw) != len(set(int(x) for x in holdout_ids_raw)):
        raise HoldoutViolationError("Duplicate IDs detected in holdout_ids.")

    dev_id_set = {int(k) for k in dev_folds.keys()}
    holdout_id_set = {int(x) for x in holdout_ids_raw}

    overlap = dev_id_set & holdout_id_set
    if overlap:
        raise HoldoutViolationError(
            f"Split overlap detected: {len(overlap)} IDs appear in both development and holdout."
        )

    expected_checksum = compute_split_checksum(dev_folds, holdout_ids_raw)
    if manifest["split_checksum"] != expected_checksum:
        raise HoldoutViolationError(
            f"Invalid split checksum: manifest has {manifest['split_checksum']}, "
            f"computed {expected_checksum}."
        )

    return manifest


def verify_dev_folds_table(
    dev_folds_path: str | Path,
    manifest_path: str | Path,
    id_col: str = "id",
    fold_col: str = "fold",
) -> pd.DataFrame:
    """Load dev_folds.parquet and verify SHA-256, unique IDs, count, and valid fold range."""
    manifest = load_and_verify_split_manifest(manifest_path)
    folds_path = Path(dev_folds_path)
    if not folds_path.exists():
        raise HoldoutViolationError(f"Missing frozen dev_folds file: {folds_path}")

    actual_sha = sha256_file(folds_path)
    expected_sha = manifest["dev_folds_parquet_sha256"]
    if actual_sha != expected_sha:
        raise HoldoutViolationError(
            f"Invalid dev_folds.parquet SHA-256: expected {expected_sha}, got {actual_sha}."
        )

    folds_df = pd.read_parquet(folds_path)
    if id_col not in folds_df.columns or fold_col not in folds_df.columns:
        raise HoldoutViolationError(f"dev_folds must contain '{id_col}' and '{fold_col}'.")
    if folds_df[id_col].isna().any() or folds_df[fold_col].isna().any():
        raise HoldoutViolationError("Null IDs or fold values found in dev_folds.")
    if folds_df[id_col].duplicated().any():
        raise HoldoutViolationError("Duplicate IDs found in dev_folds.")
    if len(folds_df) != int(manifest["n_dev"]):
        raise HoldoutViolationError(f"Expected {manifest['n_dev']} dev rows, got {len(folds_df)}.")

    n_splits = int(manifest["cv_n_splits"])
    valid_folds = set(range(n_splits))
    observed_folds = set(int(x) for x in folds_df[fold_col].unique().tolist())
    if not observed_folds.issubset(valid_folds) or observed_folds != valid_folds:
        raise HoldoutViolationError(f"Invalid fold numbers: expected {sorted(valid_folds)}, got {sorted(observed_folds)}.")

    return folds_df


def assert_path_permitted_for_development(data_path: str | Path) -> None:
    """Reject paths pointing to unrestricted raw training data or restricted holdout artifacts."""
    p = Path(data_path)
    parts_lower = {part.lower() for part in p.parts}
    hit = parts_lower & FORBIDDEN_DEV_PATH_PARTS
    if hit:
        raise HoldoutViolationError(
            f"Development entry point refused restricted/raw path '{p}' (matched {sorted(hit)})."
        )
    if p.name.lower() in {"train.csv", "holdout.parquet", "holdout_ids.parquet", "holdout_manifest.json"}:
        raise HoldoutViolationError(f"Development entry point refused restricted/raw filename '{p.name}'.")


def load_development_dataset(
    development_parquet: str | Path,
    dev_folds_parquet: str | Path,
    manifest_path: str | Path,
    id_col: str = "id",
    allow_holdout_evaluation: bool = False,
) -> pd.DataFrame:
    """Load and verify the frozen development-only dataset for routine development tasks."""
    if allow_holdout_evaluation:
        raise HoldoutViolationError(
            "Development pipelines are forbidden from evaluating the final holdout. "
            "Holdout evaluation is restricted to the Phase 10 authorized command."
        )
    assert_path_permitted_for_development(development_parquet)
    dev_path = Path(development_parquet)
    if not dev_path.exists():
        raise HoldoutViolationError(f"Missing development dataset: {dev_path}")

    folds_df = verify_dev_folds_table(dev_folds_parquet, manifest_path, id_col=id_col)
    dev_df = pd.read_parquet(dev_path)

    if id_col not in dev_df.columns:
        raise HoldoutViolationError(f"Missing ID column '{id_col}' in development dataset.")
    if dev_df[id_col].duplicated().any():
        raise HoldoutViolationError("Duplicate IDs found in development dataset.")

    expected_ids = set(folds_df[id_col].astype("int64").tolist())
    actual_ids = set(dev_df[id_col].astype("int64").tolist())
    if actual_ids != expected_ids:
        extra = len(actual_ids - expected_ids)
        missing = len(expected_ids - actual_ids)
        raise HoldoutViolationError(
            f"Development dataset ID mismatch vs frozen dev_folds: extra={extra}, missing={missing}."
        )
    return dev_df


def filter_to_development_rows(
    df: pd.DataFrame,
    manifest_path: str | Path,
    id_col: str = "id",
    allow_holdout_evaluation: bool = False,
    dev_folds_parquet: str | Path | None = None,
) -> pd.DataFrame:
    """Return ONLY development rows verified against a frozen split manifest."""
    if allow_holdout_evaluation:
        raise HoldoutViolationError(
            "Development pipelines are forbidden from evaluating the final holdout. "
            "Holdout evaluation is restricted to the Phase 10 authorized command."
        )

    if id_col not in df.columns:
        raise HoldoutViolationError(f"Expected ID column '{id_col}' not found in dataframe.")
    if df[id_col].duplicated().any():
        raise HoldoutViolationError(f"Duplicate IDs detected in input dataframe column '{id_col}'.")

    manifest = load_and_verify_split_manifest(manifest_path)

    if "dev_folds_parquet_sha256" in manifest:
        if dev_folds_parquet is None:
            raise HoldoutViolationError("dev_folds_parquet must be supplied for parquet-backed split manifests.")
        folds_df = verify_dev_folds_table(dev_folds_parquet, manifest_path, id_col=id_col)
        dev_ids = set(folds_df[id_col].astype("int64").tolist())
        filtered = df[df[id_col].astype("int64").isin(dev_ids)].copy()
        if len(filtered) != len(dev_ids):
            raise HoldoutViolationError(
                f"Expected {len(dev_ids)} development rows after filtering, got {len(filtered)}."
            )
        return filtered

    dev_ids = {int(k) for k in manifest["dev_folds"].keys()}
    holdout_ids = {int(x) for x in manifest["holdout_ids"]}

    filtered = df[df[id_col].astype("int64").isin(dev_ids)].copy()
    leaked = set(filtered[id_col].astype("int64")) & holdout_ids
    if leaked:
        raise HoldoutViolationError(f"Holdout IDs leaked into development slice: {len(leaked)}")

    return filtered


def load_development_csv_id_filtered(
    csv_path: str | Path,
    dev_folds_df: pd.DataFrame,
    expected_n_dev: int,
    expected_dev_ids_sha256: str,
    expected_folds_sha256: str,
    expected_csv_sha256: str | None = None,
    id_col: str = "id",
    fold_col: str = "fold",
    target_col: str = "Heart Disease",
    target_map: dict[str, int] | None = None,
) -> pd.DataFrame:
    """Two-pass ID-first fail-closed CSV loader that skips excluded rows BEFORE parsing labels.

    Pass 0: Verify frozen dev_folds (schema, no nulls/dups, count, SHA-256 of IDs & folds)
            and optionally stream-verify CSV SHA-256.
    Pass 1: Read ONLY the `id` column (`usecols=[id_col]`); validate no duplicate IDs and
            exact dev ID coverage; collect 1-indexed file row numbers for excluded rows.
    Pass 2: Re-read CSV with `skiprows=excluded_row_numbers` so excluded/holdout rows and
            their target labels are never parsed or materialized into memory.
    """
    path = Path(csv_path)
    if not path.exists():
        raise HoldoutViolationError(f"CSV file not found: {path}")

    if id_col not in dev_folds_df.columns or fold_col not in dev_folds_df.columns:
        raise HoldoutViolationError(f"dev_folds_df must contain '{id_col}' and '{fold_col}'.")
    if dev_folds_df[id_col].isna().any() or dev_folds_df[fold_col].isna().any():
        raise HoldoutViolationError("Null IDs or fold values found in dev_folds_df.")
    if dev_folds_df[id_col].duplicated().any():
        raise HoldoutViolationError("Duplicate IDs found in dev_folds_df.")

    folds_sorted = dev_folds_df[[id_col, fold_col]].copy()
    folds_sorted[id_col] = folds_sorted[id_col].astype("int64")
    folds_sorted[fold_col] = folds_sorted[fold_col].astype("int8")
    folds_sorted = folds_sorted.sort_values(id_col).reset_index(drop=True)

    if len(folds_sorted) != int(expected_n_dev):
        raise HoldoutViolationError(f"dev_folds count mismatch: got {len(folds_sorted)}, expected {expected_n_dev}.")

    ids_arr = folds_sorted[id_col].to_numpy(dtype="<i8")
    folds_arr = folds_sorted[fold_col].to_numpy(dtype="<i1")
    got_ids_sha = hashlib.sha256(ids_arr.tobytes()).hexdigest().upper()
    got_folds_sha = hashlib.sha256(folds_arr.tobytes()).hexdigest().upper()
    if got_ids_sha != str(expected_dev_ids_sha256).upper():
        raise HoldoutViolationError(f"dev_ids SHA-256 mismatch: got {got_ids_sha}, expected {expected_dev_ids_sha256}.")
    if got_folds_sha != str(expected_folds_sha256).upper():
        raise HoldoutViolationError(f"folds SHA-256 mismatch: got {got_folds_sha}, expected {expected_folds_sha256}.")

    if expected_csv_sha256 is not None:
        actual_csv_sha = sha256_file(path)
        if actual_csv_sha != str(expected_csv_sha256).upper():
            raise HoldoutViolationError(f"CSV SHA-256 mismatch: got {actual_csv_sha}, expected {expected_csv_sha256}.")

    # Pass 1: ID-only scan (zero label or feature parsing on excluded rows)
    try:
        id_frame = pd.read_csv(path, usecols=[id_col], dtype={id_col: "int64"})
    except Exception as exc:
        raise HoldoutViolationError(f"Failed ID-only first pass on '{path}': {exc}") from exc

    if id_frame[id_col].isna().any() or id_frame[id_col].duplicated().any():
        raise HoldoutViolationError("Null or duplicate IDs detected in CSV ID-only first pass.")

    dev_id_set = set(ids_arr.tolist())
    all_ids = id_frame[id_col].to_numpy(dtype="int64")
    keep_mask = id_frame[id_col].isin(dev_id_set).to_numpy()
    kept_ids = set(all_ids[keep_mask].tolist())
    if kept_ids != dev_id_set:
        missing = len(dev_id_set - kept_ids)
        extra = len(kept_ids - dev_id_set)
        raise HoldoutViolationError(
            f"ID-only first pass mismatch vs frozen dev_ids: missing={missing}, extra={extra}."
        )
    if int(keep_mask.sum()) != int(expected_n_dev):
        raise HoldoutViolationError(
            f"Kept row count mismatch in ID-only pass: got {int(keep_mask.sum())}, expected {expected_n_dev}."
        )

    # CSV line 0 is the header; data row i is at 1-indexed line (i + 1).
    skip_rows = [int(i) + 1 for i, keep in enumerate(keep_mask) if not keep]

    # Pass 2: Parse ONLY verified development rows (excluded/holdout rows never parsed)
    dev_df = pd.read_csv(path, skiprows=skip_rows)
    if id_col not in dev_df.columns:
        raise HoldoutViolationError(f"Missing '{id_col}' after Pass 2 load.")
    if dev_df[id_col].isna().any() or dev_df[id_col].duplicated().any():
        raise HoldoutViolationError("Null or duplicate IDs detected in Pass 2 development dataframe.")
    dev_df[id_col] = dev_df[id_col].astype("int64")
    if len(dev_df) != int(expected_n_dev) or set(dev_df[id_col].tolist()) != dev_id_set:
        raise HoldoutViolationError(
            f"Pass 2 alignment mismatch vs frozen dev_ids: got {len(dev_df)} rows, expected {expected_n_dev}."
        )

    dev_df = dev_df.merge(folds_sorted, on=id_col, how="inner", validate="one_to_one")
    if target_map is not None:
        if target_col not in dev_df.columns:
            raise HoldoutViolationError(f"Missing target column '{target_col}' in development dataframe.")
        observed = set(dev_df[target_col].dropna().unique().tolist())
        if dev_df[target_col].isna().any() or not observed.issubset(target_map.keys()):
            raise HoldoutViolationError(
                f"Unexpected or null target labels in development partition: {sorted(map(str, observed))}."
            )
        dev_df[target_col] = dev_df[target_col].map(target_map).astype("int8")

    return dev_df.sort_values(id_col).reset_index(drop=True)
