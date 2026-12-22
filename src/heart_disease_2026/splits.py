"""One-time frozen validation splitter (Protocol v3.0 Section 6).

Authorized to read data/raw/train.csv ONCE to construct:
- Stratified 10% restricted holdout (seed=2026)
- Stratified 5-fold CV within the 90% development partition (seed=42)
- Immutable SHA-256 manifests and parquet exports

Refuses to overwrite existing frozen split manifests without explicit authorization.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import platform
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from heart_disease_2026.config import load_yaml_config, sha256_canonical_json, sha256_file
from heart_disease_2026.holdout_guard import HoldoutViolationError
from heart_disease_2026.logging_utils import atomic_write_json, utc_now_iso


def map_target_binary(series: pd.Series, mapping: dict[str, int] | None = None) -> pd.Series:
    """Explicitly map Heart Disease target ('Absence'->0, 'Presence'->1) with strict validation."""
    if series.isna().any():
        raise ValueError("Null values found in target column.")
    if pd.api.types.is_numeric_dtype(series):
        vals = set(series.unique().tolist())
        if not vals.issubset({0, 1}):
            raise ValueError(f"Unexpected numeric target values: {sorted(vals)}")
        return series.astype("int8")

    lut = mapping or {"Absence": 0, "Presence": 1}
    raw_str = series.astype(str)
    unknown = set(raw_str.unique().tolist()) - set(lut.keys())
    if unknown:
        raise ValueError(f"Unexpected string target values: {sorted(unknown)}")
    return raw_str.map(lut).astype("int8")


def _sha256_int64_array(values: np.ndarray) -> str:
    arr = np.ascontiguousarray(values, dtype=np.int64)
    return hashlib.sha256(arr.tobytes()).hexdigest().upper()


def create_frozen_splits_from_dataframes(
    train_df: pd.DataFrame,
    test_ids: pd.Series | np.ndarray,
    output_paths: dict[str, Path],
    git_commit: str,
    train_dataset_sha256: str,
    test_dataset_sha256: str,
    holdout_fraction: float = 0.10,
    holdout_seed: int = 2026,
    cv_n_splits: int = 5,
    cv_seed: int = 42,
    pilot_fold: int = 0,
    id_col: str = "id",
    target_col: str = "Heart Disease",
    allow_overwrite: bool = False,
) -> dict[str, Any]:
    """Create immutable stratified holdout and 5-fold development splits."""
    manifest_path = output_paths["split_manifest_json"]
    if manifest_path.exists() and not allow_overwrite:
        raise HoldoutViolationError(
            f"Frozen split manifest already exists at {manifest_path}. "
            "Regenerating or overwriting frozen splits is forbidden without explicit authorization."
        )

    if train_df[id_col].isna().any() or train_df[id_col].duplicated().any():
        raise HoldoutViolationError("Training IDs contain nulls or duplicates.")

    test_id_set = set(pd.Series(test_ids).astype("int64").tolist())
    train_id_set = set(train_df[id_col].astype("int64").tolist())
    if train_id_set & test_id_set:
        raise HoldoutViolationError("Overlap detected between training IDs and test IDs.")

    df = train_df.copy()
    df[target_col] = map_target_binary(df[target_col])

    # 1. Stratified 10% holdout (seed=2026)
    dev_idx, holdout_idx = train_test_split(
        np.arange(len(df)),
        test_size=holdout_fraction,
        stratify=df[target_col].to_numpy(),
        random_state=holdout_seed,
    )
    dev_df = df.iloc[np.sort(dev_idx)].copy().reset_index(drop=True)
    holdout_df = df.iloc[np.sort(holdout_idx)].copy().reset_index(drop=True)

    # 2. Stratified 5-fold CV within development ONLY (seed=42)
    skf = StratifiedKFold(n_splits=cv_n_splits, shuffle=True, random_state=cv_seed)
    folds = np.full(len(dev_df), -1, dtype=np.int8)
    for fold_num, (_, val_pos) in enumerate(skf.split(dev_df[id_col], dev_df[target_col])):
        folds[val_pos] = fold_num

    if (folds < 0).any() or set(folds.tolist()) != set(range(cv_n_splits)):
        raise HoldoutViolationError("Incomplete or invalid fold assignments.")

    dev_df["fold"] = folds

    # Verify zero overlap across all 3 partitions
    dev_ids_arr = dev_df[id_col].to_numpy(dtype=np.int64)
    holdout_ids_arr = holdout_df[id_col].to_numpy(dtype=np.int64)
    dev_id_set = set(dev_ids_arr.tolist())
    holdout_id_set = set(holdout_ids_arr.tolist())

    assert len(dev_id_set & holdout_id_set) == 0, "Dev/holdout ID overlap!"
    assert len(dev_id_set & test_id_set) == 0, "Dev/test ID overlap!"
    assert len(holdout_id_set & test_id_set) == 0, "Holdout/test ID overlap!"
    assert len(dev_id_set) + len(holdout_id_set) == len(df), "Incomplete partition coverage!"

    # Ensure parent dirs exist
    for p in output_paths.values():
        p.parent.mkdir(parents=True, exist_ok=True)

    # Export datasets & ID manifests
    dev_df.to_parquet(output_paths["development_parquet"], index=False)
    holdout_df.to_parquet(output_paths["restricted_holdout_parquet"], index=False)

    dev_folds_df = dev_df[[id_col, "fold"]].copy()
    dev_folds_df.to_parquet(output_paths["dev_folds_parquet"], index=False)

    holdout_ids_df = holdout_df[[id_col]].copy()
    holdout_ids_df.to_parquet(output_paths["restricted_holdout_ids_parquet"], index=False)

    # Compute deterministic checksums (NO individual holdout labels exposed)
    dev_ids_sha = _sha256_int64_array(np.sort(dev_ids_arr))
    holdout_ids_sha = _sha256_int64_array(np.sort(holdout_ids_arr))
    dev_folds_sha = sha256_file(output_paths["dev_folds_parquet"])
    combined_checksum = sha256_canonical_json(
        {
            "dev_folds_parquet_sha256": dev_folds_sha,
            "dev_ids_sha256": dev_ids_sha,
            "holdout_ids_sha256": holdout_ids_sha,
            "holdout_seed": holdout_seed,
            "cv_seed": cv_seed,
            "cv_n_splits": cv_n_splits,
        }
    )

    fold_summary: dict[str, dict[str, Any]] = {}
    for f in range(cv_n_splits):
        sub = dev_df[dev_df["fold"] == f]
        fold_summary[str(f)] = {
            "n_rows": int(len(sub)),
            "presence_count": int(sub[target_col].sum()),
            "presence_rate": round(float(sub[target_col].mean()), 6),
        }

    created_at = utc_now_iso()
    sklearn_ver = importlib.metadata.version("scikit-learn")

    # Restricted holdout manifest (stays strictly local in data/restricted/)
    holdout_manifest = {
        "created_at": created_at,
        "git_commit": git_commit,
        "n_holdout": int(len(holdout_df)),
        "holdout_seed": holdout_seed,
        "holdout_presence_rate_aggregate_only": round(float(holdout_df[target_col].mean()), 6),
        "holdout_ids_sha256": holdout_ids_sha,
        "holdout_parquet_sha256": sha256_file(output_paths["restricted_holdout_parquet"]),
        "holdout_ids_parquet_sha256": sha256_file(output_paths["restricted_holdout_ids_parquet"]),
        "combined_split_checksum": combined_checksum,
    }
    atomic_write_json(output_paths["restricted_holdout_manifest"], holdout_manifest)

    # Public-to-dev split manifest (tracked in Git; ZERO individual holdout labels)
    split_manifest = {
        "created_at": created_at,
        "git_commit": git_commit,
        "python_version": platform.python_version(),
        "sklearn_version": sklearn_ver,
        "train_dataset_sha256": train_dataset_sha256,
        "test_dataset_sha256": test_dataset_sha256,
        "target_mapping": {"Absence": 0, "Presence": 1},
        "stratification_method": "ordinary_stratified",
        "holdout_fraction": holdout_fraction,
        "holdout_seed": holdout_seed,
        "cv_n_splits": cv_n_splits,
        "cv_shuffle": True,
        "cv_seed": cv_seed,
        "pilot_fold": pilot_fold,
        "n_total": int(len(df)),
        "n_dev": int(len(dev_df)),
        "n_holdout": int(len(holdout_df)),
        "dev_presence_rate": round(float(dev_df[target_col].mean()), 6),
        "dev_folds_parquet": str(output_paths["dev_folds_parquet"].name),
        "dev_folds_parquet_sha256": dev_folds_sha,
        "dev_ids_sha256": dev_ids_sha,
        "holdout_ids_sha256": holdout_ids_sha,
        "combined_split_checksum": combined_checksum,
        "dev_fold_summary": fold_summary,
    }
    atomic_write_json(manifest_path, split_manifest)
    return split_manifest


def run_frozen_split_from_config(project_root: str | Path, config_rel: str = "configs/phase2_splits.yaml", git_commit: str = "unknown") -> dict[str, Any]:
    """Execute one-time frozen split creation from YAML config after verifying raw SHA-256s."""
    root = Path(project_root)
    cfg = load_yaml_config(root / config_rel)

    train_path = root / cfg["raw_train_path"]
    test_path = root / cfg["raw_test_path"]

    train_sha = sha256_file(train_path)
    test_sha = sha256_file(test_path)
    if train_sha != cfg["expected_train_sha256"]:
        raise HoldoutViolationError(f"train.csv SHA-256 mismatch: {train_sha}")
    if test_sha != cfg["expected_test_sha256"]:
        raise HoldoutViolationError(f"test.csv SHA-256 mismatch: {test_sha}")

    train_df = pd.read_csv(train_path)
    test_ids = pd.read_csv(test_path, usecols=[cfg["id_col"]])[cfg["id_col"]]

    output_paths = {
        "development_parquet": root / cfg["development_parquet"],
        "restricted_holdout_parquet": root / cfg["restricted_holdout_parquet"],
        "restricted_holdout_ids_parquet": root / cfg["restricted_holdout_ids_parquet"],
        "restricted_holdout_manifest": root / cfg["restricted_holdout_manifest"],
        "dev_folds_parquet": root / cfg["dev_folds_parquet"],
        "split_manifest_json": root / cfg["split_manifest_json"],
    }

    return create_frozen_splits_from_dataframes(
        train_df=train_df,
        test_ids=test_ids,
        output_paths=output_paths,
        git_commit=git_commit,
        train_dataset_sha256=train_sha,
        test_dataset_sha256=test_sha,
        holdout_fraction=float(cfg["holdout_fraction"]),
        holdout_seed=int(cfg["holdout_seed"]),
        cv_n_splits=int(cfg["cv_n_splits"]),
        cv_seed=int(cfg["cv_seed"]),
        pilot_fold=int(cfg["pilot_fold"]),
        id_col=str(cfg["id_col"]),
        target_col=str(cfg["target_col"]),
        allow_overwrite=False,
    )
