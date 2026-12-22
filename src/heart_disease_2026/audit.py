"""Phase 1 Schema Validation and Label-Free Data Audit (Protocol v3.0 Section 5).

Strictly enforces label-free rules:
- Target column validation, binary mapping check, and aggregate class counts/proportions ONLY.
- No feature-target correlations, no disease rates by feature/subgroup, no target-dependent plots,
  and no conflicting-label counts among duplicate profiles (deferred until Phase 2).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

EXPECTED_PREDICTORS = [
    "Age",
    "Sex",
    "Chest pain type",
    "BP",
    "Cholesterol",
    "FBS over 120",
    "EKG results",
    "Max HR",
    "Exercise angina",
    "ST depression",
    "Slope of ST",
    "Number of vessels fluro",
    "Thallium",
]
ID_COL = "id"
TARGET_COL = "Heart Disease"

EXPECTED_CATEGORY_CODES: dict[str, set[int]] = {
    "Sex": {0, 1},
    "Chest pain type": {1, 2, 3, 4},
    "FBS over 120": {0, 1},
    "EKG results": {0, 1, 2},
    "Exercise angina": {0, 1},
    "Slope of ST": {1, 2, 3},
    "Number of vessels fluro": {0, 1, 2, 3},
    "Thallium": {3, 6, 7},
}

NUMERIC_COLS = ["Age", "BP", "Cholesterol", "Max HR", "ST depression"]


class SchemaValidationError(ValueError):
    """Raised when a competition CSV fails schema, ID, or target validation."""


def validate_schema(
    df: pd.DataFrame,
    require_target: bool = True,
    id_col: str = ID_COL,
    target_col: str = TARGET_COL,
    expected_predictors: list[str] | None = None,
) -> dict[str, Any]:
    """Validate columns, unique IDs, and permitted target values without modifying data."""
    predictors = expected_predictors or EXPECTED_PREDICTORS
    expected_cols = [id_col, *predictors] + ([target_col] if require_target else [])
    missing_cols = [c for c in expected_cols if c not in df.columns]
    if missing_cols:
        raise SchemaValidationError(f"Missing required columns: {missing_cols}")

    extra_cols = [c for c in df.columns if c not in expected_cols]
    if df[id_col].isna().any():
        raise SchemaValidationError(f"Null values found in ID column '{id_col}'.")
    if df[id_col].duplicated().any():
        n_dup = int(df[id_col].duplicated().sum())
        raise SchemaValidationError(f"Duplicate IDs found in '{id_col}': {n_dup} duplicates.")

    target_summary: dict[str, Any] | None = None
    if require_target:
        if df[target_col].isna().any():
            raise SchemaValidationError(f"Null values found in target column '{target_col}'.")
        raw_vals = df[target_col]
        if pd.api.types.is_numeric_dtype(raw_vals):
            unique_vals = set(raw_vals.unique().tolist())
            if not unique_vals.issubset({0, 1}):
                raise SchemaValidationError(f"Invalid numeric target values: {sorted(unique_vals)}")
            counts = raw_vals.value_counts().to_dict()
            pos_count = int(counts.get(1, 0))
            neg_count = int(counts.get(0, 0))
            mapping_note = "numeric_0_1"
        else:
            unique_vals = set(raw_vals.astype(str).unique().tolist())
            permitted_str = {"Absence", "Presence", "0", "1"}
            if not unique_vals.issubset(permitted_str):
                raise SchemaValidationError(f"Invalid string target values: {sorted(unique_vals)}")
            mapped = raw_vals.astype(str).map({"Absence": 0, "0": 0, "Presence": 1, "1": 1})
            pos_count = int((mapped == 1).sum())
            neg_count = int((mapped == 0).sum())
            mapping_note = f"string_mapped:{sorted(unique_vals)}"

        total = pos_count + neg_count
        target_summary = {
            "mapping": mapping_note,
            "absence_0_count": neg_count,
            "presence_1_count": pos_count,
            "presence_rate": round(pos_count / total, 6) if total > 0 else 0.0,
        }

    return {
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "columns": list(df.columns),
        "extra_columns": extra_cols,
        "dtypes": {c: str(df[c].dtype) for c in df.columns},
        "target_summary": target_summary,
    }


def profile_hash_series(df: pd.DataFrame, predictors: list[str] | None = None) -> pd.Series:
    """Compute a deterministic 64-bit hash per row over predictor columns only (no ID/target)."""
    cols = predictors or EXPECTED_PREDICTORS
    return pd.util.hash_pandas_object(df[cols], index=False)


def compute_label_free_feature_stats(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    predictors: list[str] | None = None,
) -> dict[str, Any]:
    """Compute label-free summary statistics, missingness, infinities, codes, and drift."""
    cols = predictors or EXPECTED_PREDICTORS
    stats: dict[str, Any] = {}
    for col in cols:
        tr = train_df[col]
        te = test_df[col]
        tr_inf = int(np.isinf(tr.to_numpy(dtype=np.float64, copy=False)).sum()) if pd.api.types.is_numeric_dtype(tr) else 0
        te_inf = int(np.isinf(te.to_numpy(dtype=np.float64, copy=False)).sum()) if pd.api.types.is_numeric_dtype(te) else 0

        entry: dict[str, Any] = {
            "train_dtype": str(tr.dtype),
            "test_dtype": str(te.dtype),
            "train_missing": int(tr.isna().sum()),
            "test_missing": int(te.isna().sum()),
            "train_inf": tr_inf,
            "test_inf": te_inf,
            "train_nunique": int(tr.nunique(dropna=True)),
            "test_nunique": int(te.nunique(dropna=True)),
            "is_constant_train": bool(tr.nunique(dropna=True) <= 1),
        }

        if pd.api.types.is_numeric_dtype(tr):
            q = tr.quantile([0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0]).to_dict()
            entry["train_quantiles"] = {str(k): round(float(v), 4) for k, v in q.items()}
            entry["train_mean"] = round(float(tr.mean()), 4)
            entry["train_std"] = round(float(tr.std()), 4)
            entry["test_mean"] = round(float(te.mean()), 4)
            entry["test_std"] = round(float(te.std()), 4)

        if col in EXPECTED_CATEGORY_CODES:
            tr_vals = set(tr.dropna().unique().tolist())
            te_vals = set(te.dropna().unique().tolist())
            expected = EXPECTED_CATEGORY_CODES[col]
            entry["unexpected_train_codes"] = sorted(v for v in tr_vals if v not in expected)
            entry["unexpected_test_codes"] = sorted(v for v in te_vals if v not in expected)
            entry["train_top_freqs"] = {str(k): int(v) for k, v in tr.value_counts().head(10).items()}

        stats[col] = entry
    return stats
