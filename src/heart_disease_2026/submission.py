"""Prediction integrity and submission validation utilities (Protocol v3.0)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score


class PredictionIntegrityError(ValueError):
    """Raised when OOF predictions, test predictions, or submission CSVs fail validation."""


def validate_oof_predictions(
    oof_df: pd.DataFrame,
    expected_dev_folds: pd.DataFrame,
    id_col: str = "id",
    fold_col: str = "fold",
    target_col: str = "target",
    prob_col: str = "probability",
    holdout_ids: set[int] | None = None,
) -> dict[str, Any]:
    """Verify complete OOF coverage, ID/fold alignment, valid probabilities, and orientation."""
    required = {id_col, fold_col, target_col, prob_col}
    missing = required - set(oof_df.columns)
    if missing:
        raise PredictionIntegrityError(f"OOF dataframe missing columns: {sorted(missing)}")

    if len(oof_df) != len(expected_dev_folds):
        raise PredictionIntegrityError(
            f"OOF row count mismatch: expected {len(expected_dev_folds)}, got {len(oof_df)}."
        )
    if oof_df[id_col].isna().any() or oof_df[id_col].duplicated().any():
        raise PredictionIntegrityError("OOF contains null or duplicate IDs.")

    if holdout_ids is not None:
        overlap = set(oof_df[id_col].astype("int64").tolist()) & holdout_ids
        if overlap:
            raise PredictionIntegrityError(f"OOF contains {len(overlap)} holdout IDs!")

    merged = expected_dev_folds[[id_col, fold_col]].merge(
        oof_df[[id_col, fold_col, target_col, prob_col]],
        on=id_col,
        how="inner",
        suffixes=("_expected", "_oof"),
    )
    if len(merged) != len(expected_dev_folds):
        raise PredictionIntegrityError(
            f"OOF IDs do not match frozen dev_folds: matched {len(merged)} of {len(expected_dev_folds)}."
        )
    if not (merged[f"{fold_col}_expected"] == merged[f"{fold_col}_oof"]).all():
        raise PredictionIntegrityError("OOF fold assignments do not match frozen dev_folds.")

    probs = merged[prob_col].to_numpy(dtype=np.float64)
    targets = merged[target_col].to_numpy(dtype=np.int64)
    if np.isnan(probs).any() or np.isinf(probs).any():
        raise PredictionIntegrityError("OOF probabilities contain NaN or Inf.")
    if (probs < 0.0).any() or (probs > 1.0).any():
        raise PredictionIntegrityError(f"OOF probabilities out of [0, 1]: min={probs.min()}, max={probs.max()}.")
    if not set(np.unique(targets).tolist()).issubset({0, 1}):
        raise PredictionIntegrityError("OOF targets must be binary 0/1.")

    pooled_auc = float(roc_auc_score(targets, probs))
    if pooled_auc < 0.5:
        raise PredictionIntegrityError(
            f"OOF pooled AUROC={pooled_auc:.6f} < 0.50; possible inverted positive-class orientation!"
        )

    return {
        "n_rows": int(len(merged)),
        "pooled_oof_auc": round(pooled_auc, 6),
        "pooled_log_loss": round(float(log_loss(targets, np.clip(probs, 1e-15, 1.0 - 1e-15))), 6),
        "pooled_brier_score": round(float(brier_score_loss(targets, probs)), 6),
        "prob_min": round(float(probs.min()), 6),
        "prob_max": round(float(probs.max()), 6),
        "prob_mean": round(float(probs.mean()), 6),
    }


def validate_submission_csv(
    submission_path: str | Path,
    sample_submission_path: str | Path,
    id_col: str = "id",
    target_col: str = "Heart Disease",
) -> dict[str, Any]:
    """Validate a local submission CSV strictly against sample_submission.csv by ID and order."""
    sub = pd.read_csv(submission_path)
    sample = pd.read_csv(sample_submission_path)

    if list(sub.columns) != list(sample.columns):
        raise PredictionIntegrityError(
            f"Submission columns {list(sub.columns)} do not match sample {list(sample.columns)}."
        )
    if len(sub) != len(sample):
        raise PredictionIntegrityError(f"Submission row count {len(sub)} != expected {len(sample)}.")
    if sub[id_col].isna().any() or sub[id_col].duplicated().any():
        raise PredictionIntegrityError("Submission contains null or duplicate IDs.")
    if not (sub[id_col].to_numpy() == sample[id_col].to_numpy()).all():
        raise PredictionIntegrityError("Submission IDs or ID order do not match sample_submission.csv.")

    probs = sub[target_col].to_numpy(dtype=np.float64)
    if np.isnan(probs).any() or np.isinf(probs).any():
        raise PredictionIntegrityError("Submission contains NaN or Inf predictions.")
    if (probs < 0.0).any() or (probs > 1.0).any():
        raise PredictionIntegrityError(f"Submission probabilities out of [0, 1]: min={probs.min()}, max={probs.max()}.")

    return {
        "submission_path": str(submission_path),
        "n_rows": int(len(sub)),
        "columns": list(sub.columns),
        "prob_min": round(float(probs.min()), 6),
        "prob_max": round(float(probs.max()), 6),
        "prob_mean": round(float(probs.mean()), 6),
        "prob_std": round(float(probs.std()), 6),
        "valid": True,
    }
