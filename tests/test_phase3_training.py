"""Phase 3 local synthetic smoke, leakage, OOF integrity, and submission validation tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from heart_disease_2026.smoke import make_synthetic_heart_dataset
from heart_disease_2026.submission import (
    PredictionIntegrityError,
    validate_oof_predictions,
    validate_submission_csv,
)
from heart_disease_2026.train import run_cv_experiment


def _make_synthetic_dev_and_test(n_dev: int = 400, n_test: int = 50) -> tuple[pd.DataFrame, pd.DataFrame]:
    from sklearn.model_selection import StratifiedKFold

    df = make_synthetic_heart_dataset(n_rows=n_dev + n_test, seed=42)
    # Ensure ~50/50 balanced synthetic target for realistic CV testing
    rng = np.random.default_rng(42)
    score = (
        0.04 * (df["Age"] - 55)
        + 0.8 * (df["Chest pain type"] == 4).astype(float)
        + 1.0 * df["Exercise angina"]
        + 0.7 * df["ST depression"]
        + 0.6 * df["Number of vessels fluro"]
        + 0.9 * (df["Thallium"] == 7).astype(float)
        - 0.025 * (df["Max HR"] - 150)
        + rng.normal(0, 0.8, size=len(df))
    )
    df["Heart Disease"] = (score > np.median(score)).astype(np.int32)
    dev = df.iloc[:n_dev].copy().reset_index(drop=True)
    folds = np.zeros(n_dev, dtype=np.int8)
    for f, (_, va_idx) in enumerate(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(dev, dev["Heart Disease"])):
        folds[va_idx] = f
    dev["fold"] = folds
    test = df.iloc[n_dev:].drop(columns=["Heart Disease"]).copy().reset_index(drop=True)
    return dev, test


@pytest.mark.parametrize("family", ["lgbm", "lgbm_native_cat", "xgb", "catboost", "logreg"])
def test_all_baseline_families_run_on_synthetic_cv_and_pass_oof_checks(family: str) -> None:
    dev, test = _make_synthetic_dev_and_test(n_dev=400, n_test=40)
    params = {"n_estimators": 60, "iterations": 60, "learning_rate": 0.1, "max_iter": 300}
    res = run_cv_experiment(
        dev_df=dev,
        test_df=test,
        model_family=family,
        params=params,
        folds_to_run=[0, 1, 2, 3, 4],
        early_stopping_rounds=20,
        n_jobs=4,
    )
    assert res["pooled_oof_auc"] > 0.60
    assert res["pooled_log_loss"] > 0.0
    assert 0.0 < res["pooled_brier_score"] < 0.5
    assert len(res["test_pred_df"]) == 40

    oof_check = validate_oof_predictions(res["oof_df"], dev[["id", "fold"]], holdout_ids={999999})
    assert oof_check["n_rows"] == 400


def test_oof_validator_rejects_holdout_overlap_nan_and_inverted_auc() -> None:
    dev, _ = _make_synthetic_dev_and_test(n_dev=100, n_test=10)
    oof = pd.DataFrame(
        {
            "id": dev["id"],
            "fold": dev["fold"],
            "target": dev["Heart Disease"],
            "probability": np.where(dev["Heart Disease"] == 1, 0.8, 0.2),
        }
    )
    assert validate_oof_predictions(oof, dev[["id", "fold"]])["pooled_oof_auc"] == 1.0

    with pytest.raises(PredictionIntegrityError, match="holdout IDs"):
        validate_oof_predictions(oof, dev[["id", "fold"]], holdout_ids={int(dev["id"].iloc[0])})

    bad_nan = oof.copy()
    bad_nan.loc[0, "probability"] = np.nan
    with pytest.raises(PredictionIntegrityError, match="NaN or Inf"):
        validate_oof_predictions(bad_nan, dev[["id", "fold"]])

    inverted = oof.copy()
    inverted["probability"] = 1.0 - inverted["probability"]
    with pytest.raises(PredictionIntegrityError, match="inverted positive-class"):
        validate_oof_predictions(inverted, dev[["id", "fold"]])


def test_submission_validator_catches_order_and_range_errors(tmp_path: Path) -> None:
    sample = pd.DataFrame({"id": [630000, 630001, 630002], "Heart Disease": [0, 0, 0]})
    sample_path = tmp_path / "sample_submission.csv"
    sample.to_csv(sample_path, index=False)

    good = pd.DataFrame({"id": [630000, 630001, 630002], "Heart Disease": [0.1, 0.5, 0.9]})
    good_path = tmp_path / "good.csv"
    good.to_csv(good_path, index=False)
    assert validate_submission_csv(good_path, sample_path)["valid"] is True

    reordered = good.iloc[::-1]
    reordered_path = tmp_path / "reordered.csv"
    reordered.to_csv(reordered_path, index=False)
    with pytest.raises(PredictionIntegrityError, match="ID order"):
        validate_submission_csv(reordered_path, sample_path)

    bad_range = good.copy()
    bad_range.loc[0, "Heart Disease"] = 1.2
    bad_range_path = tmp_path / "bad_range.csv"
    bad_range.to_csv(bad_range_path, index=False)
    with pytest.raises(PredictionIntegrityError, match="out of \\[0, 1\\]"):
        validate_submission_csv(bad_range_path, sample_path)
