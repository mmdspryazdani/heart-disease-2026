"""Tests for Phase 11 final untuned CatBoost F05 trainer and submission audit."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from heart_disease_2026.config import load_yaml_config
from heart_disease_2026.phase11_final import (
    Phase11Error,
    _enforce_governance_locks,
    _make_synthetic_dataset,
    _run_pipeline,
    audit_submission_csv,
    run_local_smoke,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "phase11_final_catboost_f05.yaml"


def _write_sample(path: Path, ids: np.ndarray) -> None:
    pd.DataFrame({"id": ids, "Heart Disease": np.zeros(len(ids), dtype=np.float64)}).to_csv(path, index=False)


def test_audit_submission_valid(tmp_path: Path) -> None:
    ids = np.arange(100, 120, dtype=np.int64)
    sample = tmp_path / "sample.csv"
    sub = tmp_path / "sub.csv"
    _write_sample(sample, ids)
    probs = np.linspace(0.05, 0.95, len(ids))
    pd.DataFrame({"id": ids, "Heart Disease": probs}).to_csv(sub, index=False)

    res = audit_submission_csv(sub, sample, expected_rows=len(ids))
    assert res["valid"] is True
    assert res["n_rows"] == 20
    assert res["raw_header_exact_match"] is True
    assert res["no_index_column"] is True
    assert res["id_exact_order_match"] is True
    assert res["row_data_included"] is False
    assert res["aggregate_stats"]["n_unique_scores"] == 20


def test_audit_submission_rejects_index_column(tmp_path: Path) -> None:
    ids = np.arange(10, dtype=np.int64)
    sample = tmp_path / "sample.csv"
    sub = tmp_path / "sub.csv"
    _write_sample(sample, ids)
    pd.DataFrame({"id": ids, "Heart Disease": np.full(10, 0.5)}).to_csv(sub, index=True)
    with pytest.raises(Phase11Error, match="header mismatch"):
        audit_submission_csv(sub, sample, expected_rows=10)


def test_audit_submission_rejects_wrong_id_order(tmp_path: Path) -> None:
    ids = np.arange(10, dtype=np.int64)
    sample = tmp_path / "sample.csv"
    sub = tmp_path / "sub.csv"
    _write_sample(sample, ids)
    pd.DataFrame({"id": ids[::-1], "Heart Disease": np.full(10, 0.5)}).to_csv(sub, index=False)
    with pytest.raises(Phase11Error, match="ID order"):
        audit_submission_csv(sub, sample, expected_rows=10)


def test_audit_submission_rejects_nan_and_out_of_range(tmp_path: Path) -> None:
    ids = np.arange(5, dtype=np.int64)
    sample = tmp_path / "sample.csv"
    _write_sample(sample, ids)

    sub_nan = tmp_path / "sub_nan.csv"
    pd.DataFrame({"id": ids, "Heart Disease": [0.1, np.nan, 0.3, 0.4, 0.5]}).to_csv(sub_nan, index=False)
    with pytest.raises(Phase11Error, match="missing/NaN"):
        audit_submission_csv(sub_nan, sample, expected_rows=5)

    sub_oob = tmp_path / "sub_oob.csv"
    pd.DataFrame({"id": ids, "Heart Disease": [0.1, 1.05, 0.3, 0.4, 0.5]}).to_csv(sub_oob, index=False)
    with pytest.raises(Phase11Error, match="\\[0, 1\\]"):
        audit_submission_csv(sub_oob, sample, expected_rows=5)


def test_audit_submission_rejects_wrong_row_count(tmp_path: Path) -> None:
    ids = np.arange(10, dtype=np.int64)
    sample = tmp_path / "sample.csv"
    sub = tmp_path / "sub.csv"
    _write_sample(sample, ids)
    pd.DataFrame({"id": ids[:8], "Heart Disease": np.full(8, 0.5)}).to_csv(sub, index=False)
    with pytest.raises(Phase11Error, match="expected 10"):
        audit_submission_csv(sub, sample, expected_rows=10)


@pytest.mark.parametrize(
    "bad_key,bad_val",
    [
        ("external_data_allowed", True),
        ("synthetic_only", False),
        ("tuning_allowed", True),
        ("holdout_reevaluation_allowed", True),
        ("kaggle_jobs_allowed", True),
        ("upload_or_submit_allowed", True),
    ],
)
def test_governance_locks_fail_closed(bad_key: str, bad_val: bool) -> None:
    cfg = load_yaml_config(DEFAULT_CONFIG_PATH)
    cfg[bad_key] = bad_val
    with pytest.raises(Phase11Error, match="Governance violation"):
        _enforce_governance_locks(cfg)


def test_local_smoke_end_to_end() -> None:
    res = run_local_smoke(DEFAULT_CONFIG_PATH)
    assert res["status"] == "COMPLETED_SMOKE"
    assert res["n_folds"] == 5
    assert res["submission_valid"] is True
    assert res["n_test_rows"] == 120
    assert res["real_data_touched"] is False


def test_synthetic_pipeline_orientation_and_artifacts(tmp_path: Path) -> None:
    cfg_path = DEFAULT_CONFIG_PATH.resolve()
    cfg = load_yaml_config(cfg_path)
    (tmp_path / "data" / "raw").mkdir(parents=True)
    train_df, test_df, sample_df = _make_synthetic_dataset(n_train=600, n_test=80, seed=42)
    train_df.to_csv(tmp_path / "data" / "raw" / "train.csv", index=False)
    test_df.to_csv(tmp_path / "data" / "raw" / "test.csv", index=False)
    sample_df.to_csv(tmp_path / "data" / "raw" / "sample_submission.csv", index=False)

    test_cfg = json.loads(json.dumps(cfg))
    test_cfg["inputs"]["expected_train_rows"] = len(train_df)
    test_cfg["inputs"]["expected_test_rows"] = len(test_df)
    test_cfg["catboost_params"]["iterations"] = 50
    test_cfg["cv"]["early_stopping_rounds"] = 10
    test_cfg["cv"]["n_jobs"] = 2
    test_cfg["f05_features"]["f05_target_encoding"]["inner_n_splits"] = 3

    manifest = _run_pipeline(tmp_path, cfg_path, test_cfg, is_smoke=True)
    assert manifest["independent_score_claimed"] is False
    assert manifest["row_data_included"] is False
    for fm in manifest["fold_training_meta"]:
        assert fm["inner_val_pos_mean"] > fm["inner_val_neg_mean"]
    assert (tmp_path / "outputs" / "submissions" / "final_submission.csv").exists()
    assert (tmp_path / "outputs" / "predictions" / "test_final_catboost_f05.parquet").exists()
    assert (tmp_path / "outputs" / "reports" / "phase11_submission_audit.json").exists()
    assert (tmp_path / "outputs" / "reports" / "phase11_manifest.json").exists()
