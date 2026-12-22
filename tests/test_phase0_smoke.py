"""Phase 0 local smoke tests: imports, deterministic ROC-AUC, logging, and holdout guards."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd
import pytest

from heart_disease_2026.config import load_yaml_config, sha256_file
from heart_disease_2026.holdout_guard import (
    HoldoutViolationError,
    compute_split_checksum,
    filter_to_development_rows,
    load_and_verify_split_manifest,
)
from heart_disease_2026.logging_utils import EXPERIMENT_LOG_FIELDS, append_experiment_row
from heart_disease_2026.smoke import make_synthetic_heart_dataset, run_synthetic_smoke


def test_required_packages_importable() -> None:
    for mod in (
        "numpy",
        "pandas",
        "scipy",
        "sklearn",
        "lightgbm",
        "xgboost",
        "catboost",
        "optuna",
        "matplotlib",
        "pyarrow",
        "joblib",
        "yaml",
        "psutil",
    ):
        __import__(mod)


def test_synthetic_smoke_deterministic_and_valid_auc() -> None:
    res1 = run_synthetic_smoke(n_rows=160, seed=2026, n_jobs=4)
    res2 = run_synthetic_smoke(n_rows=160, seed=2026, n_jobs=4)
    assert res1["scores"] == res2["scores"]
    for model_name, auc in res1["scores"].items():
        assert 0.5 < auc <= 1.0, f"Unexpected AUC for {model_name}: {auc}"


def test_experiment_logger_writes_all_21_protocol_fields(tmp_path: Path) -> None:
    log_path = tmp_path / "experiments.csv"
    append_experiment_row(
        log_path,
        {
            "run_id": "test_run_001",
            "git_commit": "abc1234",
            "seed": 2026,
            "model": "lightgbm",
            "status": "success",
            "mean_auc": 0.9123,
        },
    )
    with log_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert list(rows[0].keys()) == EXPERIMENT_LOG_FIELDS
    assert rows[0]["run_id"] == "test_run_001"
    assert rows[0]["timestamp"] != ""


def test_config_loader_reads_phase0_configs() -> None:
    root = Path(__file__).resolve().parents[1]
    smoke_cfg = load_yaml_config(root / "configs" / "phase0_smoke.yaml")
    kaggle_cfg = load_yaml_config(root / "configs" / "kaggle_defaults.yaml")
    assert smoke_cfg["n_jobs"] <= 4
    assert kaggle_cfg["is_private"] is True
    assert kaggle_cfg["enable_gpu"] is False
    assert kaggle_cfg["enable_internet"] is False


def test_holdout_guard_blocks_missing_corrupted_overlapping_and_holdout_eval(tmp_path: Path) -> None:
    df = make_synthetic_heart_dataset(n_rows=40, seed=2026)
    dev_folds = {str(i): i % 5 for i in range(36)}
    holdout_ids = list(range(36, 40))
    manifest_path = tmp_path / "split_manifest.json"

    # 1. Missing manifest must stop protected training
    with pytest.raises(HoldoutViolationError, match="Missing frozen split manifest"):
        filter_to_development_rows(df, manifest_path)

    # 2. Valid manifest filters strictly to development IDs (no holdout IDs present)
    valid_manifest = {
        "dev_folds": dev_folds,
        "holdout_ids": holdout_ids,
        "split_checksum": compute_split_checksum(dev_folds, holdout_ids),
    }
    manifest_path.write_text(json.dumps(valid_manifest), encoding="utf-8")
    dev_df = filter_to_development_rows(df, manifest_path)
    assert len(dev_df) == 36
    assert set(dev_df["id"]).isdisjoint(set(holdout_ids))

    # 3. Development pipeline cannot enable holdout evaluation
    with pytest.raises(HoldoutViolationError, match="forbidden from evaluating"):
        filter_to_development_rows(df, manifest_path, allow_holdout_evaluation=True)

    # 4. Tampered checksum stops execution
    bad_checksum = dict(valid_manifest, split_checksum="0" * 64)
    manifest_path.write_text(json.dumps(bad_checksum), encoding="utf-8")
    with pytest.raises(HoldoutViolationError, match="Invalid split checksum"):
        load_and_verify_split_manifest(manifest_path)

    # 5. Overlapping dev/holdout IDs rejected
    overlap_holdout = [35, 36, 37, 38]
    overlap_manifest = {
        "dev_folds": dev_folds,
        "holdout_ids": overlap_holdout,
        "split_checksum": compute_split_checksum(dev_folds, overlap_holdout),
    }
    manifest_path.write_text(json.dumps(overlap_manifest), encoding="utf-8")
    with pytest.raises(HoldoutViolationError, match="Split overlap detected"):
        load_and_verify_split_manifest(manifest_path)

    # 6. Duplicate IDs in input dataframe rejected
    manifest_path.write_text(json.dumps(valid_manifest), encoding="utf-8")
    dup_df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    with pytest.raises(HoldoutViolationError, match="Duplicate IDs"):
        filter_to_development_rows(dup_df, manifest_path)


def test_sha256_streaming_helper(tmp_path: Path) -> None:
    p = tmp_path / "sample.bin"
    p.write_bytes(b"heart-disease-2026")
    digest = sha256_file(p)
    assert len(digest) == 64
    assert digest == sha256_file(p, chunk_size=4)
