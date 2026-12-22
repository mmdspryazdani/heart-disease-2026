"""Synthetic sentinel and malformed-split tests for two-pass ID-first development CSV loaders."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from heart_disease_2026.holdout_guard import HoldoutViolationError, load_development_csv_id_filtered


def _make_fixture(tmp_path: Path) -> tuple[Path, pd.DataFrame, str, str]:
    csv_path = tmp_path / "synthetic_train.csv"
    # Row 102 and 104 are excluded "holdout" rows containing poison labels & non-numeric feature text.
    lines = [
        "id,Age,BP,Heart Disease",
        "100,50,120,Absence",
        "101,60,140,Presence",
        "102,HOLDOUT_BAD_NUM,POISON_BP,SENTINEL_HOLDOUT_POISON",
        "103,55,130,Absence",
        "104,BAD_AGE,BAD_BP,SENTINEL_HOLDOUT_POISON_2",
        "105,48,118,Presence",
    ]
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    folds_df = pd.DataFrame({"id": [100, 101, 103, 105], "fold": [0, 1, 0, 1]})
    ids_sha = hashlib.sha256(folds_df["id"].to_numpy(dtype="<i8").tobytes()).hexdigest().upper()
    folds_sha = hashlib.sha256(folds_df["fold"].to_numpy(dtype="<i1").tobytes()).hexdigest().upper()
    return csv_path, folds_df, ids_sha, folds_sha


def test_two_pass_loader_skips_excluded_sentinel_rows_before_parsing(tmp_path: Path) -> None:
    csv_path, folds_df, ids_sha, folds_sha = _make_fixture(tmp_path)
    dev_df = load_development_csv_id_filtered(
        csv_path=csv_path,
        dev_folds_df=folds_df,
        expected_n_dev=4,
        expected_dev_ids_sha256=ids_sha,
        expected_folds_sha256=folds_sha,
        target_map={"Absence": 0, "Presence": 1},
    )
    assert dev_df["id"].tolist() == [100, 101, 103, 105]
    assert dev_df["fold"].tolist() == [0, 1, 0, 1]
    assert dev_df["Heart Disease"].tolist() == [0, 1, 0, 1]
    # Because excluded poison rows were skipped before parsing, Age & BP stayed clean numeric ints.
    assert pd.api.types.is_numeric_dtype(dev_df["Age"])
    assert pd.api.types.is_numeric_dtype(dev_df["BP"])


def test_two_pass_loader_fails_closed_on_malformed_splits_and_checksums(tmp_path: Path) -> None:
    csv_path, folds_df, ids_sha, folds_sha = _make_fixture(tmp_path)

    with pytest.raises(HoldoutViolationError, match="dev_ids SHA-256 mismatch"):
        load_development_csv_id_filtered(csv_path, folds_df, 4, "0" * 64, folds_sha)

    with pytest.raises(HoldoutViolationError, match="folds SHA-256 mismatch"):
        load_development_csv_id_filtered(csv_path, folds_df, 4, ids_sha, "0" * 64)

    with pytest.raises(HoldoutViolationError, match="count mismatch"):
        load_development_csv_id_filtered(csv_path, folds_df, 5, ids_sha, folds_sha)

    with pytest.raises(HoldoutViolationError, match="CSV SHA-256 mismatch"):
        load_development_csv_id_filtered(csv_path, folds_df, 4, ids_sha, folds_sha, expected_csv_sha256="F" * 64)

    dup_folds = pd.concat([folds_df, folds_df.iloc[[0]]], ignore_index=True)
    with pytest.raises(HoldoutViolationError, match="Duplicate IDs"):
        load_development_csv_id_filtered(csv_path, dup_folds, 5, ids_sha, folds_sha)

    # Missing dev ID inside CSV must fail closed in Pass 1
    bad_csv = tmp_path / "missing_dev_id.csv"
    bad_csv.write_text(
        "id,Age,BP,Heart Disease\n100,50,120,Absence\n101,60,140,Presence\n103,55,130,Absence\n",
        encoding="utf-8",
    )
    with pytest.raises(HoldoutViolationError, match="mismatch vs frozen dev_ids"):
        load_development_csv_id_filtered(bad_csv, folds_df, 4, ids_sha, folds_sha)

    # Duplicate ID inside CSV must fail closed in Pass 1
    dup_csv = tmp_path / "dup_id.csv"
    dup_csv.write_text(
        "id,Age,BP,Heart Disease\n100,50,120,Absence\n100,50,120,Absence\n101,60,140,Presence\n103,55,130,Absence\n105,48,118,Presence\n",
        encoding="utf-8",
    )
    with pytest.raises(HoldoutViolationError, match="Null or duplicate IDs"):
        load_development_csv_id_filtered(dup_csv, folds_df, 4, ids_sha, folds_sha)


def test_active_kaggle_generators_use_two_pass_id_first_loader() -> None:
    root = Path(__file__).resolve().parents[1]
    for rel in ("src/heart_disease_2026/phase5_pilot.py", "src/heart_disease_2026/phase5b_cv.py"):
        src = (root / rel).read_text(encoding="utf-8")
        assert 'usecols=["id"]' in src, f"{rel} missing ID-only first pass"
        assert "skiprows=skip_rows" in src, f"{rel} missing skiprows second pass"
        assert "raw_df = pd.read_csv(train_path)" not in src, f"{rel} still performs full CSV materialization!"
