"""Unit tests for Phase 1 schema validation and label-free audit helpers."""

from __future__ import annotations

import pandas as pd
import pytest

from heart_disease_2026.audit import (
    SchemaValidationError,
    compute_label_free_feature_stats,
    profile_hash_series,
    validate_schema,
)
from heart_disease_2026.smoke import make_synthetic_heart_dataset


def test_validate_schema_passes_on_valid_synthetic_data() -> None:
    df = make_synthetic_heart_dataset(n_rows=30, seed=2026)
    res = validate_schema(df, require_target=True)
    assert res["n_rows"] == 30
    assert res["target_summary"]["absence_0_count"] + res["target_summary"]["presence_1_count"] == 30

    test_df = df.drop(columns=["Heart Disease"])
    res_test = validate_schema(test_df, require_target=False)
    assert res_test["target_summary"] is None


def test_validate_schema_rejects_missing_columns() -> None:
    df = make_synthetic_heart_dataset(n_rows=20, seed=2026).drop(columns=["Thallium"])
    with pytest.raises(SchemaValidationError, match="Missing required columns"):
        validate_schema(df, require_target=True)


def test_validate_schema_rejects_duplicate_ids() -> None:
    df = make_synthetic_heart_dataset(n_rows=20, seed=2026)
    dup = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    with pytest.raises(SchemaValidationError, match="Duplicate IDs"):
        validate_schema(dup, require_target=True)


def test_validate_schema_rejects_invalid_target_values() -> None:
    df = make_synthetic_heart_dataset(n_rows=20, seed=2026)
    df.loc[0, "Heart Disease"] = 2
    with pytest.raises(SchemaValidationError, match="Invalid numeric target values"):
        validate_schema(df, require_target=True)


def test_label_free_stats_and_profile_hash() -> None:
    df1 = make_synthetic_heart_dataset(n_rows=25, seed=1)
    df2 = make_synthetic_heart_dataset(n_rows=25, seed=2)
    stats = compute_label_free_feature_stats(df1, df2)
    assert "Age" in stats
    assert stats["Age"]["train_missing"] == 0
    assert stats["Thallium"]["unexpected_train_codes"] == []

    h = profile_hash_series(df1)
    assert len(h) == 25
