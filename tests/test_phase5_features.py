"""Phase 5 local synthetic feature engineering, leakage, alignment, and integration tests (DEC-012)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from heart_disease_2026.features import (
    ALL_RAW_FEATURES,
    FeatureConfig,
    Phase5FeaturePipeline,
    _row_tuple_keys,
    load_feature_config,
)
from heart_disease_2026.smoke import make_synthetic_heart_dataset
from heart_disease_2026.submission import validate_oof_predictions
from heart_disease_2026.train import run_cv_experiment


def _make_synthetic_dev_and_test(
    n_dev: int = 300,
    n_test: int = 60,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = make_synthetic_heart_dataset(n_rows=n_dev + n_test, seed=seed)
    rng = np.random.default_rng(seed)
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
    for f, (_, va_idx) in enumerate(
        StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(dev, dev["Heart Disease"])
    ):
        folds[va_idx] = f
    dev["fold"] = folds
    test = df.iloc[n_dev:].drop(columns=["Heart Disease"]).copy().reset_index(drop=True)
    return dev, test


def _all_blocks_config() -> FeatureConfig:
    return FeatureConfig(
        f01_clinical=True,
        f02_exact_values=True,
        f03_bins=True,
        f04_interactions=True,
        f05_target_encoding=True,
        f06_conditional_stats=True,
        f07_likelihood_ratios=True,
        te_smoothing=[10.0, 50.0],
        llr_smoothing=[10.0],
        te_inner_n_splits=5,
        llr_inner_n_splits=5,
    )


def test_template_config_loads_with_all_switches_disabled() -> None:
    cfg = load_feature_config(Path(__file__).resolve().parents[1] / "configs/phase5_features_template.yaml")
    assert cfg.enabled_blocks() == []
    assert cfg.any_enabled is False


@pytest.mark.parametrize("bad_key", ["f08_source", "f08_source_features", "f08", "external_data", "source_data"])
def test_dec012_rejects_f08_and_external_inputs(bad_key: str) -> None:
    with pytest.raises(ValueError, match="DEC-012"):
        load_feature_config({"features": {bad_key: True}})
    with pytest.raises(ValueError, match="DEC-012"):
        load_feature_config({bad_key: {"enabled": True}})


@pytest.mark.parametrize(
    "block_attr,expected_prefix",
    [
        ("f01_clinical", "f01_"),
        ("f02_exact_values", "f02_"),
        ("f03_bins", "f03_"),
        ("f04_interactions", "f04_"),
        ("f05_target_encoding", "f05_"),
        ("f06_conditional_stats", "f06_"),
        ("f07_likelihood_ratios", "f07_"),
    ],
)
def test_individual_blocks_preserve_raw13_and_index(block_attr: str, expected_prefix: str) -> None:
    dev, test = _make_synthetic_dev_and_test(n_dev=200, n_test=40)
    tr = dev.iloc[:150].copy()
    va = dev.iloc[150:].copy()
    cfg = FeatureConfig(**{block_attr: True})
    pipe = Phase5FeaturePipeline(cfg)
    tr_out, in_va_out, va_out, te_out = pipe.fit_transform_fold(
        tr[ALL_RAW_FEATURES],
        tr["Heart Disease"].to_numpy(),
        va[ALL_RAW_FEATURES].iloc[:10],
        va[ALL_RAW_FEATURES],
        test[ALL_RAW_FEATURES],
        fold_seed=42,
    )
    assert in_va_out is not None and te_out is not None
    assert all(c in tr_out.columns for c in ALL_RAW_FEATURES)
    pd.testing.assert_frame_equal(tr_out[ALL_RAW_FEATURES], tr[ALL_RAW_FEATURES])
    pd.testing.assert_frame_equal(va_out[ALL_RAW_FEATURES], va[ALL_RAW_FEATURES])
    pd.testing.assert_frame_equal(te_out[ALL_RAW_FEATURES], test[ALL_RAW_FEATURES])
    assert tr_out.index.equals(tr.index)
    assert va_out.index.equals(va.index)
    assert te_out.index.equals(test.index)
    assert any(c.startswith(expected_prefix) for c in tr_out.columns)
    assert list(va_out.columns) == list(tr_out.columns) == list(te_out.columns)


def test_f04_produces_28_pairwise_plus_three_way_and_collision_free_keys() -> None:
    dev, _ = _make_synthetic_dev_and_test(n_dev=120, n_test=20)
    pipe = Phase5FeaturePipeline(FeatureConfig(f04_interactions=True, include_three_way=True))
    tr_out, _, _, _ = pipe.fit_transform_fold(
        dev[ALL_RAW_FEATURES], dev["Heart Disease"].to_numpy(), None, dev[ALL_RAW_FEATURES], None, fold_seed=42
    )
    pair_cols = [c for c in tr_out.columns if c.startswith("f04_int2__")]
    three_cols = [c for c in tr_out.columns if c.startswith("f04_int3__")]
    assert len(pair_cols) == 28
    assert len(three_cols) == 4

    # Collision check: (1, 12) vs (11, 2) must produce distinct tuple keys
    collision_df = pd.DataFrame({"a": [1, 11], "b": [12, 2]})
    keys = _row_tuple_keys(collision_df, ("a", "b")).tolist()
    assert keys[0] != keys[1]


def test_nested_cross_fitting_prevents_self_label_leakage_f05_and_f07() -> None:
    dev, _ = _make_synthetic_dev_and_test(n_dev=200, n_test=20)
    X_tr = dev[ALL_RAW_FEATURES].iloc[:160].copy().reset_index(drop=True)
    y_tr = dev["Heart Disease"].iloc[:160].to_numpy().copy()
    X_va = dev[ALL_RAW_FEATURES].iloc[160:].copy().reset_index(drop=True)

    # Set a rare/unique Thallium value on row 0 so any self-leakage would dramatically shift row 0's encoding.
    X_tr.loc[0, "Thallium"] = 99
    cfg = FeatureConfig(
        f05_target_encoding=True,
        f07_likelihood_ratios=True,
        te_smoothing=[1.0],
        llr_smoothing=[1.0],
        te_cols=["Thallium"],
        llr_cols=["Thallium"],
        te_include_numeric_exact=False,
    )

    pipe_a = Phase5FeaturePipeline(cfg)
    tr_a, _, _, _ = pipe_a.fit_transform_fold(X_tr, y_tr, None, X_va, None, fold_seed=42)

    y_flipped = y_tr.copy()
    y_flipped[0] = 1 - y_flipped[0]
    pipe_b = Phase5FeaturePipeline(cfg)
    tr_b, _, _, _ = pipe_b.fit_transform_fold(X_tr, y_flipped, None, X_va, None, fold_seed=42)

    # For a single-row rare category, nested OOF MUST fall back to inner-train prior / 0.0 (never use y[0]).
    # Using the same fold assignment check: with flipped y[0], inner folds excluding row 0 are unchanged,
    # so the difference in tr_a[0] vs tr_b[0] for LLR must be exactly 0.0 (unseen fallback).
    assert tr_a.loc[0, "f07_llr__Thallium__m1"] == 0.0
    assert tr_b.loc[0, "f07_llr__Thallium__m1"] == 0.0
    # And for TE, row 0 sees only its inner-train prior (same value whether y[0]=0 or y[0]=1).
    # We fix the inner split by checking against exact inner-train mean or small bounded shift from stratify seed.
    assert abs(tr_a.loc[0, "f05_te__Thallium__m1"] - y_tr[1:].mean()) < 0.05


def test_outer_val_label_mutation_cannot_affect_fitted_transform_or_features() -> None:
    dev, _ = _make_synthetic_dev_and_test(n_dev=200, n_test=20)
    tr = dev.iloc[:150].copy()
    va = dev.iloc[150:].copy()
    cfg = _all_blocks_config()
    pipe = Phase5FeaturePipeline(cfg)
    _, _, va_out_1, _ = pipe.fit_transform_fold(
        tr[ALL_RAW_FEATURES], tr["Heart Disease"].to_numpy(), None, va[ALL_RAW_FEATURES], None, fold_seed=42
    )
    # transform() takes no target; passing a copy after arbitrary label mutation yields bit-identical features.
    va_mut = va.copy()
    va_mut["Heart Disease"] = 1 - va_mut["Heart Disease"]
    va_out_2 = pipe.transform(va_mut[ALL_RAW_FEATURES])
    pd.testing.assert_frame_equal(va_out_1, va_out_2)


def test_shuffled_labels_yield_near_chance_oof_te_and_llr() -> None:
    dev, _ = _make_synthetic_dev_and_test(n_dev=300, n_test=20)
    rng = np.random.default_rng(123)
    y_noise = rng.permutation(dev["Heart Disease"].to_numpy())
    cfg = FeatureConfig(
        f05_target_encoding=True,
        f07_likelihood_ratios=True,
        te_smoothing=[50.0],
        llr_smoothing=[10.0],
        te_cols=["Thallium", "Chest pain type"],
        llr_cols=["Thallium", "Chest pain type"],
        te_include_numeric_exact=False,
    )
    pipe = Phase5FeaturePipeline(cfg)
    tr_out, _, _, _ = pipe.fit_transform_fold(
        dev[ALL_RAW_FEATURES], y_noise, None, dev[ALL_RAW_FEATURES], None, fold_seed=42
    )
    for col in ("f05_te__Thallium__m50", "f07_llr__Thallium__m10"):
        auc = roc_auc_score(y_noise, tr_out[col])
        assert 0.35 <= auc <= 0.65, f"Unexpectedly high/low AUC {auc} on shuffled labels for {col}"


def test_unseen_levels_missing_values_and_zero_variance_handled_safely() -> None:
    dev, _ = _make_synthetic_dev_and_test(n_dev=150, n_test=20)
    tr = dev[ALL_RAW_FEATURES].iloc[:120].copy().reset_index(drop=True)
    y_tr = dev["Heart Disease"].iloc[:120].to_numpy()
    # Force constant column to test zero-variance quantile binning (F03) & group std/z-score (F06)
    tr["Cholesterol"] = 200.0

    va = dev[ALL_RAW_FEATURES].iloc[120:130].copy().reset_index(drop=True)
    va.loc[0, "Thallium"] = 999  # unseen category
    va.loc[0, "BP"] = 999.0  # unseen exact numeric
    va.loc[1, "Age"] = np.nan
    va.loc[1, "ST depression"] = np.nan
    va.loc[1, "Thallium"] = np.nan
    va.loc[2, "Cholesterol"] = 200.0

    pipe = Phase5FeaturePipeline(_all_blocks_config())
    tr_out, _, va_out, _ = pipe.fit_transform_fold(tr, y_tr, None, va, None, fold_seed=42)

    prior = float(np.mean(y_tr))
    # Regression test (B-01): va.loc[1, "Thallium"] = np.nan upcasts va["Thallium"] to float64.
    # Valid non-missing rows in that column MUST still match their int-typed training keys!
    valid_thal_val = va.loc[2, "Thallium"]
    assert pd.notna(valid_thal_val)
    assert va_out.loc[2, "f05_te__Thallium__m50"] == pipe._te_states["f05_te__Thallium__m50"].mapping[
        (f"n:{int(valid_thal_val)}",)
    ]
    assert va_out.loc[2, "f07_llr__Thallium__m10"] == pipe._llr_states["f07_llr__Thallium__m10"].mapping[
        (f"n:{int(valid_thal_val)}",)
    ]
    assert va_out.loc[0, "f02_cnt__BP"] == 0
    assert va_out.loc[0, "f02_exact_cat__BP"] == -1
    assert np.isclose(va_out.loc[0, "f05_te__Thallium__m50"], prior)
    assert va_out.loc[0, "f07_llr__Thallium__m10"] == 0.0
    assert np.all(tr_out["f03_qbin__Cholesterol"] == 0)
    assert np.isfinite(va_out["f06_z__age_bin_5yxSex__Cholesterol"]).all()
    assert not np.isinf(va_out.select_dtypes(include=[np.number]).to_numpy()).any()


def test_row_order_invariance_on_validation_and_test() -> None:
    dev, test = _make_synthetic_dev_and_test(n_dev=200, n_test=30)
    tr = dev.iloc[:150]
    va = dev.iloc[150:].copy()
    perm = np.random.default_rng(7).permutation(len(va))
    va_shuf = va.iloc[perm].copy()

    pipe = Phase5FeaturePipeline(_all_blocks_config())
    _, _, va_out_orig, _ = pipe.fit_transform_fold(
        tr[ALL_RAW_FEATURES], tr["Heart Disease"].to_numpy(), None, va[ALL_RAW_FEATURES], test[ALL_RAW_FEATURES], fold_seed=42
    )
    va_out_shuf = pipe.transform(va_shuf[ALL_RAW_FEATURES])
    pd.testing.assert_frame_equal(va_out_orig.iloc[perm].reset_index(drop=True), va_out_shuf.reset_index(drop=True))


@pytest.mark.parametrize("family", ["lgbm", "lgbm_native_cat", "xgb", "catboost", "logreg"])
def test_train_cv_integration_with_phase5_features_and_baseline_unchanged(family: str) -> None:
    dev, test = _make_synthetic_dev_and_test(n_dev=250, n_test=30)
    params = {"n_estimators": 40, "iterations": 40, "learning_rate": 0.1, "max_iter": 300}

    base_none = run_cv_experiment(
        dev_df=dev,
        test_df=test,
        model_family=family,
        params=params,
        folds_to_run=[0, 1],
        early_stopping_rounds=15,
        n_jobs=4,
        feature_config=None,
    )
    base_disabled = run_cv_experiment(
        dev_df=dev,
        test_df=test,
        model_family=family,
        params=params,
        folds_to_run=[0, 1],
        early_stopping_rounds=15,
        n_jobs=4,
        feature_config=FeatureConfig(),
    )
    assert base_none["feature_blocks_enabled"] == []
    assert base_none["n_features"] == 13
    assert base_none["pooled_oof_auc"] == base_disabled["pooled_oof_auc"]

    fe_res = run_cv_experiment(
        dev_df=dev,
        test_df=test,
        model_family=family,
        params=params,
        folds_to_run=[0, 1, 2, 3, 4],
        early_stopping_rounds=15,
        n_jobs=4,
        feature_config=_all_blocks_config(),
    )
    assert fe_res["feature_blocks_enabled"] == ["F01", "F02", "F03", "F04", "F05", "F06", "F07"]
    assert fe_res["n_features"] > 13
    assert 0.5 < fe_res["pooled_oof_auc"] <= 1.0
    assert len(fe_res["test_pred_df"]) == 30
    validate_oof_predictions(fe_res["oof_df"], dev[["id", "fold"]], holdout_ids={999999})
