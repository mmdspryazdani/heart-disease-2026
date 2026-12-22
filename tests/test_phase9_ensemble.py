"""Synthetic unit & safety tests for Phase 9 OOF-only ensemble pipeline (DEC-023)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from heart_disease_2026.phase9_ensemble import (
    EnsembleValidationError,
    clip_logit,
    fit_simplex_weights_logloss,
    inv_logit,
    per_fold_percentile_ranks,
    run_meta_cv_blend,
    run_meta_cv_stacker,
    validate_oof_alignment_and_values,
)


def _make_synth_oof(n: int = 200, seed: int = 7) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    rng = np.random.default_rng(seed)
    ids = np.arange(n, dtype=np.int64)
    folds = (ids % 5).astype(np.int8)
    y = rng.integers(0, 2, size=n).astype(np.int8)
    base = np.where(y == 1, 0.72, 0.28)
    m1 = np.clip(base + rng.normal(0, 0.12, size=n), 1e-4, 1 - 1e-4)
    m2 = np.clip(base + rng.normal(0, 0.15, size=n), 1e-4, 1 - 1e-4)
    dev_folds = pd.DataFrame({"id": ids, "fold": folds})
    oof = pd.DataFrame({"id": ids, "fold": folds, "target": y, "m1": m1, "m2": m2})
    return oof, dev_folds, ["m1", "m2"]


def test_id_join_rejects_mismatch_or_duplicates() -> None:
    oof, dev_folds, cols = _make_synth_oof()
    # Missing ID / row count mismatch
    with pytest.raises(EnsembleValidationError):
        validate_oof_alignment_and_values(oof.iloc[:-1], dev_folds, cols)
    # Duplicate ID
    dup_oof = oof.copy()
    dup_oof.loc[0, "id"] = dup_oof.loc[1, "id"]
    with pytest.raises(EnsembleValidationError):
        validate_oof_alignment_and_values(dup_oof, dev_folds, cols)


def test_fold_and_target_mismatch_rejected() -> None:
    oof, dev_folds, cols = _make_synth_oof()
    bad_fold = oof.copy()
    bad_fold.loc[0, "fold"] = (bad_fold.loc[0, "fold"] + 1) % 5
    with pytest.raises(EnsembleValidationError):
        validate_oof_alignment_and_values(bad_fold, dev_folds, cols)

    bad_target = oof.copy()
    bad_target.loc[0, "target"] = 2
    with pytest.raises(EnsembleValidationError):
        validate_oof_alignment_and_values(bad_target, dev_folds, cols)


def test_nan_inf_out_of_range_preds_rejected() -> None:
    oof, dev_folds, cols = _make_synth_oof()
    for bad_val in (np.nan, np.inf, -np.inf, 0.0, 1.0, -0.01, 1.01):
        bad = oof.copy()
        bad.loc[5, "m1"] = bad_val
        with pytest.raises(EnsembleValidationError):
            validate_oof_alignment_and_values(bad, dev_folds, cols)


def test_constrained_weights_simplex() -> None:
    oof, _, cols = _make_synth_oof()
    P = oof[cols].to_numpy(dtype=np.float64)
    y = oof["target"].to_numpy(dtype=np.int8)
    for space in ("prob", "logit"):
        w1 = fit_simplex_weights_logloss(P, y, space=space, anchor_idx=0, anchor_lambda=0.001)
        w2 = fit_simplex_weights_logloss(P, y, space=space, anchor_idx=0, anchor_lambda=0.001)
        assert np.all(w1 >= -1e-10)
        assert abs(float(np.sum(w1)) - 1.0) < 1e-8
        assert np.allclose(w1, w2, atol=0.0, rtol=0.0)


def test_clipped_logit_roundtrip_and_bounds() -> None:
    p = np.array([1e-12, 1e-6, 0.2, 0.5, 0.8, 1.0 - 1e-6, 1.0 - 1e-12], dtype=np.float64)
    z = clip_logit(p, eps=1e-6)
    assert np.isfinite(z).all()
    p_back = inv_logit(z)
    assert np.all((p_back > 0.0) & (p_back < 1.0))
    assert np.allclose(p_back[2:5], p[2:5], atol=1e-12)


def test_rank_averaging_per_fold_consistency() -> None:
    vals = np.array([0.1, 0.5, 0.5, 0.9, 0.2, 0.8, 0.4, 0.6], dtype=np.float64)
    folds = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int8)
    r1 = per_fold_percentile_ranks(vals, folds)
    assert np.all((r1 > 0.0) & (r1 < 1.0))
    assert r1[1] == r1[2]  # Ties averaged
    # Modifying fold 1 must NOT change fold 0 ranks!
    vals_mod = vals.copy()
    vals_mod[folds == 1] = np.array([0.99, 0.01, 0.50, 0.50])
    r2 = per_fold_percentile_ranks(vals_mod, folds)
    assert np.array_equal(r1[folds == 0], r2[folds == 0])


def test_meta_cv_zero_outer_label_leakage() -> None:
    oof, _, cols = _make_synth_oof(n=250, seed=11)
    P = oof[cols].to_numpy(dtype=np.float64)
    y_clean = oof["target"].to_numpy(dtype=np.int8)
    folds = oof["fold"].to_numpy(dtype=np.int8)

    # Flip ALL labels in outer fold 0 — weights & stacker params fitted for fold 0 MUST be identical!
    y_poison = y_clean.copy()
    y_poison[folds == 0] = 1 - y_poison[folds == 0]

    _, w_clean = run_meta_cv_blend(P, y_clean, folds, space="prob", anchor_idx=0, anchor_lambda=0.0)
    _, w_poison = run_meta_cv_blend(P, y_poison, folds, space="prob", anchor_idx=0, anchor_lambda=0.0)
    assert w_clean[0] == w_poison[0]

    _, s_clean = run_meta_cv_stacker(P, y_clean, folds, c_value=0.1, seed=42)
    _, s_poison = run_meta_cv_stacker(P, y_poison, folds, c_value=0.1, seed=42)
    assert s_clean[0] == s_poison[0]


def test_subset_reproduction_exact() -> None:
    oof, _, cols = _make_synth_oof(n=100, seed=3)
    P = oof[cols].to_numpy(dtype=np.float64)
    y = oof["target"].to_numpy(dtype=np.int8)
    folds = oof["fold"].to_numpy(dtype=np.int8)
    preds, fweights = run_meta_cv_blend(P, y, folds, space="logit", anchor_idx=0, anchor_lambda=0.001, eps=1e-6)
    manual = np.empty_like(preds)
    for f in range(5):
        m = folds == f
        w = np.array(fweights[f], dtype=np.float64)
        manual[m] = inv_logit(clip_logit(P[m], eps=1e-6) @ w)
    assert np.max(np.abs(preds - manual)) < 1e-7
