"""Unit & determinism tests for frozen development OOF empirical CDF interpolation."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import rankdata

from heart_disease_2026.frozen_rank_cdf import (
    apply_frozen_dev_cdf,
    fit_frozen_dev_cdf,
    score_frozen_e3_rank_blend,
)


def test_exact_tie_midrank_matches_rankdata() -> None:
    dev = np.array([0.1, 0.3, 0.3, 0.3, 0.8, 0.9], dtype=np.float64)
    state = fit_frozen_dev_cdf(dev)
    expected = (rankdata(dev, method="average") - 0.5) / len(dev)
    actual = apply_frozen_dev_cdf(dev, state)
    assert np.allclose(actual, expected, atol=1e-15, rtol=0.0)


def test_endpoints_and_interpolation_monotonic() -> None:
    dev = np.array([0.2, 0.4, 0.6, 0.8], dtype=np.float64)
    state = fit_frozen_dev_cdf(dev)
    q = np.array([0.0, 0.1, 0.2, 0.3, 0.5, 0.8, 0.95, 1.0], dtype=np.float64)
    r = apply_frozen_dev_cdf(q, state)
    assert r[0] == pytest.approx(0.5 / 4.0)
    assert r[1] == pytest.approx(0.5 / 4.0)
    assert r[-2] == pytest.approx(1.0 - 0.5 / 4.0)
    assert r[-1] == pytest.approx(1.0 - 0.5 / 4.0)
    assert np.all(np.diff(r) >= 0.0)
    assert np.all((r > 0.0) & (r < 1.0))


def test_permutation_and_batch_size_invariance() -> None:
    rng = np.random.default_rng(42)
    dev = np.clip(rng.uniform(0.01, 0.99, size=1000), 1e-6, 1.0 - 1e-6)
    state = fit_frozen_dev_cdf(dev)
    q = np.array([0.005, 0.25, 0.5, 0.5, 0.75, 0.995], dtype=np.float64)
    full = apply_frozen_dev_cdf(q, state)
    singles = np.array([apply_frozen_dev_cdf(np.array([x]), state)[0] for x in q])
    perm = np.array([4, 2, 0, 5, 1, 3])
    permuted = apply_frozen_dev_cdf(q[perm], state)
    assert np.array_equal(full, singles)
    assert np.array_equal(full[perm], permuted)


def test_frozen_e3_blend_weights_and_rejects_bad_inputs() -> None:
    dev = np.linspace(0.1, 0.9, 100)
    state = fit_frozen_dev_cdf(dev)
    probs = {"catboost_f05": np.array([0.2, 0.8]), "lgbm_f05": np.array([0.4, 0.6]), "enhanced_logreg_f05": np.array([0.3, 0.7])}
    cdfs = {k: state for k in probs}
    weights = {"catboost_f05": 0.70, "lgbm_f05": 0.15, "enhanced_logreg_f05": 0.15}
    s = score_frozen_e3_rank_blend(probs, cdfs, weights)
    assert s.shape == (2,)
    assert np.all((s > 0.0) & (s < 1.0))
    with pytest.raises(ValueError):
        score_frozen_e3_rank_blend(probs, cdfs, {"catboost_f05": 0.7, "lgbm_f05": 0.1, "enhanced_logreg_f05": 0.1})
    with pytest.raises(ValueError):
        apply_frozen_dev_cdf(np.array([np.nan]), state)
