"""Deterministic frozen development OOF empirical CDF interpolation for Phase 9 E3.

Provides batch-size-invariant, permutation-invariant probability-to-rank mapping
fitted strictly on frozen development OOF predictions (no holdout/test peeking).
"""

from __future__ import annotations

import numpy as np


def fit_frozen_dev_cdf(dev_probs: np.ndarray) -> dict[str, np.ndarray | int | float]:
    """Fit unique-sorted average-tie empirical mid-CDF strictly on frozen dev OOF probabilities."""
    arr = np.asarray(dev_probs, dtype=np.float64)
    if arr.ndim != 1 or len(arr) == 0:
        raise ValueError("dev_probs must be a non-empty 1D array.")
    if not np.isfinite(arr).all():
        raise ValueError("dev_probs contains NaN or Inf values.")

    n = int(len(arr))
    x_uniq, counts = np.unique(arr, return_counts=True)
    cum_hi = np.cumsum(counts, dtype=np.float64)
    cum_lo = cum_hi - counts.astype(np.float64)
    cdf_mid = (cum_lo + 0.5 * counts.astype(np.float64)) / float(n)
    return {
        "n_dev": n,
        "left_value": 0.5 / float(n),
        "right_value": 1.0 - 0.5 / float(n),
        "x_uniq": x_uniq,
        "cdf_mid": cdf_mid,
    }


def apply_frozen_dev_cdf(query_probs: np.ndarray, cdf_state: dict[str, np.ndarray | int | float]) -> np.ndarray:
    """Apply piecewise-linear frozen dev empirical CDF with deterministic tie & endpoint handling."""
    q = np.asarray(query_probs, dtype=np.float64)
    if not np.isfinite(q).all():
        raise ValueError("query_probs contains NaN or Inf values.")
    x_uniq = np.asarray(cdf_state["x_uniq"], dtype=np.float64)
    cdf_mid = np.asarray(cdf_state["cdf_mid"], dtype=np.float64)
    left_v = float(cdf_state["left_value"])
    right_v = float(cdf_state["right_value"])
    return np.interp(q, x_uniq, cdf_mid, left=left_v, right=right_v)


def score_frozen_e3_rank_blend(
    model_probs: dict[str, np.ndarray],
    cdf_states: dict[str, dict[str, np.ndarray | int | float]],
    weights: dict[str, float],
) -> np.ndarray:
    """Compute frozen E3 weighted rank blend from per-model averaged probabilities."""
    total_w = sum(float(v) for v in weights.values())
    if abs(total_w - 1.0) > 1e-12:
        raise ValueError(f"Frozen weights must sum to 1.0, got {total_w}")
    out: np.ndarray | None = None
    for model_name, w in weights.items():
        if float(w) < 0.0:
            raise ValueError(f"Negative weight not allowed for {model_name}: {w}")
        r = apply_frozen_dev_cdf(model_probs[model_name], cdf_states[model_name])
        contrib = float(w) * r
        out = contrib if out is None else (out + contrib)
    assert out is not None
    return out
