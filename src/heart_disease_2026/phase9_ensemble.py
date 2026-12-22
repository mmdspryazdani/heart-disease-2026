"""Phase 9 Ensemble Development (Local CPU-Only, OOF-Only, DEC-023).

Evaluates diversity and bounded ensemble families (E0-E3, optional E4) on verified
saved Phase 7B five-model F05 development OOF predictions under outer 5-fold meta-CV.
Explicitly labels all meta-CV scores as `nested-weight development estimates`
(shared base-model training dependencies; NOT pristine independent validation).

Zero raw/holdout/test/external data access, zero base-model retraining, zero Kaggle jobs.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import numpy as np
import pandas as pd
import psutil
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from heart_disease_2026.config import load_yaml_config, sha256_file
from heart_disease_2026.holdout_guard import load_and_verify_split_manifest
from heart_disease_2026.logging_utils import utc_now_iso


class EnsembleValidationError(RuntimeError):
    """Raised when Phase 9 OOF input integrity, alignment, or range checks fail."""


def clip_logit(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Safely transform probabilities in [0, 1] to finite log-odds."""
    arr = np.asarray(probs, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise EnsembleValidationError("Non-finite probability encountered in clip_logit.")
    return logit(np.clip(arr, eps, 1.0 - eps))


def inv_logit(logits: np.ndarray) -> np.ndarray:
    """Inverse logit mapping real numbers to (0, 1)."""
    return expit(np.asarray(logits, dtype=np.float64))


def validate_oof_alignment_and_values(
    oof_df: pd.DataFrame,
    dev_folds_df: pd.DataFrame,
    model_cols: list[str],
) -> None:
    """Fail-closed validation of ID/fold/target alignment, finiteness, range, and polarity."""
    required = {"id", "fold", "target", *model_cols}
    missing = required - set(oof_df.columns)
    if missing:
        raise EnsembleValidationError(f"Missing required columns in OOF table: {sorted(missing)}")
    if len(oof_df) != len(dev_folds_df):
        raise EnsembleValidationError(f"Row count mismatch: OOF={len(oof_df)} vs dev_folds={len(dev_folds_df)}")
    if oof_df["id"].isna().any() or oof_df["id"].duplicated().any():
        raise EnsembleValidationError("Null or duplicate IDs in OOF table.")
    if dev_folds_df["id"].isna().any() or dev_folds_df["id"].duplicated().any():
        raise EnsembleValidationError("Null or duplicate IDs in dev_folds table.")

    merged = dev_folds_df[["id", "fold"]].merge(
        oof_df[["id", "fold", "target", *model_cols]],
        on="id",
        how="inner",
        validate="one_to_one",
        suffixes=("_ref", "_oof"),
    )
    if len(merged) != len(dev_folds_df):
        raise EnsembleValidationError(
            f"ID join mismatch: matched={len(merged)} vs expected={len(dev_folds_df)}"
        )
    if not np.array_equal(
        merged["fold_ref"].to_numpy(dtype=np.int8),
        merged["fold_oof"].to_numpy(dtype=np.int8),
    ):
        raise EnsembleValidationError("Fold assignment mismatch between OOF table and dev_folds.")

    yt = merged["target"]
    if yt.isna().any() or not set(yt.unique().tolist()).issubset({0, 1}):
        raise EnsembleValidationError("Target column must contain strictly non-null binary {0, 1} values.")
    y_arr = yt.to_numpy(dtype=np.int8)

    for col in model_cols:
        arr = merged[col].to_numpy(dtype=np.float64)
        if not np.isfinite(arr).all():
            raise EnsembleValidationError(f"Column '{col}' contains NaN or Inf values.")
        if not ((arr > 0.0) & (arr < 1.0)).all():
            raise EnsembleValidationError(
                f"Column '{col}' contains out-of-range probabilities outside (0, 1): "
                f"min={arr.min()}, max={arr.max()}"
            )
        mean_pos = float(arr[y_arr == 1].mean())
        mean_neg = float(arr[y_arr == 0].mean())
        if not (mean_pos > mean_neg):
            raise EnsembleValidationError(
                f"Positive-class polarity check failed for '{col}': "
                f"mean(y=1)={mean_pos:.6f} <= mean(y=0)={mean_neg:.6f}"
            )


def load_and_verify_inputs(project_root: Path, cfg: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, str]]:
    """Verify SHA-256 checksums of manifest/splits/OOF inputs and load aligned table."""
    manifest_path = project_root / cfg["split_manifest_path"]
    dev_folds_path = project_root / cfg["dev_folds_path"]
    oof_path = project_root / cfg["oof_input_path"]

    manifest = load_and_verify_split_manifest(manifest_path)
    if manifest["combined_split_checksum"] != cfg["expected_split_checksum"]:
        raise EnsembleValidationError(
            f"Split checksum mismatch: {manifest['combined_split_checksum']} vs {cfg['expected_split_checksum']}"
        )
    dev_sha = sha256_file(dev_folds_path)
    if dev_sha != cfg["expected_dev_folds_sha256"]:
        raise EnsembleValidationError(f"dev_folds.parquet SHA-256 mismatch: {dev_sha}")
    oof_sha = sha256_file(oof_path)
    if oof_sha != cfg["expected_oof_sha256"]:
        raise EnsembleValidationError(f"OOF input SHA-256 mismatch: {oof_sha}")

    dev_folds = pd.read_parquet(dev_folds_path).sort_values("id").reset_index(drop=True)
    oof_df = pd.read_parquet(oof_path).sort_values("id").reset_index(drop=True)
    validate_oof_alignment_and_values(oof_df, dev_folds, list(cfg["base_models"]))
    return oof_df, {
        "combined_split_checksum": manifest["combined_split_checksum"],
        "dev_folds_sha256": dev_sha,
        "oof_input_sha256": oof_sha,
    }


def fit_simplex_weights_logloss(
    P_tr: np.ndarray,
    y_tr: np.ndarray,
    space: str = "prob",
    anchor_idx: int = 0,
    anchor_lambda: float = 0.0,
    eps: float = 1e-6,
) -> np.ndarray:
    """Fit nonnegative weights summing to 1 minimizing LogLoss (+ optional L2 anchor reg)."""
    k = P_tr.shape[1]
    w_anchor = np.zeros(k, dtype=np.float64)
    w_anchor[anchor_idx] = 1.0
    w0 = np.full(k, 1.0 / k, dtype=np.float64)
    y_f = np.asarray(y_tr, dtype=np.float64)

    if space == "prob":
        M = np.clip(np.asarray(P_tr, dtype=np.float64), eps, 1.0 - eps)

        def loss_fn(w: np.ndarray) -> float:
            p = np.clip(M @ w, eps, 1.0 - eps)
            ll = -float(np.mean(y_f * np.log(p) + (1.0 - y_f) * np.log(1.0 - p)))
            if anchor_lambda > 0.0:
                ll += anchor_lambda * float(np.sum((w - w_anchor) ** 2))
            return ll
    elif space == "logit":
        L = clip_logit(P_tr, eps=eps)

        def loss_fn(w: np.ndarray) -> float:
            z = L @ w
            p = np.clip(expit(z), eps, 1.0 - eps)
            ll = -float(np.mean(y_f * np.log(p) + (1.0 - y_f) * np.log(1.0 - p)))
            if anchor_lambda > 0.0:
                ll += anchor_lambda * float(np.sum((w - w_anchor) ** 2))
            return ll
    else:
        raise ValueError(f"Unsupported space: {space}")

    res = minimize(
        loss_fn,
        w0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
        options={"ftol": 1e-12, "maxiter": 300},
    )
    w = np.clip(res.x, 0.0, 1.0)
    w_sum = float(np.sum(w))
    if w_sum <= 0.0:
        raise EnsembleValidationError("Optimizer returned degenerate zero weights.")
    return w / w_sum


def per_fold_percentile_ranks(values: np.ndarray, folds: np.ndarray) -> np.ndarray:
    """Compute within-fold percentile ranks strictly inside each fold independently."""
    out = np.empty(len(values), dtype=np.float64)
    for f in sorted(np.unique(folds).tolist()):
        mask = folds == f
        n_f = int(mask.sum())
        ranks = rankdata(values[mask], method="average")
        out[mask] = (ranks - 0.5) / float(n_f)
    return out


def compute_ece_10bin(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(y_prob, edges[1:-1], right=True), 0, n_bins - 1)
    n = float(len(y_true))
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        cnt = int(m.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y_prob[m].mean()) - float(y_true[m].mean()))
    return float(ece)


def summarize_prob_predictions(y: np.ndarray, p: np.ndarray, folds: np.ndarray) -> dict[str, Any]:
    fold_aucs = [float(roc_auc_score(y[folds == f], p[folds == f])) for f in range(5)]
    fold_lls = [float(log_loss(y[folds == f], p[folds == f])) for f in range(5)]
    fold_means = [float(np.mean(p[folds == f])) for f in range(5)]
    return {
        "n_rows": int(len(y)),
        "pooled_oof_auc": round(float(roc_auc_score(y, p)), 8),
        "mean_fold_auc": round(float(np.mean(fold_aucs)), 8),
        "sd_fold_auc": round(float(np.std(fold_aucs, ddof=1)), 8),
        "fold_aucs": [round(x, 8) for x in fold_aucs],
        "log_loss": round(float(log_loss(y, p)), 8),
        "brier": round(float(brier_score_loss(y, p)), 8),
        "mean_pred": round(float(np.mean(p)), 8),
        "observed_prev": round(float(np.mean(y)), 8),
        "calib_diff": round(float(np.mean(p) - np.mean(y)), 8),
        "ece_10bin": round(compute_ece_10bin(y, p, 10), 8),
        "fold_log_losses": [round(x, 8) for x in fold_lls],
        "fold_mean_preds": [round(x, 8) for x in fold_means],
    }


def summarize_rank_predictions(y: np.ndarray, r: np.ndarray, folds: np.ndarray) -> dict[str, Any]:
    fold_aucs = [float(roc_auc_score(y[folds == f], r[folds == f])) for f in range(5)]
    return {
        "n_rows": int(len(y)),
        "pooled_oof_auc": round(float(roc_auc_score(y, r)), 8),
        "mean_fold_auc": round(float(np.mean(fold_aucs)), 8),
        "sd_fold_auc": round(float(np.std(fold_aucs, ddof=1)), 8),
        "fold_aucs": [round(x, 8) for x in fold_aucs],
        "log_loss": None,
        "brier": None,
        "mean_pred": None,
        "observed_prev": round(float(np.mean(y)), 8),
        "calib_diff": None,
        "ece_10bin": None,
        "note": "Rank blend is AUROC-only (not calibrated probabilities).",
    }


def run_meta_cv_blend(
    P: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    space: str,
    anchor_idx: int = 0,
    anchor_lambda: float = 0.0,
    eps: float = 1e-6,
) -> tuple[np.ndarray, list[list[float]]]:
    """Outer 5-fold meta-CV: fit simplex weights on 4 folds, predict 5th fold."""
    oof_pred = np.empty(len(y), dtype=np.float64)
    fold_weights: list[list[float]] = []
    for f in sorted(np.unique(folds).tolist()):
        tr = folds != f
        va = folds == f
        w = fit_simplex_weights_logloss(
            P[tr], y[tr], space=space, anchor_idx=anchor_idx, anchor_lambda=anchor_lambda, eps=eps
        )
        fold_weights.append([round(float(x), 8) for x in w])
        if space == "prob":
            oof_pred[va] = np.clip(P[va] @ w, eps, 1.0 - eps)
        else:
            oof_pred[va] = np.clip(inv_logit(clip_logit(P[va], eps=eps) @ w), eps, 1.0 - eps)
    return oof_pred, fold_weights


def run_meta_cv_stacker(
    P: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    c_value: float,
    eps: float = 1e-6,
    seed: int = 42,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Outer 5-fold meta-CV L2-regularized logistic stacker on scaled clipped logits."""
    L = clip_logit(P, eps=eps)
    oof_pred = np.empty(len(y), dtype=np.float64)
    fold_params: list[dict[str, Any]] = []
    for f in sorted(np.unique(folds).tolist()):
        tr = folds != f
        va = folds == f
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(L[tr])
        X_va = scaler.transform(L[va])
        clf = LogisticRegression(C=float(c_value), solver="lbfgs", max_iter=1000, random_state=seed)
        clf.fit(X_tr, y[tr])
        oof_pred[va] = np.clip(clf.predict_proba(X_va)[:, 1], eps, 1.0 - eps)
        fold_params.append({
            "fold": int(f),
            "coef": [round(float(x), 8) for x in clf.coef_[0]],
            "intercept": round(float(clf.intercept_[0]), 8),
            "scaler_mean": [round(float(x), 8) for x in scaler.mean_],
            "scaler_scale": [round(float(x), 8) for x in scaler.scale_],
        })
    return oof_pred, fold_params


def compute_diversity_report(df: pd.DataFrame, model_cols: list[str], benchmark: str, eps: float = 1e-6) -> dict[str, Any]:
    P = df[model_cols].to_numpy(dtype=np.float64)
    y = df["target"].to_numpy(dtype=np.float64)
    L = clip_logit(P, eps=eps)
    R = y[:, None] - P
    mid_mask = (df[benchmark].to_numpy(dtype=np.float64) >= 0.15) & (df[benchmark].to_numpy(dtype=np.float64) <= 0.85)
    b_idx = model_cols.index(benchmark)

    def _mat(M: np.ndarray) -> dict[str, dict[str, float]]:
        corr = np.corrcoef(M, rowvar=False)
        return {m1: {m2: round(float(corr[i, j]), 6) for j, m2 in enumerate(model_cols)} for i, m1 in enumerate(model_cols)}

    spear = {}
    for i, m1 in enumerate(model_cols):
        spear[m1] = {}
        for j, m2 in enumerate(model_cols):
            val = 1.0 if i == j else float(spearmanr(P[:, i], P[:, j]).statistic)
            spear[m1][m2] = round(val, 6)

    mid_abs_logit_diff = {
        m: round(float(np.mean(np.abs(L[mid_mask, i] - L[mid_mask, b_idx]))), 6)
        for i, m in enumerate(model_cols)
    }
    return {
        "pearson_prob": _mat(P),
        "spearman_prob": spear,
        "pearson_logit": _mat(L),
        "pearson_residual_y_minus_p": _mat(R),
        "mid_band_n_rows": int(mid_mask.sum()),
        "mid_band_mean_abs_logit_diff_vs_benchmark": mid_abs_logit_diff,
    }


def _bootstrap_indices_pool(n: int, B: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [rng.integers(0, n, size=n, dtype=np.int32) for _ in range(B)]


def _precompute_auc_groups(scores: np.ndarray) -> tuple[np.ndarray, int]:
    """Precompute unique sorted score group IDs for exact tie-aware weighted AUROC."""
    uniq, inv = np.unique(np.asarray(scores, dtype=np.float64), return_inverse=True)
    return inv.astype(np.int32, copy=False), int(len(uniq))


def _weighted_auc_from_groups(inv: np.ndarray, n_groups: int, w1: np.ndarray, w0: np.ndarray, denom: float) -> float:
    """Exact tie-aware Mann-Whitney AUROC identical to sklearn roc_auc_score(y[idx], s[idx])."""
    p_cnt = np.bincount(inv, weights=w1, minlength=n_groups)
    n_cnt = np.bincount(inv, weights=w0, minlength=n_groups)
    cum_n = np.cumsum(n_cnt)
    return float(np.sum(p_cnt * (cum_n - 0.5 * n_cnt)) / denom)


def paired_bootstrap_shared(
    y: np.ndarray,
    ref_probs: np.ndarray,
    cand_map: dict[str, np.ndarray],
    B: int = 500,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Shared-index paired bootstrap 95% CIs for delta AUROC over exact resamples."""
    rng = np.random.default_rng(seed)
    n = len(y)
    y_i = np.asarray(y, dtype=np.int8)
    names = list(cand_map.keys())
    deltas = {name: np.empty(B, dtype=np.float64) for name in names}
    point_ref = float(roc_auc_score(y_i, ref_probs))
    point_deltas = {name: float(roc_auc_score(y_i, cand_map[name])) - point_ref for name in names}

    ref_inv, ref_m = _precompute_auc_groups(ref_probs)
    cand_groups = {name: _precompute_auc_groups(cand_map[name]) for name in names}
    y_f = y_i.astype(np.float64)

    for b in range(B):
        idx = rng.integers(0, n, size=n)
        w = np.bincount(idx, minlength=n).astype(np.float64)
        w1 = w * y_f
        w0 = w - w1
        total_p = float(w1.sum())
        total_n = float(n - total_p)
        denom = total_p * total_n
        ref_b = _weighted_auc_from_groups(ref_inv, ref_m, w1, w0, denom)
        for name in names:
            c_inv, c_m = cand_groups[name]
            deltas[name][b] = _weighted_auc_from_groups(c_inv, c_m, w1, w0, denom) - ref_b

    out: dict[str, dict[str, float]] = {}
    for name in names:
        lo, hi = np.quantile(deltas[name], [0.025, 0.975])
        out[name] = {
            "delta_auc": round(point_deltas[name], 8),
            "ci95_low": round(float(lo), 8),
            "ci95_high": round(float(hi), 8),
        }
    return out


def paired_bootstrap_multi_ref(
    y: np.ndarray,
    ref_map: dict[str, np.ndarray],
    cand_map: dict[str, np.ndarray],
    B: int = 500,
    seed: int = 42,
) -> dict[str, dict[str, dict[str, float]]]:
    """Compute exact shared-index paired bootstrap CIs against multiple refs in one pass."""
    rng = np.random.default_rng(seed)
    n = len(y)
    y_i = np.asarray(y, dtype=np.int8)
    y_f = y_i.astype(np.float64)
    ref_names = list(ref_map.keys())
    cand_names = list(cand_map.keys())

    point_refs = {rn: float(roc_auc_score(y_i, ref_map[rn])) for rn in ref_names}
    point_cands = {cn: float(roc_auc_score(y_i, cand_map[cn])) for cn in cand_names}
    deltas = {rn: {cn: np.empty(B, dtype=np.float64) for cn in cand_names} for rn in ref_names}

    ref_groups = {rn: _precompute_auc_groups(ref_map[rn]) for rn in ref_names}
    cand_groups = {cn: _precompute_auc_groups(cand_map[cn]) for cn in cand_names}

    for b in range(B):
        idx = rng.integers(0, n, size=n)
        w = np.bincount(idx, minlength=n).astype(np.float64)
        w1 = w * y_f
        w0 = w - w1
        total_p = float(w1.sum())
        denom = total_p * float(n - total_p)
        r_aucs = {rn: _weighted_auc_from_groups(*ref_groups[rn], w1, w0, denom) for rn in ref_names}
        for cn in cand_names:
            c_auc = _weighted_auc_from_groups(*cand_groups[cn], w1, w0, denom)
            for rn in ref_names:
                deltas[rn][cn][b] = c_auc - r_aucs[rn]

    out: dict[str, dict[str, dict[str, float]]] = {}
    for rn in ref_names:
        out[rn] = {}
        for cn in cand_names:
            lo, hi = np.quantile(deltas[rn][cn], [0.025, 0.975])
            out[rn][cn] = {
                "delta_auc": round(point_cands[cn] - point_refs[rn], 8),
                "ci95_low": round(float(lo), 8),
                "ci95_high": round(float(hi), 8),
            }
    return out


def evaluate_promotion(
    cand_metrics: dict[str, Any],
    ref_metrics: dict[str, Any],
    ci: dict[str, float],
    promo_cfg: dict[str, float],
    is_rank: bool,
) -> dict[str, Any]:
    d_auc = float(ci["delta_auc"])
    lo = float(ci["ci95_low"])
    if is_rank:
        disc_win = (d_auc >= float(promo_cfg["disc_min_delta_auc"])) and (lo > 0.0)
        return {
            "discrimination_win": bool(disc_win),
            "calibration_win": False,
            "qualifies": bool(disc_win),
            "note": "E3 rank blend cannot trigger calibration win.",
        }
    d_ll = float(cand_metrics["log_loss"]) - float(ref_metrics["log_loss"])
    d_br = float(cand_metrics["brier"]) - float(ref_metrics["brier"])
    abs_cd = abs(float(cand_metrics["calib_diff"]))
    disc_win = (
        d_auc >= float(promo_cfg["disc_min_delta_auc"])
        and lo > 0.0
        and d_ll <= float(promo_cfg["disc_max_delta_ll"])
        and abs_cd <= float(promo_cfg["disc_max_abs_calib_diff"])
    )
    calib_win = (
        lo >= float(promo_cfg["calib_min_ci95_low"])
        and d_ll <= float(promo_cfg["calib_max_delta_ll"])
        and d_br <= float(promo_cfg["calib_max_delta_brier"])
    )
    return {
        "delta_log_loss": round(d_ll, 8),
        "delta_brier": round(d_br, 8),
        "discrimination_win": bool(disc_win),
        "calibration_win": bool(calib_win),
        "qualifies": bool(disc_win or calib_win),
    }


def _write_markdown_report(out_path: Path, summary: dict[str, Any]) -> None:
    bench = summary["benchmark_metrics"]
    lines = [
        "# Phase 9 Ensemble Development Results (`DEC-023`, Local CPU-Only)",
        "",
        f"- **Generated:** `{summary['generated_at']}` | **Runtime:** `{summary['runtime_sec']:.2f}s` | **Peak RSS:** `{summary['peak_rss_mb']:.2f} MB` | **Compute:** Local CPU (`4` threads, `$0`, `0` Kaggle jobs)",
        f"- **Methodological Caveat:** All meta-CV scores below are **`nested-weight development estimates`** — base-model OOF predictions share training-fold dependencies. True pristine confirmation remains reserved strictly for the locked `63,000`-row holdout in Phase 10.",
        f"- **Benchmark (`catboost_f05`, untuned Phase 7):** Pooled 5-Fold AUROC **`{bench['pooled_oof_auc']:.8f}`**, Mean `{bench['mean_fold_auc']:.6f} ± {bench['sd_fold_auc']:.6f}`, LogLoss **`{bench['log_loss']:.8f}`**, Brier **`{bench['brier']:.8f}`**, ECE `{bench['ece_10bin']:.8f}`.",
        f"- **Selected Candidate (PENDING Owner Gate 4 Freeze):** **`{summary['decision']['selected_candidate']}`** (`fallback_used={summary['decision']['fallback_to_single_catboost']}`)",
        "",
        "---",
        "",
        "## 1. Ensemble Candidates (Outer 5-Fold Meta-CV Development Estimates)",
        "",
        "| Candidate | Family | Space | Pooled AUROC | Δ vs `catboost_f05` (CI95 if finalist) | LogLoss | Brier | Mean Pred (`Δ`) | ECE | Mean Weights / Config | Qualifies? |",
        "|---|---|---|---:|---|---:|---:|---:|---:|---|:---:|",
    ]
    for name, c in summary["candidates"].items():
        m = c["metrics"]
        ci_cb = summary["bootstrap_vs_catboost_f05"].get(name)
        d_raw = m["pooled_oof_auc"] - bench["pooled_oof_auc"]
        d_str = f"`{d_raw:+.8f}`"
        if ci_cb is not None:
            d_str = f"**`{ci_cb['delta_auc']:+.8f}`** `[{ci_cb['ci95_low']:+.8f}, {ci_cb['ci95_high']:+.8f}]`"
        ll_s = f"`{m['log_loss']:.8f}`" if m["log_loss"] is not None else "*(rank)*"
        br_s = f"`{m['brier']:.8f}`" if m["brier"] is not None else "*(rank)*"
        mp_s = f"`{m['mean_pred']:.6f}` (`{m['calib_diff']:+.6f}`)" if m["mean_pred"] is not None else "*(rank)*"
        ece_s = f"`{m['ece_10bin']:.6f}`" if m["ece_10bin"] is not None else "*(rank)*"
        q_info = summary["promotion_checks"].get(name)
        q_s = f"**`{q_info['qualifies']}`**" if q_info is not None else "—"
        w_s = c.get("mean_weights_str", "")
        lines.append(f"| `{name}` | `{c['family']}` | `{c['space']}` | `{m['pooled_oof_auc']:.8f}` | {d_str} | {ll_s} | {br_s} | {mp_s} | {ece_s} | {w_s} | {q_s} |")

    lines += [
        "",
        "## 2. Diversity Summary (Full 5-Fold, `567,000` rows)",
        "",
        "- **Mid-probability band (`0.15 <= p_cb <= 0.85`, `n = " + str(summary["diversity"]["mid_band_n_rows"]) + "`):** mean |logit diff vs `catboost_f05`|:",
    ]
    for m, val in summary["diversity"]["mid_band_mean_abs_logit_diff_vs_benchmark"].items():
        lines.append(f"  - `{m}`: `{val:.6f}`")
    lines += [
        "",
        "## 3. E4 Optional Stacker Decision",
        f"- **E4 executed:** `{summary['e4_executed']}` — {summary['e4_reason']}",
        "",
        "## 4. Phase 11 Test-Prediction Prerequisite",
        "- Phase 7B deferred optional test predictions. Before any competition submission in Phase 11, test predictions must be generated on the exact frozen recipes for all base models inside the winning Phase 9 recipe.",
        "",
        "## 5. Stop Gate",
        "- Candidate recipe saved to `outputs/reports/phase09_candidate_recipe.json` (**NOT frozen yet**). Stop before Owner Gate 4.",
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")


def run_phase9(project_root: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    proc = psutil.Process()
    df, hashes = load_and_verify_inputs(project_root, cfg)

    model_cols = list(cfg["base_models"])
    bench_name = str(cfg["benchmark_model"])
    ref2_name = str(cfg["secondary_ref_model"])
    eps = float(cfg["logit_eps"])
    seed = int(cfg["seed"])

    y = df["target"].to_numpy(dtype=np.int8)
    folds = df["fold"].to_numpy(dtype=np.int8)
    bench_probs = df[bench_name].to_numpy(dtype=np.float64)
    ref2_probs = df[ref2_name].to_numpy(dtype=np.float64)

    bench_metrics = summarize_prob_predictions(y, bench_probs, folds)
    diversity = compute_diversity_report(df, model_cols, bench_name, eps=eps)

    oof_out = df[["id", "fold", "target", *model_cols]].copy()
    candidates: dict[str, dict[str, Any]] = {}

    def _register(name: str, family: str, space: str, preds: np.ndarray, is_rank: bool, extra: dict[str, Any]) -> None:
        oof_out[name] = preds
        metrics = summarize_rank_predictions(y, preds, folds) if is_rank else summarize_prob_predictions(y, preds, folds)
        candidates[name] = {"family": family, "space": space, "is_rank": is_rank, "metrics": metrics, **extra}

    # E0 — Equal-weight probability references
    for sub_name, cols in cfg["subsets"].items():
        P_sub = df[cols].to_numpy(dtype=np.float64)
        p_eq = np.mean(P_sub, axis=1)
        w_str = ", ".join(f"{1.0/len(cols):.3f}" for _ in cols)
        _register(f"e0_eq_prob_{sub_name}", "E0", "prob", p_eq, False, {"models": list(cols), "mean_weights_str": f"`[{w_str}]`"})

    # E1 — Constrained probability blends (outer 5-fold meta-CV)
    for sub_name, cols in cfg["subsets"].items():
        P_sub = df[cols].to_numpy(dtype=np.float64)
        for lam in cfg["anchor_lambdas"]:
            preds, fweights = run_meta_cv_blend(P_sub, y, folds, space="prob", anchor_idx=0, anchor_lambda=float(lam), eps=eps)
            mw = np.mean(np.array(fweights), axis=0)
            w_str = ", ".join(f"{x:.3f}" for x in mw)
            tag = f"e1_prob_{sub_name}_lam{str(lam).replace('.', 'p')}"
            _register(tag, "E1", "prob", preds, False, {
                "models": list(cols),
                "anchor_lambda": float(lam),
                "fold_weights": fweights,
                "mean_weights": [round(float(x), 8) for x in mw],
                "mean_weights_str": f"`[{w_str}]`",
            })

    # E2 — Clipped-logit averaging (equal + constrained outer 5-fold meta-CV)
    for sub_name, cols in cfg["subsets"].items():
        P_sub = df[cols].to_numpy(dtype=np.float64)
        L_sub = clip_logit(P_sub, eps=eps)
        p_eq_l = inv_logit(np.mean(L_sub, axis=1))
        w_eq = ", ".join(f"{1.0/len(cols):.3f}" for _ in cols)
        _register(f"e2_eq_logit_{sub_name}", "E2", "logit", p_eq_l, False, {"models": list(cols), "mean_weights_str": f"`[{w_eq}]`"})

        for lam in cfg["anchor_lambdas"]:
            preds, fweights = run_meta_cv_blend(P_sub, y, folds, space="logit", anchor_idx=0, anchor_lambda=float(lam), eps=eps)
            mw = np.mean(np.array(fweights), axis=0)
            w_str = ", ".join(f"{x:.3f}" for x in mw)
            tag = f"e2_logit_{sub_name}_lam{str(lam).replace('.', 'p')}"
            _register(tag, "E2", "logit", preds, False, {
                "models": list(cols),
                "anchor_lambda": float(lam),
                "fold_weights": fweights,
                "mean_weights": [round(float(x), 8) for x in mw],
                "mean_weights_str": f"`[{w_str}]`",
            })

    # E3 — Per-fold percentile-rank averaging (AUROC-only, fixed anchor weights)
    rank_cols = {m: per_fold_percentile_ranks(df[m].to_numpy(dtype=np.float64), folds) for m in model_cols}
    for w_cb in cfg["e3_cb_weights"]:
        wc = float(w_cb)
        rem = 1.0 - wc
        p_r2 = wc * rank_cols["catboost_f05"] + rem * rank_cols["lgbm_f05"]
        _register(f"e3_rank_cb_lgbm_w{int(round(wc*100))}", "E3", "rank", p_r2, True, {
            "models": ["catboost_f05", "lgbm_f05"],
            "mean_weights": [wc, round(rem, 6)],
            "mean_weights_str": f"`[{wc:.2f}, {rem:.2f}]`",
        })
        p_r3 = wc * rank_cols["catboost_f05"] + (0.5 * rem) * rank_cols["lgbm_f05"] + (0.5 * rem) * rank_cols["enhanced_logreg_f05"]
        _register(f"e3_rank_cb_lgbm_lr_w{int(round(wc*100))}", "E3", "rank", p_r3, True, {
            "models": ["catboost_f05", "lgbm_f05", "enhanced_logreg_f05"],
            "mean_weights": [wc, round(0.5 * rem, 6), round(0.5 * rem, 6)],
            "mean_weights_str": f"`[{wc:.2f}, {0.5*rem:.2f}, {0.5*rem:.2f}]`",
        })

    # Check if E1/E2 reveal headroom over benchmark to trigger optional E4 stacker
    e12_best_auc = max(v["metrics"]["pooled_oof_auc"] for v in candidates.values() if v["family"] in {"E1", "E2"})
    e12_best_ll = min(v["metrics"]["log_loss"] for v in candidates.values() if v["family"] in {"E1", "E2"})
    e4_triggered = (e12_best_auc > bench_metrics["pooled_oof_auc"]) or (e12_best_ll < bench_metrics["log_loss"])
    e4_reason = (
        f"Triggered: best E1/E2 AUC={e12_best_auc:.8f} (bench {bench_metrics['pooled_oof_auc']:.8f}), "
        f"best E1/E2 LL={e12_best_ll:.8f} (bench {bench_metrics['log_loss']:.8f})."
        if e4_triggered
        else f"Skipped: no E1/E2 beat benchmark AUC={bench_metrics['pooled_oof_auc']:.8f} or LL={bench_metrics['log_loss']:.8f}."
    )
    if e4_triggered:
        P_all = df[model_cols].to_numpy(dtype=np.float64)
        for c_val in cfg["e4_c_values"]:
            preds, fparams = run_meta_cv_stacker(P_all, y, folds, c_value=float(c_val), eps=eps, seed=seed)
            tag = f"e4_stack_logit_C{str(c_val).replace('.', 'p')}"
            _register(tag, "E4", "stack_logit", preds, False, {
                "models": model_cols,
                "C": float(c_val),
                "fold_params": fparams,
                "mean_weights_str": f"`C={c_val}` (scaled logits)",
            })

    # Select top finalists (best by AUROC from each family + best prob/logit by LogLoss) for shared B=500 paired bootstrap
    finalist_names: list[str] = []
    for fam in ("E0", "E1", "E2", "E3", "E4"):
        fam_items = [(k, v) for k, v in candidates.items() if v["family"] == fam]
        if not fam_items:
            continue
        best_auc_name = max(fam_items, key=lambda kv: kv[1]["metrics"]["pooled_oof_auc"])[0]
        if best_auc_name not in finalist_names:
            finalist_names.append(best_auc_name)
        if fam in {"E1", "E2", "E4"}:
            best_ll_name = min(fam_items, key=lambda kv: kv[1]["metrics"]["log_loss"])[0]
            if best_ll_name not in finalist_names:
                finalist_names.append(best_ll_name)

    cand_map = {n: oof_out[n].to_numpy(dtype=np.float64) for n in finalist_names}
    B = int(cfg["bootstrap_resamples"])
    b_seed = int(cfg["bootstrap_seed"])
    boot_all = paired_bootstrap_multi_ref(
        y,
        {bench_name: bench_probs, ref2_name: ref2_probs},
        cand_map,
        B=B,
        seed=b_seed,
    )
    boot_cb = boot_all[bench_name]
    boot_lgbm = boot_all[ref2_name]

    promo_cfg = dict(cfg["promotion"])
    promo_checks: dict[str, dict[str, Any]] = {}
    for n in finalist_names:
        promo_checks[n] = evaluate_promotion(
            candidates[n]["metrics"], bench_metrics, boot_cb[n], promo_cfg, is_rank=bool(candidates[n]["is_rank"])
        )

    qualifying = [n for n, res in promo_checks.items() if res["qualifies"]]
    if not qualifying:
        selected = f"fallback_single_{bench_name}"
        fallback_used = True
    else:
        # Rank qualifying by AUROC desc, applying parsimony tie-breaker within 0.000005
        top_auc = max(candidates[n]["metrics"]["pooled_oof_auc"] for n in qualifying)
        close = [n for n in qualifying if top_auc - candidates[n]["metrics"]["pooled_oof_auc"] <= float(promo_cfg["parsimony_tie_auc"])]
        fam_order = {"E0": 0, "E1": 1, "E2": 2, "E3": 3, "E4": 4}
        close.sort(key=lambda n: (len(candidates[n]["models"]), fam_order.get(candidates[n]["family"], 9), -candidates[n]["metrics"]["pooled_oof_auc"]))
        selected = close[0]
        fallback_used = False

    # Persist artifacts
    oof_out_path = project_root / cfg["outputs"]["oof_parquet"]
    oof_out_path.parent.mkdir(parents=True, exist_ok=True)
    oof_out.to_parquet(oof_out_path, index=False)

    runtime_sec = round(time.perf_counter() - t0, 3)
    peak_rss_mb = round(proc.memory_info().rss / (1024 * 1024), 2)
    generated_at = utc_now_iso()

    summary = {
        "generated_at": generated_at,
        "decision_ref": "DEC-023",
        "validation_label": "nested-weight development estimates (shared base-model training dependencies; NOT pristine independent validation)",
        "input_hashes": hashes,
        "seed": seed,
        "bootstrap_resamples": B,
        "bootstrap_seed": b_seed,
        "runtime_sec": runtime_sec,
        "peak_rss_mb": peak_rss_mb,
        "benchmark_model": bench_name,
        "benchmark_metrics": bench_metrics,
        "diversity": diversity,
        "e4_executed": bool(e4_triggered),
        "e4_reason": e4_reason,
        "finalists_bootstrapped": finalist_names,
        "bootstrap_vs_catboost_f05": boot_cb,
        "bootstrap_vs_lgbm_f05": boot_lgbm,
        "promotion_checks": promo_checks,
        "candidates": candidates,
        "decision": {
            "qualifying_candidates": qualifying,
            "selected_candidate": selected,
            "fallback_to_single_catboost": fallback_used,
            "status": "candidate_pending_owner_gate4_freeze",
        },
        "oof_output_path": str(cfg["outputs"]["oof_parquet"]),
        "oof_output_sha256": sha256_file(oof_out_path),
    }

    summary_path = project_root / cfg["outputs"]["summary_json"]
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Candidate recipe (NOT frozen yet — pending Owner Gate 4!)
    recipe = {
        "status": "CANDIDATE_PENDING_OWNER_GATE4_FREEZE",
        "frozen": False,
        "generated_at": generated_at,
        "selected_candidate": selected,
        "fallback_to_single_catboost": fallback_used,
        "input_hashes": hashes,
        "benchmark_model": bench_name,
        "benchmark_pooled_5fold_auc": bench_metrics["pooled_oof_auc"],
        "recipe_details": (
            {"family": "single", "models": [bench_name], "weights": [1.0], "transform": "identity"}
            if fallback_used
            else {
                "family": candidates[selected]["family"],
                "space": candidates[selected]["space"],
                "models": candidates[selected]["models"],
                "mean_weights": candidates[selected].get("mean_weights"),
                "fold_weights": candidates[selected].get("fold_weights"),
                "C": candidates[selected].get("C"),
                "fold_params": candidates[selected].get("fold_params"),
                "logit_eps": eps if candidates[selected]["space"] in {"logit", "stack_logit"} else None,
                "metrics": candidates[selected]["metrics"],
                "bootstrap_vs_catboost_f05": boot_cb[selected],
                "promotion_check": promo_checks[selected],
                "rank_inference_rule": "frozen_dev_cdf_interpolation" if candidates[selected]["is_rank"] else None,
            }
        ),
        "phase11_test_prediction_prerequisite": "Phase 7B deferred test predictions; generate test predictions strictly for participating models before any submission.",
    }
    recipe_path = project_root / cfg["outputs"]["candidate_recipe_json"]
    recipe_path.write_text(json.dumps(recipe, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    _write_markdown_report(project_root / cfg["outputs"]["results_md"], summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 9 local CPU-only OOF ensemble runner.")
    parser.add_argument("--config", type=str, default="configs/phase09_ensemble.yaml")
    parser.add_argument("--project-root", type=str, default=str(Path(__file__).resolve().parents[2]))
    args = parser.parse_args()
    root = Path(args.project_root).resolve()
    cfg = load_yaml_config(root / args.config if not Path(args.config).is_absolute() else Path(args.config))
    summary = run_phase9(root, cfg)
    print(json.dumps({
        "status": "complete",
        "runtime_sec": summary["runtime_sec"],
        "peak_rss_mb": summary["peak_rss_mb"],
        "selected_candidate": summary["decision"]["selected_candidate"],
        "fallback_to_single_catboost": summary["decision"]["fallback_to_single_catboost"],
        "e4_executed": summary["e4_executed"],
        "oof_output_sha256": summary["oof_output_sha256"],
    }, indent=2))


if __name__ == "__main__":
    main()
