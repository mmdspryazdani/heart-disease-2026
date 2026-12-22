"""Phase 11 final untuned CatBoost F05 full-data refit and submission audit (DEC-028).

Recreates 5 stratified folds across all 630,000 labeled rows (`seed=42`) strictly for final
unscored refit using the exact original untuned Phase 7 `catboost_f05` recipe:
- Raw 13 predictors + F05 inner 5-fold smoothed target encoding (52 features total).
- Per-fold inner 10% stratified early stopping (`random_state = 42 + fold`).
- CatBoostClassifier(iterations=3000, learning_rate=0.05, depth=6, l2_leaf_reg=3.0,
  eval_metric="AUC", early_stopping_rounds=50, use_best_model=True,
  random_seed=42+fold, thread_count=4, verbose=0, allow_writing_files=False).
- Arithmetic mean of positive-class (Presence=1) test probabilities across all 5 folds.

Preserves frozen E3, original split manifest, DEC-026/DEC-027 ledgers, and Phase 10 results
untouched. Claims NO new independent score. Never prints row data or individual predictions.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import numpy as np
import pandas as pd
import psutil
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from heart_disease_2026.config import load_yaml_config, sha256_file
from heart_disease_2026.features import (
    ALL_RAW_FEATURES,
    CATEGORICAL_COLS,
    NUMERIC_COLS,
    Phase5FeaturePipeline,
    load_feature_config,
)
from heart_disease_2026.logging_utils import utc_now_iso

TRACKED_PACKAGES = ("catboost", "lightgbm", "numpy", "pandas", "psutil", "pyarrow", "scikit-learn", "scipy", "matplotlib")

# Reference remote Kaggle Phase 5B/7 runtime versions for drift reporting
REMOTE_PHASE5B_7_VERSIONS: dict[str, str] = {
    "catboost": "1.2.10",
    "lightgbm": "4.6.0",
    "numpy": "2.1.3",
    "pandas": "2.3.3",
    "psutil": "5.9.5",
    "pyarrow": "23.0.1",
    "scikit-learn": "1.6.1",
    "xgboost": "3.4.1",
}


class Phase11Error(RuntimeError):
    """Raised when Phase 11 integrity, config, or submission validation fails."""


def _collect_runtime_versions() -> dict[str, str]:
    versions: dict[str, str] = {"python": platform.python_version()}
    for pkg in TRACKED_PACKAGES:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "MISSING"
    try:
        versions["xgboost"] = importlib.metadata.version("xgboost")
    except importlib.metadata.PackageNotFoundError:
        versions["xgboost"] = "MISSING"
    return versions


def _compare_versions(actual: dict[str, str], reference: dict[str, str]) -> dict[str, dict[str, str]]:
    drift: dict[str, dict[str, str]] = {}
    for pkg, ref_v in reference.items():
        act_v = actual.get(pkg, "MISSING")
        if act_v != ref_v:
            drift[pkg] = {"actual": act_v, "reference": ref_v}
    return drift


def _git_info(project_root: Path, git_exe: str | None) -> tuple[str | None, bool | None]:
    exe = git_exe or "git"
    if git_exe and not Path(git_exe).exists():
        exe = "git"
    try:
        head = subprocess.check_output(
            [exe, "rev-parse", "HEAD"], cwd=str(project_root), text=True, stderr=subprocess.DEVNULL
        ).strip()
        status = subprocess.check_output(
            [exe, "status", "--porcelain"], cwd=str(project_root), text=True, stderr=subprocess.DEVNULL
        ).strip()
        return head, bool(status)
    except Exception:
        return None, None


def _hash_array_bytes(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest().upper()


def _write_json_atomic(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _write_csv_atomic(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _write_parquet_atomic(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def _map_target(series: pd.Series, target_map: dict[str, int]) -> np.ndarray:
    if series.isna().any():
        raise Phase11Error("Null target values detected in training dataset.")
    if pd.api.types.is_numeric_dtype(series):
        vals = series.to_numpy(dtype=np.int8)
        uniq = set(np.unique(vals).tolist())
        if uniq != {0, 1}:
            raise Phase11Error(f"Expected binary target values {{0, 1}}, got {sorted(uniq)}.")
        return vals
    observed = set(series.unique().tolist())
    if observed != set(target_map.keys()):
        raise Phase11Error(f"Unexpected target labels: {sorted(map(str, observed))} vs {sorted(target_map.keys())}.")
    return series.map(target_map).to_numpy(dtype=np.int8)


def _enforce_governance_locks(cfg: dict[str, Any]) -> None:
    if cfg.get("external_data_allowed") is not False:
        raise Phase11Error("Governance violation: external_data_allowed must be false (DEC-012/DEC-028).")
    if cfg.get("synthetic_only") is not True:
        raise Phase11Error("Governance violation: synthetic_only must be true.")
    if cfg.get("tuning_allowed") is not False:
        raise Phase11Error("Governance violation: tuning_allowed must be false (DEC-028).")
    if cfg.get("holdout_reevaluation_allowed") is not False:
        raise Phase11Error("Governance violation: holdout_reevaluation_allowed must be false (DEC-028).")
    if cfg.get("kaggle_jobs_allowed") is not False:
        raise Phase11Error("Governance violation: kaggle_jobs_allowed must be false (DEC-028).")
    if cfg.get("upload_or_submit_allowed") is not False:
        raise Phase11Error("Governance violation: upload_or_submit_allowed must be false (DEC-028).")


def audit_submission_csv(
    submission_path: Path,
    sample_submission_path: Path,
    *,
    id_col: str = "id",
    target_col: str = "Heart Disease",
    expected_rows: int = 270000,
    positive_class_label: str = "Presence",
    positive_class_index: int = 1,
) -> dict[str, Any]:
    """Strictly validate submission CSV against sample_submission.csv with aggregate stats only."""
    if not submission_path.exists():
        raise Phase11Error(f"Submission file missing: {submission_path}")
    if not sample_submission_path.exists():
        raise Phase11Error(f"Sample submission file missing: {sample_submission_path}")

    # Check raw header directly to catch accidental index column (e.g., ',id,Heart Disease' or 'Unnamed: 0')
    with submission_path.open("r", encoding="utf-8") as fh:
        raw_header = fh.readline().rstrip("\r\n")
    with sample_submission_path.open("r", encoding="utf-8") as fh:
        sample_raw_header = fh.readline().rstrip("\r\n")
    if raw_header != sample_raw_header:
        raise Phase11Error(
            f"Raw CSV header mismatch: submission={raw_header!r} vs sample={sample_raw_header!r}."
        )

    sub = pd.read_csv(submission_path)
    sample = pd.read_csv(sample_submission_path)

    if any(str(c).startswith("Unnamed:") for c in sub.columns):
        raise Phase11Error(f"Accidental index column detected in submission: {list(sub.columns)}.")
    if list(sub.columns) != list(sample.columns):
        raise Phase11Error(f"Submission columns {list(sub.columns)} != sample columns {list(sample.columns)}.")
    if len(sub) != expected_rows:
        raise Phase11Error(f"Submission row count {len(sub)} != expected {expected_rows}.")
    if len(sub) != len(sample):
        raise Phase11Error(f"Submission row count {len(sub)} != sample row count {len(sample)}.")

    if sub[id_col].isna().any() or sub[id_col].duplicated().any():
        raise Phase11Error("Submission contains null or duplicate IDs.")
    if not np.array_equal(sub[id_col].to_numpy(dtype=np.int64), sample[id_col].to_numpy(dtype=np.int64)):
        raise Phase11Error("Submission IDs or ID order do not exactly match sample_submission.csv.")

    raw_preds = sub[target_col]
    if raw_preds.isna().any():
        raise Phase11Error("Submission contains missing/NaN prediction values.")
    if not pd.api.types.is_numeric_dtype(raw_preds):
        raise Phase11Error(f"Submission prediction column must be numeric, got {raw_preds.dtype}.")

    probs = raw_preds.to_numpy(dtype=np.float64)
    if not np.isfinite(probs).all():
        raise Phase11Error("Submission contains NaN or Inf prediction values.")
    if (probs < 0.0).any() or (probs > 1.0).any():
        raise Phase11Error(
            f"Submission probabilities out of [0, 1]: min={float(probs.min())}, max={float(probs.max())}."
        )

    quantiles = np.quantile(probs, [0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0])
    # Histogram counts only (10 equal-width bins on [0, 1]) — zero row data
    hist_counts, hist_edges = np.histogram(probs, bins=np.linspace(0.0, 1.0, 11))

    return {
        "valid": True,
        "checked_at_utc": utc_now_iso(),
        "submission_path": str(submission_path),
        "submission_bytes": int(submission_path.stat().st_size),
        "submission_sha256": sha256_file(submission_path),
        "sample_submission_sha256": sha256_file(sample_submission_path),
        "raw_header_exact_match": True,
        "no_index_column": True,
        "columns": list(sub.columns),
        "n_rows": int(len(sub)),
        "expected_rows": int(expected_rows),
        "n_unique_ids": int(sub[id_col].nunique()),
        "id_exact_order_match": True,
        "n_missing": 0,
        "n_nonfinite": 0,
        "in_unit_interval": True,
        "positive_class_label": positive_class_label,
        "positive_class_index": int(positive_class_index),
        "aggregate_stats": {
            "n_unique_scores": int(pd.Series(probs).nunique()),
            "min": round(float(probs.min()), 8),
            "max": round(float(probs.max()), 8),
            "mean": round(float(probs.mean()), 8),
            "std": round(float(probs.std()), 8),
            "q01": round(float(quantiles[1]), 8),
            "q05": round(float(quantiles[2]), 8),
            "q25": round(float(quantiles[3]), 8),
            "q50": round(float(quantiles[4]), 8),
            "q75": round(float(quantiles[5]), 8),
            "q95": round(float(quantiles[6]), 8),
            "q99": round(float(quantiles[7]), 8),
            "hist_10bin_edges": [round(float(x), 2) for x in hist_edges.tolist()],
            "hist_10bin_counts": [int(c) for c in hist_counts.tolist()],
        },
        "row_data_included": False,
    }


def _train_and_predict_final_catboost_f05(
    train_df: pd.DataFrame,
    y_all: np.ndarray,
    test_df: pd.DataFrame,
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, list[dict[str, Any]], dict[str, Any]]:
    """Train 5-fold untuned CatBoost F05 on full labeled data and average test probabilities."""
    id_col = str(cfg["id_col"])
    cv_cfg = cfg["cv"]
    n_splits = int(cv_cfg["n_splits"])
    seed = int(cv_cfg["seed"])
    shuffle = bool(cv_cfg.get("shuffle", True))
    inner_val_frac = float(cv_cfg["inner_val_fraction"])
    es_rounds = int(cv_cfg["early_stopping_rounds"])
    n_jobs = int(cv_cfg["n_jobs"])
    cb_hp = cfg["catboost_params"]
    f05_cfg = cfg["f05_features"]

    X_all = train_df[ALL_RAW_FEATURES].reset_index(drop=True)
    X_test = test_df[ALL_RAW_FEATURES].reset_index(drop=True)
    test_ids = test_df[id_col].to_numpy(dtype=np.int64)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=shuffle, random_state=seed)
    fold_test_preds = np.zeros((len(X_test), n_splits), dtype=np.float64)
    fold_meta: list[dict[str, Any]] = []

    peak_rss_mb = float(psutil.Process().memory_info().rss) / (1024.0 * 1024.0)
    fcfg = load_feature_config({"features": f05_cfg})

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_all, y_all)):
        t_fold0 = time.perf_counter()
        fold_seed = seed + fold

        X_outer_tr = X_all.iloc[tr_idx].reset_index(drop=True)
        y_outer_tr = y_all[tr_idx]

        # Deterministic inner 10% stratified split for early stopping (exact DEC-010 / Phase 7 policy)
        in_tr_idx, in_va_idx = train_test_split(
            np.arange(len(X_outer_tr)),
            test_size=inner_val_frac,
            stratify=y_outer_tr,
            random_state=fold_seed,
        )
        X_in_tr = X_outer_tr.iloc[in_tr_idx].reset_index(drop=True)
        y_in_tr = y_outer_tr[in_tr_idx]
        X_in_va = X_outer_tr.iloc[in_va_idx].reset_index(drop=True)
        y_in_va = y_outer_tr[in_va_idx]

        # Fit F05 strictly on inner training rows; transform inner val & test
        t_fe0 = time.perf_counter()
        pipe = Phase5FeaturePipeline(fcfg)
        fe_in_tr, fe_in_va, fe_test, _ = pipe.fit_transform_fold(
            X_in_tr, y_in_tr, X_in_va, X_test, None, fold_seed=fold_seed
        )
        fe_sec = time.perf_counter() - t_fe0
        f05_cols = [c for c in pipe.feature_cols_ if c.startswith("f05_")]
        if not f05_cols:
            raise Phase11Error(f"Fold {fold}: F05 pipeline produced zero engineered columns.")

        # Cast 8 raw categorical columns identically to phase7b.py & phase10_holdout_eval.py
        for c in CATEGORICAL_COLS:
            fe_in_tr[c] = fe_in_tr[c].fillna(-1).astype("int32")
            fe_in_va[c] = fe_in_va[c].fillna(-1).astype("int32")
            fe_test[c] = fe_test[c].fillna(-1).astype("int32")

        t_m0 = time.perf_counter()
        clf = CatBoostClassifier(
            iterations=int(cb_hp["iterations"]),
            learning_rate=float(cb_hp["learning_rate"]),
            depth=int(cb_hp["depth"]),
            l2_leaf_reg=float(cb_hp["l2_leaf_reg"]),
            eval_metric=str(cb_hp.get("eval_metric", "AUC")),
            early_stopping_rounds=es_rounds,
            random_seed=fold_seed,
            thread_count=n_jobs,
            verbose=0,
            allow_writing_files=False,
        )
        clf.fit(
            fe_in_tr,
            y_in_tr,
            cat_features=CATEGORICAL_COLS,
            eval_set=(fe_in_va, y_in_va),
            use_best_model=bool(cb_hp.get("use_best_model", True)),
        )
        model_sec = time.perf_counter() - t_m0

        best_iter = int(clf.get_best_iteration() + 1)
        in_va_probs = clf.predict_proba(fe_in_va)[:, 1].astype(np.float64)
        in_va_auc = float(roc_auc_score(y_in_va, in_va_probs))
        # Positive-class orientation sanity check (class 1 = Presence)
        pos_mean = float(in_va_probs[y_in_va == 1].mean())
        neg_mean = float(in_va_probs[y_in_va == 0].mean())
        if not (pos_mean > neg_mean):
            raise Phase11Error(
                f"Fold {fold}: positive-class orientation check failed (pos_mean={pos_mean:.6f} <= neg_mean={neg_mean:.6f})."
            )

        test_probs = clf.predict_proba(fe_test)[:, 1].astype(np.float64)
        if not np.isfinite(test_probs).all() or not ((test_probs >= 0.0) & (test_probs <= 1.0)).all():
            raise Phase11Error(f"Fold {fold}: invalid test probabilities detected.")
        fold_test_preds[:, fold] = test_probs

        cur_rss_mb = float(psutil.Process().memory_info().rss) / (1024.0 * 1024.0)
        peak_rss_mb = max(peak_rss_mb, cur_rss_mb)

        meta = {
            "fold": int(fold),
            "fold_seed": int(fold_seed),
            "n_outer_train": int(len(tr_idx)),
            "n_outer_unused_hold_idx": int(len(va_idx)),
            "n_inner_train": int(len(in_tr_idx)),
            "n_inner_val": int(len(in_va_idx)),
            "n_features": int(fe_in_tr.shape[1]),
            "n_f05_features": int(len(f05_cols)),
            "best_iteration": best_iter,
            "inner_val_auc_non_independent_es_diag": round(in_va_auc, 8),
            "inner_val_pos_mean": round(pos_mean, 6),
            "inner_val_neg_mean": round(neg_mean, 6),
            "f05_fit_sec": round(fe_sec, 3),
            "model_fit_predict_sec": round(model_sec, 3),
            "fold_total_sec": round(time.perf_counter() - t_fold0, 3),
            "rss_mb": round(cur_rss_mb, 2),
            "test_probs_mean": round(float(test_probs.mean()), 8),
            "test_probs_std": round(float(test_probs.std()), 8),
            "test_probs_sha256": _hash_array_bytes(test_probs),
        }
        fold_meta.append(meta)
        print(
            f"[Phase11] fold={fold}/{n_splits - 1} best_iter={best_iter} "
            f"inner_val_auc_diag={in_va_auc:.6f} feat={fe_in_tr.shape[1]} "
            f"fe={fe_sec:.1f}s model={model_sec:.1f}s rss={cur_rss_mb:.1f}MB",
            flush=True,
        )

        del X_outer_tr, X_in_tr, X_in_va, fe_in_tr, fe_in_va, fe_test, clf, pipe
        gc.collect()

    mean_probs = fold_test_preds.mean(axis=1).astype(np.float64)
    if not np.isfinite(mean_probs).all() or not ((mean_probs >= 0.0) & (mean_probs <= 1.0)).all():
        raise Phase11Error("Averaged test probabilities contain non-finite or out-of-range values.")

    # Pairwise fold prediction correlation (aggregate stability check)
    corr_mat = np.corrcoef(fold_test_preds.T)
    off_diag = corr_mat[np.triu_indices(n_splits, k=1)]

    pred_data: dict[str, Any] = {id_col: test_ids}
    for fold in range(n_splits):
        pred_data[f"fold_{fold}"] = fold_test_preds[:, fold]
    pred_data["probability"] = mean_probs
    pred_df = pd.DataFrame(pred_data)

    extra = {
        "peak_rss_mb": round(peak_rss_mb, 2),
        "train_prevalence": round(float(y_all.mean()), 8),
        "mean_test_prob_vs_train_prev": round(float(mean_probs.mean() - y_all.mean()), 8),
        "fold_test_corr_min": round(float(off_diag.min()), 8),
        "fold_test_corr_mean": round(float(off_diag.mean()), 8),
        "fold_test_corr_max": round(float(off_diag.max()), 8),
        "fold_test_prob_std_mean": round(float(fold_test_preds.std(axis=1).mean()), 8),
        "fold_test_prob_std_max": round(float(fold_test_preds.std(axis=1).max()), 8),
    }
    return pred_df, fold_meta, extra


def _verify_preserved_artifacts(project_root: Path, cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    preserved: dict[str, dict[str, Any]] = {}
    for key, rel_path in cfg.get("preserved_artifacts", {}).items():
        p = project_root / rel_path
        if not p.exists():
            raise Phase11Error(f"Required preserved artifact missing: {p}")
        preserved[key] = {
            "path": str(rel_path),
            "bytes": int(p.stat().st_size),
            "sha256": sha256_file(p),
        }
    return preserved


def _run_pipeline(project_root: Path, cfg_path: Path, cfg: dict[str, Any], *, is_smoke: bool) -> dict[str, Any]:
    _enforce_governance_locks(cfg)
    t_start = time.perf_counter()
    started_at = utc_now_iso()

    out_cfg = cfg["outputs"]
    sub_path = project_root / out_cfg["final_submission_csv"]
    pred_parquet_path = project_root / out_cfg["test_predictions_parquet"]
    audit_path = project_root / out_cfg["submission_audit_json"]
    manifest_path = project_root / out_cfg["reproducibility_manifest_json"]

    # Fail-closed overwrite protection for real final run
    if not is_smoke:
        for p in (sub_path, pred_parquet_path, audit_path, manifest_path):
            if p.exists():
                raise Phase11Error(f"Refusing to overwrite existing Phase 11 output: {p}")

    inputs = cfg["inputs"]
    train_path = project_root / inputs["train_csv"]
    test_path = project_root / inputs["test_csv"]
    sample_path = project_root / inputs["sample_submission_csv"]

    for p in (train_path, test_path, sample_path):
        if not p.exists():
            raise Phase11Error(f"Input file missing: {p}")

    # Verify raw input SHA-256 locks before parsing (real run)
    train_sha = sha256_file(train_path)
    test_sha = sha256_file(test_path)
    sample_sha = sha256_file(sample_path)
    if not is_smoke:
        if train_sha != str(inputs["train_csv_sha256"]).upper():
            raise Phase11Error(f"train.csv SHA-256 mismatch: {train_sha} != {inputs['train_csv_sha256']}")
        if test_sha != str(inputs["test_csv_sha256"]).upper():
            raise Phase11Error(f"test.csv SHA-256 mismatch: {test_sha} != {inputs['test_csv_sha256']}")
        if sample_sha != str(inputs["sample_submission_sha256"]).upper():
            raise Phase11Error(f"sample_submission.csv SHA-256 mismatch: {sample_sha} != {inputs['sample_submission_sha256']}")

    preserved_before = {} if is_smoke else _verify_preserved_artifacts(project_root, cfg)

    id_col = str(cfg["id_col"])
    target_col = str(cfg["target_col"])
    target_map = dict(cfg["target_map"])

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    sample_df = pd.read_csv(sample_path)

    expected_train_rows = int(inputs["expected_train_rows"])
    expected_test_rows = int(inputs["expected_test_rows"])
    if len(train_df) != expected_train_rows:
        raise Phase11Error(f"Train row count {len(train_df)} != expected {expected_train_rows}.")
    if len(test_df) != expected_test_rows or len(sample_df) != expected_test_rows:
        raise Phase11Error(f"Test/sample row count mismatch vs expected {expected_test_rows}.")

    expected_train_cols = {id_col, target_col, *ALL_RAW_FEATURES}
    if set(train_df.columns) != expected_train_cols:
        raise Phase11Error(f"Unexpected train columns: {sorted(train_df.columns)}")
    expected_test_cols = {id_col, *ALL_RAW_FEATURES}
    if set(test_df.columns) != expected_test_cols:
        raise Phase11Error(f"Unexpected test columns: {sorted(test_df.columns)}")

    if train_df[id_col].isna().any() or train_df[id_col].duplicated().any():
        raise Phase11Error("Train dataset contains null or duplicate IDs.")
    if test_df[id_col].isna().any() or test_df[id_col].duplicated().any():
        raise Phase11Error("Test dataset contains null or duplicate IDs.")
    if not np.array_equal(test_df[id_col].to_numpy(dtype=np.int64), sample_df[id_col].to_numpy(dtype=np.int64)):
        raise Phase11Error("test.csv IDs/order do not match sample_submission.csv.")
    if set(train_df[id_col].astype("int64").tolist()) & set(test_df[id_col].astype("int64").tolist()):
        raise Phase11Error("ID overlap detected between train.csv and test.csv.")

    y_all = _map_target(train_df[target_col], target_map)
    pred_df, fold_meta, extra = _train_and_predict_final_catboost_f05(train_df, y_all, test_df, cfg)

    # Atomic write of test predictions parquet & final submission CSV (no index)
    _write_parquet_atomic(pred_parquet_path, pred_df)
    sub_df = pd.DataFrame({
        id_col: sample_df[id_col].to_numpy(dtype=np.int64),
        target_col: pred_df["probability"].to_numpy(dtype=np.float64),
    })
    _write_csv_atomic(sub_path, sub_df)

    # Strict post-write submission audit against sample_submission.csv
    audit_report = audit_submission_csv(
        sub_path,
        sample_path,
        id_col=id_col,
        target_col=target_col,
        expected_rows=expected_test_rows,
        positive_class_label=str(cfg.get("positive_class_label", "Presence")),
        positive_class_index=int(cfg.get("positive_class_index", 1)),
    )
    _write_json_atomic(audit_path, audit_report)

    # Verify preserved artifacts remain bit-for-bit unchanged after run
    preserved_after = {} if is_smoke else _verify_preserved_artifacts(project_root, cfg)
    if preserved_before != preserved_after:
        raise Phase11Error("Preserved artifact SHA-256 changed during Phase 11 run!")

    runtime_versions = _collect_runtime_versions()
    version_drift = _compare_versions(runtime_versions, REMOTE_PHASE5B_7_VERSIONS)
    git_head, git_dirty = _git_info(project_root, cfg.get("git_exe"))
    completed_at = utc_now_iso()
    total_sec = round(time.perf_counter() - t_start, 3)

    code_hashes: dict[str, str] = {}
    for rel in (
        "src/heart_disease_2026/phase11_final.py",
        "src/heart_disease_2026/features.py",
        "src/heart_disease_2026/config.py",
        "src/heart_disease_2026/submission.py",
    ):
        cp = (Path(__file__).resolve().parents[2] if is_smoke else project_root) / rel
        if cp.exists():
            code_hashes[rel] = sha256_file(cp)

    manifest = {
        "schema_version": "1.0",
        "status": "COMPLETED_SMOKE" if is_smoke else "COMPLETED",
        "run_id": cfg["run_id"],
        "decision_ref": cfg["decision_ref"],
        "model_name": cfg["model_name"],
        "model_selection_rationale": (
            "Original untuned catboost_f05 selected for simplicity and native probability output "
            "after frozen E3 rank ensemble showed no statistically significant holdout gain "
            "(DEC-027: delta=-0.00000917, CI95=[-0.00003310, +0.00001218]). No superiority claim."
        ),
        "independent_score_claimed": False,
        "independent_score_note": (
            "All 630,000 labeled rows participate in this final refit; inner_val AUROCs are "
            "early-stopping diagnostic values only, NOT independent validation or holdout scores."
        ),
        "started_at_utc": started_at,
        "completed_at_utc": completed_at,
        "total_runtime_sec": total_sec,
        "peak_rss_mb": extra["peak_rss_mb"],
        "compute": {
            "location": "local_cpu",
            "n_jobs": int(cfg["cv"]["n_jobs"]),
            "kaggle_jobs": 0,
            "gpu_hours": 0.0,
            "tpu_hours": 0.0,
            "cost_usd": 0.0,
        },
        "git_head": git_head,
        "git_dirty": git_dirty,
        "config_path": str(cfg_path),
        "config_sha256": sha256_file(cfg_path),
        "code_sha256": code_hashes,
        "input_sha256": {
            "train_csv": train_sha,
            "test_csv": test_sha,
            "sample_submission_csv": sample_sha,
        },
        "output_artifacts": {
            "final_submission_csv": {
                "path": str(out_cfg["final_submission_csv"]),
                "bytes": int(sub_path.stat().st_size),
                "sha256": sha256_file(sub_path),
            },
            "test_predictions_parquet": {
                "path": str(out_cfg["test_predictions_parquet"]),
                "bytes": int(pred_parquet_path.stat().st_size),
                "sha256": sha256_file(pred_parquet_path),
            },
            "submission_audit_json": {
                "path": str(out_cfg["submission_audit_json"]),
                "bytes": int(audit_path.stat().st_size),
                "sha256": sha256_file(audit_path),
            },
        },
        "preserved_artifacts_verified_unchanged": preserved_after,
        "dataset_summary": {
            "n_train_rows": int(len(train_df)),
            "n_test_rows": int(len(test_df)),
            "train_positive_prevalence": extra["train_prevalence"],
            "mean_test_prob_vs_train_prev": extra["mean_test_prob_vs_train_prev"],
        },
        "cv_config": dict(cfg["cv"]),
        "f05_features": dict(cfg["f05_features"]),
        "catboost_params": dict(cfg["catboost_params"]),
        "fold_training_meta": fold_meta,
        "fold_prediction_stability": {
            "pairwise_corr_min": extra["fold_test_corr_min"],
            "pairwise_corr_mean": extra["fold_test_corr_mean"],
            "pairwise_corr_max": extra["fold_test_corr_max"],
            "rowwise_std_mean": extra["fold_test_prob_std_mean"],
            "rowwise_std_max": extra["fold_test_prob_std_max"],
        },
        "submission_audit_summary": {
            "valid": audit_report["valid"],
            "n_rows": audit_report["n_rows"],
            "raw_header_exact_match": audit_report["raw_header_exact_match"],
            "id_exact_order_match": audit_report["id_exact_order_match"],
            "no_index_column": audit_report["no_index_column"],
            "aggregate_stats": audit_report["aggregate_stats"],
        },
        "runtime_versions": runtime_versions,
        "version_drift_vs_remote_phase5b_7": version_drift,
        "row_data_included": False,
    }
    _write_json_atomic(manifest_path, manifest)
    return manifest


def _make_synthetic_dataset(n_train: int = 300, n_test: int = 120, seed: int = 2026) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)

    def _gen_features(n: int) -> dict[str, Any]:
        return {
            "Age": rng.integers(30, 80, size=n),
            "Sex": rng.integers(0, 2, size=n),
            "Chest pain type": rng.integers(1, 5, size=n),
            "BP": rng.integers(95, 190, size=n),
            "Cholesterol": rng.integers(130, 380, size=n),
            "FBS over 120": rng.integers(0, 2, size=n),
            "EKG results": rng.integers(0, 3, size=n),
            "Max HR": rng.integers(85, 200, size=n),
            "Exercise angina": rng.integers(0, 2, size=n),
            "ST depression": np.round(rng.uniform(0.0, 4.5, size=n), 1),
            "Slope of ST": rng.integers(1, 4, size=n),
            "Number of vessels fluro": rng.integers(0, 4, size=n),
            "Thallium": rng.choice([3, 6, 7], size=n),
        }

    tr_data = {"id": np.arange(n_train, dtype=np.int64), **_gen_features(n_train)}
    logit = (
        0.04 * (tr_data["Age"] - 55)
        + 0.8 * tr_data["Exercise angina"]
        + 0.6 * tr_data["Number of vessels fluro"]
        + 0.5 * (tr_data["Thallium"] == 7).astype(float)
        + 0.4 * tr_data["ST depression"]
        - 0.03 * (tr_data["Max HR"] - 150)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    y = (rng.uniform(size=n_train) < prob).astype(int)
    tr_data["Heart Disease"] = np.where(y == 1, "Presence", "Absence")
    train_df = pd.DataFrame(tr_data)

    te_ids = np.arange(n_train, n_train + n_test, dtype=np.int64)
    te_data = {"id": te_ids, **_gen_features(n_test)}
    test_df = pd.DataFrame(te_data)
    sample_df = pd.DataFrame({"id": te_ids, "Heart Disease": np.zeros(n_test, dtype=np.float64)})
    return train_df, test_df, sample_df


def run_local_smoke(cfg_path: Path) -> dict[str, Any]:
    """Run an isolated synthetic 5-fold smoke test without touching real data."""
    cfg = load_yaml_config(cfg_path)
    _enforce_governance_locks(cfg)
    with tempfile.TemporaryDirectory(prefix="hd2026_p11_smoke_") as tmpdir:
        root = Path(tmpdir)
        (root / "data" / "raw").mkdir(parents=True)
        train_df, test_df, sample_df = _make_synthetic_dataset(n_train=300, n_test=120, seed=2026)
        train_df.to_csv(root / "data" / "raw" / "train.csv", index=False)
        test_df.to_csv(root / "data" / "raw" / "test.csv", index=False)
        sample_df.to_csv(root / "data" / "raw" / "sample_submission.csv", index=False)

        smoke_cfg = json.loads(json.dumps(cfg))
        smoke_cfg["run_id"] = "phase11_smoke_synthetic"
        smoke_cfg["inputs"]["expected_train_rows"] = len(train_df)
        smoke_cfg["inputs"]["expected_test_rows"] = len(test_df)
        smoke_cfg["catboost_params"]["iterations"] = 40
        smoke_cfg["cv"]["early_stopping_rounds"] = 10
        smoke_cfg["cv"]["n_jobs"] = 2
        smoke_cfg["f05_features"]["f05_target_encoding"]["inner_n_splits"] = 3
        manifest = _run_pipeline(root, cfg_path, smoke_cfg, is_smoke=True)
        return {
            "status": manifest["status"],
            "n_folds": len(manifest["fold_training_meta"]),
            "submission_valid": manifest["submission_audit_summary"]["valid"],
            "n_test_rows": manifest["submission_audit_summary"]["n_rows"],
            "total_runtime_sec": manifest["total_runtime_sec"],
            "peak_rss_mb": manifest["peak_rss_mb"],
            "real_data_touched": False,
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 11 final untuned CatBoost F05 trainer and submission audit.")
    parser.add_argument("--config", default="configs/phase11_final_catboost_f05.yaml", help="YAML config path.")
    parser.add_argument("--project-root", default=".", help="Project root directory.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--local-smoke", action="store_true", help="Run isolated synthetic 5-fold smoke test.")
    mode.add_argument("--run-final", action="store_true", help="Execute full 630k-row Phase 11 refit.")
    args = parser.parse_args(argv)

    project_root = Path(args.project_root).resolve()
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = (project_root / cfg_path).resolve()

    if args.local_smoke:
        summary = run_local_smoke(cfg_path)
        print(json.dumps(summary, indent=2))
        return 0

    cfg = load_yaml_config(cfg_path)
    manifest = _run_pipeline(project_root, cfg_path, cfg, is_smoke=False)
    print(
        json.dumps(
            {
                "status": manifest["status"],
                "run_id": manifest["run_id"],
                "total_runtime_sec": manifest["total_runtime_sec"],
                "peak_rss_mb": manifest["peak_rss_mb"],
                "independent_score_claimed": manifest["independent_score_claimed"],
                "submission_valid": manifest["submission_audit_summary"]["valid"],
                "submission_n_rows": manifest["submission_audit_summary"]["n_rows"],
                "output_artifacts": manifest["output_artifacts"],
                "version_drift_count": len(manifest["version_drift_vs_remote_phase5b_7"]),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
