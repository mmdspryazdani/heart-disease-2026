"""Phase 5B Kaggle CPU Five-Fold Confirmation CV harness (DEC-012, DEC-014).

Evaluates all 4 configurations (`raw_control`, `f05_target_encoding`, `f02_exact_values`,
`f05_plus_f02`) across all 5 frozen development folds (0–4) inside ONE bounded private
free Kaggle CPU job (<=3600s, GPU/TPU/internet off, zero retries, zero external data,
zero holdout access, zero raw uploads).

Reports both full 5-fold (567,000 rows) AND unscreened folds 1–4 (453,600 rows) separately
with paired bootstrap 95% CIs vs raw_control and vs best single block.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from heart_disease_2026.config import load_yaml_config, sha256_canonical_json
from heart_disease_2026.features import ALL_RAW_FEATURES, Phase5FeaturePipeline, load_feature_config
from heart_disease_2026.holdout_guard import load_and_verify_split_manifest, verify_dev_folds_table
from heart_disease_2026.kaggle_runner import push_private_kernel
from heart_disease_2026.phase5_pilot import (
    EXPECTED_TRAIN_SHA256,
    _strip_package_imports,
    encode_dev_folds_payload,
)


def _paired_bootstrap_ci(
    y: np.ndarray,
    preds_a: np.ndarray,
    preds_b: np.ndarray,
    n_boot: int,
    seed: int,
) -> list[float] | None:
    """Fast exact paired bootstrap 95% CI for roc_auc(y, a) - roc_auc(y, b)."""
    from sklearn.metrics import roc_auc_score

    if n_boot <= 0:
        return None
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if yb.min() == yb.max():
            diffs[b] = np.nan
            continue
        diffs[b] = roc_auc_score(yb, preds_a[idx]) - roc_auc_score(yb, preds_b[idx])
    valid = diffs[np.isfinite(diffs)]
    if len(valid) < 10:
        return None
    return [round(float(np.quantile(valid, 0.025)), 6), round(float(np.quantile(valid, 0.975)), 6)]


def run_phase5b_on_dataframe(
    dev_df: pd.DataFrame,
    cfg: dict[str, Any],
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Run all 4 Phase 5B configurations across configured folds (used for local synthetic smoke)."""
    import gc
    import time

    import lightgbm as lgb
    import psutil
    from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
    from sklearn.model_selection import train_test_split

    folds = [int(f) for f in cfg.get("folds", [0, 1, 2, 3, 4])]
    unscreened_folds = [int(f) for f in cfg.get("unscreened_folds", [1, 2, 3, 4])]
    seed = int(cfg.get("seed", 42))
    inner_frac = float(cfg.get("inner_val_fraction", 0.10))
    es_rounds = int(cfg.get("early_stopping_rounds", 50))
    n_jobs = min(int(cfg.get("n_jobs", 4)), 4)
    n_boot = int(cfg.get("bootstrap_resamples", 500))
    params = dict(cfg["lgbm_params"])
    arms = list(cfg["arms"])

    proc = psutil.Process()
    dev_sorted = dev_df.sort_values("id").reset_index(drop=True)
    oof_frame = pd.DataFrame(
        {
            "id": dev_sorted["id"].to_numpy(dtype=np.int64),
            "fold": dev_sorted["fold"].to_numpy(dtype=np.int8),
            "target": dev_sorted["Heart Disease"].to_numpy(dtype=np.int8),
        }
    )
    for arm in arms:
        oof_frame[str(arm["name"])] = np.full(len(oof_frame), np.nan, dtype=np.float64)

    per_arm_folds: dict[str, list[dict[str, Any]]] = {str(a["name"]): [] for a in arms}
    arm_failures: dict[str, list[dict[str, Any]]] = {}

    for f in folds:
        fold_seed = seed + f
        tr_mask = (dev_sorted["fold"] != f).to_numpy()
        va_mask = (dev_sorted["fold"] == f).to_numpy()
        X_tr = dev_sorted.loc[tr_mask, ALL_RAW_FEATURES].reset_index(drop=True)
        y_tr = dev_sorted.loc[tr_mask, "Heart Disease"].to_numpy(dtype=np.int8)
        X_va = dev_sorted.loc[va_mask, ALL_RAW_FEATURES].reset_index(drop=True)
        y_va = dev_sorted.loc[va_mask, "Heart Disease"].to_numpy(dtype=np.int8)

        in_tr_idx, in_va_idx = train_test_split(
            np.arange(len(X_tr)),
            test_size=inner_frac,
            stratify=y_tr,
            random_state=fold_seed,
        )
        X_in_tr, y_in_tr = X_tr.iloc[in_tr_idx], y_tr[in_tr_idx]
        X_in_va, y_in_va = X_tr.iloc[in_va_idx], y_tr[in_va_idx]

        for arm in arms:
            name = str(arm["name"])
            expected_prefixes = list(arm.get("expected_prefixes", []))
            t_arm0 = time.perf_counter()
            try:
                fcfg = load_feature_config({"features": dict(arm.get("features", {}))})
                t_feat0 = time.perf_counter()
                pipe = Phase5FeaturePipeline(fcfg)
                fe_in_tr, fe_in_va, fe_va, _ = pipe.fit_transform_fold(
                    X_in_tr, y_in_tr, X_in_va, X_va, None, fold_seed=fold_seed
                )
                feat_sec = time.perf_counter() - t_feat0
                added = [c for c in pipe.feature_cols_ if c not in ALL_RAW_FEATURES]
                for pfx in expected_prefixes:
                    if not any(c.startswith(pfx) for c in added):
                        raise RuntimeError(f"Arm '{name}' fold {f} missing expected feature prefix '{pfx}'.")
                if not expected_prefixes and len(added) != 0:
                    raise RuntimeError(f"Raw control arm '{name}' unexpectedly added features: {added}")

                t_tr0 = time.perf_counter()
                clf = lgb.LGBMClassifier(
                    n_estimators=int(params["n_estimators"]),
                    learning_rate=float(params["learning_rate"]),
                    num_leaves=int(params["num_leaves"]),
                    subsample=float(params["subsample"]),
                    subsample_freq=int(params["subsample_freq"]),
                    colsample_bytree=float(params["colsample_bytree"]),
                    min_child_samples=int(params["min_child_samples"]),
                    random_state=fold_seed,
                    n_jobs=n_jobs,
                    verbose=-1,
                )
                clf.fit(
                    fe_in_tr,
                    y_in_tr,
                    eval_set=[(fe_in_va, y_in_va)],
                    eval_metric="auc",
                    callbacks=[lgb.early_stopping(es_rounds, verbose=False)],
                )
                best_iter = int(clf.best_iteration_ or clf.n_estimators)
                train_sec = time.perf_counter() - t_tr0

                t_inf0 = time.perf_counter()
                va_probs = clf.predict_proba(fe_va)[:, 1].astype(np.float64)
                infer_sec = time.perf_counter() - t_inf0
                if not np.isfinite(va_probs).all():
                    raise RuntimeError(f"Non-finite validation predictions in '{name}' fold {f}.")

                oof_frame.loc[va_mask, name] = va_probs
                clipped = np.clip(va_probs, 1e-15, 1.0 - 1e-15)
                per_arm_folds[name].append(
                    {
                        "fold": f,
                        "n_val": int(len(y_va)),
                        "n_features": int(len(pipe.feature_cols_)),
                        "n_added_features": int(len(added)),
                        "auc": round(float(roc_auc_score(y_va, va_probs)), 6),
                        "log_loss": round(float(log_loss(y_va, clipped)), 6),
                        "brier_score": round(float(brier_score_loss(y_va, va_probs)), 6),
                        "best_iteration": best_iter,
                        "feature_time_sec": round(feat_sec, 3),
                        "train_time_sec": round(train_sec, 3),
                        "infer_time_sec": round(infer_sec, 3),
                        "total_fold_time_sec": round(time.perf_counter() - t_arm0, 3),
                        "rss_mb": round(proc.memory_info().rss / (1024 * 1024), 2),
                        "val_probs_sha256": hashlib.sha256(va_probs.tobytes()).hexdigest().upper(),
                    }
                )
                del clf, fe_in_tr, fe_in_va, fe_va, pipe
                gc.collect()
            except Exception as exc:
                arm_failures.setdefault(name, []).append(
                    {"fold": f, "error_type": type(exc).__name__, "error": str(exc)}
                )

    def _summarize(slice_folds: list[int], tag: str) -> dict[str, Any]:
        mask = oof_frame["fold"].isin(slice_folds).to_numpy()
        y_s = oof_frame.loc[mask, "target"].to_numpy(dtype=np.int8)
        raw_p = oof_frame.loc[mask, "raw_control"].to_numpy(dtype=np.float64)
        single_names = [str(a["name"]) for a in arms if len(a.get("expected_prefixes", [])) == 1]
        best_single = max(
            (n for n in single_names if np.isfinite(oof_frame.loc[mask, n]).all()),
            key=lambda n: float(roc_auc_score(y_s, oof_frame.loc[mask, n])),
            default=None,
        )
        best_single_p = oof_frame.loc[mask, best_single].to_numpy(dtype=np.float64) if best_single else None
        out: dict[str, Any] = {"tag": tag, "folds": slice_folds, "n_rows": int(mask.sum()), "best_single": best_single, "arms": {}}
        for arm in arms:
            name = str(arm["name"])
            p = oof_frame.loc[mask, name].to_numpy(dtype=np.float64)
            if not np.isfinite(p).all():
                out["arms"][name] = {"status": "incomplete"}
                continue
            f_recs = [r for r in per_arm_folds[name] if r["fold"] in slice_folds]
            aucs = [r["auc"] for r in f_recs]
            pooled_auc = float(roc_auc_score(y_s, p))
            clipped = np.clip(p, 1e-15, 1.0 - 1e-15)
            d_raw = pooled_auc - float(roc_auc_score(y_s, raw_p)) if np.isfinite(raw_p).all() else None
            ci_raw = (
                _paired_bootstrap_ci(y_s, p, raw_p, n_boot=n_boot, seed=seed)
                if name != "raw_control" and np.isfinite(raw_p).all()
                else None
            )
            d_best = (
                pooled_auc - float(roc_auc_score(y_s, best_single_p))
                if best_single_p is not None and name != best_single
                else (0.0 if name == best_single else None)
            )
            ci_best = (
                _paired_bootstrap_ci(y_s, p, best_single_p, n_boot=n_boot, seed=seed + 17)
                if best_single_p is not None and name not in (best_single, "raw_control")
                else None
            )
            out["arms"][name] = {
                "status": "success",
                "fold_aucs": aucs,
                "mean_auc": round(float(np.mean(aucs)), 6),
                "sd_auc": round(float(np.std(aucs, ddof=1)), 6) if len(aucs) > 1 else 0.0,
                "pooled_auc": round(pooled_auc, 6),
                "pooled_log_loss": round(float(log_loss(y_s, clipped)), 6),
                "pooled_brier_score": round(float(brier_score_loss(y_s, p)), 6),
                "delta_vs_raw_control": round(d_raw, 6) if d_raw is not None else None,
                "ci95_vs_raw_control": ci_raw,
                "delta_vs_best_single": round(d_best, 6) if d_best is not None else None,
                "ci95_vs_best_single": ci_best,
                "total_time_sec": round(sum(r["total_fold_time_sec"] for r in f_recs), 3),
                "n_features": f_recs[0]["n_features"] if f_recs else None,
                "n_added_features": f_recs[0]["n_added_features"] if f_recs else None,
            }
        return out

    summary = {
        "full_5fold": _summarize(folds, "full_5fold"),
        "unscreened_folds_1_4": _summarize(unscreened_folds, "unscreened_folds_1_4"),
        "per_arm_folds": per_arm_folds,
        "arm_failures": arm_failures,
        "oof_frame": oof_frame,
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        oof_frame.to_parquet(out_dir / "oof_5fold_phase5b.parquet", index=False)
    return summary


def build_remote_phase5b_script(project_root: Path, cfg: dict[str, Any], git_commit: str) -> str:
    """Generate the self-contained remote Kaggle CPU script embedding dev_folds & features.py verbatim."""
    manifest = load_and_verify_split_manifest(project_root / "outputs/splits/split_manifest.json")
    dev_folds = verify_dev_folds_table(
        project_root / "outputs/splits/dev_folds.parquet",
        project_root / "outputs/splits/split_manifest.json",
    )
    payload_b64, dev_ids_sha, folds_sha = encode_dev_folds_payload(dev_folds)
    features_source = (project_root / "src/heart_disease_2026/features.py").read_text(encoding="utf-8")
    features_standalone = _strip_package_imports(features_source)
    config_sha = sha256_canonical_json(cfg)

    return f'''"""Phase 5B Kaggle CPU Five-Fold Confirmation CV (DEC-012, DEC-014).
Synthetic-only, private, CPU-only (4 threads), internet off, zero external data, zero holdout access.
"""
from __future__ import annotations

import base64
import datetime as dt
import gc
import hashlib
import importlib.metadata
import json
import os
import platform
try:
    import resource
except ImportError:  # pragma: no cover - Windows local preview only
    resource = None
import time
import zlib
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"

import lightgbm as lgb
import numpy as np
import pandas as pd
import psutil
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split

RUN_ID = {cfg["run_id"]!r}
GIT_COMMIT = {git_commit!r}
CONFIG_SHA256 = {config_sha!r}
SPLIT_CHECKSUM = {manifest["combined_split_checksum"]!r}
EXPECTED_DEV_IDS_SHA256 = {dev_ids_sha!r}
EXPECTED_FOLDS_ARR_SHA256 = {folds_sha!r}
EXPECTED_TRAIN_SHA256 = {EXPECTED_TRAIN_SHA256!r}
N_DEV = {int(manifest["n_dev"])}
CV_CFG = json.loads({json.dumps(cfg)!r})
PAYLOAD_B64 = {payload_b64!r}

# --- Embedded verbatim from src/heart_disease_2026/features.py ---
{features_standalone}
# --- End embedded features.py ---


def sha256_stream(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def _paired_bootstrap_ci(y: np.ndarray, a: np.ndarray, b: np.ndarray, n_boot: int, seed: int):
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = np.empty(n_boot, dtype=np.float64)
    # Fast exact rank-based AUC on resamples using scipy-free tie-aware trick via sklearn
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if yb.min() == yb.max():
            diffs[i] = np.nan
            continue
        diffs[i] = roc_auc_score(yb, a[idx]) - roc_auc_score(yb, b[idx])
    valid = diffs[np.isfinite(diffs)]
    if len(valid) < 10:
        return None
    return [round(float(np.quantile(valid, 0.025)), 6), round(float(np.quantile(valid, 0.975)), 6)]


def resolve_comp_dir(slug: str = "playground-series-s6e2") -> Path:
    for cand in (Path("/kaggle/input/competitions") / slug, Path("/kaggle/input") / slug):
        if cand.exists() and cand.is_dir():
            return cand
    for child in Path("/kaggle/input").rglob(slug):
        if child.is_dir():
            return child
    raise FileNotFoundError(f"Competition directory not found for {{slug}}")


def load_verified_dev_df(comp_dir: Path) -> pd.DataFrame:
    # 1. Verify embedded dev_folds (id + fold ONLY; zero holdout IDs/labels)
    raw_bytes = zlib.decompress(base64.b64decode(PAYLOAD_B64.encode("ascii")))
    split_pos = N_DEV * 4
    id_deltas = np.frombuffer(raw_bytes[:split_pos], dtype="<i4")
    ids_arr = np.cumsum(id_deltas.astype("<i8"))
    folds_arr = np.frombuffer(raw_bytes[split_pos:], dtype="<i1")
    if len(ids_arr) != N_DEV or len(folds_arr) != N_DEV:
        raise RuntimeError(f"dev_folds count mismatch: ids={{len(ids_arr)}} folds={{len(folds_arr)}} vs {{N_DEV}}")
    got_ids_sha = hashlib.sha256(ids_arr.tobytes()).hexdigest().upper()
    got_folds_sha = hashlib.sha256(folds_arr.tobytes()).hexdigest().upper()
    if got_ids_sha != EXPECTED_DEV_IDS_SHA256:
        raise RuntimeError(f"dev_ids SHA mismatch: {{got_ids_sha}} vs {{EXPECTED_DEV_IDS_SHA256}}")
    if got_folds_sha != EXPECTED_FOLDS_ARR_SHA256:
        raise RuntimeError(f"folds SHA mismatch: {{got_folds_sha}} vs {{EXPECTED_FOLDS_ARR_SHA256}}")
    folds_df = pd.DataFrame({{"id": ids_arr, "fold": folds_arr}})

    # 2. Verify mounted train.csv SHA-256 BEFORE reading labels
    train_path = comp_dir / "train.csv"
    actual_train_sha = sha256_stream(train_path)
    if actual_train_sha != EXPECTED_TRAIN_SHA256:
        raise RuntimeError(f"train.csv SHA mismatch: {{actual_train_sha}} vs {{EXPECTED_TRAIN_SHA256}}")

    # 3. Two-pass ID-first fail-closed load: skip excluded/holdout rows BEFORE parsing labels
    dev_id_set = set(ids_arr.tolist())
    id_frame = pd.read_csv(train_path, usecols=["id"], dtype={{"id": "int64"}})
    if id_frame["id"].isna().any() or id_frame["id"].duplicated().any():
        raise RuntimeError("Null or duplicate IDs in train.csv ID-only first pass.")
    all_ids = id_frame["id"].to_numpy(dtype=np.int64)
    keep_mask = id_frame["id"].isin(dev_id_set).to_numpy()
    kept_ids = set(all_ids[keep_mask].tolist())
    if kept_ids != dev_id_set or int(keep_mask.sum()) != N_DEV:
        raise RuntimeError(
            f"ID-only first pass mismatch: kept={{int(keep_mask.sum())}}, missing={{len(dev_id_set - kept_ids)}}, extra={{len(kept_ids - dev_id_set)}}"
        )
    skip_rows = [int(i) + 1 for i, keep in enumerate(keep_mask) if not keep]
    del id_frame, all_ids, keep_mask
    gc.collect()

    dev_df = pd.read_csv(train_path, skiprows=skip_rows)
    if "id" not in dev_df.columns or dev_df["id"].isna().any() or dev_df["id"].duplicated().any():
        raise RuntimeError("Invalid or duplicate IDs in Pass 2 development dataframe.")
    dev_df["id"] = dev_df["id"].astype("int64")
    if len(dev_df) != N_DEV or set(dev_df["id"].tolist()) != dev_id_set:
        raise RuntimeError(f"Filtered development rows invalid: len={{len(dev_df)}}")

    # 4. Merge frozen folds and map binary target ONLY on verified development rows
    dev_df = dev_df.merge(folds_df, on="id", how="inner", validate="one_to_one")
    target_map = {{"Absence": 0, "Presence": 1}}
    if dev_df["Heart Disease"].isna().any() or not set(dev_df["Heart Disease"].dropna().unique()).issubset(target_map.keys()):
        raise RuntimeError("Unexpected or null target labels in development partition.")
    dev_df["Heart Disease"] = dev_df["Heart Disease"].map(target_map).astype("int8")
    return dev_df.sort_values("id").reset_index(drop=True)


def main() -> None:
    started_at = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
    t0 = time.perf_counter()
    comp_dir = resolve_comp_dir("playground-series-s6e2")
    dev_df = load_verified_dev_df(comp_dir)

    folds = [int(f) for f in CV_CFG["folds"]]
    unscreened_folds = [int(f) for f in CV_CFG["unscreened_folds"]]
    seed = int(CV_CFG["seed"])
    inner_frac = float(CV_CFG["inner_val_fraction"])
    es_rounds = int(CV_CFG["early_stopping_rounds"])
    n_jobs = min(int(CV_CFG["n_jobs"]), 4)
    n_boot = int(CV_CFG.get("bootstrap_resamples", 500))
    params = dict(CV_CFG["lgbm_params"])
    arms = list(CV_CFG["arms"])

    proc = psutil.Process()
    oof_frame = pd.DataFrame({{
        "id": dev_df["id"].to_numpy(dtype=np.int64),
        "fold": dev_df["fold"].to_numpy(dtype=np.int8),
        "target": dev_df["Heart Disease"].to_numpy(dtype=np.int8),
    }})
    for arm in arms:
        oof_frame[str(arm["name"])] = np.full(len(oof_frame), np.nan, dtype=np.float64)

    per_arm_folds = {{str(a["name"]): [] for a in arms}}
    arm_failures = {{}}

    for f in folds:
        fold_seed = seed + f
        tr_mask = (dev_df["fold"] != f).to_numpy()
        va_mask = (dev_df["fold"] == f).to_numpy()
        X_tr = dev_df.loc[tr_mask, ALL_RAW_FEATURES].reset_index(drop=True)
        y_tr = dev_df.loc[tr_mask, "Heart Disease"].to_numpy(dtype=np.int8)
        X_va = dev_df.loc[va_mask, ALL_RAW_FEATURES].reset_index(drop=True)
        y_va = dev_df.loc[va_mask, "Heart Disease"].to_numpy(dtype=np.int8)

        in_tr_idx, in_va_idx = train_test_split(
            np.arange(len(X_tr)), test_size=inner_frac, stratify=y_tr, random_state=fold_seed
        )
        X_in_tr, y_in_tr = X_tr.iloc[in_tr_idx], y_tr[in_tr_idx]
        X_in_va, y_in_va = X_tr.iloc[in_va_idx], y_tr[in_va_idx]
        del X_tr, y_tr
        gc.collect()

        for arm in arms:
            name = str(arm["name"])
            expected_prefixes = list(arm.get("expected_prefixes", []))
            t_arm0 = time.perf_counter()
            print(f"FOLD_ARM_START fold={{f}} arm={{name}}")
            try:
                fcfg = load_feature_config({{"features": dict(arm.get("features", {{}}))}})
                t_feat0 = time.perf_counter()
                pipe = Phase5FeaturePipeline(fcfg)
                fe_in_tr, fe_in_va, fe_va, _ = pipe.fit_transform_fold(
                    X_in_tr, y_in_tr, X_in_va, X_va, None, fold_seed=fold_seed
                )
                feat_sec = time.perf_counter() - t_feat0
                added = [c for c in pipe.feature_cols_ if c not in ALL_RAW_FEATURES]
                for pfx in expected_prefixes:
                    if not any(c.startswith(pfx) for c in added):
                        raise RuntimeError(f"Arm '{{name}}' fold {{f}} missing prefix '{{pfx}}'.")
                if not expected_prefixes and len(added) != 0:
                    raise RuntimeError(f"Raw control '{{name}}' unexpectedly added features.")

                t_tr0 = time.perf_counter()
                clf = lgb.LGBMClassifier(
                    n_estimators=int(params["n_estimators"]),
                    learning_rate=float(params["learning_rate"]),
                    num_leaves=int(params["num_leaves"]),
                    subsample=float(params["subsample"]),
                    subsample_freq=int(params["subsample_freq"]),
                    colsample_bytree=float(params["colsample_bytree"]),
                    min_child_samples=int(params["min_child_samples"]),
                    random_state=fold_seed,
                    n_jobs=n_jobs,
                    verbose=-1,
                )
                clf.fit(
                    fe_in_tr,
                    y_in_tr,
                    eval_set=[(fe_in_va, y_in_va)],
                    eval_metric="auc",
                    callbacks=[lgb.early_stopping(es_rounds, verbose=False)],
                )
                best_iter = int(clf.best_iteration_ or clf.n_estimators)
                train_sec = time.perf_counter() - t_tr0

                t_inf0 = time.perf_counter()
                va_probs = clf.predict_proba(fe_va)[:, 1].astype(np.float64)
                infer_sec = time.perf_counter() - t_inf0
                if not np.isfinite(va_probs).all():
                    raise RuntimeError(f"Non-finite predictions in '{{name}}' fold {{f}}.")

                oof_frame.loc[va_mask, name] = va_probs
                auc = float(roc_auc_score(y_va, va_probs))
                clipped = np.clip(va_probs, 1e-15, 1.0 - 1e-15)
                peak_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2) if resource is not None else round(proc.memory_info().rss / (1024 * 1024), 2)
                total_sec = time.perf_counter() - t_arm0
                per_arm_folds[name].append({{
                    "fold": f,
                    "n_val": int(len(y_va)),
                    "n_features": int(len(pipe.feature_cols_)),
                    "n_added_features": int(len(added)),
                    "added_features": added,
                    "auc": round(auc, 6),
                    "log_loss": round(float(log_loss(y_va, clipped)), 6),
                    "brier_score": round(float(brier_score_loss(y_va, va_probs)), 6),
                    "best_iteration": best_iter,
                    "feature_time_sec": round(feat_sec, 3),
                    "train_time_sec": round(train_sec, 3),
                    "infer_time_sec": round(infer_sec, 3),
                    "total_fold_time_sec": round(total_sec, 3),
                    "rss_mb": round(proc.memory_info().rss / (1024 * 1024), 2),
                    "peak_rss_mb": peak_mb,
                    "val_probs_sha256": hashlib.sha256(va_probs.tobytes()).hexdigest().upper(),
                }})
                print(f"FOLD_ARM_DONE fold={{f}} arm={{name}} auc={{auc:.6f}} feats={{len(pipe.feature_cols_)}} iter={{best_iter}} time={{total_sec:.1f}}s")
                del clf, fe_in_tr, fe_in_va, fe_va, pipe
                gc.collect()
            except Exception as exc:
                arm_failures.setdefault(name, []).append({{"fold": f, "error_type": type(exc).__name__, "error": str(exc)}})
                print(f"FOLD_ARM_FAILED fold={{f}} arm={{name}}: {{type(exc).__name__}}: {{exc}}")

        del X_in_tr, y_in_tr, X_in_va, y_in_va, X_va, y_va
        gc.collect()

    def _summarize(slice_folds: list[int], tag: str) -> dict:
        mask = oof_frame["fold"].isin(slice_folds).to_numpy()
        y_s = oof_frame.loc[mask, "target"].to_numpy(dtype=np.int8)
        raw_p = oof_frame.loc[mask, "raw_control"].to_numpy(dtype=np.float64)
        single_names = [str(a["name"]) for a in arms if len(a.get("expected_prefixes", [])) == 1]
        best_single = max(
            (n for n in single_names if np.isfinite(oof_frame.loc[mask, n]).all()),
            key=lambda n: float(roc_auc_score(y_s, oof_frame.loc[mask, n])),
            default=None,
        )
        best_single_p = oof_frame.loc[mask, best_single].to_numpy(dtype=np.float64) if best_single else None
        out = {{"tag": tag, "folds": slice_folds, "n_rows": int(mask.sum()), "best_single": best_single, "arms": {{}}}}
        for arm in arms:
            name = str(arm["name"])
            p = oof_frame.loc[mask, name].to_numpy(dtype=np.float64)
            if not np.isfinite(p).all():
                out["arms"][name] = {{"status": "incomplete"}}
                continue
            f_recs = [r for r in per_arm_folds[name] if r["fold"] in slice_folds]
            aucs = [r["auc"] for r in f_recs]
            pooled_auc = float(roc_auc_score(y_s, p))
            clipped = np.clip(p, 1e-15, 1.0 - 1e-15)
            d_raw = pooled_auc - float(roc_auc_score(y_s, raw_p)) if np.isfinite(raw_p).all() else None
            ci_raw = _paired_bootstrap_ci(y_s, p, raw_p, n_boot=n_boot, seed=seed) if name != "raw_control" and np.isfinite(raw_p).all() else None
            d_best = (
                pooled_auc - float(roc_auc_score(y_s, best_single_p))
                if best_single_p is not None and name != best_single
                else (0.0 if name == best_single else None)
            )
            ci_best = (
                _paired_bootstrap_ci(y_s, p, best_single_p, n_boot=n_boot, seed=seed + 17)
                if best_single_p is not None and name not in (best_single, "raw_control")
                else None
            )
            out["arms"][name] = {{
                "status": "success",
                "fold_aucs": aucs,
                "mean_auc": round(float(np.mean(aucs)), 6),
                "sd_auc": round(float(np.std(aucs, ddof=1)), 6) if len(aucs) > 1 else 0.0,
                "pooled_auc": round(pooled_auc, 6),
                "pooled_log_loss": round(float(log_loss(y_s, clipped)), 6),
                "pooled_brier_score": round(float(brier_score_loss(y_s, p)), 6),
                "delta_vs_raw_control": round(d_raw, 6) if d_raw is not None else None,
                "ci95_vs_raw_control": ci_raw,
                "delta_vs_best_single": round(d_best, 6) if d_best is not None else None,
                "ci95_vs_best_single": ci_best,
                "total_time_sec": round(sum(r["total_fold_time_sec"] for r in f_recs), 3),
                "n_features": f_recs[0]["n_features"] if f_recs else None,
                "n_added_features": f_recs[0]["n_added_features"] if f_recs else None,
            }}
        return out

    full_summary = _summarize(folds, "full_5fold")
    unscreened_summary = _summarize(unscreened_folds, "unscreened_folds_1_4")

    completed_at = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
    peak_rss_total = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2) if resource is not None else round(proc.memory_info().rss / (1024 * 1024), 2)
    out_dir = Path("/kaggle/working")
    oof_path = out_dir / "oof_5fold_phase5b.parquet"
    oof_frame.to_parquet(oof_path, index=False)

    n_ok = sum(len(v) for v in per_arm_folds.values())
    n_expected = len(arms) * len(folds)
    payload = {{
        "run_id": RUN_ID,
        "git_commit": GIT_COMMIT,
        "config_sha256": CONFIG_SHA256,
        "split_checksum": SPLIT_CHECKSUM,
        "dev_ids_sha256": EXPECTED_DEV_IDS_SHA256,
        "folds_arr_sha256": EXPECTED_FOLDS_ARR_SHA256,
        "train_dataset_sha256": EXPECTED_TRAIN_SHA256,
        "synthetic_only": True,
        "external_data_used": False,
        "holdout_rows_included": 0,
        "n_dev_rows": N_DEV,
        "folds": folds,
        "unscreened_folds": unscreened_folds,
        "n_jobs_completed": n_ok,
        "n_jobs_expected": n_expected,
        "lgbm_params": params,
        "started_at": started_at,
        "completed_at": completed_at,
        "total_runtime_sec": round(time.perf_counter() - t0, 3),
        "peak_rss_mb": peak_rss_total,
        "hardware": {{
            "os": platform.platform(),
            "python_version": platform.python_version(),
            "cpu_logical_cores": os.cpu_count(),
            "ram_total_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        }},
        "package_versions": {{
            p: importlib.metadata.version(p)
            for p in ("lightgbm", "scikit-learn", "pandas", "numpy", "pyarrow", "psutil")
        }},
        "full_5fold": full_summary,
        "unscreened_folds_1_4": unscreened_summary,
        "per_arm_folds": per_arm_folds,
        "arm_failures": arm_failures,
        "status": "success" if n_ok == n_expected and not arm_failures else ("partial" if n_ok > 0 else "failed"),
    }}

    res_path = out_dir / "phase5b_5fold_results.json"
    res_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\\n", encoding="utf-8")

    manifest_out = {{
        "run_id": RUN_ID,
        "generated_at": completed_at,
        "artifacts": {{
            res_path.name: {{"size_bytes": res_path.stat().st_size, "sha256": sha256_stream(res_path)}},
            oof_path.name: {{"size_bytes": oof_path.stat().st_size, "sha256": sha256_stream(oof_path)}},
        }},
        "remote_metadata": {{
            "python_version": platform.python_version(),
            "started_at": started_at,
            "completed_at": completed_at,
            "peak_rss_mb": peak_rss_total,
        }},
    }}
    (out_dir / "artifact_manifest.json").write_text(json.dumps(manifest_out, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    print("PHASE5B_COMPLETE", payload["status"], f"{{n_ok}}/{{n_expected}}", payload["total_runtime_sec"])


if __name__ == "__main__":
    main()
'''


def _current_git_commit(project_root: Path) -> str:
    import shutil

    git_bin = shutil.which("git")
    if git_bin:
        proc = subprocess.run([git_bin, "-C", str(project_root), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    return "UNKNOWN"


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 5B Kaggle CPU five-fold CV harness.")
    parser.add_argument("--config", type=str, default="configs/phase5b_5fold_cv.yaml")
    parser.add_argument("--project-root", type=str, default=".")
    parser.add_argument("--local-smoke", action="store_true", help="Smoke-test all 4 configs across 5 synthetic folds.")
    parser.add_argument("--prepare-only", action="store_true", help="Generate script, syntax-check, and exec definitions.")
    parser.add_argument("--launch", action="store_true", help="Stage and push single private Kaggle CPU job.")
    args = parser.parse_args()

    root = Path(args.project_root).resolve()
    cfg = load_yaml_config(root / args.config if not Path(args.config).is_absolute() else args.config)

    if args.local_smoke:
        from sklearn.model_selection import StratifiedKFold

        from heart_disease_2026.smoke import make_synthetic_heart_dataset

        df = make_synthetic_heart_dataset(n_rows=400, seed=42)
        rng = np.random.default_rng(42)
        score = 0.04 * (df["Age"] - 55) + 0.9 * df["Exercise angina"] + 0.7 * df["ST depression"] + rng.normal(0, 0.8, len(df))
        df["Heart Disease"] = (score > np.median(score)).astype(np.int8)
        folds = np.zeros(len(df), dtype=np.int8)
        for f, (_, vi) in enumerate(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(df, df["Heart Disease"])):
            folds[vi] = f
        df["fold"] = folds

        smoke_cfg = dict(cfg)
        smoke_cfg["lgbm_params"] = {**cfg["lgbm_params"], "n_estimators": 40, "learning_rate": 0.1}
        smoke_cfg["early_stopping_rounds"] = 15
        smoke_cfg["bootstrap_resamples"] = 30
        res = run_phase5b_on_dataframe(df, smoke_cfg, out_dir=None)
        print(json.dumps({
            "local_smoke": "ok" if not res["arm_failures"] else "failed",
            "full_5fold": res["full_5fold"]["arms"],
            "unscreened_folds_1_4": res["unscreened_folds_1_4"]["arms"],
            "failures": res["arm_failures"],
        }, indent=2))
        if res["arm_failures"]:
            sys.exit(1)
        return

    git_commit = _current_git_commit(root)
    script = build_remote_phase5b_script(root, cfg, git_commit=git_commit)
    compile(script, f"{cfg['run_id']}_main.py", "exec")

    if args.prepare_only:
        preview_dir = root / "outputs" / "kaggle_staging" / f"{cfg['run_id']}_preview"
        preview_dir.mkdir(parents=True, exist_ok=True)
        out_path = preview_dir / "main.py"
        out_path.write_text(script, encoding="utf-8")
        marker = 'if __name__ == "__main__":'
        assert marker in script
        ns: dict[str, Any] = {}
        exec(compile(script.split(marker)[0], str(out_path), "exec"), ns)
        print(json.dumps({
            "prepared": str(out_path),
            "bytes": len(script.encode("utf-8")),
            "syntax_ok": True,
            "exec_defs_ok": all(k in ns for k in ("Phase5FeaturePipeline", "_TargetEncoderState", "load_verified_dev_df", "main")),
            "git_commit": git_commit,
        }, indent=2))
        return

    if args.launch:
        rec = push_private_kernel(
            project_root=root,
            run_id=cfg["run_id"],
            kernel_slug=cfg["kernel_slug"],
            title=cfg["title"],
            script_source=script,
            git_commit=git_commit,
            config_payload=cfg,
            timeout_seconds=int(cfg["timeout_seconds"]),
            enable_gpu=False,
            enable_internet=False,
        )
        print(json.dumps(rec, indent=2))
        if rec.get("push_exit_code") != 0:
            sys.exit(1)


if __name__ == "__main__":
    main()
