"""Phase 5 Kaggle CPU pilot-fold (fold=0) harness builder, smoke tester, and launcher (DEC-012, DEC-013).

Enforces:
- Single bounded private free Kaggle CPU job (is_private=True, enable_gpu=False, enable_tpu=False,
  enable_internet=False, timeout<=3600s, zero auto-retries, zero raw uploads, zero external data).
- Embeds ONLY `dev_folds.parquet` (id + fold, ZERO holdout IDs/labels) and verifies SHA-256 of
  split manifest, dev_folds, dev_ids, folds array, and mounted train.csv BEFORE using labels.
- Embeds the tested `src/heart_disease_2026/features.py` logic verbatim (no drift).
- Runs same-run raw control + F01–F07 individually on identical rows/seeds/splits with the
  exact unchanged Phase 3 primary LightGBM configuration.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import subprocess
import sys
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from heart_disease_2026.config import load_yaml_config, sha256_canonical_json, sha256_file
from heart_disease_2026.features import ALL_RAW_FEATURES, Phase5FeaturePipeline, load_feature_config
from heart_disease_2026.holdout_guard import load_and_verify_split_manifest, verify_dev_folds_table
from heart_disease_2026.kaggle_runner import push_private_kernel

EXPECTED_TRAIN_SHA256 = "B462C43A8DFE19A8A6966038F590D8E15A9ABED5FC9479F3AE5D99077B9855DC"


def _strip_package_imports(features_source: str) -> str:
    """Make features.py self-contained for single-file Kaggle script execution."""
    lines = features_source.splitlines()
    cleaned: list[str] = []
    for line in lines:
        if line.strip() == "from __future__ import annotations":
            continue
        if line.startswith("from heart_disease_2026.config import load_yaml_config"):
            cleaned.append(
                "def load_yaml_config(path):\n"
                "    raise RuntimeError('YAML file loading disabled in standalone remote script; pass dict config.')"
            )
            continue
        cleaned.append(line)
    # Strip CLI main guard so importing/defining does not execute main()
    out: list[str] = []
    for line in cleaned:
        if line.startswith("def main() -> None:"):
            break
        out.append(line)
    return "\n".join(out) + "\n"


def encode_dev_folds_payload(dev_folds_df: pd.DataFrame) -> tuple[str, str, str]:
    """Encode id/fold table ONLY (zero holdout IDs/labels) compactly as delta-compressed binary."""
    df = dev_folds_df[["id", "fold"]].copy()
    df["id"] = df["id"].astype("int64")
    df["fold"] = df["fold"].astype("int8")
    df = df.sort_values("id").reset_index(drop=True)
    ids = df["id"].to_numpy(dtype="<i8")
    folds = df["fold"].to_numpy(dtype="<i1")
    dev_ids_sha = hashlib.sha256(ids.tobytes()).hexdigest().upper()
    folds_sha = hashlib.sha256(folds.tobytes()).hexdigest().upper()
    id_deltas = np.diff(ids, prepend=np.int64(0)).astype("<i4")
    raw_bytes = id_deltas.tobytes() + folds.tobytes()
    payload_b64 = base64.b64encode(zlib.compress(raw_bytes, level=9)).decode("ascii")
    return payload_b64, dev_ids_sha, folds_sha


def run_pilot_arms_on_dataframe(
    dev_df: pd.DataFrame,
    pilot_cfg: dict[str, Any],
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute raw control + F01–F07 arms sequentially on frozen fold 0 (usable locally for smoke tests)."""
    import gc
    import time

    import lightgbm as lgb
    import psutil
    from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
    from sklearn.model_selection import train_test_split

    fold = int(pilot_cfg.get("pilot_fold", 0))
    seed = int(pilot_cfg.get("seed", 42))
    inner_frac = float(pilot_cfg.get("inner_val_fraction", 0.10))
    es_rounds = int(pilot_cfg.get("early_stopping_rounds", 50))
    n_jobs = min(int(pilot_cfg.get("n_jobs", 4)), 4)
    n_boot = int(pilot_cfg.get("bootstrap_resamples", 500))
    params = dict(pilot_cfg["lgbm_params"])
    arms = list(pilot_cfg["arms"])
    fold_seed = seed + fold

    tr_mask = dev_df["fold"] != fold
    va_mask = dev_df["fold"] == fold
    X_tr = dev_df.loc[tr_mask, ALL_RAW_FEATURES].reset_index(drop=True)
    y_tr = dev_df.loc[tr_mask, "Heart Disease"].to_numpy(dtype=np.int8)
    X_va = dev_df.loc[va_mask, ALL_RAW_FEATURES].reset_index(drop=True)
    y_va = dev_df.loc[va_mask, "Heart Disease"].to_numpy(dtype=np.int8)
    va_ids = dev_df.loc[va_mask, "id"].to_numpy(dtype=np.int64)

    # Shared inner split across ALL arms for exact apples-to-apples comparison
    in_tr_idx, in_va_idx = train_test_split(
        np.arange(len(X_tr)),
        test_size=inner_frac,
        stratify=y_tr,
        random_state=fold_seed,
    )
    X_in_tr, y_in_tr = X_tr.iloc[in_tr_idx], y_tr[in_tr_idx]
    X_in_va, y_in_va = X_tr.iloc[in_va_idx], y_tr[in_va_idx]

    proc = psutil.Process()
    oof_frame = pd.DataFrame(
        {
            "id": va_ids,
            "fold": np.full(len(va_ids), fold, dtype=np.int8),
            "target": y_va.astype(np.int8),
        }
    )
    arm_results: dict[str, Any] = {}
    raw_preds: np.ndarray | None = None
    raw_auc: float | None = None

    for arm in arms:
        name = str(arm["name"])
        feat_dict = dict(arm.get("features", {}))
        t_arm0 = time.perf_counter()
        try:
            fcfg = load_feature_config({"features": feat_dict})
            t_feat0 = time.perf_counter()
            pipe = Phase5FeaturePipeline(fcfg)
            fe_in_tr, fe_in_va, fe_va, _ = pipe.fit_transform_fold(
                X_in_tr, y_in_tr, X_in_va, X_va, None, fold_seed=fold_seed
            )
            feat_sec = time.perf_counter() - t_feat0
            added = [c for c in pipe.feature_cols_ if c not in ALL_RAW_FEATURES]
            if fcfg.any_enabled and len(added) == 0:
                raise RuntimeError(f"Feature block arm '{name}' produced zero engineered features.")
            if not fcfg.any_enabled and len(added) != 0:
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
                raise RuntimeError(f"Non-finite validation predictions in arm '{name}'.")

            auc = float(roc_auc_score(y_va, va_probs))
            clipped = np.clip(va_probs, 1e-15, 1.0 - 1e-15)
            ll = float(log_loss(y_va, clipped))
            brier = float(brier_score_loss(y_va, va_probs))
            pred_sha = hashlib.sha256(va_probs.tobytes()).hexdigest().upper()
            oof_frame[name] = va_probs

            delta_auc: float | None = None
            boot_ci: list[float] | None = None
            if name == "raw_control":
                raw_preds = va_probs
                raw_auc = auc
                delta_auc = 0.0
            elif raw_preds is not None and raw_auc is not None:
                delta_auc = auc - raw_auc
                if n_boot > 0:
                    rng = np.random.default_rng(seed)
                    n = len(y_va)
                    diffs = np.empty(n_boot, dtype=np.float64)
                    for b in range(n_boot):
                        idx = rng.integers(0, n, size=n)
                        yb = y_va[idx]
                        if yb.min() == yb.max():
                            diffs[b] = np.nan
                            continue
                        diffs[b] = roc_auc_score(yb, va_probs[idx]) - roc_auc_score(yb, raw_preds[idx])
                    valid = diffs[np.isfinite(diffs)]
                    if len(valid) >= 10:
                        boot_ci = [round(float(np.quantile(valid, 0.025)), 6), round(float(np.quantile(valid, 0.975)), 6)]

            total_sec = time.perf_counter() - t_arm0
            arm_results[name] = {
                "status": "success",
                "fold": fold,
                "n_train_outer": int(len(X_tr)),
                "n_inner_train": int(len(X_in_tr)),
                "n_inner_val": int(len(X_in_va)),
                "n_val": int(len(X_va)),
                "enabled_blocks": fcfg.enabled_blocks(),
                "n_features": int(len(pipe.feature_cols_)),
                "n_added_features": int(len(added)),
                "added_features": added,
                "auc": round(auc, 6),
                "delta_auc_vs_raw_control": round(delta_auc, 6) if delta_auc is not None else None,
                "paired_bootstrap_ci95_delta": boot_ci,
                "log_loss": round(ll, 6),
                "brier_score": round(brier, 6),
                "best_iteration": best_iter,
                "feature_time_sec": round(feat_sec, 3),
                "train_time_sec": round(train_sec, 3),
                "infer_time_sec": round(infer_sec, 3),
                "total_arm_time_sec": round(total_sec, 3),
                "est_5fold_time_min": round(total_sec * 5.0 / 60.0, 2),
                "rss_mb": round(proc.memory_info().rss / (1024 * 1024), 2),
                "val_probs_sha256": pred_sha,
            }
            del clf, fe_in_tr, fe_in_va, fe_va, pipe
            gc.collect()
        except Exception as exc:
            arm_results[name] = {
                "status": "failed",
                "fold": fold,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "total_arm_time_sec": round(time.perf_counter() - t_arm0, 3),
                "rss_mb": round(proc.memory_info().rss / (1024 * 1024), 2),
            }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        oof_frame.to_parquet(out_dir / "oof_fold0_phase5_pilot.parquet", index=False)

    return {"arm_results": arm_results, "oof_frame": oof_frame}


def build_remote_pilot_script(project_root: Path, pilot_cfg: dict[str, Any], git_commit: str) -> str:
    """Generate the self-contained remote Kaggle CPU script embedding dev_folds & features.py verbatim."""
    manifest = load_and_verify_split_manifest(project_root / "outputs/splits/split_manifest.json")
    dev_folds = verify_dev_folds_table(
        project_root / "outputs/splits/dev_folds.parquet",
        project_root / "outputs/splits/split_manifest.json",
    )
    payload_b64, dev_ids_sha, folds_sha = encode_dev_folds_payload(dev_folds)
    features_source = (project_root / "src/heart_disease_2026/features.py").read_text(encoding="utf-8")
    features_standalone = _strip_package_imports(features_source)
    config_sha = sha256_canonical_json(pilot_cfg)

    return f'''"""Phase 5 Kaggle CPU Pilot-Fold (fold=0) Ablation Screen (DEC-012, DEC-013).
Synthetic-only, private, CPU-only (4 threads), internet off, zero external data, zero holdout access.
"""
from __future__ import annotations

import base64
import datetime as dt
import gc
import hashlib
import importlib.metadata
import io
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

RUN_ID = {pilot_cfg["run_id"]!r}
GIT_COMMIT = {git_commit!r}
CONFIG_SHA256 = {config_sha!r}
SPLIT_CHECKSUM = {manifest["combined_split_checksum"]!r}
EXPECTED_DEV_IDS_SHA256 = {dev_ids_sha!r}
EXPECTED_FOLDS_ARR_SHA256 = {folds_sha!r}
EXPECTED_TRAIN_SHA256 = {EXPECTED_TRAIN_SHA256!r}
N_DEV = {int(manifest["n_dev"])}
PILOT_CFG = json.loads({json.dumps(pilot_cfg)!r})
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
    folds_df = pd.DataFrame({{"id": ids_arr, "fold": folds_arr}})
    got_ids_sha = hashlib.sha256(ids_arr.tobytes()).hexdigest().upper()
    got_folds_sha = hashlib.sha256(folds_arr.tobytes()).hexdigest().upper()
    if got_ids_sha != EXPECTED_DEV_IDS_SHA256:
        raise RuntimeError(f"dev_ids SHA mismatch: {{got_ids_sha}} vs {{EXPECTED_DEV_IDS_SHA256}}")
    if got_folds_sha != EXPECTED_FOLDS_ARR_SHA256:
        raise RuntimeError(f"folds SHA mismatch: {{got_folds_sha}} vs {{EXPECTED_FOLDS_ARR_SHA256}}")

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

    fold = int(PILOT_CFG["pilot_fold"])
    seed = int(PILOT_CFG["seed"])
    inner_frac = float(PILOT_CFG["inner_val_fraction"])
    es_rounds = int(PILOT_CFG["early_stopping_rounds"])
    n_jobs = min(int(PILOT_CFG["n_jobs"]), 4)
    n_boot = int(PILOT_CFG.get("bootstrap_resamples", 500))
    params = dict(PILOT_CFG["lgbm_params"])
    arms = list(PILOT_CFG["arms"])
    fold_seed = seed + fold

    tr_mask = dev_df["fold"] != fold
    va_mask = dev_df["fold"] == fold
    X_tr = dev_df.loc[tr_mask, ALL_RAW_FEATURES].reset_index(drop=True)
    y_tr = dev_df.loc[tr_mask, "Heart Disease"].to_numpy(dtype=np.int8)
    X_va = dev_df.loc[va_mask, ALL_RAW_FEATURES].reset_index(drop=True)
    y_va = dev_df.loc[va_mask, "Heart Disease"].to_numpy(dtype=np.int8)
    va_ids = dev_df.loc[va_mask, "id"].to_numpy(dtype=np.int64)
    del dev_df
    gc.collect()

    in_tr_idx, in_va_idx = train_test_split(
        np.arange(len(X_tr)),
        test_size=inner_frac,
        stratify=y_tr,
        random_state=fold_seed,
    )
    X_in_tr, y_in_tr = X_tr.iloc[in_tr_idx], y_tr[in_tr_idx]
    X_in_va, y_in_va = X_tr.iloc[in_va_idx], y_tr[in_va_idx]
    del X_tr, y_tr
    gc.collect()

    proc = psutil.Process()
    oof_frame = pd.DataFrame({{
        "id": va_ids,
        "fold": np.full(len(va_ids), fold, dtype=np.int8),
        "target": y_va.astype(np.int8),
    }})
    arm_results = {{}}
    raw_preds = None
    raw_auc = None

    for arm in arms:
        name = str(arm["name"])
        feat_dict = dict(arm.get("features", {{}}))
        t_arm0 = time.perf_counter()
        print(f"ARM_START {{name}}")
        try:
            fcfg = load_feature_config({{"features": feat_dict}})
            t_feat0 = time.perf_counter()
            pipe = Phase5FeaturePipeline(fcfg)
            fe_in_tr, fe_in_va, fe_va, _ = pipe.fit_transform_fold(
                X_in_tr, y_in_tr, X_in_va, X_va, None, fold_seed=fold_seed
            )
            feat_sec = time.perf_counter() - t_feat0
            added = [c for c in pipe.feature_cols_ if c not in ALL_RAW_FEATURES]
            if fcfg.any_enabled and len(added) == 0:
                raise RuntimeError(f"Feature arm '{{name}}' produced zero engineered features.")
            if not fcfg.any_enabled and len(added) != 0:
                raise RuntimeError(f"Raw control arm '{{name}}' unexpectedly added features.")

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
                raise RuntimeError(f"Non-finite predictions in arm '{{name}}'.")

            auc = float(roc_auc_score(y_va, va_probs))
            clipped = np.clip(va_probs, 1e-15, 1.0 - 1e-15)
            ll = float(log_loss(y_va, clipped))
            brier = float(brier_score_loss(y_va, va_probs))
            pred_sha = hashlib.sha256(va_probs.tobytes()).hexdigest().upper()
            oof_frame[name] = va_probs

            delta_auc = None
            boot_ci = None
            if name == "raw_control":
                raw_preds = va_probs
                raw_auc = auc
                delta_auc = 0.0
            elif raw_preds is not None and raw_auc is not None:
                delta_auc = auc - raw_auc
                rng = np.random.default_rng(seed)
                n = len(y_va)
                diffs = np.empty(n_boot, dtype=np.float64)
                for b in range(n_boot):
                    idx = rng.integers(0, n, size=n)
                    yb = y_va[idx]
                    diffs[b] = roc_auc_score(yb, va_probs[idx]) - roc_auc_score(yb, raw_preds[idx]) if yb.min() != yb.max() else np.nan
                valid = diffs[np.isfinite(diffs)]
                if len(valid) >= 10:
                    boot_ci = [round(float(np.quantile(valid, 0.025)), 6), round(float(np.quantile(valid, 0.975)), 6)]

            total_sec = time.perf_counter() - t_arm0
            peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2) if resource is not None else round(proc.memory_info().rss / (1024 * 1024), 2)
            arm_results[name] = {{
                "status": "success",
                "fold": fold,
                "n_inner_train": int(len(X_in_tr)),
                "n_inner_val": int(len(X_in_va)),
                "n_val": int(len(X_va)),
                "enabled_blocks": fcfg.enabled_blocks(),
                "n_features": int(len(pipe.feature_cols_)),
                "n_added_features": int(len(added)),
                "added_features": added,
                "auc": round(auc, 6),
                "delta_auc_vs_raw_control": round(delta_auc, 6) if delta_auc is not None else None,
                "paired_bootstrap_ci95_delta": boot_ci,
                "log_loss": round(ll, 6),
                "brier_score": round(brier, 6),
                "best_iteration": best_iter,
                "feature_time_sec": round(feat_sec, 3),
                "train_time_sec": round(train_sec, 3),
                "infer_time_sec": round(infer_sec, 3),
                "total_arm_time_sec": round(total_sec, 3),
                "est_5fold_time_min": round(total_sec * 5.0 / 60.0, 2),
                "rss_mb": round(proc.memory_info().rss / (1024 * 1024), 2),
                "peak_rss_mb": peak_rss_mb,
                "val_probs_sha256": pred_sha,
            }}
            delta_str = f"{{delta_auc:.6f}}" if delta_auc is not None else "None"
            print(f"ARM_DONE {{name}} auc={{auc:.6f}} delta={{delta_str}} feats={{len(pipe.feature_cols_)}} iter={{best_iter}} time={{total_sec:.1f}}s")
            del clf, fe_in_tr, fe_in_va, fe_va, pipe
            gc.collect()
        except Exception as exc:
            arm_results[name] = {{
                "status": "failed",
                "fold": fold,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "total_arm_time_sec": round(time.perf_counter() - t_arm0, 3),
                "rss_mb": round(proc.memory_info().rss / (1024 * 1024), 2),
            }}
            print(f"ARM_FAILED {{name}}: {{type(exc).__name__}}: {{exc}}")

    completed_at = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
    peak_rss_total = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2) if resource is not None else round(proc.memory_info().rss / (1024 * 1024), 2)
    out_dir = Path("/kaggle/working")
    oof_path = out_dir / "oof_fold0_phase5_pilot.parquet"
    oof_frame.to_parquet(oof_path, index=False)

    n_ok = sum(1 for r in arm_results.values() if r.get("status") == "success")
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
        "pilot_fold": fold,
        "n_dev_rows": N_DEV,
        "n_arms_total": len(arms),
        "n_arms_succeeded": n_ok,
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
        "val_ids_sha256": hashlib.sha256(va_ids.astype("<i8").tobytes()).hexdigest().upper(),
        "arm_results": arm_results,
        "status": "success" if n_ok == len(arms) else ("partial" if n_ok > 0 else "failed"),
    }}

    res_path = out_dir / "phase5_pilot_fold0_results.json"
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
    print("PHASE5_PILOT_COMPLETE", payload["status"], f"{{n_ok}}/{{len(arms)}}", payload["total_runtime_sec"])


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
    parser = argparse.ArgumentParser(description="Phase 5 Kaggle CPU pilot harness.")
    parser.add_argument("--config", type=str, default="configs/phase5_pilot_fold0.yaml")
    parser.add_argument("--project-root", type=str, default=".")
    parser.add_argument("--local-smoke", action="store_true", help="Smoke-test all arms on synthetic data locally.")
    parser.add_argument("--prepare-only", action="store_true", help="Generate script & syntax-check without launching.")
    parser.add_argument("--launch", action="store_true", help="Stage and push single private Kaggle CPU job.")
    args = parser.parse_args()

    root = Path(args.project_root).resolve()
    pilot_cfg = load_yaml_config(root / args.config if not Path(args.config).is_absolute() else args.config)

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

        smoke_cfg = dict(pilot_cfg)
        smoke_cfg["lgbm_params"] = {**pilot_cfg["lgbm_params"], "n_estimators": 40, "learning_rate": 0.1}
        smoke_cfg["early_stopping_rounds"] = 15
        smoke_cfg["bootstrap_resamples"] = 50
        res = run_pilot_arms_on_dataframe(df, smoke_cfg, out_dir=None)
        summary = {
            name: {
                "status": r["status"],
                "n_features": r.get("n_features"),
                "n_added": r.get("n_added_features"),
                "auc": r.get("auc"),
                "delta": r.get("delta_auc_vs_raw_control"),
            }
            for name, r in res["arm_results"].items()
        }
        print(json.dumps({"local_smoke": "ok", "arms": summary}, indent=2))
        if any(r["status"] != "success" for r in res["arm_results"].values()):
            sys.exit(1)
        return

    git_commit = _current_git_commit(root)
    script = build_remote_pilot_script(root, pilot_cfg, git_commit=git_commit)
    compile(script, f"{pilot_cfg['run_id']}_main.py", "exec")

    if args.prepare_only:
        preview_dir = root / "outputs" / "kaggle_staging" / f"{pilot_cfg['run_id']}_preview"
        preview_dir.mkdir(parents=True, exist_ok=True)
        out_path = preview_dir / "main.py"
        out_path.write_text(script, encoding="utf-8")
        print(json.dumps({"prepared": str(out_path), "bytes": len(script.encode("utf-8")), "syntax_ok": True, "git_commit": git_commit}, indent=2))
        return

    if args.launch:
        rec = push_private_kernel(
            project_root=root,
            run_id=pilot_cfg["run_id"],
            kernel_slug=pilot_cfg["kernel_slug"],
            title=pilot_cfg["title"],
            script_source=script,
            git_commit=git_commit,
            config_payload=pilot_cfg,
            timeout_seconds=int(pilot_cfg["timeout_seconds"]),
            enable_gpu=False,
            enable_internet=False,
        )
        print(json.dumps(rec, indent=2))
        if rec.get("push_exit_code") != 0:
            sys.exit(1)


if __name__ == "__main__":
    main()
