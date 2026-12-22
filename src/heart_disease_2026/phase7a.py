"""Phase 7 Stage 7A Kaggle CPU pilot (fold=0) harness builder, smoke tester & launcher (DEC-016).

Supports two bounded private free Kaggle CPU jobs (<=3600s each, GPU/TPU/internet off,
zero auto-retries, zero external data, zero holdout access, zero raw uploads):
  1. `trees_logreg`: CatBoost (F05), XGBoost (F05), Enhanced Logistic Regression (F05).
  2. `mlp_cpu`: PyTorch CPU MLP (F05) with small pilot probe before scaling to full fold 0.

Uses the canonical two-pass ID-first fail-closed CSV loader (usecols=["id"] -> skiprows)
and embeds the tested `src/heart_disease_2026/features.py` logic verbatim.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from heart_disease_2026.config import load_yaml_config, sha256_canonical_json
from heart_disease_2026.features import (
    ALL_RAW_FEATURES,
    CATEGORICAL_COLS,
    NUMERIC_COLS,
    Phase5FeaturePipeline,
    load_feature_config,
)
from heart_disease_2026.holdout_guard import load_and_verify_split_manifest, verify_dev_folds_table
from heart_disease_2026.kaggle_runner import push_private_kernel
from heart_disease_2026.phase5_pilot import (
    EXPECTED_TRAIN_SHA256,
    _strip_package_imports,
    encode_dev_folds_payload,
)


def _common_remote_header(
    project_root: Path,
    cfg: dict[str, Any],
    git_commit: str,
) -> tuple[str, str]:
    """Build shared self-contained remote script preamble with two-pass ID-first loader."""
    manifest = load_and_verify_split_manifest(project_root / "outputs/splits/split_manifest.json")
    dev_folds = verify_dev_folds_table(
        project_root / "outputs/splits/dev_folds.parquet",
        project_root / "outputs/splits/split_manifest.json",
    )
    payload_b64, dev_ids_sha, folds_sha = encode_dev_folds_payload(dev_folds)
    features_source = (project_root / "src/heart_disease_2026/features.py").read_text(encoding="utf-8")
    features_standalone = _strip_package_imports(features_source)
    config_sha = sha256_canonical_json(cfg)

    header = f'''"""Phase 7 Stage 7A Kaggle CPU Pilot (fold=0) — {cfg["job_type"]} (DEC-016).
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
import warnings
import zlib
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"

import numpy as np
import pandas as pd
import psutil
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, SplineTransformer, StandardScaler

RUN_ID = {cfg["run_id"]!r}
JOB_TYPE = {cfg["job_type"]!r}
GIT_COMMIT = {git_commit!r}
CONFIG_SHA256 = {config_sha!r}
SPLIT_CHECKSUM = {manifest["combined_split_checksum"]!r}
EXPECTED_DEV_IDS_SHA256 = {dev_ids_sha!r}
EXPECTED_FOLDS_ARR_SHA256 = {folds_sha!r}
EXPECTED_TRAIN_SHA256 = {EXPECTED_TRAIN_SHA256!r}
N_DEV = {int(manifest["n_dev"])}
JOB_CFG = json.loads({json.dumps(cfg)!r})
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


def get_peak_rss_mb(proc) -> float:
    if resource is not None:
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
    return round(proc.memory_info().rss / (1024 * 1024), 2)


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
'''
    return header, config_sha


def build_trees_logreg_script(project_root: Path, cfg: dict[str, Any], git_commit: str) -> str:
    header, _ = _common_remote_header(project_root, cfg, git_commit)
    body = r'''
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier


def main() -> None:
    started_at = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
    t0 = time.perf_counter()
    comp_dir = resolve_comp_dir("playground-series-s6e2")
    dev_df = load_verified_dev_df(comp_dir)

    fold = int(JOB_CFG["pilot_fold"])
    seed = int(JOB_CFG["seed"])
    inner_frac = float(JOB_CFG["inner_val_fraction"])
    es_rounds = int(JOB_CFG["early_stopping_rounds"])
    n_jobs = min(int(JOB_CFG["n_jobs"]), 4)
    fold_seed = seed + fold

    tr_mask = (dev_df["fold"] != fold).to_numpy()
    va_mask = (dev_df["fold"] == fold).to_numpy()
    X_tr = dev_df.loc[tr_mask, ALL_RAW_FEATURES].reset_index(drop=True)
    y_tr = dev_df.loc[tr_mask, "Heart Disease"].to_numpy(dtype=np.int8)
    X_va = dev_df.loc[va_mask, ALL_RAW_FEATURES].reset_index(drop=True)
    y_va = dev_df.loc[va_mask, "Heart Disease"].to_numpy(dtype=np.int8)
    va_ids = dev_df.loc[va_mask, "id"].to_numpy(dtype=np.int64)
    del dev_df
    gc.collect()

    in_tr_idx, in_va_idx = train_test_split(
        np.arange(len(X_tr)), test_size=inner_frac, stratify=y_tr, random_state=fold_seed
    )
    X_in_tr, y_in_tr = X_tr.iloc[in_tr_idx], y_tr[in_tr_idx]
    X_in_va, y_in_va = X_tr.iloc[in_va_idx], y_tr[in_va_idx]
    del X_tr, y_tr
    gc.collect()

    # Shared F05 nested inner-OOF fit strictly on inner training rows (408,240 rows)
    t_fe0 = time.perf_counter()
    fcfg = load_feature_config({"features": dict(JOB_CFG["f05_features"])})
    pipe = Phase5FeaturePipeline(fcfg)
    fe_in_tr, fe_in_va, fe_va, _ = pipe.fit_transform_fold(
        X_in_tr, y_in_tr, X_in_va, X_va, None, fold_seed=fold_seed
    )
    fe_sec = time.perf_counter() - t_fe0
    f05_cols = [c for c in pipe.feature_cols_ if c.startswith("f05_")]
    if not f05_cols:
        raise RuntimeError("F05 feature block produced zero engineered features.")
    del X_in_tr, X_in_va, X_va
    gc.collect()

    proc = psutil.Process()
    oof_frame = pd.DataFrame({
        "id": va_ids,
        "fold": np.full(len(va_ids), fold, dtype=np.int8),
        "target": y_va.astype(np.int8),
    })
    model_results = {}
    m_cfgs = dict(JOB_CFG["models"])

    # 1. CatBoost (F05)
    for model_name in ("catboost_f05", "xgb_f05", "enhanced_logreg_f05"):
        t_m0 = time.perf_counter()
        mp = dict(m_cfgs[model_name])
        conv_warnings = []
        print(f"MODEL_START {model_name}")
        try:
            if model_name == "catboost_f05":
                tr_m = fe_in_tr.copy()
                in_va_m = fe_in_va.copy()
                va_m = fe_va.copy()
                for c in CATEGORICAL_COLS:
                    tr_m[c] = tr_m[c].fillna(-1).astype("int32")
                    in_va_m[c] = in_va_m[c].fillna(-1).astype("int32")
                    va_m[c] = va_m[c].fillna(-1).astype("int32")
                clf = CatBoostClassifier(
                    iterations=int(mp["iterations"]),
                    learning_rate=float(mp["learning_rate"]),
                    depth=int(mp["depth"]),
                    l2_leaf_reg=float(mp["l2_leaf_reg"]),
                    eval_metric="AUC",
                    early_stopping_rounds=es_rounds,
                    random_seed=fold_seed,
                    thread_count=n_jobs,
                    verbose=0,
                    allow_writing_files=False,
                )
                clf.fit(tr_m, y_in_tr, cat_features=CATEGORICAL_COLS, eval_set=(in_va_m, y_in_va), use_best_model=True)
                best_iter = int(clf.get_best_iteration() + 1)
                train_sec = time.perf_counter() - t_m0
                t_inf0 = time.perf_counter()
                va_probs = clf.predict_proba(va_m)[:, 1].astype(np.float64)
                infer_sec = time.perf_counter() - t_inf0
                inner_val_auc = float(roc_auc_score(y_in_va, clf.predict_proba(in_va_m)[:, 1]))
                n_model_feats = int(tr_m.shape[1])
                del tr_m, in_va_m, va_m, clf
            elif model_name == "xgb_f05":
                clf = XGBClassifier(
                    n_estimators=int(mp["n_estimators"]),
                    learning_rate=float(mp["learning_rate"]),
                    max_depth=int(mp["max_depth"]),
                    subsample=float(mp["subsample"]),
                    colsample_bytree=float(mp["colsample_bytree"]),
                    min_child_weight=float(mp["min_child_weight"]),
                    tree_method="hist",
                    eval_metric="auc",
                    early_stopping_rounds=es_rounds,
                    random_state=fold_seed,
                    n_jobs=n_jobs,
                )
                clf.fit(fe_in_tr, y_in_tr, eval_set=[(fe_in_va, y_in_va)], verbose=False)
                best_iter = int((clf.best_iteration + 1) if getattr(clf, "best_iteration", None) is not None else clf.n_estimators)
                train_sec = time.perf_counter() - t_m0
                t_inf0 = time.perf_counter()
                va_probs = clf.predict_proba(fe_va)[:, 1].astype(np.float64)
                infer_sec = time.perf_counter() - t_inf0
                inner_val_auc = float(roc_auc_score(y_in_va, clf.predict_proba(fe_in_va)[:, 1]))
                n_model_feats = int(fe_in_tr.shape[1])
                del clf
            else:
                # Enhanced Logistic Regression: splines + pairwise numeric interactions + OHE + F05
                raw_num = list(NUMERIC_COLS)
                num_other = list(f05_cols)
                num_spline_pipe = Pipeline([
                    ("imp", SimpleImputer(strategy="median")),
                    ("sc", StandardScaler()),
                    ("sp", SplineTransformer(n_knots=int(mp["spline_n_knots"]), degree=int(mp["spline_degree"]), include_bias=False)),
                ])
                num_inter_pipe = Pipeline([
                    ("imp", SimpleImputer(strategy="median")),
                    ("sc", StandardScaler()),
                    ("poly", PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)),
                ])
                f05_pipe = Pipeline([
                    ("imp", SimpleImputer(strategy="median")),
                    ("sc", StandardScaler()),
                ])
                pre = ColumnTransformer([
                    ("splines", num_spline_pipe, raw_num),
                    ("num_inter", num_inter_pipe, raw_num),
                    ("f05_scaled", f05_pipe, num_other),
                    ("cat_ohe", OneHotEncoder(handle_unknown="ignore"), list(CATEGORICAL_COLS)),
                ])
                clf = Pipeline([
                    ("pre", pre),
                    ("clf", LogisticRegression(C=float(mp["C"]), max_iter=int(mp["max_iter"]), solver=str(mp["solver"]), random_state=fold_seed)),
                ])
                with warnings.catch_warnings(record=True) as w_list:
                    warnings.simplefilter("always", ConvergenceWarning)
                    clf.fit(fe_in_tr, y_in_tr)
                    conv_warnings = [str(w.message) for w in w_list]
                best_iter = int(clf.named_steps["clf"].n_iter_[0])
                train_sec = time.perf_counter() - t_m0
                t_inf0 = time.perf_counter()
                va_probs = clf.predict_proba(fe_va)[:, 1].astype(np.float64)
                infer_sec = time.perf_counter() - t_inf0
                inner_val_auc = float(roc_auc_score(y_in_va, clf.predict_proba(fe_in_va)[:, 1]))
                n_model_feats = int(clf.named_steps["clf"].n_features_in_)
                del clf

            if not np.isfinite(va_probs).all():
                raise RuntimeError(f"Non-finite predictions in {model_name}.")

            oof_frame[model_name] = va_probs
            auc = float(roc_auc_score(y_va, va_probs))
            clipped = np.clip(va_probs, 1e-15, 1.0 - 1e-15)
            model_results[model_name] = {
                "status": "success",
                "fold": fold,
                "n_inner_train": int(len(y_in_tr)),
                "n_inner_val": int(len(y_in_va)),
                "n_val": int(len(y_va)),
                "n_f05_features": int(len(f05_cols)),
                "n_model_features": n_model_feats,
                "inner_val_auc": round(inner_val_auc, 6),
                "auc": round(auc, 6),
                "log_loss": round(float(log_loss(y_va, clipped)), 6),
                "brier_score": round(float(brier_score_loss(y_va, va_probs)), 6),
                "best_iteration": best_iter,
                "train_time_sec": round(train_sec, 3),
                "infer_time_sec": round(infer_sec, 3),
                "total_model_time_sec": round(time.perf_counter() - t_m0, 3),
                "peak_rss_mb": get_peak_rss_mb(proc),
                "val_probs_sha256": hashlib.sha256(va_probs.tobytes()).hexdigest().upper(),
                "warnings": conv_warnings,
            }
            print(f"MODEL_DONE {model_name} auc={auc:.6f} inner_auc={inner_val_auc:.6f} iter={best_iter} time={time.perf_counter() - t_m0:.1f}s")
            gc.collect()
        except Exception as exc:
            model_results[model_name] = {
                "status": "failed",
                "fold": fold,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "peak_rss_mb": get_peak_rss_mb(proc),
            }
            print(f"MODEL_FAILED {model_name}: {type(exc).__name__}: {exc}")

    completed_at = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
    peak_rss_total = get_peak_rss_mb(proc)
    out_dir = Path("/kaggle/working")
    oof_path = out_dir / "oof_fold0_phase7a_trees_logreg.parquet"
    oof_frame.to_parquet(oof_path, index=False)

    n_ok = sum(1 for r in model_results.values() if r.get("status") == "success")
    payload = {
        "run_id": RUN_ID,
        "job_type": JOB_TYPE,
        "git_commit": GIT_COMMIT,
        "config_sha256": CONFIG_SHA256,
        "split_checksum": SPLIT_CHECKSUM,
        "dev_ids_sha256": EXPECTED_DEV_IDS_SHA256,
        "folds_arr_sha256": EXPECTED_FOLDS_ARR_SHA256,
        "train_dataset_sha256": EXPECTED_TRAIN_SHA256,
        "two_pass_id_first_loader": True,
        "synthetic_only": True,
        "external_data_used": False,
        "holdout_rows_included": 0,
        "pilot_fold": fold,
        "n_dev_rows": N_DEV,
        "shared_f05_fit_time_sec": round(fe_sec, 3),
        "n_f05_features": int(len(f05_cols)),
        "started_at": started_at,
        "completed_at": completed_at,
        "total_runtime_sec": round(time.perf_counter() - t0, 3),
        "peak_rss_mb": peak_rss_total,
        "hardware": {
            "os": platform.platform(),
            "python_version": platform.python_version(),
            "cpu_logical_cores": os.cpu_count(),
            "ram_total_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        },
        "package_versions": {
            p: importlib.metadata.version(p)
            for p in ("lightgbm", "catboost", "xgboost", "scikit-learn", "pandas", "numpy", "pyarrow", "psutil")
        },
        "val_ids_sha256": hashlib.sha256(va_ids.astype("<i8").tobytes()).hexdigest().upper(),
        "model_results": model_results,
        "status": "success" if n_ok == 3 else ("partial" if n_ok > 0 else "failed"),
    }
    res_path = out_dir / "phase7a_trees_logreg_results.json"
    res_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    manifest_out = {
        "run_id": RUN_ID,
        "generated_at": completed_at,
        "artifacts": {
            res_path.name: {"size_bytes": res_path.stat().st_size, "sha256": sha256_stream(res_path)},
            oof_path.name: {"size_bytes": oof_path.stat().st_size, "sha256": sha256_stream(oof_path)},
        },
        "remote_metadata": {
            "python_version": platform.python_version(),
            "started_at": started_at,
            "completed_at": completed_at,
            "peak_rss_mb": peak_rss_total,
        },
    }
    (out_dir / "artifact_manifest.json").write_text(json.dumps(manifest_out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("PHASE7A_TREES_LOGREG_COMPLETE", payload["status"], f"{n_ok}/3", payload["total_runtime_sec"])


if __name__ == "__main__":
    main()
'''
    return header + body


def build_mlp_cpu_script(project_root: Path, cfg: dict[str, Any], git_commit: str) -> str:
    header, _ = _common_remote_header(project_root, cfg, git_commit)
    body = r'''
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class TabularMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dims: list[int], dropout: float):
        super().__init__()
        layers = []
        d_prev = in_dim
        for h in hidden_dims:
            layers.append(nn.Linear(d_prev, h))
            layers.append(nn.LayerNorm(h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            d_prev = h
        layers.append(nn.Linear(d_prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _train_torch_mlp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    hidden_dims: list[int],
    dropout: float,
    lr: float,
    weight_decay: float,
    batch_size: int,
    max_epochs: int,
    patience: int,
    seed: int,
    max_wall_sec: float,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(4)

    model = TabularMLP(X_tr.shape[1], hidden_dims, dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    crit = nn.BCEWithLogitsLoss()

    ds_tr = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr.astype(np.float32)))
    loader_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, drop_last=False)
    X_val_t = torch.from_numpy(X_val)

    best_auc = -1.0
    best_epoch = 0
    best_state = None
    no_imp = 0
    history = []
    t_start = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        te0 = time.perf_counter()
        model.train()
        loss_sum = 0.0
        n_seen = 0
        for bx, by in loader_tr:
            opt.zero_grad()
            logits = model(bx)
            loss = crit(logits, by)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch}.")
            loss.backward()
            opt.step()
            loss_sum += float(loss.item()) * len(by)
            n_seen += len(by)

        model.eval()
        with torch.no_grad():
            val_probs = torch.sigmoid(model(X_val_t)).numpy().astype(np.float64)
        val_auc = float(roc_auc_score(y_val, val_probs))
        ep_sec = time.perf_counter() - te0
        history.append({
            "epoch": epoch,
            "train_bce": round(loss_sum / max(n_seen, 1), 6),
            "inner_val_auc": round(val_auc, 6),
            "epoch_sec": round(ep_sec, 3),
        })
        print(f"MLP_EPOCH {epoch}/{max_epochs} loss={loss_sum/max(n_seen,1):.5f} inner_auc={val_auc:.6f} sec={ep_sec:.2f}")

        if val_auc > best_auc + 1e-7:
            best_auc = val_auc
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

        if (time.perf_counter() - t_start) >= max_wall_sec:
            print(f"MLP_WALL_CAP_REACHED at epoch {epoch}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history, best_epoch, best_auc, (time.perf_counter() - t_start)


def main() -> None:
    started_at = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
    t0 = time.perf_counter()
    comp_dir = resolve_comp_dir("playground-series-s6e2")
    dev_df = load_verified_dev_df(comp_dir)

    fold = int(JOB_CFG["pilot_fold"])
    seed = int(JOB_CFG["seed"])
    inner_frac = float(JOB_CFG["inner_val_fraction"])
    fold_seed = seed + fold

    tr_mask = (dev_df["fold"] != fold).to_numpy()
    va_mask = (dev_df["fold"] == fold).to_numpy()
    X_tr = dev_df.loc[tr_mask, ALL_RAW_FEATURES].reset_index(drop=True)
    y_tr = dev_df.loc[tr_mask, "Heart Disease"].to_numpy(dtype=np.int8)
    X_va = dev_df.loc[va_mask, ALL_RAW_FEATURES].reset_index(drop=True)
    y_va = dev_df.loc[va_mask, "Heart Disease"].to_numpy(dtype=np.int8)
    va_ids = dev_df.loc[va_mask, "id"].to_numpy(dtype=np.int64)
    del dev_df
    gc.collect()

    in_tr_idx, in_va_idx = train_test_split(
        np.arange(len(X_tr)), test_size=inner_frac, stratify=y_tr, random_state=fold_seed
    )
    X_in_tr, y_in_tr = X_tr.iloc[in_tr_idx], y_tr[in_tr_idx]
    X_in_va, y_in_va = X_tr.iloc[in_va_idx], y_tr[in_va_idx]
    del X_tr, y_tr
    gc.collect()

    # Shared F05 nested inner-OOF fit strictly on inner training rows
    t_fe0 = time.perf_counter()
    fcfg = load_feature_config({"features": dict(JOB_CFG["f05_features"])})
    pipe = Phase5FeaturePipeline(fcfg)
    fe_in_tr, fe_in_va, fe_va, _ = pipe.fit_transform_fold(
        X_in_tr, y_in_tr, X_in_va, X_va, None, fold_seed=fold_seed
    )
    fe_sec = time.perf_counter() - t_fe0
    f05_cols = [c for c in pipe.feature_cols_ if c.startswith("f05_")]
    if not f05_cols:
        raise RuntimeError("F05 feature block produced zero engineered features.")

    # Train-only preprocessing: scale raw numerics + F05, one-hot 8 categoricals -> float32 dense
    num_cols = list(NUMERIC_COLS) + list(f05_cols)
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(CATEGORICAL_COLS)),
    ])
    X_in_tr_arr = pre.fit_transform(fe_in_tr).astype(np.float32)
    X_in_va_arr = pre.transform(fe_in_va).astype(np.float32)
    X_va_arr = pre.transform(fe_va).astype(np.float32)
    del fe_in_tr, fe_in_va, fe_va, X_in_tr, X_in_va, X_va
    gc.collect()

    proc = psutil.Process()
    pilot_cfg = dict(JOB_CFG["mlp_pilot"])
    full_cfg = dict(JOB_CFG["mlp_full"])

    # 1. Small pilot timing & stability probe BEFORE scaling
    rng = np.random.default_rng(fold_seed)
    n_sub = min(int(pilot_cfg["subset_rows"]), len(X_in_tr_arr))
    sub_idx = rng.choice(len(X_in_tr_arr), size=n_sub, replace=False)
    print(f"MLP_PILOT_START n_sub={n_sub} epochs={pilot_cfg['epochs']} in_dim={X_in_tr_arr.shape[1]}")
    _, p_hist, p_best_ep, p_best_auc, p_sec = _train_torch_mlp(
        X_in_tr_arr[sub_idx], y_in_tr[sub_idx], X_in_va_arr, y_in_va,
        hidden_dims=list(full_cfg["hidden_dims"]),
        dropout=float(full_cfg["dropout"]),
        lr=float(full_cfg["lr"]),
        weight_decay=float(full_cfg["weight_decay"]),
        batch_size=int(pilot_cfg["batch_size"]),
        max_epochs=int(pilot_cfg["epochs"]),
        patience=int(pilot_cfg["epochs"]),
        seed=fold_seed,
        max_wall_sec=300.0,
    )
    avg_pilot_ep_sec = p_sec / max(len(p_hist), 1)
    est_full_ep_sec = avg_pilot_ep_sec * (len(X_in_tr_arr) / max(n_sub, 1))
    est_full_total_sec = est_full_ep_sec * float(full_cfg["max_epochs"])
    pilot_summary = {
        "subset_rows": n_sub,
        "epochs_run": len(p_hist),
        "best_epoch": p_best_ep,
        "best_inner_val_auc": round(p_best_auc, 6),
        "pilot_time_sec": round(p_sec, 3),
        "est_full_epoch_sec": round(est_full_ep_sec, 3),
        "est_full_max_epochs_sec": round(est_full_total_sec, 1),
        "history": p_hist,
    }
    print("MLP_PILOT_DONE", json.dumps(pilot_summary))

    oof_frame = pd.DataFrame({
        "id": va_ids,
        "fold": np.full(len(va_ids), fold, dtype=np.int8),
        "target": y_va.astype(np.int8),
    })
    full_result = None
    status = "pilot_only_exceeded_budget"

    # 2. Scale to full fold-0 inner train if projected runtime is within budget
    if est_full_ep_sec * 10 <= float(pilot_cfg["max_full_est_sec"]):
        print(f"MLP_FULL_START n_train={len(X_in_tr_arr)} in_dim={X_in_tr_arr.shape[1]}")
        model, f_hist, best_ep, best_inner_auc, full_sec = _train_torch_mlp(
            X_in_tr_arr, y_in_tr, X_in_va_arr, y_in_va,
            hidden_dims=list(full_cfg["hidden_dims"]),
            dropout=float(full_cfg["dropout"]),
            lr=float(full_cfg["lr"]),
            weight_decay=float(full_cfg["weight_decay"]),
            batch_size=int(full_cfg["batch_size"]),
            max_epochs=int(full_cfg["max_epochs"]),
            patience=int(full_cfg["patience"]),
            seed=fold_seed,
            max_wall_sec=float(full_cfg["max_wall_sec"]),
        )
        t_inf0 = time.perf_counter()
        model.eval()
        with torch.no_grad():
            va_probs = torch.sigmoid(model(torch.from_numpy(X_va_arr))).numpy().astype(np.float64)
        infer_sec = time.perf_counter() - t_inf0
        if not np.isfinite(va_probs).all():
            raise RuntimeError("Non-finite predictions in full CPU MLP.")
        oof_frame["mlp_cpu_f05"] = va_probs
        auc = float(roc_auc_score(y_va, va_probs))
        clipped = np.clip(va_probs, 1e-15, 1.0 - 1e-15)
        full_result = {
            "status": "success",
            "fold": fold,
            "n_inner_train": int(len(X_in_tr_arr)),
            "n_inner_val": int(len(X_in_va_arr)),
            "n_val": int(len(y_va)),
            "n_input_features": int(X_in_tr_arr.shape[1]),
            "best_epoch": best_ep,
            "epochs_run": len(f_hist),
            "inner_val_auc": round(best_inner_auc, 6),
            "auc": round(auc, 6),
            "log_loss": round(float(log_loss(y_va, clipped)), 6),
            "brier_score": round(float(brier_score_loss(y_va, va_probs)), 6),
            "train_time_sec": round(full_sec, 3),
            "infer_time_sec": round(infer_sec, 3),
            "peak_rss_mb": get_peak_rss_mb(proc),
            "val_probs_sha256": hashlib.sha256(va_probs.tobytes()).hexdigest().upper(),
            "history": f_hist,
        }
        status = "success"
        print(f"MLP_FULL_DONE auc={auc:.6f} inner_auc={best_inner_auc:.6f} best_ep={best_ep} time={full_sec:.1f}s")

    completed_at = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
    peak_rss_total = get_peak_rss_mb(proc)
    out_dir = Path("/kaggle/working")
    oof_path = out_dir / "oof_fold0_phase7a_mlp_cpu.parquet"
    oof_frame.to_parquet(oof_path, index=False)

    payload = {
        "run_id": RUN_ID,
        "job_type": JOB_TYPE,
        "git_commit": GIT_COMMIT,
        "config_sha256": CONFIG_SHA256,
        "split_checksum": SPLIT_CHECKSUM,
        "dev_ids_sha256": EXPECTED_DEV_IDS_SHA256,
        "folds_arr_sha256": EXPECTED_FOLDS_ARR_SHA256,
        "train_dataset_sha256": EXPECTED_TRAIN_SHA256,
        "two_pass_id_first_loader": True,
        "synthetic_only": True,
        "external_data_used": False,
        "holdout_rows_included": 0,
        "pilot_fold": fold,
        "n_dev_rows": N_DEV,
        "shared_f05_fit_time_sec": round(fe_sec, 3),
        "n_f05_features": int(len(f05_cols)),
        "started_at": started_at,
        "completed_at": completed_at,
        "total_runtime_sec": round(time.perf_counter() - t0, 3),
        "peak_rss_mb": peak_rss_total,
        "hardware": {
            "os": platform.platform(),
            "python_version": platform.python_version(),
            "cpu_logical_cores": os.cpu_count(),
            "ram_total_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        },
        "package_versions": {
            p: importlib.metadata.version(p)
            for p in ("torch", "scikit-learn", "pandas", "numpy", "pyarrow", "psutil")
        },
        "val_ids_sha256": hashlib.sha256(va_ids.astype("<i8").tobytes()).hexdigest().upper(),
        "pilot_probe": pilot_summary,
        "model_results": {"mlp_cpu_f05": full_result} if full_result else {},
        "status": status,
    }
    res_path = out_dir / "phase7a_mlp_cpu_results.json"
    res_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    manifest_out = {
        "run_id": RUN_ID,
        "generated_at": completed_at,
        "artifacts": {
            res_path.name: {"size_bytes": res_path.stat().st_size, "sha256": sha256_stream(res_path)},
            oof_path.name: {"size_bytes": oof_path.stat().st_size, "sha256": sha256_stream(oof_path)},
        },
        "remote_metadata": {
            "python_version": platform.python_version(),
            "started_at": started_at,
            "completed_at": completed_at,
            "peak_rss_mb": peak_rss_total,
        },
    }
    (out_dir / "artifact_manifest.json").write_text(json.dumps(manifest_out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("PHASE7A_MLP_CPU_COMPLETE", status, payload["total_runtime_sec"])


if __name__ == "__main__":
    main()
'''
    return header + body


def _local_smoke(cfg: dict[str, Any]) -> dict[str, Any]:
    """Run synthetic local smoke test of F05 + preprocessing + model families without PyTorch."""
    from catboost import CatBoostClassifier
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, train_test_split
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, SplineTransformer, StandardScaler
    from xgboost import XGBClassifier

    from heart_disease_2026.smoke import make_synthetic_heart_dataset

    df = make_synthetic_heart_dataset(n_rows=320, seed=42)
    rng = np.random.default_rng(42)
    score = 0.04 * (df["Age"] - 55) + 0.9 * df["Exercise angina"] + 0.7 * df["ST depression"] + rng.normal(0, 0.8, len(df))
    df["Heart Disease"] = (score > np.median(score)).astype(np.int8)
    folds = np.zeros(len(df), dtype=np.int8)
    for f, (_, vi) in enumerate(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(df, df["Heart Disease"])):
        folds[vi] = f
    df["fold"] = folds

    tr_df = df[df["fold"] != 0]
    va_df = df[df["fold"] == 0]
    in_tr_i, in_va_i = train_test_split(np.arange(len(tr_df)), test_size=0.10, stratify=tr_df["Heart Disease"], random_state=42)
    X_in_tr = tr_df[ALL_RAW_FEATURES].iloc[in_tr_i]
    y_in_tr = tr_df["Heart Disease"].to_numpy()[in_tr_i]
    X_in_va = tr_df[ALL_RAW_FEATURES].iloc[in_va_i]
    y_in_va = tr_df["Heart Disease"].to_numpy()[in_va_i]
    X_va = va_df[ALL_RAW_FEATURES]
    y_va = va_df["Heart Disease"].to_numpy()

    fcfg = load_feature_config({"features": dict(cfg["f05_features"])})
    pipe = Phase5FeaturePipeline(fcfg)
    fe_in_tr, fe_in_va, fe_va, _ = pipe.fit_transform_fold(X_in_tr, y_in_tr, X_in_va, X_va, None, fold_seed=42)
    f05_cols = [c for c in pipe.feature_cols_ if c.startswith("f05_")]
    assert len(f05_cols) > 0

    out: dict[str, Any] = {"job_type": cfg["job_type"], "n_f05_features": len(f05_cols), "models": {}}
    if cfg["job_type"] == "trees_logreg":
        cb_tr, cb_in_va, cb_va = fe_in_tr.copy(), fe_in_va.copy(), fe_va.copy()
        for c in CATEGORICAL_COLS:
            cb_tr[c] = cb_tr[c].fillna(-1).astype("int32")
            cb_in_va[c] = cb_in_va[c].fillna(-1).astype("int32")
            cb_va[c] = cb_va[c].fillna(-1).astype("int32")
        cb = CatBoostClassifier(iterations=40, learning_rate=0.1, depth=4, random_seed=42, thread_count=4, verbose=0, allow_writing_files=False)
        cb.fit(cb_tr, y_in_tr, cat_features=CATEGORICAL_COLS, eval_set=(cb_in_va, y_in_va), use_best_model=True)
        out["models"]["catboost_f05"] = round(float(roc_auc_score(y_va, cb.predict_proba(cb_va)[:, 1])), 6)

        xgb = XGBClassifier(n_estimators=40, learning_rate=0.1, max_depth=4, tree_method="hist", eval_metric="auc", early_stopping_rounds=15, random_state=42, n_jobs=4)
        xgb.fit(fe_in_tr, y_in_tr, eval_set=[(fe_in_va, y_in_va)], verbose=False)
        out["models"]["xgb_f05"] = round(float(roc_auc_score(y_va, xgb.predict_proba(fe_va)[:, 1])), 6)

        pre = ColumnTransformer([
            ("splines", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("sp", SplineTransformer(n_knots=5, degree=3, include_bias=False))]), list(NUMERIC_COLS)),
            ("num_inter", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("poly", PolynomialFeatures(degree=2, interaction_only=True, include_bias=False))]), list(NUMERIC_COLS)),
            ("f05_scaled", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), f05_cols),
            ("cat_ohe", OneHotEncoder(handle_unknown="ignore"), list(CATEGORICAL_COLS)),
        ])
        lr = Pipeline([("pre", pre), ("clf", LogisticRegression(C=0.5, max_iter=500, random_state=42))])
        lr.fit(fe_in_tr, y_in_tr)
        out["models"]["enhanced_logreg_f05"] = round(float(roc_auc_score(y_va, lr.predict_proba(fe_va)[:, 1])), 6)
    else:
        pre = ColumnTransformer([
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), list(NUMERIC_COLS) + f05_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(CATEGORICAL_COLS)),
        ])
        Xtr_a = pre.fit_transform(fe_in_tr).astype(np.float32)
        Xva_a = pre.transform(fe_va).astype(np.float32)
        mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=100, random_state=42)
        mlp.fit(Xtr_a, y_in_tr)
        out["models"]["mlp_cpu_f05_sklearn_smoke"] = round(float(roc_auc_score(y_va, mlp.predict_proba(Xva_a)[:, 1])), 6)
        out["in_dim"] = int(Xtr_a.shape[1])
    return out


def _current_git_commit(project_root: Path) -> str:
    import shutil

    git_bin = shutil.which("git")
    if git_bin:
        proc = subprocess.run([git_bin, "-C", str(project_root), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    return "UNKNOWN"


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 7 Stage 7A Kaggle CPU pilot harness.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--project-root", type=str, default=".")
    parser.add_argument("--local-smoke", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--launch", action="store_true")
    args = parser.parse_args()

    root = Path(args.project_root).resolve()
    cfg = load_yaml_config(root / args.config if not Path(args.config).is_absolute() else args.config)

    if args.local_smoke:
        print(json.dumps(_local_smoke(cfg), indent=2))
        return

    git_commit = _current_git_commit(root)
    if cfg["job_type"] == "trees_logreg":
        script = build_trees_logreg_script(root, cfg, git_commit)
    elif cfg["job_type"] == "mlp_cpu":
        script = build_mlp_cpu_script(root, cfg, git_commit)
    else:
        raise ValueError(f"Unsupported job_type: {cfg['job_type']}")

    compile(script, f"{cfg['run_id']}_main.py", "exec")

    if args.prepare_only:
        preview_dir = root / "outputs" / "kaggle_staging" / f"{cfg['run_id']}_preview"
        preview_dir.mkdir(parents=True, exist_ok=True)
        out_path = preview_dir / "main.py"
        out_path.write_text(script, encoding="utf-8")
        marker = 'if __name__ == "__main__":'
        assert marker in script
        ns: dict[str, Any] = {}
        if cfg["job_type"] == "trees_logreg":
            exec(compile(script.split(marker)[0], str(out_path), "exec"), ns)
            exec_ok = all(k in ns for k in ("Phase5FeaturePipeline", "load_verified_dev_df", "main"))
        else:
            # Avoid importing torch locally (PyTorch not installed in local .venv; AST check verifies imports/defs).
            import ast
            ast.parse(script)
            exec_ok = "def _train_torch_mlp(" in script and "def load_verified_dev_df(" in script and "usecols=[\"id\"]" in script
        print(json.dumps({
            "run_id": cfg["run_id"],
            "prepared": str(out_path),
            "bytes": len(script.encode("utf-8")),
            "syntax_ok": True,
            "defs_ok": exec_ok,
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
