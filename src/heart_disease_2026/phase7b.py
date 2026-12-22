"""Phase 7 Stage 7B Kaggle CPU five-fold confirmation harness (folds 1–4, DEC-017).

Completes folds 1, 2, 3, 4 across 3 bounded private free Kaggle CPU jobs (<=3600s each,
4 threads, GPU/TPU/internet off, zero retries, zero external data, zero holdout access,
zero raw uploads, zero test predictions):
  1. `catboost_f05`: CatBoost (F05)
  2. `xgb_logreg_f05`: XGBoost (F05) + Enhanced Logistic Regression (F05)
  3. `mlp_cpu_f05`: PyTorch CPU MLP (F05)

Exact unchanged Stage 7A recipes (`fold_seed = 42 + f`). Verified matching Stage 7A fold-0
OOFs and saved Phase 5B LightGBM (F05) 5-fold OOF are reused locally during closeout.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from heart_disease_2026.config import load_yaml_config
from heart_disease_2026.features import (
    ALL_RAW_FEATURES,
    CATEGORICAL_COLS,
    NUMERIC_COLS,
    Phase5FeaturePipeline,
    load_feature_config,
)
from heart_disease_2026.kaggle_runner import push_private_kernel
from heart_disease_2026.phase7a import _common_remote_header


def build_catboost_or_xgb_logreg_script(project_root: Path, cfg: dict[str, Any], git_commit: str) -> str:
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

    folds = [int(f) for f in JOB_CFG["folds"]]
    seed = int(JOB_CFG["seed"])
    inner_frac = float(JOB_CFG["inner_val_fraction"])
    es_rounds = int(JOB_CFG["early_stopping_rounds"])
    n_jobs = min(int(JOB_CFG["n_jobs"]), 4)
    m_cfgs = dict(JOB_CFG["models"])
    model_names = list(m_cfgs.keys())
    proc = psutil.Process()

    f_mask_all = dev_df["fold"].isin(folds).to_numpy()
    oof_frame = pd.DataFrame({
        "id": dev_df.loc[f_mask_all, "id"].to_numpy(dtype=np.int64),
        "fold": dev_df.loc[f_mask_all, "fold"].to_numpy(dtype=np.int8),
        "target": dev_df.loc[f_mask_all, "Heart Disease"].to_numpy(dtype=np.int8),
    }).sort_values("id").reset_index(drop=True)
    for mn in model_names:
        oof_frame[mn] = np.full(len(oof_frame), np.nan, dtype=np.float64)

    per_model_folds = {mn: [] for mn in model_names}
    failures = {}
    fcfg = load_feature_config({"features": dict(JOB_CFG["f05_features"])})

    for f in folds:
        fold_seed = seed + f
        tr_mask = (dev_df["fold"] != f).to_numpy()
        va_mask = (dev_df["fold"] == f).to_numpy()
        X_tr = dev_df.loc[tr_mask, ALL_RAW_FEATURES].reset_index(drop=True)
        y_tr = dev_df.loc[tr_mask, "Heart Disease"].to_numpy(dtype=np.int8)
        X_va = dev_df.loc[va_mask, ALL_RAW_FEATURES].reset_index(drop=True)
        y_va = dev_df.loc[va_mask, "Heart Disease"].to_numpy(dtype=np.int8)
        va_ids = dev_df.loc[va_mask, "id"].to_numpy(dtype=np.int64)

        in_tr_idx, in_va_idx = train_test_split(
            np.arange(len(X_tr)), test_size=inner_frac, stratify=y_tr, random_state=fold_seed
        )
        X_in_tr, y_in_tr = X_tr.iloc[in_tr_idx], y_tr[in_tr_idx]
        X_in_va, y_in_va = X_tr.iloc[in_va_idx], y_tr[in_va_idx]
        del X_tr, y_tr
        gc.collect()

        t_fe0 = time.perf_counter()
        pipe = Phase5FeaturePipeline(fcfg)
        fe_in_tr, fe_in_va, fe_va, _ = pipe.fit_transform_fold(
            X_in_tr, y_in_tr, X_in_va, X_va, None, fold_seed=fold_seed
        )
        fe_sec = time.perf_counter() - t_fe0
        f05_cols = [c for c in pipe.feature_cols_ if c.startswith("f05_")]
        if not f05_cols:
            raise RuntimeError(f"Fold {f}: F05 produced zero features.")
        del X_in_tr, X_in_va, X_va
        gc.collect()

        oof_va_idx = (oof_frame["fold"] == f).to_numpy()
        if not np.array_equal(oof_frame.loc[oof_va_idx, "id"].to_numpy(dtype=np.int64), va_ids):
            raise RuntimeError(f"Fold {f}: OOF ID alignment mismatch.")

        for mn in model_names:
            t_m0 = time.perf_counter()
            mp = dict(m_cfgs[mn])
            conv_warnings = []
            print(f"FOLD_MODEL_START fold={f} model={mn}")
            try:
                if mn == "catboost_f05":
                    tr_m, in_va_m, va_m = fe_in_tr.copy(), fe_in_va.copy(), fe_va.copy()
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
                elif mn == "xgb_f05":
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
                elif mn == "enhanced_logreg_f05":
                    raw_num = list(NUMERIC_COLS)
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
                        ("f05_scaled", f05_pipe, list(f05_cols)),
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
                else:
                    raise ValueError(f"Unsupported model: {mn}")

                if not np.isfinite(va_probs).all():
                    raise RuntimeError(f"Non-finite predictions in {mn} fold {f}.")
                oof_frame.loc[oof_va_idx, mn] = va_probs
                auc = float(roc_auc_score(y_va, va_probs))
                clipped = np.clip(va_probs, 1e-15, 1.0 - 1e-15)
                per_model_folds[mn].append({
                    "fold": f,
                    "n_inner_train": int(len(y_in_tr)),
                    "n_inner_val": int(len(y_in_va)),
                    "n_val": int(len(y_va)),
                    "n_f05_features": int(len(f05_cols)),
                    "n_model_features": n_model_feats,
                    "f05_fit_time_sec": round(fe_sec, 3),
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
                })
                print(f"FOLD_MODEL_DONE fold={f} model={mn} auc={auc:.6f} iter={best_iter} time={time.perf_counter() - t_m0:.1f}s")
                gc.collect()
            except Exception as exc:
                failures.setdefault(mn, []).append({"fold": f, "error_type": type(exc).__name__, "error": str(exc)})
                print(f"FOLD_MODEL_FAILED fold={f} model={mn}: {type(exc).__name__}: {exc}")

        del fe_in_tr, fe_in_va, fe_va, pipe, y_in_tr, y_in_va, y_va
        gc.collect()

    completed_at = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
    peak_rss_total = get_peak_rss_mb(proc)
    out_dir = Path("/kaggle/working")
    oof_path = out_dir / f"oof_f1_4_{JOB_TYPE}.parquet"
    oof_frame.to_parquet(oof_path, index=False)

    n_ok = sum(len(v) for v in per_model_folds.values())
    n_exp = len(model_names) * len(folds)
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
        "folds": folds,
        "n_jobs_completed": n_ok,
        "n_jobs_expected": n_exp,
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
            for p in ("catboost", "xgboost", "scikit-learn", "pandas", "numpy", "pyarrow", "psutil")
        },
        "val_ids_sha256": hashlib.sha256(oof_frame["id"].to_numpy(dtype="<i8").tobytes()).hexdigest().upper(),
        "per_model_folds": per_model_folds,
        "failures": failures,
        "status": "success" if n_ok == n_exp and not failures else ("partial" if n_ok > 0 else "failed"),
    }
    res_path = out_dir / f"phase7b_{JOB_TYPE}_results.json"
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
    print("PHASE7B_COMPLETE", JOB_TYPE, payload["status"], f"{n_ok}/{n_exp}", payload["total_runtime_sec"])


if __name__ == "__main__":
    main()
'''
    return header + body


def build_mlp_cpu_f1_4_script(project_root: Path, cfg: dict[str, Any], git_commit: str) -> str:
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
        if not np.isfinite(val_probs).all():
            raise RuntimeError(f"Non-finite inner val predictions at epoch {epoch}.")
        val_auc = float(roc_auc_score(y_val, val_probs))
        ep_sec = time.perf_counter() - te0
        history.append({
            "epoch": epoch,
            "train_bce": round(loss_sum / max(n_seen, 1), 6),
            "inner_val_auc": round(val_auc, 6),
            "epoch_sec": round(ep_sec, 3),
        })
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
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history, best_epoch, best_auc, (time.perf_counter() - t_start)


def main() -> None:
    started_at = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
    t0 = time.perf_counter()
    comp_dir = resolve_comp_dir("playground-series-s6e2")
    dev_df = load_verified_dev_df(comp_dir)

    folds = [int(f) for f in JOB_CFG["folds"]]
    seed = int(JOB_CFG["seed"])
    inner_frac = float(JOB_CFG["inner_val_fraction"])
    full_cfg = dict(JOB_CFG["mlp_full"])
    proc = psutil.Process()

    f_mask_all = dev_df["fold"].isin(folds).to_numpy()
    oof_frame = pd.DataFrame({
        "id": dev_df.loc[f_mask_all, "id"].to_numpy(dtype=np.int64),
        "fold": dev_df.loc[f_mask_all, "fold"].to_numpy(dtype=np.int8),
        "target": dev_df.loc[f_mask_all, "Heart Disease"].to_numpy(dtype=np.int8),
        "mlp_cpu_f05": np.full(int(f_mask_all.sum()), np.nan, dtype=np.float64),
    }).sort_values("id").reset_index(drop=True)

    per_model_folds = {"mlp_cpu_f05": []}
    failures = {}
    fcfg = load_feature_config({"features": dict(JOB_CFG["f05_features"])})

    for f in folds:
        fold_seed = seed + f
        t_f0 = time.perf_counter()
        print(f"FOLD_START fold={f} model=mlp_cpu_f05")
        try:
            tr_mask = (dev_df["fold"] != f).to_numpy()
            va_mask = (dev_df["fold"] == f).to_numpy()
            X_tr = dev_df.loc[tr_mask, ALL_RAW_FEATURES].reset_index(drop=True)
            y_tr = dev_df.loc[tr_mask, "Heart Disease"].to_numpy(dtype=np.int8)
            X_va = dev_df.loc[va_mask, ALL_RAW_FEATURES].reset_index(drop=True)
            y_va = dev_df.loc[va_mask, "Heart Disease"].to_numpy(dtype=np.int8)
            va_ids = dev_df.loc[va_mask, "id"].to_numpy(dtype=np.int64)

            in_tr_idx, in_va_idx = train_test_split(
                np.arange(len(X_tr)), test_size=inner_frac, stratify=y_tr, random_state=fold_seed
            )
            X_in_tr, y_in_tr = X_tr.iloc[in_tr_idx], y_tr[in_tr_idx]
            X_in_va, y_in_va = X_tr.iloc[in_va_idx], y_tr[in_va_idx]
            del X_tr, y_tr
            gc.collect()

            t_fe0 = time.perf_counter()
            pipe = Phase5FeaturePipeline(fcfg)
            fe_in_tr, fe_in_va, fe_va, _ = pipe.fit_transform_fold(
                X_in_tr, y_in_tr, X_in_va, X_va, None, fold_seed=fold_seed
            )
            fe_sec = time.perf_counter() - t_fe0
            f05_cols = [c for c in pipe.feature_cols_ if c.startswith("f05_")]
            if not f05_cols:
                raise RuntimeError(f"Fold {f}: F05 produced zero features.")

            num_cols = list(NUMERIC_COLS) + list(f05_cols)
            pre = ColumnTransformer([
                ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(CATEGORICAL_COLS)),
            ])
            X_in_tr_arr = pre.fit_transform(fe_in_tr).astype(np.float32)
            X_in_va_arr = pre.transform(fe_in_va).astype(np.float32)
            X_va_arr = pre.transform(fe_va).astype(np.float32)
            del fe_in_tr, fe_in_va, fe_va, X_in_tr, X_in_va, X_va, pipe
            gc.collect()

            model, hist, best_ep, best_inner_auc, train_sec = _train_torch_mlp(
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
                raise RuntimeError(f"Non-finite predictions in mlp_cpu_f05 fold {f}.")

            oof_va_idx = (oof_frame["fold"] == f).to_numpy()
            if not np.array_equal(oof_frame.loc[oof_va_idx, "id"].to_numpy(dtype=np.int64), va_ids):
                raise RuntimeError(f"Fold {f}: OOF ID alignment mismatch.")
            oof_frame.loc[oof_va_idx, "mlp_cpu_f05"] = va_probs

            auc = float(roc_auc_score(y_va, va_probs))
            clipped = np.clip(va_probs, 1e-15, 1.0 - 1e-15)
            per_model_folds["mlp_cpu_f05"].append({
                "fold": f,
                "n_inner_train": int(len(X_in_tr_arr)),
                "n_inner_val": int(len(X_in_va_arr)),
                "n_val": int(len(y_va)),
                "n_input_features": int(X_in_tr_arr.shape[1]),
                "f05_fit_time_sec": round(fe_sec, 3),
                "best_epoch": best_ep,
                "epochs_run": len(hist),
                "inner_val_auc": round(best_inner_auc, 6),
                "auc": round(auc, 6),
                "log_loss": round(float(log_loss(y_va, clipped)), 6),
                "brier_score": round(float(brier_score_loss(y_va, va_probs)), 6),
                "train_time_sec": round(train_sec, 3),
                "infer_time_sec": round(infer_sec, 3),
                "total_model_time_sec": round(time.perf_counter() - t_f0, 3),
                "peak_rss_mb": get_peak_rss_mb(proc),
                "val_probs_sha256": hashlib.sha256(va_probs.tobytes()).hexdigest().upper(),
                "warnings": [],
                "history": hist,
            })
            print(f"FOLD_DONE fold={f} model=mlp_cpu_f05 auc={auc:.6f} best_ep={best_ep}/{len(hist)} time={time.perf_counter() - t_f0:.1f}s")
            del model, X_in_tr_arr, X_in_va_arr, X_va_arr, y_in_tr, y_in_va, y_va
            gc.collect()
        except Exception as exc:
            failures.setdefault("mlp_cpu_f05", []).append({"fold": f, "error_type": type(exc).__name__, "error": str(exc)})
            print(f"FOLD_FAILED fold={f} model=mlp_cpu_f05: {type(exc).__name__}: {exc}")

    completed_at = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
    peak_rss_total = get_peak_rss_mb(proc)
    out_dir = Path("/kaggle/working")
    oof_path = out_dir / "oof_f1_4_mlp_cpu_f05.parquet"
    oof_frame.to_parquet(oof_path, index=False)

    n_ok = len(per_model_folds["mlp_cpu_f05"])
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
        "folds": folds,
        "n_jobs_completed": n_ok,
        "n_jobs_expected": len(folds),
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
        "val_ids_sha256": hashlib.sha256(oof_frame["id"].to_numpy(dtype="<i8").tobytes()).hexdigest().upper(),
        "per_model_folds": per_model_folds,
        "warnings": [],
        "failures": failures,
        "status": "success" if n_ok == len(folds) and not failures else ("partial" if n_ok > 0 else "failed"),
    }
    res_path = out_dir / "phase7b_mlp_cpu_f05_results.json"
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
    print("PHASE7B_COMPLETE", JOB_TYPE, payload["status"], f"{n_ok}/{len(folds)}", payload["total_runtime_sec"])


if __name__ == "__main__":
    main()
'''
    return header + body


def _current_git_commit(project_root: Path) -> str:
    import shutil

    git_bin = shutil.which("git")
    if git_bin:
        proc = subprocess.run([git_bin, "-C", str(project_root), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    return "UNKNOWN"


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 7 Stage 7B Kaggle CPU confirmation harness (folds 1-4).")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--project-root", type=str, default=".")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--launch", action="store_true")
    args = parser.parse_args()

    root = Path(args.project_root).resolve()
    cfg = load_yaml_config(root / args.config if not Path(args.config).is_absolute() else args.config)
    git_commit = _current_git_commit(root)

    if cfg["job_type"] in ("catboost_f05", "xgb_logreg_f05"):
        script = build_catboost_or_xgb_logreg_script(root, cfg, git_commit)
    elif cfg["job_type"] == "mlp_cpu_f05":
        script = build_mlp_cpu_f1_4_script(root, cfg, git_commit)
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
        if cfg["job_type"] in ("catboost_f05", "xgb_logreg_f05"):
            ns: dict[str, Any] = {}
            exec(compile(script.split(marker)[0], str(out_path), "exec"), ns)
            defs_ok = all(k in ns for k in ("Phase5FeaturePipeline", "load_verified_dev_df", "main"))
        else:
            import ast
            ast.parse(script)
            defs_ok = "def _train_torch_mlp(" in script and "def load_verified_dev_df(" in script and 'usecols=["id"]' in script
        print(json.dumps({
            "run_id": cfg["run_id"],
            "prepared": str(out_path),
            "bytes": len(script.encode("utf-8")),
            "syntax_ok": True,
            "defs_ok": defs_ok,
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
