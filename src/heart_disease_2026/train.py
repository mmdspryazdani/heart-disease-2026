"""Reusable, config-driven training CLI (Phase 3 baselines + optional Phase 5 F01–F07 features).

Supports:
- lgbm (numeric raw baseline)
- lgbm_native_cat (controlled native-categorical comparison)
- xgb (CPU histogram boosting)
- catboost (explicit categorical declarations)
- logreg (fold-fitted StandardScaler + OneHotEncoder + LogisticRegression)

Strict leakage prevention:
- Baseline defaults use ONLY the original 13 predictors (unchanged when `feature_config` is None/disabled).
- Optional Phase 5 synthetic-only feature blocks F01–F07 (`DEC-012`) fit strictly inside each
  permitted training fold (for boosting, inner training rows only) with nested cross-fitting
  for supervised transforms (`F05`, `F07`).
- Uses an inner 10% stratified validation split strictly inside each outer training fold
  for early stopping, so outer validation fold labels NEVER influence iteration counts.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from pathlib import Path
from typing import Any

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "4")

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from heart_disease_2026.config import load_yaml_config
from heart_disease_2026.features import FeatureConfig, Phase5FeaturePipeline, load_feature_config
from heart_disease_2026.holdout_guard import load_development_dataset
from heart_disease_2026.logging_utils import get_memory_snapshot

NUMERIC_COLS = ["Age", "BP", "Cholesterol", "Max HR", "ST depression"]
CATEGORICAL_COLS = [
    "Sex",
    "Chest pain type",
    "FBS over 120",
    "EKG results",
    "Exercise angina",
    "Slope of ST",
    "Number of vessels fluro",
    "Thallium",
]
ALL_FEATURES = NUMERIC_COLS + CATEGORICAL_COLS


def _prepare_features_for_model(
    X_tr: pd.DataFrame,
    X_in_va: pd.DataFrame | None,
    X_va: pd.DataFrame,
    X_te: pd.DataFrame | None,
    model_family: str,
    feature_cols: list[str] | None = None,
    cat_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame, pd.DataFrame | None]:
    """Format predictors cleanly per model family (fit strictly on X_tr)."""
    cols = feature_cols if feature_cols is not None else ALL_FEATURES
    cats_to_use = cat_cols if cat_cols is not None else CATEGORICAL_COLS
    tr = X_tr[cols].copy()
    in_va = X_in_va[cols].copy() if X_in_va is not None else None
    va = X_va[cols].copy()
    te = X_te[cols].copy() if X_te is not None else None

    if model_family == "lgbm_native_cat":
        for col in cats_to_use:
            cats = sorted(tr[col].dropna().unique().tolist())
            dtype = pd.CategoricalDtype(categories=cats)
            tr[col] = tr[col].astype(dtype)
            if in_va is not None:
                in_va[col] = in_va[col].astype(dtype)
            va[col] = va[col].astype(dtype)
            if te is not None:
                te[col] = te[col].astype(dtype)
    elif model_family == "catboost":
        for col in cats_to_use:
            tr[col] = tr[col].fillna(-1).astype("int32")
            if in_va is not None:
                in_va[col] = in_va[col].fillna(-1).astype("int32")
            va[col] = va[col].fillna(-1).astype("int32")
            if te is not None:
                te[col] = te[col].fillna(-1).astype("int32")
    return tr, in_va, va, te


def fit_predict_one_fold(
    model_family: str,
    params: dict[str, Any],
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: pd.DataFrame,
    X_te: pd.DataFrame | None,
    fold_seed: int,
    inner_val_fraction: float = 0.10,
    early_stopping_rounds: int = 50,
    n_jobs: int = 4,
    feature_config: FeatureConfig | dict[str, Any] | str | Path | None = None,
) -> dict[str, Any]:
    """Fit one outer fold using strictly inner-train/inner-val early stopping (never outer X_va/y_va)."""
    n_jobs = min(int(n_jobs), 4)
    t_train_start = time.perf_counter()
    conv_warnings: list[str] = []
    best_iter: int | None = None

    feat_cfg = load_feature_config(feature_config)
    use_fe = feat_cfg.any_enabled
    enabled_blocks = feat_cfg.enabled_blocks()

    if model_family == "logreg":
        if use_fe:
            pipe = Phase5FeaturePipeline(feat_cfg)
            fe_tr, _, fe_va, fe_te = pipe.fit_transform_fold(
                X_tr, y_tr, None, X_va, X_te, fold_seed=fold_seed
            )
            num_cols = pipe.numeric_feature_cols_
            cat_cols = pipe.categorical_feature_cols_
            tr_df, _, va_df, te_df = _prepare_features_for_model(
                fe_tr, None, fe_va, fe_te, model_family,
                feature_cols=pipe.feature_cols_, cat_cols=cat_cols,
            )
            pre = ColumnTransformer(
                [
                    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
                    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
                ]
            )
            n_features = len(pipe.feature_cols_)
        else:
            tr_df, _, va_df, te_df = _prepare_features_for_model(X_tr, None, X_va, X_te, model_family)
            pre = ColumnTransformer(
                [
                    ("num", StandardScaler(), NUMERIC_COLS),
                    ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
                ]
            )
            n_features = len(ALL_FEATURES)
        clf = Pipeline(
            [
                ("pre", pre),
                (
                    "clf",
                    LogisticRegression(
                        C=float(params.get("C", 1.0)),
                        max_iter=int(params.get("max_iter", 1000)),
                        solver=str(params.get("solver", "lbfgs")),
                        random_state=fold_seed,
                    ),
                ),
            ]
        )
        with warnings.catch_warnings(record=True) as w_list:
            warnings.simplefilter("always", ConvergenceWarning)
            clf.fit(tr_df, y_tr)
            conv_warnings = [str(w.message) for w in w_list]
        train_time = time.perf_counter() - t_train_start
        t_inf = time.perf_counter()
        va_preds = clf.predict_proba(va_df)[:, 1]
        te_preds = clf.predict_proba(te_df)[:, 1] if te_df is not None else None
        infer_time = time.perf_counter() - t_inf
        best_iter = int(clf.named_steps["clf"].n_iter_[0])
        return {
            "val_preds": va_preds,
            "test_preds": te_preds,
            "train_time_sec": round(train_time, 3),
            "infer_time_sec": round(infer_time, 3),
            "best_iteration": best_iter,
            "warnings": conv_warnings,
            "feature_blocks_enabled": enabled_blocks,
            "n_features": n_features,
        }

    # Boosting models: create inner stratified split strictly inside outer training rows
    in_tr_idx, in_va_idx = train_test_split(
        np.arange(len(X_tr)),
        test_size=inner_val_fraction,
        stratify=y_tr,
        random_state=fold_seed,
    )
    X_in_tr, y_in_tr = X_tr.iloc[in_tr_idx], y_tr[in_tr_idx]
    X_in_va, y_in_va = X_tr.iloc[in_va_idx], y_tr[in_va_idx]
    if use_fe:
        # Fit Phase 5 features strictly on inner training rows so y_in_va and y_va never leak.
        pipe = Phase5FeaturePipeline(feat_cfg)
        fe_in_tr, fe_in_va, fe_va, fe_te = pipe.fit_transform_fold(
            X_in_tr, y_in_tr, X_in_va, X_va, X_te, fold_seed=fold_seed
        )
        active_cols = pipe.feature_cols_
        active_cat_cols = pipe.categorical_feature_cols_
        tr_df, in_va_df, va_df, te_df = _prepare_features_for_model(
            fe_in_tr, fe_in_va, fe_va, fe_te, model_family,
            feature_cols=active_cols, cat_cols=active_cat_cols,
        )
        n_features = len(active_cols)
    else:
        active_cat_cols = CATEGORICAL_COLS
        tr_df, in_va_df, va_df, te_df = _prepare_features_for_model(X_in_tr, X_in_va, X_va, X_te, model_family)
        n_features = len(ALL_FEATURES)

    if model_family in ("lgbm", "lgbm_native_cat"):
        model = lgb.LGBMClassifier(
            n_estimators=int(params.get("n_estimators", 3000)),
            learning_rate=float(params.get("learning_rate", 0.03)),
            num_leaves=int(params.get("num_leaves", 31)),
            subsample=float(params.get("subsample", 0.8)),
            subsample_freq=int(params.get("subsample_freq", 1)),
            colsample_bytree=float(params.get("colsample_bytree", 0.8)),
            min_child_samples=int(params.get("min_child_samples", 20)),
            random_state=fold_seed,
            n_jobs=n_jobs,
            verbose=-1,
        )
        cat_arg = active_cat_cols if model_family == "lgbm_native_cat" else "auto"
        model.fit(
            tr_df,
            y_in_tr,
            eval_set=[(in_va_df, y_in_va)],
            eval_metric="auc",
            categorical_feature=cat_arg,
            callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
        )
        best_iter = int(model.best_iteration_ or model.n_estimators)
        train_time = time.perf_counter() - t_train_start
        t_inf = time.perf_counter()
        va_preds = model.predict_proba(va_df)[:, 1]
        te_preds = model.predict_proba(te_df)[:, 1] if te_df is not None else None
        infer_time = time.perf_counter() - t_inf
    elif model_family == "xgb":
        model = XGBClassifier(
            n_estimators=int(params.get("n_estimators", 3000)),
            learning_rate=float(params.get("learning_rate", 0.03)),
            max_depth=int(params.get("max_depth", 6)),
            subsample=float(params.get("subsample", 0.8)),
            colsample_bytree=float(params.get("colsample_bytree", 0.8)),
            min_child_weight=float(params.get("min_child_weight", 1.0)),
            tree_method="hist",
            eval_metric="auc",
            early_stopping_rounds=early_stopping_rounds,
            random_state=fold_seed,
            n_jobs=n_jobs,
        )
        model.fit(tr_df, y_in_tr, eval_set=[(in_va_df, y_in_va)], verbose=False)
        best_iter = int((model.best_iteration + 1) if getattr(model, "best_iteration", None) is not None else model.n_estimators)
        train_time = time.perf_counter() - t_train_start
        t_inf = time.perf_counter()
        va_preds = model.predict_proba(va_df)[:, 1]
        te_preds = model.predict_proba(te_df)[:, 1] if te_df is not None else None
        infer_time = time.perf_counter() - t_inf
    elif model_family == "catboost":
        model = CatBoostClassifier(
            iterations=int(params.get("iterations", 3000)),
            learning_rate=float(params.get("learning_rate", 0.05)),
            depth=int(params.get("depth", 6)),
            l2_leaf_reg=float(params.get("l2_leaf_reg", 3.0)),
            eval_metric="AUC",
            early_stopping_rounds=early_stopping_rounds,
            random_seed=fold_seed,
            thread_count=n_jobs,
            verbose=0,
            allow_writing_files=False,
        )
        model.fit(tr_df, y_in_tr, cat_features=active_cat_cols, eval_set=(in_va_df, y_in_va), use_best_model=True)
        best_iter = int(model.get_best_iteration() + 1)
        train_time = time.perf_counter() - t_train_start
        t_inf = time.perf_counter()
        va_preds = model.predict_proba(va_df)[:, 1]
        te_preds = model.predict_proba(te_df)[:, 1] if te_df is not None else None
        infer_time = time.perf_counter() - t_inf
    else:
        raise ValueError(f"Unsupported model_family: {model_family}")

    return {
        "val_preds": va_preds,
        "test_preds": te_preds,
        "train_time_sec": round(train_time, 3),
        "infer_time_sec": round(infer_time, 3),
        "best_iteration": best_iter,
        "warnings": conv_warnings,
        "feature_blocks_enabled": enabled_blocks,
        "n_features": n_features,
    }


def run_cv_experiment(
    dev_df: pd.DataFrame,
    test_df: pd.DataFrame | None,
    model_family: str,
    params: dict[str, Any],
    folds_to_run: list[int] | None = None,
    base_seed: int = 42,
    inner_val_fraction: float = 0.10,
    early_stopping_rounds: int = 50,
    n_jobs: int = 4,
    id_col: str = "id",
    target_col: str = "Heart Disease",
    fold_col: str = "fold",
    feature_config: FeatureConfig | dict[str, Any] | str | Path | None = None,
) -> dict[str, Any]:
    """Run pilot-fold or full 5-fold CV strictly on the permitted development dataframe."""
    feat_cfg = load_feature_config(feature_config)
    selected_folds = folds_to_run if folds_to_run is not None else sorted(dev_df[fold_col].unique().tolist())
    oof_parts: list[pd.DataFrame] = []
    fold_metrics: list[dict[str, Any]] = []
    test_pred_accum = np.zeros(len(test_df), dtype=np.float64) if test_df is not None else None
    last_n_features = len(ALL_FEATURES)

    for f in selected_folds:
        tr_mask = dev_df[fold_col] != f
        va_mask = dev_df[fold_col] == f
        X_tr = dev_df.loc[tr_mask, ALL_FEATURES]
        y_tr = dev_df.loc[tr_mask, target_col].to_numpy(dtype=np.int8)
        X_va = dev_df.loc[va_mask, ALL_FEATURES]
        y_va = dev_df.loc[va_mask, target_col].to_numpy(dtype=np.int8)
        va_ids = dev_df.loc[va_mask, id_col].to_numpy(dtype=np.int64)
        X_te = test_df[ALL_FEATURES] if test_df is not None else None

        res = fit_predict_one_fold(
            model_family=model_family,
            params=params,
            X_tr=X_tr,
            y_tr=y_tr,
            X_va=X_va,
            X_te=X_te,
            fold_seed=base_seed + int(f),
            inner_val_fraction=inner_val_fraction,
            early_stopping_rounds=early_stopping_rounds,
            n_jobs=n_jobs,
            feature_config=feat_cfg,
        )
        last_n_features = int(res.get("n_features", len(ALL_FEATURES)))
        va_probs = res["val_preds"]
        clipped = np.clip(va_probs, 1e-15, 1.0 - 1e-15)
        fold_metrics.append(
            {
                "fold": int(f),
                "n_val": int(len(y_va)),
                "auc": round(float(roc_auc_score(y_va, va_probs)), 6),
                "log_loss": round(float(log_loss(y_va, clipped)), 6),
                "brier_score": round(float(brier_score_loss(y_va, va_probs)), 6),
                "train_time_sec": res["train_time_sec"],
                "infer_time_sec": res["infer_time_sec"],
                "best_iteration": res["best_iteration"],
                "warnings": res["warnings"],
            }
        )
        oof_parts.append(
            pd.DataFrame(
                {
                    "id": va_ids,
                    "fold": np.full(len(va_ids), int(f), dtype=np.int8),
                    "target": y_va.astype(np.int8),
                    "probability": va_probs.astype(np.float64),
                }
            )
        )
        if test_pred_accum is not None and res["test_preds"] is not None:
            test_pred_accum += res["test_preds"] / len(selected_folds)

    oof_df = pd.concat(oof_parts, axis=0, ignore_index=True).sort_values("id").reset_index(drop=True)
    aucs = [m["auc"] for m in fold_metrics]
    pooled_auc = float(roc_auc_score(oof_df["target"], oof_df["probability"]))
    pooled_ll = float(log_loss(oof_df["target"], np.clip(oof_df["probability"], 1e-15, 1.0 - 1e-15)))
    pooled_brier = float(brier_score_loss(oof_df["target"], oof_df["probability"]))

    test_pred_df = (
        pd.DataFrame({"id": test_df[id_col].to_numpy(dtype=np.int64), "probability": test_pred_accum})
        if test_df is not None and test_pred_accum is not None
        else None
    )

    return {
        "model_family": model_family,
        "folds_run": [int(f) for f in selected_folds],
        "fold_metrics": fold_metrics,
        "mean_auc": round(float(np.mean(aucs)), 6),
        "sd_auc": round(float(np.std(aucs, ddof=1)), 6) if len(aucs) > 1 else 0.0,
        "pooled_oof_auc": round(pooled_auc, 6),
        "pooled_log_loss": round(pooled_ll, 6),
        "pooled_brier_score": round(pooled_brier, 6),
        "total_train_time_sec": round(sum(m["train_time_sec"] for m in fold_metrics), 3),
        "total_infer_time_sec": round(sum(m["infer_time_sec"] for m in fold_metrics), 3),
        "feature_blocks_enabled": feat_cfg.enabled_blocks(),
        "n_features": last_n_features,
        "memory": get_memory_snapshot(),
        "oof_df": oof_df,
        "test_pred_df": test_pred_df,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Config-driven Phase 3 baseline training CLI.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--pilot-only", action="store_true")
    parser.add_argument("--project-root", type=str, default=".")
    args = parser.parse_args()

    root = Path(args.project_root).resolve()
    cfg = load_yaml_config(root / args.config if not Path(args.config).is_absolute() else args.config)
    dev_df = load_development_dataset(
        root / "data/processed/development.parquet",
        root / "outputs/splits/dev_folds.parquet",
        root / "outputs/splits/split_manifest.json",
    )
    folds = [0] if args.pilot_only else None
    out = run_cv_experiment(
        dev_df=dev_df,
        test_df=None,
        model_family=cfg["model_family"],
        params=cfg.get("params", {}),
        folds_to_run=folds,
        base_seed=int(cfg.get("seed", 42)),
        inner_val_fraction=float(cfg.get("inner_val_fraction", 0.10)),
        early_stopping_rounds=int(cfg.get("early_stopping_rounds", 50)),
        n_jobs=int(cfg.get("n_jobs", 4)),
        feature_config=cfg.get("features"),
    )
    summary = {k: v for k, v in out.items() if k not in ("oof_df", "test_pred_df")}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
