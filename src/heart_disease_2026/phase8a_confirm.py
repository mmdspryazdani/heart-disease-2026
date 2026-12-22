"""Phase 8 Stage 8A CatBoost (F05) five-fold confirmation harness (DEC-020).

Enforces:
- Private free Kaggle CPU only (is_private=True, enable_gpu=False, enable_internet=False, 4 threads).
- Exact per-job external timeout enforcement (3000s confirm, soft cutoff 2700s from job start incl. setup).
- Two-pass ID-first fail-closed CSV loader (usecols=["id"] -> skiprows).
- Exact fixed folds [0, 1, 2, 3, 4], seed=42, fold seed=42+f, nested 5-fold inner OOF F05.
- Inner 10% stratified early stopping strictly inside each outer training fold.
- Saves ID-aligned 5-fold OOF parquet (id, fold, target, pred_col), JSON summary, and SHA-256 manifest.
- Zero test predictions, zero holdout access, zero external data, zero tuning.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

from heart_disease_2026.config import load_yaml_config
from heart_disease_2026.kaggle_runner import KaggleSafetyError, push_private_kernel
from heart_disease_2026.phase7a import _common_remote_header


def validate_phase8a_confirm_config(cfg: dict[str, Any]) -> None:
    """Fail-closed validation of Stage 8A five-fold confirmation caps."""
    timeout_s = int(cfg["timeout_seconds"])
    soft_s = int(cfg["soft_cutoff_seconds"])
    n_jobs = int(cfg["n_jobs"])
    folds = [int(f) for f in cfg["folds"]]
    if timeout_s <= 0 or timeout_s > 3000:
        raise KaggleSafetyError(f"Stage 8A confirm timeout_seconds={timeout_s} exceeds cap 3000s.")
    if soft_s <= 0 or soft_s > timeout_s - 300:
        raise KaggleSafetyError(
            f"soft_cutoff_seconds={soft_s} must be at least 300s below timeout_seconds={timeout_s}."
        )
    if folds != [0, 1, 2, 3, 4]:
        raise KaggleSafetyError(f"Confirmation must run exact fixed folds [0, 1, 2, 3, 4], got {folds}.")
    if n_jobs < 1 or n_jobs > 4:
        raise KaggleSafetyError(f"n_jobs={n_jobs} must be in [1, 4].")
    if cfg.get("role") not in {"primary", "exploratory"}:
        raise KaggleSafetyError(f"Invalid role={cfg.get('role')!r}; must be 'primary' or 'exploratory'.")
    mp = dict(cfg["model_params"])
    if mp.get("bootstrap_type") == "Bernoulli" and "subsample" not in mp:
        raise KaggleSafetyError("Bernoulli bootstrap requires 'subsample'.")
    if mp.get("bootstrap_type") == "Bayesian" and "bagging_temperature" not in mp:
        raise KaggleSafetyError("Bayesian bootstrap requires 'bagging_temperature'.")


def build_phase8a_confirm_script(project_root: Path, cfg: dict[str, Any], git_commit: str) -> str:
    validate_phase8a_confirm_config(cfg)
    header, _ = _common_remote_header(project_root, cfg, git_commit)
    header = header.replace(
        f'"""Phase 7 Stage 7A Kaggle CPU Pilot (fold=0) — {cfg["job_type"]} (DEC-016).',
        f'"""Phase 8 Stage 8A CatBoost (F05) Five-Fold Confirmation — {cfg["role"]} t{cfg["source_trial_number"]} (DEC-020).',
        1,
    )
    body = r'''
from catboost import CatBoostClassifier


def _compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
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


def main() -> None:
    job_t0 = time.monotonic()
    started_at = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
    proc = psutil.Process()

    soft_cutoff_sec = float(JOB_CFG["soft_cutoff_seconds"])
    timeout_sec = int(JOB_CFG["timeout_seconds"])
    folds = [int(f) for f in JOB_CFG["folds"]]
    seed = int(JOB_CFG["seed"])
    inner_frac = float(JOB_CFG["inner_val_fraction"])
    n_jobs = min(int(JOB_CFG["n_jobs"]), 4)
    role = str(JOB_CFG["role"])
    trial_num = int(JOB_CFG["source_trial_number"])
    pred_col = f"catboost_f05_t{trial_num}_{role}"
    fixed = dict(JOB_CFG["fixed_params"])
    model_params = dict(JOB_CFG["model_params"])
    out_dir = Path(os.environ.get("HD2026_OUTPUT_DIR", "/kaggle/working"))
    out_dir.mkdir(parents=True, exist_ok=True)
    oof_path = out_dir / str(JOB_CFG["oof_filename"])
    results_path = out_dir / str(JOB_CFG["results_filename"])
    manifest_path = out_dir / "artifact_manifest.json"

    # 1. Verified two-pass ID-first load (zero holdout rows parsed/materialized)
    comp_dir = resolve_comp_dir("playground-series-s6e2")
    dev_df = load_verified_dev_df(comp_dir)

    oof_frame = pd.DataFrame({
        "id": dev_df["id"].to_numpy(dtype=np.int64),
        "fold": dev_df["fold"].to_numpy(dtype=np.int8),
        "target": dev_df["Heart Disease"].to_numpy(dtype=np.int8),
        pred_col: np.full(len(dev_df), np.nan, dtype=np.float64),
    }).sort_values("id").reset_index(drop=True)

    fcfg = load_feature_config({"features": dict(JOB_CFG["f05_features"])})
    fold_metrics = []
    fold_times = []
    stopped_by_cutoff = False

    def _flush(status_label: str) -> None:
        valid_mask = oof_frame[pred_col].notna().to_numpy()
        pooled_metrics = None
        f1_4_metrics = None
        if int(valid_mask.sum()) == len(oof_frame):
            yt = oof_frame["target"].to_numpy(dtype=np.int8)
            yp = oof_frame[pred_col].to_numpy(dtype=np.float64)
            aucs = [float(fm["auc"]) for fm in fold_metrics]
            pooled_metrics = {
                "n_rows": int(len(yt)),
                "pooled_oof_auc": round(float(roc_auc_score(yt, yp)), 8),
                "mean_auc": round(float(np.mean(aucs)), 8),
                "sd_auc": round(float(np.std(aucs, ddof=1)), 8) if len(aucs) > 1 else 0.0,
                "log_loss": round(float(log_loss(yt, yp)), 8),
                "brier_score": round(float(brier_score_loss(yt, yp)), 8),
                "mean_pred": round(float(np.mean(yp)), 8),
                "observed_prev": round(float(np.mean(yt)), 8),
                "ece_10bin": round(_compute_ece(yt, yp, 10), 8),
            }
            m14 = (oof_frame["fold"] != 0).to_numpy()
            yt14, yp14 = yt[m14], yp[m14]
            aucs14 = [float(fm["auc"]) for fm in fold_metrics if int(fm["fold"]) != 0]
            f1_4_metrics = {
                "n_rows": int(len(yt14)),
                "note": "IN_TUNING_DESCRIPTIVE_ONLY (folds 1-4 were outer train for fold=0 tuning)",
                "pooled_oof_auc": round(float(roc_auc_score(yt14, yp14)), 8),
                "mean_auc": round(float(np.mean(aucs14)), 8),
                "sd_auc": round(float(np.std(aucs14, ddof=1)), 8) if len(aucs14) > 1 else 0.0,
                "log_loss": round(float(log_loss(yt14, yp14)), 8),
                "brier_score": round(float(brier_score_loss(yt14, yp14)), 8),
                "mean_pred": round(float(np.mean(yp14)), 8),
                "observed_prev": round(float(np.mean(yt14)), 8),
            }

        completed_at = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
        payload = {
            "run_id": RUN_ID,
            "role": role,
            "source_trial_number": trial_num,
            "source_run_id": str(JOB_CFG["source_run_id"]),
            "pred_col": pred_col,
            "git_commit": GIT_COMMIT,
            "config_sha256": CONFIG_SHA256,
            "split_checksum": SPLIT_CHECKSUM,
            "two_pass_id_first_loader": True,
            "holdout_rows_included": 0,
            "external_data_used": False,
            "synthetic_only": True,
            "test_predictions_generated": False,
            "timeout_seconds": timeout_sec,
            "soft_cutoff_seconds": soft_cutoff_sec,
            "stopped_by_cutoff": stopped_by_cutoff,
            "status": status_label,
            "folds_completed": [int(fm["fold"]) for fm in fold_metrics],
            "model_params": model_params,
            "fixed_params": fixed,
            "fold_metrics": fold_metrics,
            "full_5fold_descriptive": pooled_metrics,
            "folds_1_4_descriptive_in_tuning": f1_4_metrics,
            "elapsed_sec": round(time.monotonic() - job_t0, 3),
            "peak_rss_mb": get_peak_rss_mb(proc),
            "hardware": {
                "os": platform.platform(),
                "python_version": platform.python_version(),
                "cpu_logical_cores": os.cpu_count(),
                "catboost_version": importlib.metadata.version("catboost"),
            },
            "started_at": started_at,
            "completed_at": completed_at,
        }
        results_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        oof_frame.to_parquet(oof_path, index=False)
        artifacts = {}
        for p in (results_path, oof_path):
            artifacts[p.name] = {"size_bytes": p.stat().st_size, "sha256": sha256_stream(p)}
        manifest = {
            "run_id": RUN_ID,
            "generated_at": completed_at,
            "artifacts": artifacts,
            "remote_metadata": {
                "python_version": platform.python_version(),
                "started_at": started_at,
                "completed_at": completed_at,
                "peak_rss_mb": get_peak_rss_mb(proc),
            },
        }
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    for f in folds:
        elapsed = time.monotonic() - job_t0
        est_next = max(180.0, float(np.percentile(fold_times, 90)) if fold_times else 210.0)
        if elapsed + est_next > soft_cutoff_sec:
            stopped_by_cutoff = True
            print(f"SOFT_CUTOFF_STOP before fold={f} elapsed={elapsed:.1f}s")
            break

        t_f0 = time.perf_counter()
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
        X_in_tr, y_in_tr = X_tr.iloc[in_tr_idx].reset_index(drop=True), y_tr[in_tr_idx]
        X_in_va, y_in_va = X_tr.iloc[in_va_idx].reset_index(drop=True), y_tr[in_va_idx]
        del X_tr, y_tr
        gc.collect()

        t_fe0 = time.perf_counter()
        pipe = Phase5FeaturePipeline(fcfg)
        fe_in_tr, fe_in_va, fe_va, _ = pipe.fit_transform_fold(
            X_in_tr, y_in_tr, X_in_va, X_va, None, fold_seed=fold_seed
        )
        fe_sec = round(time.perf_counter() - t_fe0, 3)
        f05_cols = [c for c in pipe.feature_cols_ if c.startswith("f05_")]
        if not f05_cols:
            raise RuntimeError(f"Fold {f}: F05 produced zero features.")
        for c in CATEGORICAL_COLS:
            fe_in_tr[c] = fe_in_tr[c].fillna(-1).astype("int32")
            fe_in_va[c] = fe_in_va[c].fillna(-1).astype("int32")
            fe_va[c] = fe_va[c].fillna(-1).astype("int32")
        del X_in_tr, X_in_va, X_va
        gc.collect()

        cb_kwargs = dict(
            iterations=int(fixed["iterations"]),
            early_stopping_rounds=int(fixed["early_stopping_rounds"]),
            loss_function=str(fixed["loss_function"]),
            eval_metric=str(fixed["eval_metric"]),
            thread_count=n_jobs,
            random_seed=fold_seed,
            verbose=False,
            allow_writing_files=False,
            cat_features=CATEGORICAL_COLS,
            **model_params,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            clf = CatBoostClassifier(**cb_kwargs)
            clf.fit(
                fe_in_tr,
                y_in_tr,
                eval_set=(fe_in_va, y_in_va),
                use_best_model=True,
                verbose=False,
            )
            va_preds = clf.predict_proba(fe_va)[:, 1]
        n_warn = len(caught)
        if not np.isfinite(va_preds).all():
            raise RuntimeError(f"Fold {f}: non-finite predictions detected.")

        oof_idx = (oof_frame["fold"] == f).to_numpy()
        if not np.array_equal(oof_frame.loc[oof_idx, "id"].to_numpy(dtype=np.int64), va_ids):
            raise RuntimeError(f"Fold {f}: OOF ID alignment mismatch.")
        oof_frame.loc[oof_idx, pred_col] = va_preds

        raw_best_iter = clf.get_best_iteration()
        best_iter = int(raw_best_iter) + 1 if raw_best_iter is not None else int(fixed["iterations"])
        f_auc = float(roc_auc_score(y_va, va_preds))
        f_ll = float(log_loss(y_va, va_preds))
        f_brier = float(brier_score_loss(y_va, va_preds))
        f_sec = round(time.perf_counter() - t_f0, 3)
        fold_times.append(f_sec)
        fold_metrics.append({
            "fold": f,
            "n_val": int(len(y_va)),
            "n_features": int(fe_in_tr.shape[1]),
            "auc": round(f_auc, 8),
            "log_loss": round(f_ll, 8),
            "brier_score": round(f_brier, 8),
            "mean_pred": round(float(np.mean(va_preds)), 8),
            "ece_10bin": round(_compute_ece(y_va, va_preds, 10), 8),
            "best_iteration": best_iter,
            "fe_time_sec": fe_sec,
            "runtime_sec": f_sec,
            "warnings_count": n_warn,
        })
        _flush("running")
        print(f"FOLD_DONE fold={f} auc={f_auc:.8f} ll={f_ll:.6f} iter={best_iter} sec={f_sec} warnings={n_warn}")
        del clf, fe_in_tr, fe_in_va, fe_va, va_preds
        gc.collect()

    final_status = "stopped_by_cutoff" if stopped_by_cutoff else "complete"
    _flush(final_status)
    print(f"PHASE8A_CONFIRM_COMPLETE role={role} trial={trial_num} status={final_status} folds={len(fold_metrics)} elapsed={time.monotonic()-job_t0:.2f}s")


if __name__ == "__main__":
    main()
'''
    return header + body


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 8A CatBoost F05 five-fold confirmation harness.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--project-root", type=str, default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--launch", action="store_true")
    args = parser.parse_args()

    root = Path(args.project_root).resolve()
    cfg = load_yaml_config(root / args.config if not Path(args.config).is_absolute() else Path(args.config))
    validate_phase8a_confirm_config(cfg)

    import shutil

    git_bin = shutil.which("git") or "git"
    git_commit = subprocess.check_output([git_bin, "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    script = build_phase8a_confirm_script(root, cfg, git_commit)

    if args.prepare_only:
        out_dir = root / "outputs" / "kaggle_staging" / f"{cfg['run_id']}_preview"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "main.py"
        out_path.write_text(script, encoding="utf-8")
        print(f"PREPARED {out_path} ({len(script)} bytes, timeout={cfg['timeout_seconds']}s, soft={cfg['soft_cutoff_seconds']}s)")
        return

    if args.launch:
        rec = push_private_kernel(
            project_root=root,
            run_id=str(cfg["run_id"]),
            kernel_slug=str(cfg["kernel_slug"]),
            title=str(cfg["title"]),
            script_source=script,
            git_commit=git_commit,
            config_payload=cfg,
            timeout_seconds=int(cfg["timeout_seconds"]),
            enable_gpu=False,
            enable_internet=False,
        )
        print(json.dumps(rec, indent=2))
        return

    parser.print_help()


if __name__ == "__main__":
    main()
