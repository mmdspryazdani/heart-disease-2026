"""Phase 8 Stage 8A CatBoost (F05) Optuna TPE tuning harness (DEC-018).

Enforces:
- Private free Kaggle CPU only (is_private=True, enable_gpu=False, enable_internet=False, 4 threads).
- Exact per-job external timeout enforcement (2700s tuning, soft cutoff 2400s from job start incl. setup).
- Two-pass ID-first fail-closed CSV loader (usecols=["id"] -> skiprows).
- Outer fold=0 validation (113,400 rows) is NEVER sliced or passed to Optuna.
- F05 nested 5-fold inner OOF fit strictly inside inner training rows (408,240 rows).
- Trial 0 enqueued default comparator counts inside the 8-trial batch cap.
- Resumed continuation (b2) uses n_startup_trials=0 and distinct seed to prevent startup replay.
- Preselection & freeze helpers rank completed non-default trials solely by inner_val ROC-AUC.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from heart_disease_2026.config import load_yaml_config
from heart_disease_2026.features import (
    ALL_RAW_FEATURES,
    CATEGORICAL_COLS,
    Phase5FeaturePipeline,
    load_feature_config,
)
from heart_disease_2026.kaggle_runner import KaggleSafetyError, push_private_kernel
from heart_disease_2026.phase7a import _common_remote_header


def validate_phase8a_tuning_config(cfg: dict[str, Any]) -> None:
    """Fail-closed validation of Stage 8A tuning caps and runtime enforcement."""
    timeout_s = int(cfg["timeout_seconds"])
    soft_s = int(cfg["soft_cutoff_seconds"])
    n_trials = int(cfg["n_trials"])
    n_jobs = int(cfg["n_jobs"])
    if timeout_s <= 0 or timeout_s > 2700:
        raise KaggleSafetyError(f"Stage 8A tuning timeout_seconds={timeout_s} exceeds cap 2700s.")
    if soft_s <= 0 or soft_s > timeout_s - 300:
        raise KaggleSafetyError(
            f"soft_cutoff_seconds={soft_s} must be at least 300s below timeout_seconds={timeout_s}."
        )
    if n_trials <= 0 or n_trials > 8:
        raise KaggleSafetyError(f"Stage 8A tuning batch n_trials={n_trials} exceeds cap 8.")
    if n_jobs < 1 or n_jobs > 4:
        raise KaggleSafetyError(f"n_jobs={n_jobs} must be in [1, 4].")
    if int(cfg["batch_index"]) == 2 and int(cfg["n_startup_trials"]) != 0:
        raise KaggleSafetyError("Resumed Batch 2 MUST set n_startup_trials=0 to avoid replaying startup draws.")


def sample_catboost_params(trial: Any, cfg: dict[str, Any]) -> dict[str, Any]:
    """Sample CatBoost CPU-supported hyperparameters with conditional constraints."""
    space = cfg["search_space"]
    bootstrap_type = trial.suggest_categorical("bootstrap_type", list(space["bootstrap_type"]))
    params: dict[str, Any] = {
        "learning_rate": float(trial.suggest_float("learning_rate", float(space["learning_rate"][0]), float(space["learning_rate"][1]), log=True)),
        "depth": int(trial.suggest_int("depth", int(space["depth"][0]), int(space["depth"][1]))),
        "l2_leaf_reg": float(trial.suggest_float("l2_leaf_reg", float(space["l2_leaf_reg"][0]), float(space["l2_leaf_reg"][1]), log=True)),
        "random_strength": float(trial.suggest_float("random_strength", float(space["random_strength"][0]), float(space["random_strength"][1]))),
        "border_count": int(trial.suggest_categorical("border_count", [int(x) for x in space["border_count"]])),
        "bootstrap_type": bootstrap_type,
        "rsm": float(trial.suggest_float("rsm", float(space["rsm"][0]), float(space["rsm"][1]))),
    }
    if bootstrap_type == "Bayesian":
        params["bagging_temperature"] = float(
            trial.suggest_float("bagging_temperature", float(space["bagging_temperature"][0]), float(space["bagging_temperature"][1]))
        )
    elif bootstrap_type == "Bernoulli":
        params["subsample"] = float(
            trial.suggest_float("subsample", float(space["subsample"][0]), float(space["subsample"][1]))
        )
    else:
        raise ValueError(f"Unsupported bootstrap_type: {bootstrap_type}")
    return params


def select_and_freeze_finalists(trials: list[dict[str, Any]], max_exploratory: int = 1) -> dict[str, Any]:
    """Preselect ONE primary and up to one distinct exploratory finalist by inner_val AUROC only."""
    eligible = [
        t for t in trials
        if t.get("state") == "COMPLETE" and not t.get("is_default_comparator", False) and t.get("value") is not None
    ]
    ranked = sorted(eligible, key=lambda t: (-float(t["value"]), int(t["number"])))
    if not ranked:
        return {"primary": None, "exploratory": [], "selection_metric": "inner_val_roc_auc", "outer_fold_used": False}
    primary = ranked[0]
    exploratory: list[dict[str, Any]] = []
    seen_params = {json.dumps(primary["params"], sort_keys=True)}
    for cand in ranked[1:]:
        key = json.dumps(cand["params"], sort_keys=True)
        if key not in seen_params and len(exploratory) < max_exploratory:
            exploratory.append(cand)
            seen_params.add(key)
    return {
        "selection_metric": "inner_val_roc_auc",
        "outer_fold_used": False,
        "primary": primary,
        "exploratory": exploratory,
    }


def build_phase8a_tuning_script(project_root: Path, cfg: dict[str, Any], git_commit: str) -> str:
    validate_phase8a_tuning_config(cfg)
    header, _ = _common_remote_header(project_root, cfg, git_commit)
    header = header.replace(
        f'"""Phase 7 Stage 7A Kaggle CPU Pilot (fold=0) — {cfg["job_type"]} (DEC-016).',
        f'"""Phase 8 Stage 8A CatBoost (F05) Optuna TPE Tuning — {cfg["job_type"]} (DEC-018).',
        1,
    )
    body = r'''
import optuna
from optuna.samplers import TPESampler
from catboost import CatBoostClassifier


def _sample_params(trial, space):
    bootstrap_type = trial.suggest_categorical("bootstrap_type", list(space["bootstrap_type"]))
    params = {
        "learning_rate": float(trial.suggest_float("learning_rate", float(space["learning_rate"][0]), float(space["learning_rate"][1]), log=True)),
        "depth": int(trial.suggest_int("depth", int(space["depth"][0]), int(space["depth"][1]))),
        "l2_leaf_reg": float(trial.suggest_float("l2_leaf_reg", float(space["l2_leaf_reg"][0]), float(space["l2_leaf_reg"][1]), log=True)),
        "random_strength": float(trial.suggest_float("random_strength", float(space["random_strength"][0]), float(space["random_strength"][1]))),
        "border_count": int(trial.suggest_categorical("border_count", [int(x) for x in space["border_count"]])),
        "bootstrap_type": bootstrap_type,
        "rsm": float(trial.suggest_float("rsm", float(space["rsm"][0]), float(space["rsm"][1]))),
    }
    if bootstrap_type == "Bayesian":
        params["bagging_temperature"] = float(
            trial.suggest_float("bagging_temperature", float(space["bagging_temperature"][0]), float(space["bagging_temperature"][1]))
        )
    else:
        params["subsample"] = float(
            trial.suggest_float("subsample", float(space["subsample"][0]), float(space["subsample"][1]))
        )
    return params


def _select_finalists(trial_records):
    eligible = [
        t for t in trial_records
        if t.get("state") == "COMPLETE" and not t.get("is_default_comparator", False) and t.get("inner_val_auc") is not None
    ]
    ranked = sorted(eligible, key=lambda t: (-float(t["inner_val_auc"]), int(t["number"])))
    if not ranked:
        return {"selection_metric": "inner_val_roc_auc", "outer_fold_used": False, "primary": None, "exploratory": []}
    primary = ranked[0]
    exploratory = []
    seen = {json.dumps(primary["params"], sort_keys=True)}
    for cand in ranked[1:]:
        k = json.dumps(cand["params"], sort_keys=True)
        if k not in seen:
            exploratory.append(cand)
            seen.add(k)
            break
    return {
        "selection_metric": "inner_val_roc_auc",
        "outer_fold_used": False,
        "primary": primary,
        "exploratory": exploratory,
    }


def main() -> None:
    # Start monotonic wall-clock immediately at entry (INCLUDES setup & data loading!)
    job_t0 = time.monotonic()
    started_at = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
    proc = psutil.Process()

    soft_cutoff_sec = float(JOB_CFG["soft_cutoff_seconds"])
    timeout_sec = int(JOB_CFG["timeout_seconds"])
    batch_index = int(JOB_CFG["batch_index"])
    n_trials_batch = int(JOB_CFG["n_trials"])
    expected_prev = int(JOB_CFG["expected_prev_trials"])
    sampler_seed = int(JOB_CFG["sampler_seed"])
    n_startup = int(JOB_CFG["n_startup_trials"])
    outer_fold = int(JOB_CFG["tuning_outer_fold"])
    seed = int(JOB_CFG["seed"])
    inner_frac = float(JOB_CFG["inner_val_fraction"])
    n_jobs = min(int(JOB_CFG["n_jobs"]), 4)
    fold_seed = seed + outer_fold

    fixed = dict(JOB_CFG["fixed_params"])
    default_params = dict(JOB_CFG["default_trial_params"])
    space = dict(JOB_CFG["search_space"])
    study_name = str(JOB_CFG["study_name"])
    out_dir = Path(os.environ.get("HD2026_OUTPUT_DIR", "/kaggle/working"))
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = out_dir / str(JOB_CFG["study_db_filename"])
    results_path = out_dir / str(JOB_CFG["results_filename"])
    manifest_path = out_dir / "artifact_manifest.json"
    storage_url = f"sqlite:///{db_path.as_posix()}"

    # 1. Verified two-pass ID-first load (zero holdout rows parsed/materialized)
    comp_dir = resolve_comp_dir("playground-series-s6e2")
    dev_df = load_verified_dev_df(comp_dir)

    # 2. Structural isolation: select ONLY outer training fold (folds 1-4 = 453,600 rows)
    #    Outer fold=0 validation (113,400 rows) is IMMEDIATELY dropped & never referenced again!
    tr_mask = (dev_df["fold"] != outer_fold).to_numpy()
    X_tr = dev_df.loc[tr_mask, ALL_RAW_FEATURES].reset_index(drop=True)
    y_tr = dev_df.loc[tr_mask, "Heart Disease"].to_numpy(dtype=np.int8)
    n_outer_train = int(len(X_tr))
    n_outer_val_dropped = int((~tr_mask).sum())
    del dev_df, tr_mask
    gc.collect()

    # 3. Deterministic inner 10% stratified split (408,240 inner train / 45,360 inner val)
    in_tr_idx, in_va_idx = train_test_split(
        np.arange(n_outer_train), test_size=inner_frac, stratify=y_tr, random_state=fold_seed
    )
    X_in_tr, y_in_tr = X_tr.iloc[in_tr_idx].reset_index(drop=True), y_tr[in_tr_idx]
    X_in_va, y_in_va = X_tr.iloc[in_va_idx].reset_index(drop=True), y_tr[in_va_idx]
    n_in_tr = int(len(X_in_tr))
    n_in_va = int(len(X_in_va))
    del X_tr, y_tr
    gc.collect()

    # 4. Fit F05 nested 5-fold inner OOF ONCE strictly on inner train rows (408,240 rows)
    t_fe0 = time.perf_counter()
    fcfg = load_feature_config({"features": dict(JOB_CFG["f05_features"])})
    pipe = Phase5FeaturePipeline(fcfg)
    fe_in_tr, fe_in_va, _, _ = pipe.fit_transform_fold(
        X_in_tr, y_in_tr, X_in_va, None, None, fold_seed=fold_seed
    )
    fe_sec = round(time.perf_counter() - t_fe0, 3)
    f05_cols = [c for c in pipe.feature_cols_ if c.startswith("f05_")]
    if not f05_cols:
        raise RuntimeError("F05 produced zero engineered features.")
    for c in CATEGORICAL_COLS:
        fe_in_tr[c] = fe_in_tr[c].fillna(-1).astype("int32")
        fe_in_va[c] = fe_in_va[c].fillna(-1).astype("int32")
    n_features = int(fe_in_tr.shape[1])
    del X_in_tr, X_in_va
    gc.collect()

    setup_sec = round(time.monotonic() - job_t0, 3)
    print(f"SETUP_COMPLETE setup_sec={setup_sec} fe_sec={fe_sec} n_in_tr={n_in_tr} n_in_va={n_in_va} n_outer_val_dropped={n_outer_val_dropped} n_feats={n_features}")

    # 5. Create / resume persistent Optuna SQLite study (zero startup replay on b2!)
    sampler = TPESampler(seed=sampler_seed, n_startup_trials=n_startup)
    study = optuna.create_study(
        study_name=study_name,
        storage=storage_url,
        direction="maximize",
        sampler=sampler,
        load_if_exists=True,
    )
    if len(study.trials) != expected_prev:
        raise RuntimeError(f"Expected {expected_prev} existing trials in study, found {len(study.trials)}.")

    if batch_index == 1 and len(study.trials) == 0:
        study.enqueue_trial(default_params)

    trial_records = []
    trial_times = []
    stopped_by_cutoff = False

    def _flush_results(status_label: str) -> None:
        default_rec = next((r for r in trial_records if r.get("is_default_comparator")), None)
        completed_non_def = [r for r in trial_records if r.get("state") == "COMPLETE" and not r.get("is_default_comparator")]
        best_non_def = max(completed_non_def, key=lambda r: float(r["inner_val_auc"])) if completed_non_def else None
        delta_best_vs_def = (
            round(float(best_non_def["inner_val_auc"]) - float(default_rec["inner_val_auc"]), 8)
            if (default_rec and best_non_def and default_rec.get("inner_val_auc") is not None)
            else None
        )
        completed_at = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
        payload = {
            "run_id": RUN_ID,
            "job_type": JOB_TYPE,
            "batch_index": batch_index,
            "git_commit": GIT_COMMIT,
            "config_sha256": CONFIG_SHA256,
            "split_checksum": SPLIT_CHECKSUM,
            "two_pass_id_first_loader": True,
            "holdout_rows_included": 0,
            "external_data_used": False,
            "synthetic_only": True,
            "outer_fold_val_accessed": False,
            "n_outer_train_rows": n_outer_train,
            "n_outer_val_rows_dropped": n_outer_val_dropped,
            "n_inner_train_rows": n_in_tr,
            "n_inner_val_rows": n_in_va,
            "n_features": n_features,
            "study_name": study_name,
            "sampler_seed": sampler_seed,
            "n_startup_trials": n_startup,
            "timeout_seconds": timeout_sec,
            "soft_cutoff_seconds": soft_cutoff_sec,
            "setup_sec": setup_sec,
            "fe_sec": fe_sec,
            "elapsed_sec": round(time.monotonic() - job_t0, 3),
            "peak_rss_mb": get_peak_rss_mb(proc),
            "stopped_by_cutoff": stopped_by_cutoff,
            "status": status_label,
            "n_trials_recorded": len(trial_records),
            "default_inner_val_auc": default_rec.get("inner_val_auc") if default_rec else None,
            "best_non_default_inner_val_auc": best_non_def.get("inner_val_auc") if best_non_def else None,
            "delta_best_vs_default_inner_val_auc": delta_best_vs_def,
            "frozen_preselection": _select_finalists(trial_records),
            "trials": trial_records,
            "hardware": {
                "os": platform.platform(),
                "python_version": platform.python_version(),
                "cpu_logical_cores": os.cpu_count(),
                "catboost_version": importlib.metadata.version("catboost"),
                "optuna_version": importlib.metadata.version("optuna"),
            },
            "started_at": started_at,
            "completed_at": completed_at,
        }
        results_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        artifacts = {}
        for p in (results_path, db_path):
            if p.exists():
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

    def objective(trial):
        nonlocal stopped_by_cutoff
        elapsed = time.monotonic() - job_t0
        est_next = max(180.0, float(np.percentile(trial_times, 90)) if trial_times else 210.0)
        if elapsed + est_next > soft_cutoff_sec:
            stopped_by_cutoff = True
            study.stop()
            raise optuna.TrialPruned(f"Pre-trial soft cutoff guard triggered at elapsed={elapsed:.1f}s")

        t_tr0 = time.perf_counter()
        is_default = (batch_index == 1 and trial.number == 0)
        params = _sample_params(trial, space)
        trial.set_user_attr("is_default_comparator", is_default)
        print(f"TRIAL_START num={trial.number} is_default={is_default} params={json.dumps(params, sort_keys=True)}")

        cb_kwargs = dict(
            iterations=int(fixed["iterations"]),
            early_stopping_rounds=int(fixed["early_stopping_rounds"]),
            loss_function=str(fixed["loss_function"]),
            eval_metric=str(fixed["eval_metric"]),
            thread_count=n_jobs,
            random_seed=int(fixed["random_seed"]),
            verbose=False,
            allow_writing_files=False,
            cat_features=CATEGORICAL_COLS,
            **params,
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
            preds = clf.predict_proba(fe_in_va)[:, 1]
        n_warn = len(caught)
        auc = float(roc_auc_score(y_in_va, preds))
        ll = float(log_loss(y_in_va, preds))
        brier = float(brier_score_loss(y_in_va, preds))
        raw_best_iter = clf.get_best_iteration()
        best_iter = int(raw_best_iter) + 1 if raw_best_iter is not None else int(fixed["iterations"])
        t_sec = round(time.perf_counter() - t_tr0, 3)
        trial_times.append(t_sec)

        rec = {
            "number": int(trial.number),
            "is_default_comparator": bool(is_default),
            "state": "COMPLETE",
            "params": params,
            "inner_val_auc": round(auc, 8),
            "inner_val_log_loss": round(ll, 8),
            "inner_val_brier": round(brier, 8),
            "best_iteration": best_iter,
            "runtime_sec": t_sec,
            "peak_rss_mb": get_peak_rss_mb(proc),
            "warnings_count": n_warn,
            "elapsed_total_sec": round(time.monotonic() - job_t0, 3),
        }
        trial_records.append(rec)
        _flush_results("running")
        print(f"TRIAL_DONE num={trial.number} auc={auc:.8f} ll={ll:.6f} iter={best_iter} sec={t_sec} warnings={n_warn}")
        del clf, preds
        gc.collect()
        return auc

    try:
        remaining = max(1.0, soft_cutoff_sec - (time.monotonic() - job_t0))
        study.optimize(objective, n_trials=n_trials_batch, timeout=remaining, catch=(Exception,))
        final_status = "stopped_by_cutoff" if stopped_by_cutoff else "complete"
    except Exception as exc:
        _flush_results(f"failed:{type(exc).__name__}")
        raise

    # Record any failed/pruned trials missing from trial_records
    recorded_nums = {r["number"] for r in trial_records}
    for tr in study.trials:
        if tr.number not in recorded_nums and tr.number >= expected_prev:
            trial_records.append({
                "number": int(tr.number),
                "is_default_comparator": bool(batch_index == 1 and tr.number == 0),
                "state": str(tr.state.name),
                "params": dict(tr.params),
                "inner_val_auc": float(tr.value) if tr.value is not None else None,
            })
    _flush_results(final_status)
    print(f"PHASE8A_BATCH_COMPLETE status={final_status} n_trials={len(trial_records)} elapsed={time.monotonic()-job_t0:.2f}s")


if __name__ == "__main__":
    main()
'''
    return header + body


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 8A CatBoost F05 tuning harness.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--project-root", type=str, default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--launch", action="store_true")
    args = parser.parse_args()

    root = Path(args.project_root).resolve()
    cfg = load_yaml_config(root / args.config if not Path(args.config).is_absolute() else Path(args.config))
    validate_phase8a_tuning_config(cfg)

    import shutil

    git_bin = shutil.which("git") or "git"
    git_commit = subprocess.check_output([git_bin, "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    script = build_phase8a_tuning_script(root, cfg, git_commit)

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
