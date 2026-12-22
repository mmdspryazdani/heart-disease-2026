"""Phase 10 one-time holdout evaluation runner for frozen E3 rank ensemble (DEC-024, DEC-025).

Compares frozen `e3_rank_cb_lgbm_lr_w70` (70% catboost_f05, 15% lgbm_f05, 15% enhanced_logreg_f05)
against untuned single comparator `catboost_f05` on the exact same ID-sorted holdout rows using:
  1. Exact per-fold F05 nested inner-OOF preprocessing & inner 10% early stopping (`fold_seed = 42 + f`).
  2. Average fold probabilities per participating base model first: `p_m = mean_{f=0..4}(p_{m,f})`.
  3. Apply each model's own frozen development OOF empirical CDF interpolation (`frozen_rank_cdf.py`).
  4. Combine deterministically: `score_e3 = 0.70 * r_cb + 0.15 * r_lgbm + 0.15 * r_lr`.
  5. Evaluate paired AUROC + weighted Mann-Whitney paired bootstrap 95% CI (B=500, seed=42).

Security & anti-leakage controls (fail-closed):
  - Real holdout access is refused BEFORE opening any restricted path unless BOTH
    `--unlock-holdout-once` AND a valid future owner Phase 10B `--authorization-file` are supplied
    (matching recipe SHA-256, current clean Git commit, PASS pre-holdout audit hash, and scope).
  - Exclusive atomic lock file (`O_CREAT | O_EXCL`) prevents concurrent runs.
  - Permanent evaluation ledger written BEFORE reading holdout labels prevents repeat runs
    even after a post-access failure or crash.
  - Holdout target labels are NEVER passed to feature fitting, model training, early stopping,
    CDF fitting, probability averaging, or blending; they are extracted strictly in the final
    isolated scoring step after all predictions are finalized.
  - Never prints holdout rows or individual predictions.
  - `--verify-only` checks recipe/hashes/splits/versions strictly on development artifacts (zero
    restricted/raw/test access).
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import socket
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import lightgbm as lgb
import numpy as np
import pandas as pd
import psutil
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, SplineTransformer, StandardScaler

from heart_disease_2026.config import load_yaml_config, sha256_canonical_json, sha256_file
from heart_disease_2026.features import (
    ALL_RAW_FEATURES,
    CATEGORICAL_COLS,
    NUMERIC_COLS,
    Phase5FeaturePipeline,
    load_feature_config,
)
from heart_disease_2026.frozen_rank_cdf import fit_frozen_dev_cdf, score_frozen_e3_rank_blend
from heart_disease_2026.holdout_guard import load_and_verify_split_manifest, verify_dev_folds_table
from heart_disease_2026.logging_utils import utc_now_iso
from heart_disease_2026.phase9_ensemble import compute_ece_10bin, paired_bootstrap_shared

REQUIRED_AUTH_SCOPE = "phase10b_one_time_holdout_eval"
FORBIDDEN_PHASE_DECISIONS = {"DEC-024", "DEC-025"}
EXPECTED_PARTICIPATING_MODELS = ("catboost_f05", "lgbm_f05", "enhanced_logreg_f05")
EXPECTED_COMPARATOR_MODEL = "catboost_f05"
EXPECTED_SELECTED_NAME = "e3_rank_cb_lgbm_lr_w70"
TRACKED_PACKAGES = ("catboost", "lightgbm", "numpy", "pandas", "psutil", "pyarrow", "scikit-learn", "scipy")


class HoldoutEvalError(RuntimeError):
    """Base error for Phase 10 holdout runner failures."""


class HoldoutAccessDeniedError(HoldoutEvalError):
    """Raised when authorization gate rejects restricted holdout access."""


class HoldoutIntegrityError(HoldoutEvalError):
    """Raised when recipe, hash, split, ID, or version verification fails."""


class HoldoutLockError(HoldoutEvalError):
    """Raised when concurrent execution or repeat holdout evaluation is blocked."""


def _collect_runtime_versions() -> dict[str, str]:
    versions: dict[str, str] = {"python": platform.python_version()}
    for pkg in TRACKED_PACKAGES:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "MISSING"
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


def _hash_ids_int64(ids: np.ndarray) -> str:
    arr = np.sort(np.asarray(ids, dtype="<i8"))
    return hashlib.sha256(arr.tobytes()).hexdigest().upper()


def _hash_array_bytes(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest().upper()


def load_and_verify_frozen_recipe(recipe_path: Path) -> tuple[dict[str, Any], str]:
    """Load and validate frozen Phase 9 Gate 4 recipe (DEC-024)."""
    if not recipe_path.exists():
        raise HoldoutIntegrityError(f"Missing frozen recipe: {recipe_path}")
    recipe_sha = sha256_file(recipe_path)
    with recipe_path.open("r", encoding="utf-8") as fh:
        recipe = json.load(fh)

    if recipe.get("frozen") is not True or recipe.get("status") != "FROZEN_BY_OWNER_GATE4":
        raise HoldoutIntegrityError("Recipe is not marked FROZEN_BY_OWNER_GATE4 with frozen=true.")

    locks = recipe.get("data_and_split_locks", {})
    if locks.get("external_data_allowed") is not False or locks.get("synthetic_only") is not True:
        raise HoldoutIntegrityError("Recipe violates DEC-012 synthetic-only / no-external-data lock.")

    sel = recipe.get("selected_model", {})
    if sel.get("name") != EXPECTED_SELECTED_NAME:
        raise HoldoutIntegrityError(f"Unexpected selected_model.name: {sel.get('name')}")
    if sel.get("space") != "rank" or sel.get("auroc_only") is not True:
        raise HoldoutIntegrityError("Selected model must be AUROC-only rank ensemble.")
    if tuple(sel.get("participating_models", ())) != EXPECTED_PARTICIPATING_MODELS:
        raise HoldoutIntegrityError(
            f"Unexpected participating_models: {sel.get('participating_models')} != {list(EXPECTED_PARTICIPATING_MODELS)}"
        )

    weights = sel.get("weights", {})
    if set(weights.keys()) != set(EXPECTED_PARTICIPATING_MODELS):
        raise HoldoutIntegrityError(f"Weight keys mismatch: {sorted(weights.keys())}")
    for m, w in weights.items():
        if not isinstance(w, (int, float)) or float(w) < 0.0:
            raise HoldoutIntegrityError(f"Invalid weight for {m}: {w}")
    if abs(sum(float(weights[m]) for m in EXPECTED_PARTICIPATING_MODELS) - 1.0) > 1e-12:
        raise HoldoutIntegrityError(f"Frozen weights must sum to 1.0, got {weights}")

    comp = recipe.get("baseline_comparator", {})
    if comp.get("name") != EXPECTED_COMPARATOR_MODEL:
        raise HoldoutIntegrityError(f"Unexpected baseline_comparator.name: {comp.get('name')}")

    return recipe, recipe_sha


def validate_phase10b_authorization(
    auth_path: Path | None,
    unlock_flag: bool,
    project_root: Path,
    frozen_recipe_sha256: str,
    git_head: str | None,
    git_dirty: bool | None,
    require_clean_git: bool,
    is_synthetic_test: bool = False,
) -> dict[str, Any]:
    """Fail-closed validation of separate future owner Phase 10B authorization."""
    if not unlock_flag:
        raise HoldoutAccessDeniedError(
            "Holdout access refused: missing explicit --unlock-holdout-once flag. "
            "Phase 10A prepares and verifies the runner only; Phase 10B requires separate owner authorization."
        )
    if auth_path is None:
        raise HoldoutAccessDeniedError(
            "Holdout access refused: missing --authorization-file for separate owner Phase 10B approval."
        )
    if not auth_path.exists():
        raise HoldoutAccessDeniedError(f"Authorization file not found: {auth_path}")

    try:
        with auth_path.open("r", encoding="utf-8") as fh:
            auth = json.load(fh)
    except Exception as exc:
        raise HoldoutAccessDeniedError(f"Failed to parse authorization JSON '{auth_path}': {exc}") from exc

    required_keys = {
        "authorized",
        "scope",
        "decision_ref",
        "approved_by",
        "approved_at_local",
        "frozen_recipe_sha256",
        "git_commit",
        "holdout_eval_count_allowed",
        "pre_holdout_audit_path",
        "pre_holdout_audit_sha256",
    }
    missing = required_keys - set(auth.keys())
    if missing:
        raise HoldoutAccessDeniedError(f"Authorization file missing required keys: {sorted(missing)}")

    if auth["authorized"] is not True:
        raise HoldoutAccessDeniedError("Authorization field 'authorized' must be boolean true.")
    if auth["scope"] != REQUIRED_AUTH_SCOPE:
        raise HoldoutAccessDeniedError(
            f"Authorization scope must be '{REQUIRED_AUTH_SCOPE}', got {auth['scope']!r}."
        )
    if int(auth["holdout_eval_count_allowed"]) != 1:
        raise HoldoutAccessDeniedError("Authorization 'holdout_eval_count_allowed' must be exactly 1.")
    dec_ref = str(auth["decision_ref"]).strip()
    if not dec_ref or dec_ref.upper() in FORBIDDEN_PHASE_DECISIONS:
        raise HoldoutAccessDeniedError(
            f"Authorization decision_ref {dec_ref!r} is invalid or reuses a prior non-10B decision "
            f"({sorted(FORBIDDEN_PHASE_DECISIONS)})."
        )
    if not str(auth["approved_by"]).strip() or not str(auth["approved_at_local"]).strip():
        raise HoldoutAccessDeniedError("Authorization approved_by and approved_at_local must be non-empty.")

    if str(auth["frozen_recipe_sha256"]).upper() != frozen_recipe_sha256.upper():
        raise HoldoutAccessDeniedError(
            f"Authorization frozen_recipe_sha256 mismatch: "
            f"{auth['frozen_recipe_sha256']} vs {frozen_recipe_sha256}"
        )

    audit_path = Path(auth["pre_holdout_audit_path"])
    if not audit_path.is_absolute():
        audit_path = project_root / audit_path
    if not audit_path.exists():
        raise HoldoutAccessDeniedError(f"Pre-holdout audit file not found: {audit_path}")
    actual_audit_sha = sha256_file(audit_path)
    if actual_audit_sha != str(auth["pre_holdout_audit_sha256"]).upper():
        raise HoldoutAccessDeniedError(
            f"Pre-holdout audit SHA-256 mismatch: {actual_audit_sha} vs {auth['pre_holdout_audit_sha256']}"
        )
    audit_text = audit_path.read_text(encoding="utf-8")
    verdict_headers = re.findall(r"(?mi)^\s*Verdict\s*:", audit_text)
    if len(verdict_headers) != 1:
        raise HoldoutAccessDeniedError(
            f"Pre-holdout audit must contain exactly one canonical 'Verdict:' line; found {len(verdict_headers)}."
        )
    verdict_matches = re.findall(r"(?m)^Verdict:\s*(PASS|FAIL)\s*$", audit_text)
    if len(verdict_matches) != 1 or verdict_matches[0] != "PASS":
        raise HoldoutAccessDeniedError(
            "Pre-holdout audit must contain exactly one canonical line 'Verdict: PASS' "
            f"(got {verdict_matches!r})."
        )

    commit_headers = re.findall(r"(?mi)^\s*Audited Commit\s*:", audit_text)
    if len(commit_headers) != 1:
        raise HoldoutAccessDeniedError(
            "Pre-holdout audit must contain exactly one canonical 'Audited Commit:' line; "
            f"found {len(commit_headers)}."
        )
    commit_matches = re.findall(r"(?m)^Audited Commit:\s*([0-9a-fA-F]{40})\s*$", audit_text)
    if len(commit_matches) != 1:
        raise HoldoutAccessDeniedError(
            "Pre-holdout audit 'Audited Commit:' must be a single canonical 40-hex commit SHA."
        )
    audited_commit = commit_matches[0].lower()
    auth_commit = str(auth["git_commit"]).strip().lower()
    if audited_commit != auth_commit:
        raise HoldoutAccessDeniedError(
            f"Pre-holdout audit commit mismatch vs authorization: "
            f"audit={audited_commit} vs auth={auth_commit}"
        )

    if not is_synthetic_test:
        if git_head is None:
            raise HoldoutAccessDeniedError("Unable to determine current Git HEAD commit for real holdout run.")
        if auth_commit != git_head.lower():
            raise HoldoutAccessDeniedError(
                f"Authorization git_commit mismatch: {auth['git_commit']} vs HEAD {git_head}"
            )
        if audited_commit != git_head.lower():
            raise HoldoutAccessDeniedError(
                f"Pre-holdout audit commit mismatch vs HEAD: {audited_commit} vs {git_head}"
            )
        if require_clean_git and git_dirty is not False:
            raise HoldoutAccessDeniedError(
                "Working tree is dirty or indeterminate; real holdout evaluation requires a clean committed tree."
            )
    else:
        if not auth_commit:
            raise HoldoutAccessDeniedError("Synthetic authorization must supply non-empty git_commit string.")

    return auth


def _verify_pinned_files(
    project_root: Path,
    recipe: dict[str, Any],
    cfg: dict[str, Any],
    is_synthetic_test: bool = False,
) -> dict[str, str]:
    """Verify SHA-256 checksums for split manifest, dev_folds, dev_reference_oof, configs, and helpers."""
    hashes: dict[str, str] = {}

    manifest_path = project_root / cfg["split_manifest_path"]
    manifest = load_and_verify_split_manifest(manifest_path)
    manifest_sha = sha256_file(manifest_path)
    hashes["split_manifest.json"] = manifest_sha

    dev_folds_path = project_root / cfg["dev_folds_path"]
    verify_dev_folds_table(dev_folds_path, manifest_path, id_col=str(cfg["id_col"]), fold_col=str(cfg["fold_col"]))
    dev_folds_sha = sha256_file(dev_folds_path)
    hashes["dev_folds.parquet"] = dev_folds_sha

    if not is_synthetic_test:
        locks = recipe["data_and_split_locks"]
        if manifest_sha != str(locks["split_manifest_sha256"]).upper():
            raise HoldoutIntegrityError(f"split_manifest.json SHA mismatch: {manifest_sha}")
        if manifest["combined_split_checksum"] != str(locks["combined_split_checksum"]).upper():
            raise HoldoutIntegrityError(f"combined_split_checksum mismatch: {manifest['combined_split_checksum']}")
        if dev_folds_sha != str(locks["dev_folds_sha256"]).upper():
            raise HoldoutIntegrityError(f"dev_folds.parquet SHA mismatch: {dev_folds_sha}")

    ref_oof_path = project_root / cfg["dev_reference_oof_path"]
    if not ref_oof_path.exists():
        raise HoldoutIntegrityError(f"Missing dev reference OOF file: {ref_oof_path}")
    ref_oof_sha = sha256_file(ref_oof_path)
    hashes["dev_reference_oof"] = ref_oof_sha
    if not is_synthetic_test:
        expected_oof_sha = str(recipe["rank_transform_and_inference_spec"]["dev_reference_oof_sha256"]).upper()
        if ref_oof_sha != expected_oof_sha:
            raise HoldoutIntegrityError(
                f"dev_reference_oof SHA mismatch: {ref_oof_sha} vs expected {expected_oof_sha}"
            )

    if not is_synthetic_test:
        # Verify pinned base model config hashes & helper module hashes
        for model_name in EXPECTED_PARTICIPATING_MODELS:
            for c_entry in recipe["base_model_recipes"][model_name]["config_files"]:
                c_path = project_root / c_entry["path"]
                if not c_path.exists():
                    raise HoldoutIntegrityError(f"Missing pinned config file: {c_path}")
                actual_c = sha256_file(c_path)
                expected_c = str(c_entry["sha256"]).upper()
                if actual_c != expected_c:
                    raise HoldoutIntegrityError(
                        f"Pinned config hash mismatch for {c_entry['path']}: {actual_c} vs {expected_c}"
                    )
                hashes[c_entry["path"]] = actual_c

        spec = recipe["rank_transform_and_inference_spec"]
        for label, path_key, sha_key in (
            ("frozen_rank_cdf.py", "helper_module", "helper_sha256"),
        ):
            p = project_root / spec[path_key]
            if not p.exists():
                raise HoldoutIntegrityError(f"Missing helper module: {p}")
            actual_h = sha256_file(p)
            expected_h = str(spec[sha_key]).upper()
            if actual_h != expected_h:
                raise HoldoutIntegrityError(f"Helper hash mismatch for {label}: {actual_h} vs {expected_h}")
            hashes[spec[path_key]] = actual_h

        key_files = recipe.get("git_and_working_tree_state", {}).get("key_working_file_sha256", {})
        for rel_check in ("src/heart_disease_2026/features.py", "src/heart_disease_2026/holdout_guard.py"):
            if rel_check in key_files:
                p = project_root / rel_check
                actual_h = sha256_file(p)
                expected_h = str(key_files[rel_check]).upper()
                if actual_h != expected_h:
                    raise HoldoutIntegrityError(f"Core module hash mismatch for {rel_check}: {actual_h} vs {expected_h}")
                hashes[rel_check] = actual_h

    return hashes


def _acquire_exclusive_lock(lock_path: Path, metadata: dict[str, Any]) -> int:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise HoldoutLockError(
            f"Concurrent or stale holdout lock detected at '{lock_path}'. "
            "Refusing to run while another evaluation may be active or unresolved."
        ) from exc
    payload = json.dumps(metadata, indent=2)
    os.write(fd, payload.encode("utf-8"))
    os.fsync(fd)
    return fd


def _release_lock(lock_path: Path, fd: int | None) -> None:
    if fd is not None:
        try:
            os.close(fd)
        except OSError:
            pass
    try:
        if lock_path.exists():
            lock_path.unlink()
    except OSError:
        pass


def _write_json_atomic(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _check_ledger_and_outputs(ledger_path: Path, output_paths: list[Path]) -> None:
    if ledger_path.exists():
        try:
            with ledger_path.open("r", encoding="utf-8") as fh:
                existing = json.load(fh)
            status = existing.get("status", "UNKNOWN")
        except Exception:
            status = "UNREADABLE"
        raise HoldoutLockError(
            f"Repeat holdout evaluation blocked: ledger '{ledger_path}' already exists (status={status}). "
            "Protocol v3.0 §14 permits exactly one holdout evaluation."
        )
    for out_p in output_paths:
        if out_p.exists():
            raise HoldoutLockError(
                f"Output overwrite blocked: '{out_p}' already exists. Refusing to overwrite holdout artifact."
            )


def _extract_model_hyperparams(recipe: dict[str, Any]) -> dict[str, dict[str, Any]]:
    base = recipe["base_model_recipes"]
    return {m: dict(base[m]["hyperparameters"]) for m in EXPECTED_PARTICIPATING_MODELS}


def _train_and_predict_one_fold(
    fold: int,
    X_in_tr: pd.DataFrame,
    y_in_tr: np.ndarray,
    X_in_va: pd.DataFrame,
    y_in_va: np.ndarray,
    X_query: pd.DataFrame,
    hyperparams: dict[str, dict[str, Any]],
    f05_cfg: dict[str, Any],
    seed: int,
    es_rounds: int,
    n_jobs: int,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
    """Train all 3 participating models strictly on dev inner-train/inner-val and predict X_query (no holdout labels)."""
    fold_seed = seed + fold
    t_fe0 = time.perf_counter()
    fcfg = load_feature_config({"features": f05_cfg})
    pipe = Phase5FeaturePipeline(fcfg)
    fe_in_tr, fe_in_va, fe_query, _ = pipe.fit_transform_fold(
        X_in_tr, y_in_tr, X_in_va, X_query, None, fold_seed=fold_seed
    )
    fe_sec = time.perf_counter() - t_fe0
    f05_cols = [c for c in pipe.feature_cols_ if c.startswith("f05_")]
    if not f05_cols:
        raise HoldoutIntegrityError(f"Fold {fold}: F05 feature pipeline produced zero engineered columns.")

    preds: dict[str, np.ndarray] = {}
    meta: dict[str, dict[str, Any]] = {}

    # 1. catboost_f05 (exact phase7b.py recipe)
    t0 = time.perf_counter()
    cb_hp = hyperparams["catboost_f05"]
    tr_cb, in_va_cb, q_cb = fe_in_tr.copy(), fe_in_va.copy(), fe_query.copy()
    for c in CATEGORICAL_COLS:
        tr_cb[c] = tr_cb[c].fillna(-1).astype("int32")
        in_va_cb[c] = in_va_cb[c].fillna(-1).astype("int32")
        q_cb[c] = q_cb[c].fillna(-1).astype("int32")
    cb_clf = CatBoostClassifier(
        iterations=int(cb_hp["iterations"]),
        learning_rate=float(cb_hp["learning_rate"]),
        depth=int(cb_hp["depth"]),
        l2_leaf_reg=float(cb_hp["l2_leaf_reg"]),
        eval_metric="AUC",
        early_stopping_rounds=es_rounds,
        random_seed=fold_seed,
        thread_count=n_jobs,
        verbose=0,
        allow_writing_files=False,
    )
    cb_clf.fit(tr_cb, y_in_tr, cat_features=CATEGORICAL_COLS, eval_set=(in_va_cb, y_in_va), use_best_model=True)
    cb_best_iter = int(cb_clf.get_best_iteration() + 1)
    cb_probs = cb_clf.predict_proba(q_cb)[:, 1].astype(np.float64)
    cb_in_auc = float(roc_auc_score(y_in_va, cb_clf.predict_proba(in_va_cb)[:, 1]))
    preds["catboost_f05"] = cb_probs
    meta["catboost_f05"] = {
        "fold": fold,
        "best_iteration": cb_best_iter,
        "inner_val_auc": round(cb_in_auc, 8),
        "n_features": int(tr_cb.shape[1]),
        "f05_fit_sec": round(fe_sec, 3),
        "model_sec": round(time.perf_counter() - t0, 3),
        "fold_probs_sha256": _hash_array_bytes(cb_probs),
    }
    del tr_cb, in_va_cb, q_cb, cb_clf
    gc.collect()

    # 2. lgbm_f05 (exact phase5b_cv.py recipe)
    t0 = time.perf_counter()
    lg_hp = hyperparams["lgbm_f05"]
    lg_clf = lgb.LGBMClassifier(
        n_estimators=int(lg_hp["n_estimators"]),
        learning_rate=float(lg_hp["learning_rate"]),
        num_leaves=int(lg_hp["num_leaves"]),
        subsample=float(lg_hp["subsample"]),
        subsample_freq=int(lg_hp["subsample_freq"]),
        colsample_bytree=float(lg_hp["colsample_bytree"]),
        min_child_samples=int(lg_hp["min_child_samples"]),
        random_state=fold_seed,
        n_jobs=n_jobs,
        verbose=-1,
    )
    lg_clf.fit(
        fe_in_tr,
        y_in_tr,
        eval_set=[(fe_in_va, y_in_va)],
        eval_metric="auc",
        callbacks=[lgb.early_stopping(es_rounds, verbose=False)],
    )
    lg_best_iter = int(lg_clf.best_iteration_ or lg_clf.n_estimators)
    lg_probs = lg_clf.predict_proba(fe_query)[:, 1].astype(np.float64)
    lg_in_auc = float(roc_auc_score(y_in_va, lg_clf.predict_proba(fe_in_va)[:, 1]))
    preds["lgbm_f05"] = lg_probs
    meta["lgbm_f05"] = {
        "fold": fold,
        "best_iteration": lg_best_iter,
        "inner_val_auc": round(lg_in_auc, 8),
        "n_features": int(fe_in_tr.shape[1]),
        "f05_fit_sec": round(fe_sec, 3),
        "model_sec": round(time.perf_counter() - t0, 3),
        "fold_probs_sha256": _hash_array_bytes(lg_probs),
    }
    del lg_clf
    gc.collect()

    # 3. enhanced_logreg_f05 (exact phase7b.py recipe)
    t0 = time.perf_counter()
    lr_hp = hyperparams["enhanced_logreg_f05"]
    raw_num = list(NUMERIC_COLS)
    num_spline_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("sp", SplineTransformer(n_knots=int(lr_hp["spline_n_knots"]), degree=int(lr_hp["spline_degree"]), include_bias=False)),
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
    lr_clf = Pipeline([
        ("pre", pre),
        ("clf", LogisticRegression(C=float(lr_hp["C"]), max_iter=int(lr_hp["max_iter"]), solver=str(lr_hp["solver"]), random_state=fold_seed)),
    ])
    conv_warnings: list[str] = []
    with warnings.catch_warnings(record=True) as w_list:
        warnings.simplefilter("always", ConvergenceWarning)
        lr_clf.fit(fe_in_tr, y_in_tr)
        conv_warnings = [str(w.message) for w in w_list]
    lr_best_iter = int(lr_clf.named_steps["clf"].n_iter_[0])
    lr_probs = lr_clf.predict_proba(fe_query)[:, 1].astype(np.float64)
    lr_in_auc = float(roc_auc_score(y_in_va, lr_clf.predict_proba(fe_in_va)[:, 1]))
    preds["enhanced_logreg_f05"] = lr_probs
    meta["enhanced_logreg_f05"] = {
        "fold": fold,
        "best_iteration": lr_best_iter,
        "inner_val_auc": round(lr_in_auc, 8),
        "n_features": int(lr_clf.named_steps["clf"].n_features_in_),
        "f05_fit_sec": round(fe_sec, 3),
        "model_sec": round(time.perf_counter() - t0, 3),
        "fold_probs_sha256": _hash_array_bytes(lr_probs),
        "warnings": conv_warnings,
    }
    del lr_clf, fe_in_tr, fe_in_va, fe_query, pipe
    gc.collect()

    for mn, arr in preds.items():
        if not np.isfinite(arr).all() or not ((arr >= 0.0) & (arr <= 1.0)).all():
            raise HoldoutIntegrityError(f"Fold {fold} model '{mn}' produced invalid probabilities.")
    return preds, meta


def align_development_folds(
    dev_df: pd.DataFrame,
    dev_folds: pd.DataFrame,
    *,
    id_col: str,
    fold_col: str,
    expected_n_dev: int,
    expected_dev_ids_sha256: str,
    expected_folds: tuple[int, ...] = (0, 1, 2, 3, 4),
) -> tuple[pd.DataFrame, np.ndarray]:
    """Fail-closed alignment of development data with frozen fold assignments.

    Verifies exact ID coverage, uniqueness, non-nulls, ID SHA-256, and exact
    fold agreement whenever `fold_col` already exists in `dev_df` (preventing
    silent `fold_x`/`fold_y` pandas merge collisions).
    """
    if id_col not in dev_df.columns:
        raise HoldoutIntegrityError(f"Development dataset missing id column '{id_col}'.")
    if id_col not in dev_folds.columns or fold_col not in dev_folds.columns:
        raise HoldoutIntegrityError(f"dev_folds missing required columns '{id_col}' or '{fold_col}'.")

    if dev_df[id_col].isna().any() or dev_df[id_col].duplicated().any():
        raise HoldoutIntegrityError("Null or duplicate IDs in development dataset.")
    if dev_folds[id_col].isna().any() or dev_folds[id_col].duplicated().any():
        raise HoldoutIntegrityError("Null or duplicate IDs in dev_folds.")

    dev_sorted = dev_df.sort_values(id_col).reset_index(drop=True)
    folds_sorted = dev_folds[[id_col, fold_col]].sort_values(id_col).reset_index(drop=True)

    if len(dev_sorted) != expected_n_dev or len(folds_sorted) != expected_n_dev:
        raise HoldoutIntegrityError(
            f"Development row count mismatch vs split manifest: "
            f"dev={len(dev_sorted)}, dev_folds={len(folds_sorted)}, expected={expected_n_dev}."
        )

    dev_ids_arr = dev_sorted[id_col].to_numpy(dtype=np.int64)
    folds_ids_arr = folds_sorted[id_col].to_numpy(dtype=np.int64)
    if _hash_ids_int64(dev_ids_arr) != expected_dev_ids_sha256.upper():
        raise HoldoutIntegrityError("Development IDs SHA-256 mismatch vs split manifest.")
    if not np.array_equal(dev_ids_arr, folds_ids_arr):
        raise HoldoutIntegrityError("Development IDs do not match dev_folds IDs.")

    if folds_sorted[fold_col].isna().any():
        raise HoldoutIntegrityError("Null fold values found in frozen dev_folds.")
    frozen_fold_vals = folds_sorted[fold_col].to_numpy()
    if not np.issubdtype(frozen_fold_vals.dtype, np.integer):
        raise HoldoutIntegrityError(f"Frozen dev_folds '{fold_col}' must be integer dtype, got {frozen_fold_vals.dtype}.")
    frozen_folds_i64 = frozen_fold_vals.astype(np.int64)
    invalid_frozen = set(np.unique(frozen_folds_i64).tolist()) - set(expected_folds)
    if invalid_frozen:
        raise HoldoutIntegrityError(f"Unexpected fold values in dev_folds: {sorted(invalid_frozen)}.")

    if fold_col in dev_sorted.columns:
        if dev_sorted[fold_col].isna().any():
            raise HoldoutIntegrityError(f"Existing '{fold_col}' column in development dataset contains nulls.")
        existing_raw = dev_sorted[fold_col].to_numpy()
        if not np.issubdtype(existing_raw.dtype, np.integer):
            raise HoldoutIntegrityError(
                f"Existing '{fold_col}' column in development dataset must be integer dtype, got {existing_raw.dtype}."
            )
        existing_i64 = existing_raw.astype(np.int64)
        mismatch_mask = existing_i64 != frozen_folds_i64
        if mismatch_mask.any():
            n_bad = int(mismatch_mask.sum())
            raise HoldoutIntegrityError(
                f"Existing '{fold_col}' column in development dataset conflicts with frozen dev_folds "
                f"on {n_bad} row(s)."
            )
        dev_aligned = dev_sorted.copy()
        dev_aligned[fold_col] = frozen_folds_i64
    else:
        dev_aligned = dev_sorted.merge(folds_sorted, on=id_col, how="inner", validate="one_to_one")
        dev_aligned[fold_col] = dev_aligned[fold_col].astype(np.int64)

    for bad_suffix in (f"{fold_col}_x", f"{fold_col}_y"):
        if bad_suffix in dev_aligned.columns:
            raise HoldoutIntegrityError(f"Unexpected duplicate merge column '{bad_suffix}' detected.")
    if fold_col not in dev_aligned.columns:
        raise HoldoutIntegrityError(f"Aligned development dataset missing '{fold_col}' column.")

    return dev_aligned, dev_ids_arr


def _map_target_column(series: pd.Series, target_map: dict[str, int] | None, label: str) -> np.ndarray:
    if series.isna().any():
        raise HoldoutIntegrityError(f"Null target values detected in {label}.")
    if pd.api.types.is_numeric_dtype(series):
        vals = series.to_numpy(dtype=np.int8)
        uniq = set(np.unique(vals).tolist())
        if not uniq.issubset({0, 1}):
            raise HoldoutIntegrityError(f"Unexpected numeric target values in {label}: {sorted(uniq)}")
        return vals
    if not target_map:
        raise HoldoutIntegrityError(f"String target column in {label} requires target_map.")
    observed = set(series.unique().tolist())
    if not observed.issubset(set(target_map.keys())):
        raise HoldoutIntegrityError(f"Unexpected string target labels in {label}: {sorted(map(str, observed))}")
    return series.map(target_map).to_numpy(dtype=np.int8)


def _validate_prior_failed_attempt(project_root: Path, cfg: dict[str, Any]) -> dict[str, Any] | None:
    """Validate optional preserved prior FAILED_AFTER_ACCESS ledger before lock or holdout read."""
    prior_cfg = cfg.get("prior_failed_attempt")
    if not prior_cfg:
        return None
    required = {
        "ledger_path",
        "expected_sha256",
        "expected_status",
        "expected_decision_ref",
        "expected_error_type",
        "expected_error",
    }
    missing = required - set(prior_cfg.keys())
    if missing:
        raise HoldoutIntegrityError(f"prior_failed_attempt config missing keys: {sorted(missing)}")

    prior_path = Path(prior_cfg["ledger_path"])
    if not prior_path.is_absolute():
        prior_path = project_root / prior_path
    if not prior_path.exists():
        raise HoldoutIntegrityError(f"Preserved prior failed ledger not found: {prior_path}")

    actual_sha = sha256_file(prior_path)
    expected_sha = str(prior_cfg["expected_sha256"]).upper()
    if actual_sha != expected_sha:
        raise HoldoutIntegrityError(
            f"Preserved prior failed ledger SHA-256 mismatch: {actual_sha} vs {expected_sha}"
        )

    try:
        prior_data = json.loads(prior_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise HoldoutIntegrityError(f"Failed to parse prior failed ledger '{prior_path}': {exc}") from exc

    checks = (
        ("status", "expected_status"),
        ("authorization_decision_ref", "expected_decision_ref"),
        ("error_type", "expected_error_type"),
        ("error", "expected_error"),
    )
    for data_key, cfg_key in checks:
        if str(prior_data.get(data_key)) != str(prior_cfg[cfg_key]):
            raise HoldoutIntegrityError(
                f"Prior failed ledger field '{data_key}' mismatch: "
                f"{prior_data.get(data_key)!r} vs {prior_cfg[cfg_key]!r}"
            )

    return {
        "ledger_path": str(prior_cfg["ledger_path"]),
        "sha256": actual_sha,
        "status": prior_data.get("status"),
        "authorization_decision_ref": prior_data.get("authorization_decision_ref"),
        "error_type": prior_data.get("error_type"),
        "error": prior_data.get("error"),
        "original_run_id": prior_data.get("run_id"),
        "original_git_head": prior_data.get("git_head"),
    }


def verify_readiness_only(project_root: Path, cfg_path: Path) -> dict[str, Any]:
    """Phase 10A read-only pre-flight check (NEVER touches data/restricted/, data/raw/, or test.csv)."""
    cfg = load_yaml_config(cfg_path)
    recipe_path = project_root / cfg["frozen_recipe_path"]
    recipe, recipe_sha = load_and_verify_frozen_recipe(recipe_path)
    verified_hashes = _verify_pinned_files(project_root, recipe, cfg, is_synthetic_test=False)
    prior_failure = _validate_prior_failed_attempt(project_root, cfg)

    git_head, git_dirty = _git_info(project_root, cfg.get("git_exe"))
    runtime_versions = _collect_runtime_versions()
    ref_remote = recipe.get("environment_versions", {}).get("remote_training_kaggle_cpu_phase5b_7a_7b", {})
    version_drift = _compare_versions(runtime_versions, ref_remote)

    lock_path = project_root / cfg["lock_path"]
    ledger_path = project_root / cfg["ledger_path"]
    return {
        "mode": "verify_only",
        "checked_at_utc": utc_now_iso(),
        "frozen_recipe_path": str(cfg["frozen_recipe_path"]),
        "frozen_recipe_sha256": recipe_sha,
        "selected_model": recipe["selected_model"]["name"],
        "weights": recipe["selected_model"]["weights"],
        "comparator_model": recipe["baseline_comparator"]["name"],
        "verified_hashes": verified_hashes,
        "prior_failed_attempt_verified": prior_failure,
        "git_head": git_head,
        "git_dirty": git_dirty,
        "runtime_versions": runtime_versions,
        "version_drift_vs_remote_phase5b_7": version_drift,
        "lock_exists": lock_path.exists(),
        "ledger_exists": ledger_path.exists(),
        "restricted_holdout_touched": False,
        "raw_data_touched": False,
        "test_data_touched": False,
    }


def _render_markdown_summary(result: dict[str, Any]) -> str:
    comp = result["metrics"]["comparator_catboost_f05"]
    e3 = result["metrics"]["candidate_e3_rank_cb_lgbm_lr_w70"]
    paired = result["metrics"]["paired_comparison_e3_vs_catboost"]
    lines = [
        "# Phase 10 Holdout Evaluation Report",
        "",
        f"- **Run ID:** `{result['run_id']}`",
        f"- **Mode:** `{result['mode']}`",
        f"- **Completed (UTC):** `{result['completed_at_utc']}`",
        f"- **Git Commit:** `{result['git_head']}` (dirty={result['git_dirty']})",
        f"- **Frozen Recipe SHA-256:** `{result['frozen_recipe_sha256']}`",
        f"- **Authorization Ref:** `{result['authorization']['decision_ref']}` (approved by `{result['authorization']['approved_by']}` at `{result['authorization']['approved_at_local']}`)",
        f"- **Holdout Rows:** `{result['n_holdout']}` (zero overlap with `{result['n_dev']}` dev rows)",
        "",
        "## Primary Comparison (Same ID-Sorted Holdout Rows)",
        "",
        "| Model | Space | Holdout AUROC | LogLoss | Brier | ECE (10-bin) |",
        "|---|---|---:|---:|---:|---:|",
        f"| `{comp['name']}` (comparator) | probability | {comp['auroc']:.8f} | {comp['log_loss']:.8f} | {comp['brier']:.8f} | {comp['ece_10bin']:.8f} |",
        f"| `{e3['name']}` (frozen E3) | rank (AUROC-only) | {e3['auroc']:.8f} | N/A | N/A | N/A |",
        "",
        f"- **Delta AUROC (E3 - CatBoost):** `{paired['delta_auc']:+.8f}`",
        f"- **Paired Bootstrap 95% CI (B={result['bootstrap_resamples']}, seed={result['bootstrap_seed']}):** `[{paired['ci95_low']:+.8f}, {paired['ci95_high']:+.8f}]`",
        "",
        "## Caveats",
        "",
        "- E3 rank scores are **AUROC-only**, not calibrated probabilities.",
        "- Holdout evaluation is **one-time only**; do not tune or retry based on these results.",
        f"- Runtime package drift vs remote Phase 5B/7 training env: `{len(result['version_drift_vs_remote_phase5b_7'])}` package(s).",
        "",
    ]
    return "\n".join(lines)


def run_holdout_evaluation(
    project_root: Path,
    cfg_path: Path,
    unlock_holdout_once: bool = False,
    authorization_file: Path | None = None,
    command_str: str | None = None,
    is_synthetic_test: bool = False,
) -> dict[str, Any]:
    """Execute the one-time frozen Phase 10 holdout evaluation with fail-closed guards."""
    t_start = time.perf_counter()
    started_at = utc_now_iso()
    cfg = load_yaml_config(cfg_path)

    # Hard guard: synthetic test mode can NEVER run against the real project root.
    real_root = Path(__file__).resolve().parents[2]
    if is_synthetic_test and project_root.resolve() == real_root:
        raise HoldoutAccessDeniedError(
            "Refusing --synthetic-test-root pointing to the real project workspace."
        )

    recipe_path = project_root / cfg["frozen_recipe_path"]
    recipe, recipe_sha = load_and_verify_frozen_recipe(recipe_path)
    git_head, git_dirty = _git_info(project_root, cfg.get("git_exe"))

    # 1. Separate future owner Phase 10B authorization gate (BEFORE any restricted read or lock creation)
    auth = validate_phase10b_authorization(
        auth_path=authorization_file,
        unlock_flag=unlock_holdout_once,
        project_root=project_root,
        frozen_recipe_sha256=recipe_sha,
        git_head=git_head,
        git_dirty=git_dirty,
        require_clean_git=bool(cfg.get("require_clean_git", True)),
        is_synthetic_test=is_synthetic_test,
    )

    # 2. Verify pinned configs, helpers, split manifest, dev_folds, and dev_reference_oof
    verified_hashes = _verify_pinned_files(project_root, recipe, cfg, is_synthetic_test=is_synthetic_test)
    prior_failure = _validate_prior_failed_attempt(project_root, cfg)
    if prior_failure is not None:
        verified_hashes["prior_failed_ledger"] = str(prior_failure["sha256"])

    # 3. Verify runtime package versions (strict fail if configured)
    runtime_versions = _collect_runtime_versions()
    ref_remote = recipe.get("environment_versions", {}).get("remote_training_kaggle_cpu_phase5b_7a_7b", {})
    version_drift = _compare_versions(runtime_versions, ref_remote)
    if bool(cfg.get("strict_versions", False)) and version_drift:
        raise HoldoutIntegrityError(f"Strict version check failed; drift detected: {version_drift}")

    # 4. Anti-repeat & output overwrite check + exclusive OS lock
    lock_path = project_root / cfg["lock_path"]
    ledger_path = project_root / cfg["ledger_path"]
    out_preds_path = project_root / cfg["outputs"]["predictions_parquet"]
    out_json_path = project_root / cfg["outputs"]["report_json"]
    out_md_path = project_root / cfg["outputs"]["report_md"]
    _check_ledger_and_outputs(ledger_path, [out_preds_path, out_json_path, out_md_path])

    lock_fd = _acquire_exclusive_lock(
        lock_path,
        {
            "pid": os.getpid(),
            "host": socket.gethostname(),
            "started_at_utc": started_at,
            "run_id": cfg["run_id"],
            "git_head": git_head,
            "decision_ref": auth["decision_ref"],
        },
    )

    restricted_touched = False
    try:
        # Re-check ledger inside lock to eliminate TOCTOU race
        _check_ledger_and_outputs(ledger_path, [out_preds_path, out_json_path, out_md_path])

        # Load & verify development dataset + dev_folds + dev reference OOF (NO holdout read yet)
        id_col = str(cfg["id_col"])
        fold_col = str(cfg["fold_col"])
        target_col = str(cfg["target_col"])
        target_map = dict(cfg.get("target_map", {"Absence": 0, "Presence": 1}))

        manifest = load_and_verify_split_manifest(project_root / cfg["split_manifest_path"])
        dev_folds = pd.read_parquet(project_root / cfg["dev_folds_path"])
        dev_df_raw = pd.read_parquet(project_root / cfg["development_parquet_path"])
        dev_df, dev_ids_arr = align_development_folds(
            dev_df_raw,
            dev_folds,
            id_col=id_col,
            fold_col=fold_col,
            expected_n_dev=int(manifest["n_dev"]),
            expected_dev_ids_sha256=str(manifest["dev_ids_sha256"]),
        )
        dev_y = _map_target_column(dev_df[target_col], target_map, "development")

        # Fit frozen dev empirical CDF states strictly on verified development reference OOF
        dev_ref_oof = pd.read_parquet(project_root / cfg["dev_reference_oof_path"]).sort_values(id_col).reset_index(drop=True)
        if not np.array_equal(dev_ref_oof[id_col].to_numpy(dtype=np.int64), dev_ids_arr):
            raise HoldoutIntegrityError("dev_reference_oof IDs do not match development IDs.")
        cdf_states = {
            m: fit_frozen_dev_cdf(dev_ref_oof[m].to_numpy(dtype=np.float64))
            for m in EXPECTED_PARTICIPATING_MODELS
        }
        del dev_ref_oof
        gc.collect()

        # Verify holdout manifest & expected parquet SHA-256 BEFORE reading holdout.parquet
        # Schema pinned from src/heart_disease_2026/splits.py:160-171 (never bypassable in authorized mode).
        holdout_manifest_path = project_root / cfg["holdout_manifest_path"]
        holdout_path = project_root / cfg["holdout_parquet_path"]
        if not holdout_path.exists():
            raise HoldoutIntegrityError(f"Missing holdout file: {holdout_path}")
        if not holdout_manifest_path.exists():
            raise HoldoutIntegrityError(f"Missing required holdout manifest: {holdout_manifest_path}")
        try:
            with holdout_manifest_path.open("r", encoding="utf-8") as fh:
                hm = json.load(fh)
        except Exception as exc:
            raise HoldoutIntegrityError(
                f"Failed to parse required holdout manifest '{holdout_manifest_path}': {exc}"
            ) from exc

        required_hm_keys = {
            "n_holdout",
            "holdout_ids_sha256",
            "holdout_parquet_sha256",
            "combined_split_checksum",
        }
        missing_hm = required_hm_keys - set(hm.keys())
        if missing_hm:
            raise HoldoutIntegrityError(
                f"Holdout manifest missing required keys: {sorted(missing_hm)}"
            )
        expected_h_sha = str(hm["holdout_parquet_sha256"]).strip().upper()
        if not re.fullmatch(r"[0-9A-F]{64}", expected_h_sha):
            raise HoldoutIntegrityError(
                f"Holdout manifest holdout_parquet_sha256 is not a valid 64-hex SHA-256: {expected_h_sha!r}"
            )
        if int(hm["n_holdout"]) != int(manifest["n_holdout"]):
            raise HoldoutIntegrityError(
                f"Holdout manifest n_holdout mismatch: {hm['n_holdout']} vs split_manifest {manifest['n_holdout']}"
            )
        if str(hm["holdout_ids_sha256"]).strip().upper() != str(manifest["holdout_ids_sha256"]).upper():
            raise HoldoutIntegrityError("Holdout manifest holdout_ids_sha256 mismatch vs split_manifest.")
        if str(hm["combined_split_checksum"]).strip().upper() != str(manifest["combined_split_checksum"]).upper():
            raise HoldoutIntegrityError("Holdout manifest combined_split_checksum mismatch vs split_manifest.")

        actual_h_sha = sha256_file(holdout_path)
        if actual_h_sha != expected_h_sha:
            raise HoldoutIntegrityError(
                f"holdout.parquet SHA-256 mismatch: {actual_h_sha} vs {expected_h_sha}"
            )
        verified_hashes["holdout_manifest.json"] = sha256_file(holdout_manifest_path)
        verified_hashes["holdout.parquet"] = actual_h_sha

        # Record irreversible STARTED_RESTRICTED_ACCESS sentinel BEFORE reading holdout rows/labels
        _write_json_atomic(
            ledger_path,
            {
                "status": "STARTED_RESTRICTED_ACCESS",
                "run_id": cfg["run_id"],
                "mode": "synthetic_test" if is_synthetic_test else "real_holdout_once",
                "started_at_utc": started_at,
                "git_head": git_head,
                "frozen_recipe_sha256": recipe_sha,
                "authorization_decision_ref": auth["decision_ref"],
            },
        )
        restricted_touched = True

        # Load holdout FEATURES ONLY first (never expose labels to feature/model/blend stages)
        holdout_features_raw = pd.read_parquet(holdout_path, columns=[id_col, *ALL_RAW_FEATURES])
        if holdout_features_raw[id_col].isna().any() or holdout_features_raw[id_col].duplicated().any():
            raise HoldoutIntegrityError("Null or duplicate IDs in holdout dataset.")
        holdout_features_raw = holdout_features_raw.sort_values(id_col).reset_index(drop=True)
        holdout_ids = holdout_features_raw[id_col].to_numpy(dtype=np.int64)

        if len(holdout_ids) != int(manifest["n_holdout"]):
            raise HoldoutIntegrityError(
                f"Holdout row count mismatch: got {len(holdout_ids)}, expected {manifest['n_holdout']}."
            )
        if _hash_ids_int64(holdout_ids) != str(manifest["holdout_ids_sha256"]).upper():
            raise HoldoutIntegrityError("Holdout IDs SHA-256 mismatch vs split manifest.")
        overlap = set(dev_ids_arr.tolist()) & set(holdout_ids.tolist())
        if overlap:
            raise HoldoutIntegrityError(f"CRITICAL: {len(overlap)} IDs overlap between development and holdout!")

        X_holdout = holdout_features_raw[ALL_RAW_FEATURES].reset_index(drop=True)
        del holdout_features_raw
        gc.collect()

        # Train 5 fold models strictly on development data and collect holdout fold probabilities
        folds = [int(f) for f in cfg["folds"]]
        if folds != [0, 1, 2, 3, 4]:
            raise HoldoutIntegrityError(f"Frozen recipe requires folds [0,1,2,3,4], got {folds}.")
        seed = int(cfg["seed"])
        inner_frac = float(cfg["inner_val_fraction"])
        es_rounds = int(cfg["early_stopping_rounds"])
        n_jobs = min(int(cfg["n_jobs"]), 4)
        hyperparams = _extract_model_hyperparams(recipe)
        f05_cfg = {
            "f05_target_encoding": {
                "enabled": True,
                "smoothing": [10.0, 50.0, 200.0],
                "inner_n_splits": 5,
                "include_numeric_exact": True,
                "include_interactions": False,
            }
        }

        fold_prob_accum: dict[str, list[np.ndarray]] = {m: [] for m in EXPECTED_PARTICIPATING_MODELS}
        fold_training_meta: dict[str, list[dict[str, Any]]] = {m: [] for m in EXPECTED_PARTICIPATING_MODELS}

        for f in folds:
            tr_mask = (dev_df[fold_col] != f).to_numpy()
            X_tr_f = dev_df.loc[tr_mask, ALL_RAW_FEATURES].reset_index(drop=True)
            y_tr_f = dev_y[tr_mask]
            in_tr_idx, in_va_idx = train_test_split(
                np.arange(len(X_tr_f)), test_size=inner_frac, stratify=y_tr_f, random_state=seed + f
            )
            preds_f, meta_f = _train_and_predict_one_fold(
                fold=f,
                X_in_tr=X_tr_f.iloc[in_tr_idx],
                y_in_tr=y_tr_f[in_tr_idx],
                X_in_va=X_tr_f.iloc[in_va_idx],
                y_in_va=y_tr_f[in_va_idx],
                X_query=X_holdout,
                hyperparams=hyperparams,
                f05_cfg=f05_cfg,
                seed=seed,
                es_rounds=es_rounds,
                n_jobs=n_jobs,
            )
            for m in EXPECTED_PARTICIPATING_MODELS:
                fold_prob_accum[m].append(preds_f[m])
                fold_training_meta[m].append(meta_f[m])

        # Exact DEC-024 aggregation order:
        #   1) Average fold probabilities per model first
        #   2) Apply each model's frozen dev empirical CDF
        #   3) Weighted linear combination using frozen weights (70/15/15)
        avg_probs = {
            m: np.mean(np.vstack(fold_prob_accum[m]), axis=0, dtype=np.float64)
            for m in EXPECTED_PARTICIPATING_MODELS
        }
        weights = {m: float(recipe["selected_model"]["weights"][m]) for m in EXPECTED_PARTICIPATING_MODELS}
        e3_scores = score_frozen_e3_rank_blend(avg_probs, cdf_states, weights)
        cb_scores = avg_probs[EXPECTED_COMPARATOR_MODEL]

        # Final isolated scoring step: ONLY NOW read holdout target labels and verify ID order
        holdout_labels_df = pd.read_parquet(holdout_path, columns=[id_col, target_col]).sort_values(id_col).reset_index(drop=True)
        if not np.array_equal(holdout_labels_df[id_col].to_numpy(dtype=np.int64), holdout_ids):
            raise HoldoutIntegrityError("Holdout label IDs do not match finalized prediction IDs.")
        y_holdout = _map_target_column(holdout_labels_df[target_col], target_map, "holdout")

        b_resamples = int(cfg["bootstrap_resamples"])
        b_seed = int(cfg["bootstrap_seed"])
        comp_auc = float(roc_auc_score(y_holdout, cb_scores))
        e3_auc = float(roc_auc_score(y_holdout, e3_scores))
        comp_clipped = np.clip(cb_scores, 1e-15, 1.0 - 1e-15)
        paired = paired_bootstrap_shared(
            y_holdout,
            cb_scores,
            {EXPECTED_SELECTED_NAME: e3_scores},
            B=b_resamples,
            seed=b_seed,
        )[EXPECTED_SELECTED_NAME]

        # Persist ID-aligned prediction artifact
        preds_df = pd.DataFrame({
            id_col: holdout_ids,
            "target": y_holdout,
            "catboost_f05_prob": avg_probs["catboost_f05"],
            "lgbm_f05_prob": avg_probs["lgbm_f05"],
            "enhanced_logreg_f05_prob": avg_probs["enhanced_logreg_f05"],
            "e3_rank_cb_lgbm_lr_w70_score": e3_scores,
        })
        out_preds_path.parent.mkdir(parents=True, exist_ok=True)
        preds_df.to_parquet(out_preds_path, index=False)
        preds_sha = sha256_file(out_preds_path)

        completed_at = utc_now_iso()
        runtime_sec = round(time.perf_counter() - t_start, 3)
        peak_rss_mb = round(psutil.Process().memory_info().rss / (1024 * 1024), 2)

        result: dict[str, Any] = {
            "schema_version": "1.0",
            "status": "COMPLETED",
            "run_id": cfg["run_id"],
            "mode": "synthetic_test" if is_synthetic_test else "real_holdout_once",
            "command": command_str or " ".join(sys.argv),
            "started_at_utc": started_at,
            "completed_at_utc": completed_at,
            "runtime_sec": runtime_sec,
            "peak_rss_mb": peak_rss_mb,
            "git_head": git_head,
            "git_dirty": git_dirty,
            "frozen_recipe_path": str(cfg["frozen_recipe_path"]),
            "frozen_recipe_sha256": recipe_sha,
            "authorization": {
                "decision_ref": auth["decision_ref"],
                "approved_by": auth["approved_by"],
                "approved_at_local": auth["approved_at_local"],
                "scope": auth["scope"],
                "pre_holdout_audit_path": auth["pre_holdout_audit_path"],
                "pre_holdout_audit_sha256": auth["pre_holdout_audit_sha256"],
            },
            "verified_hashes": verified_hashes,
            "predictions_parquet_path": str(cfg["outputs"]["predictions_parquet"]),
            "predictions_parquet_sha256": preds_sha,
            "n_dev": int(len(dev_ids_arr)),
            "n_holdout": int(len(holdout_ids)),
            "bootstrap_resamples": b_resamples,
            "bootstrap_seed": b_seed,
            "runtime_versions": runtime_versions,
            "version_drift_vs_remote_phase5b_7": version_drift,
            "weights": weights,
            "fold_training_meta": fold_training_meta,
            "observed_vs_dev_best_iterations": {
                m: {
                    "observed_holdout_run": [r["best_iteration"] for r in fold_training_meta[m]],
                    "dev_phase5b_7_reference": recipe["base_model_recipes"][m]["observed_dev_best_iterations"],
                }
                for m in EXPECTED_PARTICIPATING_MODELS
            },
            "metrics": {
                "comparator_catboost_f05": {
                    "name": EXPECTED_COMPARATOR_MODEL,
                    "space": "probability",
                    "auroc": round(comp_auc, 8),
                    "log_loss": round(float(log_loss(y_holdout, comp_clipped)), 8),
                    "brier": round(float(brier_score_loss(y_holdout, cb_scores)), 8),
                    "ece_10bin": round(compute_ece_10bin(y_holdout, cb_scores, 10), 8),
                },
                "candidate_e3_rank_cb_lgbm_lr_w70": {
                    "name": EXPECTED_SELECTED_NAME,
                    "space": "rank",
                    "auroc_only": True,
                    "calibrated_probabilities": False,
                    "auroc": round(e3_auc, 8),
                    "log_loss": None,
                    "brier": None,
                    "ece_10bin": None,
                },
                "paired_comparison_e3_vs_catboost": paired,
            },
        }
        _write_json_atomic(out_json_path, result)
        out_md_path.parent.mkdir(parents=True, exist_ok=True)
        out_md_path.write_text(_render_markdown_summary(result), encoding="utf-8")

        _write_json_atomic(
            ledger_path,
            {
                "status": "COMPLETED",
                "run_id": cfg["run_id"],
                "mode": result["mode"],
                "started_at_utc": started_at,
                "completed_at_utc": completed_at,
                "git_head": git_head,
                "frozen_recipe_sha256": recipe_sha,
                "authorization_decision_ref": auth["decision_ref"],
                "report_json_sha256": sha256_file(out_json_path),
                "predictions_parquet_sha256": preds_sha,
            },
        )
        return result
    except Exception as exc:
        if restricted_touched:
            _write_json_atomic(
                ledger_path,
                {
                    "status": "FAILED_AFTER_ACCESS",
                    "run_id": cfg["run_id"],
                    "mode": "synthetic_test" if is_synthetic_test else "real_holdout_once",
                    "started_at_utc": started_at,
                    "failed_at_utc": utc_now_iso(),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "git_head": git_head,
                    "frozen_recipe_sha256": recipe_sha,
                    "authorization_decision_ref": auth["decision_ref"],
                },
            )
        raise
    finally:
        _release_lock(lock_path, lock_fd)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 10 one-time holdout evaluation runner (DEC-024, DEC-025)."
    )
    parser.add_argument("--config", type=str, default="configs/phase10_holdout_eval.yaml")
    parser.add_argument("--project-root", type=str, default=".")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Read-only pre-flight check of recipe, hashes, splits, and versions (zero holdout/raw/test access).",
    )
    parser.add_argument(
        "--unlock-holdout-once",
        action="store_true",
        help="Explicitly unlock one-time holdout evaluation (requires valid Phase 10B --authorization-file).",
    )
    parser.add_argument(
        "--authorization-file",
        type=str,
        default=None,
        help="Path to separate future owner Phase 10B authorization JSON.",
    )
    parser.add_argument(
        "--synthetic-test-root",
        type=str,
        default=None,
        help="Isolated temporary directory for end-to-end synthetic fixture tests (cannot point to real workspace).",
    )
    args = parser.parse_args()

    if args.synthetic_test_root:
        root = Path(args.synthetic_test_root).resolve()
        is_syn = True
    else:
        root = Path(args.project_root).resolve()
        is_syn = False

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = root / cfg_path

    if args.verify_only:
        summary = verify_readiness_only(root, cfg_path)
        print(json.dumps(summary, indent=2))
        return

    auth_p = Path(args.authorization_file) if args.authorization_file else None
    result = run_holdout_evaluation(
        project_root=root,
        cfg_path=cfg_path,
        unlock_holdout_once=bool(args.unlock_holdout_once),
        authorization_file=auth_p,
        command_str=" ".join(sys.argv),
        is_synthetic_test=is_syn,
    )
    print(json.dumps({
        "status": result["status"],
        "run_id": result["run_id"],
        "mode": result["mode"],
        "n_holdout": result["n_holdout"],
        "comparator_auroc": result["metrics"]["comparator_catboost_f05"]["auroc"],
        "e3_auroc": result["metrics"]["candidate_e3_rank_cb_lgbm_lr_w70"]["auroc"],
        "paired_delta_auc": result["metrics"]["paired_comparison_e3_vs_catboost"]["delta_auc"],
        "paired_ci95": [
            result["metrics"]["paired_comparison_e3_vs_catboost"]["ci95_low"],
            result["metrics"]["paired_comparison_e3_vs_catboost"]["ci95_high"],
        ],
        "report_json": str(load_yaml_config(cfg_path)["outputs"]["report_json"]),
    }, indent=2))


if __name__ == "__main__":
    main()
