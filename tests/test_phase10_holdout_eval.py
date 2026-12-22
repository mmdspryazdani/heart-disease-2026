"""End-to-end synthetic tests for Phase 10 one-time holdout evaluation runner (DEC-024, DEC-025).

Covers:
  - End-to-end synthetic execution (preprocessing, 5-fold training, probability averaging,
    frozen dev CDF interpolation, weighted E3 rank blend, ID alignment, paired bootstrap CI).
  - Strict authorization gate rejection (missing flag, missing file, prior DEC-024/DEC-025 ref,
    wrong scope, mismatched recipe hash, missing/corrupt/FAIL audit, synthetic root pointing to real repo).
  - Split/hash tampering rejection (dev_folds hash, holdout IDs hash, dev/holdout overlap).
  - Label isolation: mutating holdout labels leaves predicted scores bit-for-bit identical.
  - Concurrency lock rejection (pre-existing lock file blocks execution).
  - Repeat prevention (existing ledger blocks second run, including FAILED_AFTER_ACCESS).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.model_selection import StratifiedKFold

from heart_disease_2026.config import sha256_canonical_json, sha256_file
from heart_disease_2026.features import ALL_RAW_FEATURES
from heart_disease_2026.phase10_holdout_eval import (
    HoldoutAccessDeniedError,
    HoldoutIntegrityError,
    HoldoutLockError,
    _validate_prior_failed_attempt,
    align_development_folds,
    run_holdout_evaluation,
)
from heart_disease_2026.smoke import make_synthetic_heart_dataset


def _hash_ids(ids: np.ndarray) -> str:
    return hashlib.sha256(np.sort(np.asarray(ids, dtype="<i8")).tobytes()).hexdigest().upper()


def _build_synthetic_workspace(
    tmp_path: Path,
    *,
    n_dev: int = 200,
    n_holdout: int = 100,
    seed: int = 123,
    holdout_label_flip: bool = False,
) -> tuple[Path, Path, Path]:
    """Create a fully isolated synthetic workspace matching the real Phase 10 contract."""
    root = tmp_path / "syn_ws"
    for d in (
        "configs",
        "data/processed",
        "data/restricted",
        "outputs/splits",
        "outputs/oof",
        "outputs/reports",
        "outputs/reviews",
        "outputs/logs",
        "outputs/predictions",
    ):
        (root / d).mkdir(parents=True, exist_ok=True)

    full = make_synthetic_heart_dataset(n_rows=n_dev + n_holdout, seed=seed)
    full["id"] = np.arange(1000, 1000 + n_dev + n_holdout, dtype=np.int64)
    # Use string target labels matching real dataset ("Absence"/"Presence")
    y_bin = full["Heart Disease"].to_numpy(dtype=np.int8)
    full["Heart Disease"] = np.where(y_bin == 1, "Presence", "Absence")

    dev_df = full.iloc[:n_dev].copy().reset_index(drop=True)
    holdout_df = full.iloc[n_dev:].copy().reset_index(drop=True)
    if holdout_label_flip:
        holdout_df["Heart Disease"] = np.where(
            holdout_df["Heart Disease"] == "Presence", "Absence", "Presence"
        )

    dev_y_bin = (dev_df["Heart Disease"] == "Presence").to_numpy(dtype=np.int8)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = np.zeros(n_dev, dtype=np.int8)
    for f, (_, va_idx) in enumerate(skf.split(dev_df[ALL_RAW_FEATURES], dev_y_bin)):
        folds[va_idx] = f
    dev_folds = pd.DataFrame({"id": dev_df["id"].astype("int64"), "fold": folds})

    dev_folds_path = root / "outputs/splits/dev_folds.parquet"
    dev_folds.to_parquet(dev_folds_path, index=False)
    dev_path = root / "data/processed/development.parquet"
    dev_df.to_parquet(dev_path, index=False)
    holdout_path = root / "data/restricted/holdout.parquet"
    holdout_df.to_parquet(holdout_path, index=False)

    dev_folds_sha = sha256_file(dev_folds_path)
    dev_ids_sha = _hash_ids(dev_df["id"].to_numpy(dtype=np.int64))
    holdout_ids_sha = _hash_ids(holdout_df["id"].to_numpy(dtype=np.int64))
    holdout_sha = sha256_file(holdout_path)
    combined = sha256_canonical_json({
        "dev_folds_parquet_sha256": dev_folds_sha,
        "dev_ids_sha256": dev_ids_sha,
        "holdout_ids_sha256": holdout_ids_sha,
        "holdout_seed": 2026,
        "cv_seed": 42,
        "cv_n_splits": 5,
    })

    manifest_path = root / "outputs/splits/split_manifest.json"
    manifest_path.write_text(json.dumps({
        "n_dev": n_dev,
        "n_holdout": n_holdout,
        "cv_n_splits": 5,
        "holdout_seed": 2026,
        "cv_seed": 42,
        "dev_folds_parquet": "outputs/splits/dev_folds.parquet",
        "dev_folds_parquet_sha256": dev_folds_sha,
        "dev_ids_sha256": dev_ids_sha,
        "holdout_ids_sha256": holdout_ids_sha,
        "combined_split_checksum": combined,
    }, indent=2), encoding="utf-8")

    (root / "data/restricted/holdout_manifest.json").write_text(json.dumps({
        "n_holdout": n_holdout,
        "holdout_ids_sha256": holdout_ids_sha,
        "holdout_parquet_sha256": holdout_sha,
        "combined_split_checksum": combined,
    }, indent=2), encoding="utf-8")

    rng = np.random.default_rng(7)
    base_sig = np.where(dev_y_bin == 1, 0.72, 0.28)
    ref_oof = pd.DataFrame({
        "id": dev_df["id"].astype("int64"),
        "fold": folds,
        "target": dev_y_bin,
        "catboost_f05": np.clip(base_sig + rng.normal(0, 0.12, n_dev), 1e-4, 1 - 1e-4),
        "lgbm_f05": np.clip(base_sig + rng.normal(0, 0.14, n_dev), 1e-4, 1 - 1e-4),
        "enhanced_logreg_f05": np.clip(base_sig + rng.normal(0, 0.16, n_dev), 1e-4, 1 - 1e-4),
    })
    ref_oof.to_parquet(root / "outputs/oof/oof_5fold_phase7b_all_models.parquet", index=False)

    recipe: dict[str, Any] = {
        "schema_version": "1.0",
        "status": "FROZEN_BY_OWNER_GATE4",
        "frozen": True,
        "selected_model": {
            "name": "e3_rank_cb_lgbm_lr_w70",
            "space": "rank",
            "auroc_only": True,
            "participating_models": ["catboost_f05", "lgbm_f05", "enhanced_logreg_f05"],
            "weights": {"catboost_f05": 0.7, "lgbm_f05": 0.15, "enhanced_logreg_f05": 0.15},
        },
        "baseline_comparator": {"name": "catboost_f05"},
        "data_and_split_locks": {
            "external_data_allowed": False,
            "synthetic_only": True,
        },
        "base_model_recipes": {
            "catboost_f05": {
                "hyperparameters": {"iterations": 25, "learning_rate": 0.1, "depth": 3, "l2_leaf_reg": 3.0},
                "observed_dev_best_iterations": [10, 10, 10, 10, 10],
            },
            "lgbm_f05": {
                "hyperparameters": {
                    "n_estimators": 25, "learning_rate": 0.1, "num_leaves": 7,
                    "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "min_child_samples": 5,
                },
                "observed_dev_best_iterations": [10, 10, 10, 10, 10],
            },
            "enhanced_logreg_f05": {
                "hyperparameters": {"C": 0.5, "max_iter": 200, "solver": "lbfgs", "spline_n_knots": 4, "spline_degree": 3},
                "observed_dev_best_iterations": [10, 10, 10, 10, 10],
            },
        },
        "environment_versions": {"remote_training_kaggle_cpu_phase5b_7a_7b": {}},
    }
    recipe_path = root / "outputs/reports/phase09_frozen_recipe.json"
    recipe_path.write_text(json.dumps(recipe, indent=2), encoding="utf-8")
    recipe_sha = sha256_file(recipe_path)

    audit_commit = "0" * 40
    audit_path = root / "outputs/reviews/final_audit.md"
    audit_path.write_text(
        f"# Synthetic Pre-Holdout Audit\n\nVerdict: PASS\nAudited Commit: {audit_commit}\n",
        encoding="utf-8",
    )
    audit_sha = sha256_file(audit_path)

    auth_path = root / "outputs/reports/phase10b_auth.json"
    auth_path.write_text(json.dumps({
        "authorized": True,
        "scope": "phase10b_one_time_holdout_eval",
        "decision_ref": "DEC-999-SYNTHETIC",
        "approved_by": "owner",
        "approved_at_local": "2026-12-22 11:00 America/Chicago",
        "frozen_recipe_sha256": recipe_sha,
        "git_commit": audit_commit,
        "holdout_eval_count_allowed": 1,
        "pre_holdout_audit_path": str(audit_path),
        "pre_holdout_audit_sha256": audit_sha,
    }, indent=2), encoding="utf-8")

    cfg_path = root / "configs/phase10_holdout_eval.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "run_id": "phase10_syn_001",
        "frozen_recipe_path": "outputs/reports/phase09_frozen_recipe.json",
        "split_manifest_path": "outputs/splits/split_manifest.json",
        "dev_folds_path": "outputs/splits/dev_folds.parquet",
        "development_parquet_path": "data/processed/development.parquet",
        "dev_reference_oof_path": "outputs/oof/oof_5fold_phase7b_all_models.parquet",
        "holdout_parquet_path": "data/restricted/holdout.parquet",
        "holdout_manifest_path": "data/restricted/holdout_manifest.json",
        "id_col": "id",
        "fold_col": "fold",
        "target_col": "Heart Disease",
        "target_map": {"Absence": 0, "Presence": 1},
        "folds": [0, 1, 2, 3, 4],
        "seed": 42,
        "inner_val_fraction": 0.15,
        "early_stopping_rounds": 10,
        "n_jobs": 2,
        "bootstrap_resamples": 40,
        "bootstrap_seed": 42,
        "strict_versions": False,
        "require_clean_git": False,
        "lock_path": "outputs/logs/phase10_holdout_eval.lock",
        "ledger_path": "outputs/reports/phase10_holdout_eval_ledger.json",
        "outputs": {
            "predictions_parquet": "outputs/predictions/phase10_holdout_predictions.parquet",
            "report_json": "outputs/reports/phase10_holdout_results.json",
            "report_md": "outputs/reports/phase10_holdout_results.md",
        },
    }), encoding="utf-8")
    return root, cfg_path, auth_path


def test_end_to_end_synthetic_holdout_eval(tmp_path: Path) -> None:
    root, cfg_path, auth_path = _build_synthetic_workspace(tmp_path)
    result = run_holdout_evaluation(
        project_root=root,
        cfg_path=cfg_path,
        unlock_holdout_once=True,
        authorization_file=auth_path,
        is_synthetic_test=True,
    )
    assert result["status"] == "COMPLETED"
    assert result["n_holdout"] == 100
    assert result["n_dev"] == 200
    assert result["metrics"]["candidate_e3_rank_cb_lgbm_lr_w70"]["auroc_only"] is True
    assert result["metrics"]["candidate_e3_rank_cb_lgbm_lr_w70"]["log_loss"] is None
    assert 0.0 <= result["metrics"]["comparator_catboost_f05"]["auroc"] <= 1.0
    assert 0.0 <= result["metrics"]["candidate_e3_rank_cb_lgbm_lr_w70"]["auroc"] <= 1.0
    paired = result["metrics"]["paired_comparison_e3_vs_catboost"]
    assert np.isfinite(paired["delta_auc"])
    assert np.isfinite(paired["ci95_low"])
    assert np.isfinite(paired["ci95_high"])

    preds = pd.read_parquet(root / "outputs/predictions/phase10_holdout_predictions.parquet")
    assert len(preds) == 100
    assert preds["id"].is_monotonic_increasing
    assert not preds["id"].duplicated().any()
    assert (root / "outputs/reports/phase10_holdout_results.json").exists()
    assert (root / "outputs/reports/phase10_holdout_results.md").exists()
    assert (root / "outputs/reports/phase10_holdout_eval_ledger.json").exists()
    assert not (root / "outputs/logs/phase10_holdout_eval.lock").exists()


def test_holdout_label_isolation_bit_exact(tmp_path: Path) -> None:
    """Flipping holdout labels MUST NOT alter predicted model probabilities or E3 rank scores."""
    root_a, cfg_a, auth_a = _build_synthetic_workspace(tmp_path / "a", holdout_label_flip=False)
    root_b, cfg_b, auth_b = _build_synthetic_workspace(tmp_path / "b", holdout_label_flip=True)

    run_holdout_evaluation(root_a, cfg_a, unlock_holdout_once=True, authorization_file=auth_a, is_synthetic_test=True)
    run_holdout_evaluation(root_b, cfg_b, unlock_holdout_once=True, authorization_file=auth_b, is_synthetic_test=True)

    pa = pd.read_parquet(root_a / "outputs/predictions/phase10_holdout_predictions.parquet")
    pb = pd.read_parquet(root_b / "outputs/predictions/phase10_holdout_predictions.parquet")
    assert np.array_equal(pa["id"].to_numpy(), pb["id"].to_numpy())
    for col in ("catboost_f05_prob", "lgbm_f05_prob", "enhanced_logreg_f05_prob", "e3_rank_cb_lgbm_lr_w70_score"):
        assert np.array_equal(pa[col].to_numpy(), pb[col].to_numpy())
    assert not np.array_equal(pa["target"].to_numpy(), pb["target"].to_numpy())


def test_authorization_gate_failures(tmp_path: Path) -> None:
    root, cfg_path, auth_path = _build_synthetic_workspace(tmp_path)

    # 1. Missing --unlock-holdout-once
    with pytest.raises(HoldoutAccessDeniedError):
        run_holdout_evaluation(root, cfg_path, unlock_holdout_once=False, authorization_file=auth_path, is_synthetic_test=True)

    # 2. Missing authorization file
    with pytest.raises(HoldoutAccessDeniedError):
        run_holdout_evaluation(root, cfg_path, unlock_holdout_once=True, authorization_file=None, is_synthetic_test=True)

    # 3. Reusing prior non-10B decision ref (DEC-024 / DEC-025)
    bad_auth = json.loads(auth_path.read_text(encoding="utf-8"))
    bad_auth["decision_ref"] = "DEC-025"
    bad_path = root / "outputs/reports/bad_auth.json"
    bad_path.write_text(json.dumps(bad_auth), encoding="utf-8")
    with pytest.raises(HoldoutAccessDeniedError):
        run_holdout_evaluation(root, cfg_path, unlock_holdout_once=True, authorization_file=bad_path, is_synthetic_test=True)

    # 4. Wrong scope
    bad_auth = json.loads(auth_path.read_text(encoding="utf-8"))
    bad_auth["scope"] = "phase10a_prep"
    bad_path.write_text(json.dumps(bad_auth), encoding="utf-8")
    with pytest.raises(HoldoutAccessDeniedError):
        run_holdout_evaluation(root, cfg_path, unlock_holdout_once=True, authorization_file=bad_path, is_synthetic_test=True)

    # 5. Recipe hash mismatch
    bad_auth = json.loads(auth_path.read_text(encoding="utf-8"))
    bad_auth["frozen_recipe_sha256"] = "A" * 64
    bad_path.write_text(json.dumps(bad_auth), encoding="utf-8")
    with pytest.raises(HoldoutAccessDeniedError):
        run_holdout_evaluation(root, cfg_path, unlock_holdout_once=True, authorization_file=bad_path, is_synthetic_test=True)

    # 6. Audit FAIL verdict rejected even with incidental PASS elsewhere (M-01 regression)
    audit_path = root / "outputs/reviews/final_audit.md"
    audit_commit = "0" * 40
    for bad_text in (
        f"# Audit\nNote: previous check said PASS.\nVerdict: FAIL\nAudited Commit: {audit_commit}\n",
        f"# Audit\nThis document mentions PASS in prose only.\nAudited Commit: {audit_commit}\n",
        f"# Audit\nVerdict: PASS\nVerdict: FAIL\nAudited Commit: {audit_commit}\n",
        f"# Audit\nVerdict: PASS\nVerdict: PASS\nAudited Commit: {audit_commit}\n",
        f"# Audit\nVerdict: PASS WITH NON-BLOCKING ISSUES\nAudited Commit: {audit_commit}\n",
        "# Audit\nVerdict: PASS\n",
        f"# Audit\nVerdict: PASS\nAudited Commit: {'a' * 40}\n",
        f"# Audit\nVerdict: PASS\nAudited Commit: {audit_commit}\nAudited Commit: {'b' * 40}\n",
    ):
        audit_path.write_text(bad_text, encoding="utf-8")
        bad_auth = json.loads(auth_path.read_text(encoding="utf-8"))
        bad_auth["pre_holdout_audit_sha256"] = sha256_file(audit_path)
        bad_path.write_text(json.dumps(bad_auth), encoding="utf-8")
        with pytest.raises(HoldoutAccessDeniedError):
            run_holdout_evaluation(root, cfg_path, unlock_holdout_once=True, authorization_file=bad_path, is_synthetic_test=True)

    # 7. Refuses --synthetic-test-root pointing to real workspace
    real_root = Path(__file__).resolve().parents[1]
    with pytest.raises(HoldoutAccessDeniedError):
        run_holdout_evaluation(
            real_root,
            real_root / "configs/phase10_holdout_eval.yaml",
            unlock_holdout_once=True,
            authorization_file=auth_path,
            is_synthetic_test=True,
        )


def test_repeat_and_concurrent_lock_prevention(tmp_path: Path) -> None:
    root, cfg_path, auth_path = _build_synthetic_workspace(tmp_path)

    # Pre-existing lock file blocks concurrent run
    lock_path = root / "outputs/logs/phase10_holdout_eval.lock"
    lock_path.write_text('{"pid": 12345}', encoding="utf-8")
    with pytest.raises(HoldoutLockError):
        run_holdout_evaluation(root, cfg_path, unlock_holdout_once=True, authorization_file=auth_path, is_synthetic_test=True)
    lock_path.unlink()

    # First run succeeds
    run_holdout_evaluation(root, cfg_path, unlock_holdout_once=True, authorization_file=auth_path, is_synthetic_test=True)

    # Second run blocked permanently by ledger
    with pytest.raises(HoldoutLockError):
        run_holdout_evaluation(root, cfg_path, unlock_holdout_once=True, authorization_file=auth_path, is_synthetic_test=True)


def test_tampered_holdout_hash_fails_before_scoring(tmp_path: Path) -> None:
    root, cfg_path, auth_path = _build_synthetic_workspace(tmp_path)
    hp = root / "data/restricted/holdout.parquet"
    df = pd.read_parquet(hp)
    df.loc[0, "Age"] = int(df.loc[0, "Age"]) + 1
    df.to_parquet(hp, index=False)

    with pytest.raises(HoldoutIntegrityError):
        run_holdout_evaluation(root, cfg_path, unlock_holdout_once=True, authorization_file=auth_path, is_synthetic_test=True)
    # Ledger must NOT have been marked STARTED_RESTRICTED_ACCESS since hash failed before reading rows
    assert not (root / "outputs/reports/phase10_holdout_eval_ledger.json").exists()


def test_missing_manifest_or_missing_checksum_rejected_before_ledger(tmp_path: Path) -> None:
    # 1. Missing holdout_manifest.json (L-01 regression)
    root1, cfg1, auth1 = _build_synthetic_workspace(tmp_path / "missing_manifest")
    (root1 / "data/restricted/holdout_manifest.json").unlink()
    with pytest.raises(HoldoutIntegrityError):
        run_holdout_evaluation(root1, cfg1, unlock_holdout_once=True, authorization_file=auth1, is_synthetic_test=True)
    assert not (root1 / "outputs/reports/phase10_holdout_eval_ledger.json").exists()

    # 2. Manifest missing holdout_parquet_sha256 key (L-01 regression)
    root2, cfg2, auth2 = _build_synthetic_workspace(tmp_path / "missing_sha")
    mp2 = root2 / "data/restricted/holdout_manifest.json"
    hm2 = json.loads(mp2.read_text(encoding="utf-8"))
    del hm2["holdout_parquet_sha256"]
    mp2.write_text(json.dumps(hm2), encoding="utf-8")
    with pytest.raises(HoldoutIntegrityError):
        run_holdout_evaluation(root2, cfg2, unlock_holdout_once=True, authorization_file=auth2, is_synthetic_test=True)
    assert not (root2 / "outputs/reports/phase10_holdout_eval_ledger.json").exists()

    # 3. Manifest with malformed holdout_parquet_sha256 (L-01 regression)
    hm2["holdout_parquet_sha256"] = "not-a-sha"
    mp2.write_text(json.dumps(hm2), encoding="utf-8")
    with pytest.raises(HoldoutIntegrityError):
        run_holdout_evaluation(root2, cfg2, unlock_holdout_once=True, authorization_file=auth2, is_synthetic_test=True)
    assert not (root2 / "outputs/reports/phase10_holdout_eval_ledger.json").exists()


def test_align_development_folds_matching_absent_conflicting(tmp_path: Path) -> None:
    """Regression test for DEC-026 KeyError('fold') merge collision and fail-closed fold checks."""
    # Case 1: Existing matching 'fold' column succeeds with no fold_x/fold_y collision
    root_match, cfg_match, auth_match = _build_synthetic_workspace(tmp_path / "match")
    dev_path = root_match / "data/processed/development.parquet"
    folds_path = root_match / "outputs/splits/dev_folds.parquet"
    dev_df = pd.read_parquet(dev_path)
    folds_df = pd.read_parquet(folds_path)
    dev_with_fold = dev_df.merge(folds_df[["id", "fold"]], on="id", how="inner", validate="one_to_one")
    dev_with_fold.to_parquet(dev_path, index=False)

    res = run_holdout_evaluation(
        root_match, cfg_match, unlock_holdout_once=True, authorization_file=auth_match, is_synthetic_test=True
    )
    assert res["status"] == "COMPLETED"
    assert (root_match / "outputs/reports/phase10_holdout_eval_ledger.json").exists()

    # Case 2: Absent 'fold' column merges cleanly
    manifest = json.loads((root_match / "outputs/splits/split_manifest.json").read_text(encoding="utf-8"))
    aligned_absent, ids_absent = align_development_folds(
        dev_df,
        folds_df,
        id_col="id",
        fold_col="fold",
        expected_n_dev=int(manifest["n_dev"]),
        expected_dev_ids_sha256=str(manifest["dev_ids_sha256"]),
    )
    assert "fold" in aligned_absent.columns
    assert "fold_x" not in aligned_absent.columns and "fold_y" not in aligned_absent.columns
    assert len(ids_absent) == int(manifest["n_dev"])

    # Case 3: Conflicting existing 'fold' column fails closed BEFORE ledger write
    root_bad, cfg_bad, auth_bad = _build_synthetic_workspace(tmp_path / "conflict")
    dev_bad_p = root_bad / "data/processed/development.parquet"
    folds_bad_p = root_bad / "outputs/splits/dev_folds.parquet"
    dev_bad = pd.read_parquet(dev_bad_p).merge(
        pd.read_parquet(folds_bad_p)[["id", "fold"]], on="id", how="inner", validate="one_to_one"
    )
    dev_bad.loc[0, "fold"] = (int(dev_bad.loc[0, "fold"]) + 1) % 5
    dev_bad.to_parquet(dev_bad_p, index=False)
    with pytest.raises(HoldoutIntegrityError, match="conflicts with frozen dev_folds"):
        run_holdout_evaluation(
            root_bad, cfg_bad, unlock_holdout_once=True, authorization_file=auth_bad, is_synthetic_test=True
        )
    assert not (root_bad / "outputs/reports/phase10_holdout_eval_ledger.json").exists()

    # Case 4: Duplicate IDs and missing IDs fail closed
    dup_df = dev_with_fold.copy()
    dup_df.loc[0, "id"] = dup_df.loc[1, "id"]
    with pytest.raises(HoldoutIntegrityError, match="duplicate"):
        align_development_folds(
            dup_df, folds_df, id_col="id", fold_col="fold",
            expected_n_dev=int(manifest["n_dev"]), expected_dev_ids_sha256=str(manifest["dev_ids_sha256"]),
        )
    with pytest.raises(HoldoutIntegrityError, match="row count mismatch"):
        align_development_folds(
            dev_with_fold.iloc[:-1], folds_df, id_col="id", fold_col="fold",
            expected_n_dev=int(manifest["n_dev"]), expected_dev_ids_sha256=str(manifest["dev_ids_sha256"]),
        )
    null_fold_df = dev_with_fold.copy()
    null_fold_df["fold"] = null_fold_df["fold"].astype("float64")
    null_fold_df.loc[0, "fold"] = np.nan
    with pytest.raises(HoldoutIntegrityError, match="nulls"):
        align_development_folds(
            null_fold_df, folds_df, id_col="id", fold_col="fold",
            expected_n_dev=int(manifest["n_dev"]), expected_dev_ids_sha256=str(manifest["dev_ids_sha256"]),
        )


def test_validate_prior_failed_attempt_fail_closed(tmp_path: Path) -> None:
    """Continuation config must validate exact preserved DEC-026 ledger SHA-256 and fields."""
    prior_ledger = tmp_path / "outputs/reports/phase10_holdout_eval_ledger.json"
    prior_ledger.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "status": "FAILED_AFTER_ACCESS",
        "run_id": "phase10_holdout_eval_once_001",
        "authorization_decision_ref": "DEC-026",
        "error_type": "KeyError",
        "error": "'fold'",
        "git_head": "454a368c3a3021e0c8a9f64f248405143ed260c9",
    }
    prior_ledger.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    good_sha = sha256_file(prior_ledger)
    cfg = {
        "prior_failed_attempt": {
            "ledger_path": "outputs/reports/phase10_holdout_eval_ledger.json",
            "expected_sha256": good_sha,
            "expected_status": "FAILED_AFTER_ACCESS",
            "expected_decision_ref": "DEC-026",
            "expected_error_type": "KeyError",
            "expected_error": "'fold'",
        }
    }
    res = _validate_prior_failed_attempt(tmp_path, cfg)
    assert res is not None and res["sha256"] == good_sha

    # Tampered SHA-256 fails closed
    bad_sha_cfg = json.loads(json.dumps(cfg))
    bad_sha_cfg["prior_failed_attempt"]["expected_sha256"] = "0" * 64
    with pytest.raises(HoldoutIntegrityError, match="SHA-256 mismatch"):
        _validate_prior_failed_attempt(tmp_path, bad_sha_cfg)

    # Status mismatch fails closed
    bad_status_cfg = json.loads(json.dumps(cfg))
    bad_status_cfg["prior_failed_attempt"]["expected_status"] = "COMPLETED"
    with pytest.raises(HoldoutIntegrityError, match="status"):
        _validate_prior_failed_attempt(tmp_path, bad_status_cfg)

    # Missing file fails closed
    prior_ledger.unlink()
    with pytest.raises(HoldoutIntegrityError, match="not found"):
        _validate_prior_failed_attempt(tmp_path, cfg)
