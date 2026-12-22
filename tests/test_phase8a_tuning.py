"""Synthetic unit & safety tests for Phase 8 Stage 8A CatBoost F05 tuning harness (DEC-018)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import pytest
from optuna.samplers import TPESampler

from heart_disease_2026.config import load_yaml_config
from heart_disease_2026.holdout_guard import sha256_canonical_json, sha256_file
from heart_disease_2026.kaggle_runner import KaggleSafetyError
from heart_disease_2026.phase8a import (
    build_phase8a_tuning_script,
    sample_catboost_params,
    select_and_freeze_finalists,
    validate_phase8a_tuning_config,
)

ROOT = Path(__file__).resolve().parents[1]


def _build_synthetic_builder_root(base_dir: Path, dev_folds: pd.DataFrame, n_holdout: int) -> Path:
    """Create a self-contained synthetic builder root with verified manifest and features.py."""
    builder_root = base_dir / "builder_root"
    splits_dir = builder_root / "outputs" / "splits"
    src_dir = builder_root / "src" / "heart_disease_2026"
    splits_dir.mkdir(parents=True, exist_ok=True)
    src_dir.mkdir(parents=True, exist_ok=True)

    folds_path = splits_dir / "dev_folds.parquet"
    dev_folds.to_parquet(folds_path, index=False)
    folds_sha = sha256_file(folds_path)

    dev_ids = [int(x) for x in dev_folds["id"].tolist()]
    holdout_ids = list(range(len(dev_ids), len(dev_ids) + n_holdout))
    dev_ids_sha = sha256_canonical_json(sorted(dev_ids))
    holdout_ids_sha = sha256_canonical_json(sorted(holdout_ids))

    manifest = {
        "n_dev": len(dev_ids),
        "n_holdout": n_holdout,
        "cv_n_splits": 5,
        "holdout_seed": 2026,
        "cv_seed": 42,
        "dev_folds_parquet": "dev_folds.parquet",
        "dev_folds_parquet_sha256": folds_sha,
        "dev_ids_sha256": dev_ids_sha,
        "holdout_ids_sha256": holdout_ids_sha,
    }
    manifest["combined_split_checksum"] = sha256_canonical_json(
        {
            "dev_folds_parquet_sha256": manifest["dev_folds_parquet_sha256"],
            "dev_ids_sha256": manifest["dev_ids_sha256"],
            "holdout_ids_sha256": manifest["holdout_ids_sha256"],
            "holdout_seed": manifest["holdout_seed"],
            "cv_seed": manifest["cv_seed"],
            "cv_n_splits": manifest["cv_n_splits"],
        }
    )
    (splits_dir / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    shutil.copyfile(ROOT / "src" / "heart_disease_2026" / "features.py", src_dir / "features.py")
    return builder_root


def _load_b1_cfg() -> dict:
    return load_yaml_config(ROOT / "configs/phase8a_catboost_tune_b1.yaml")


def test_b1_config_enforces_exact_caps() -> None:
    cfg = _load_b1_cfg()
    validate_phase8a_tuning_config(cfg)
    assert cfg["timeout_seconds"] == 2700
    assert cfg["soft_cutoff_seconds"] == 2400
    assert cfg["n_trials"] == 8
    assert cfg["n_jobs"] == 4
    assert cfg["sampler_seed"] == 42
    assert cfg["n_startup_trials"] == 5


def test_config_validation_fails_closed_on_over_cap_or_replay() -> None:
    cfg = _load_b1_cfg()
    bad_timeout = dict(cfg, timeout_seconds=3600)
    with pytest.raises(KaggleSafetyError):
        validate_phase8a_tuning_config(bad_timeout)

    bad_soft = dict(cfg, soft_cutoff_seconds=2600)
    with pytest.raises(KaggleSafetyError):
        validate_phase8a_tuning_config(bad_soft)

    bad_b2_replay = dict(cfg, batch_index=2, n_startup_trials=5)
    with pytest.raises(KaggleSafetyError):
        validate_phase8a_tuning_config(bad_b2_replay)

    ok_b2 = dict(cfg, batch_index=2, n_startup_trials=0, sampler_seed=43)
    validate_phase8a_tuning_config(ok_b2)


def test_resumed_tpe_and_conditional_sampling_no_replay() -> None:
    cfg = _load_b1_cfg()
    study = optuna.create_study(direction="maximize", sampler=TPESampler(seed=42, n_startup_trials=5))
    study.enqueue_trial(dict(cfg["default_trial_params"]))

    def obj(trial: optuna.Trial) -> float:
        p = sample_catboost_params(trial, cfg)
        if p["bootstrap_type"] == "Bayesian":
            assert "bagging_temperature" in p and "subsample" not in p
        else:
            assert "subsample" in p and "bagging_temperature" not in p
        assert 4 <= p["depth"] <= 8
        assert 0.6 <= p["rsm"] <= 1.0
        return 0.95 + 0.0001 * trial.number

    study.optimize(obj, n_trials=8)
    assert len(study.trials) == 8
    assert study.trials[0].params["depth"] == 6
    assert study.trials[0].params["learning_rate"] == 0.05
    assert study.trials[0].params["l2_leaf_reg"] == 3.0


def test_preselection_excludes_default_and_uses_inner_only() -> None:
    trials = [
        {"number": 0, "state": "COMPLETE", "is_default_comparator": True, "value": 0.9999, "params": {"d": 6}},
        {"number": 1, "state": "COMPLETE", "is_default_comparator": False, "value": 0.9551, "params": {"d": 5}},
        {"number": 2, "state": "COMPLETE", "is_default_comparator": False, "value": 0.9554, "params": {"d": 7}},
        {"number": 3, "state": "COMPLETE", "is_default_comparator": False, "value": 0.9553, "params": {"d": 7}},
        {"number": 4, "state": "COMPLETE", "is_default_comparator": False, "value": 0.9552, "params": {"d": 8}},
    ]
    sel = select_and_freeze_finalists(trials)
    assert sel["selection_metric"] == "inner_val_roc_auc"
    assert sel["outer_fold_used"] is False
    assert sel["primary"]["number"] == 2
    assert len(sel["exploratory"]) == 1
    assert sel["exploratory"][0]["number"] == 4


def test_generated_script_enforces_isolation_and_two_pass_loader(tmp_path: Path) -> None:
    cfg = _load_b1_cfg()
    dev_folds = pd.DataFrame({
        "id": np.arange(50, dtype=np.int64),
        "fold": np.arange(50, dtype=np.int8) % 5,
    })
    builder_root = _build_synthetic_builder_root(tmp_path, dev_folds, n_holdout=10)
    src = build_phase8a_tuning_script(builder_root, cfg, "9b0206f9e40a9d79c894d142c9f15ee29e87be3f")
    compile(src, "phase8a_main.py", "exec")
    assert 'usecols=["id"]' in src
    assert "skiprows=skip_rows" in src
    assert "del dev_df, tr_mask" in src
    assert '"outer_fold_val_accessed": False' in src
    assert "study.enqueue_trial(default_params)" in src
    assert "job_t0 = time.monotonic()" in src
    assert "data/restricted" not in src
    assert "holdout.parquet" not in src
    assert "Phase 8 Stage 8A CatBoost (F05) Optuna TPE Tuning" in src


def test_fit_transform_fold_supports_inner_only_none_outer_val() -> None:
    import numpy as np
    import pandas as pd

    from heart_disease_2026.features import ALL_RAW_FEATURES, Phase5FeaturePipeline, load_feature_config

    rng = np.random.default_rng(7)
    n = 120
    df = pd.DataFrame({
        "Age": rng.integers(30, 75, size=n),
        "Sex": rng.integers(0, 2, size=n),
        "Chest pain type": rng.integers(1, 5, size=n),
        "BP": rng.integers(100, 180, size=n),
        "Cholesterol": rng.integers(150, 350, size=n),
        "FBS over 120": rng.integers(0, 2, size=n),
        "EKG results": rng.integers(0, 3, size=n),
        "Max HR": rng.integers(80, 190, size=n),
        "Exercise angina": rng.integers(0, 2, size=n),
        "ST depression": rng.uniform(0.0, 4.0, size=n).round(1),
        "Slope of ST": rng.integers(1, 4, size=n),
        "Number of vessels fluro": rng.integers(0, 4, size=n),
        "Thallium": rng.choice([3, 6, 7], size=n),
    })[ALL_RAW_FEATURES]
    y = rng.integers(0, 2, size=n).astype(np.int8)

    # F05 enabled: inner-only (X_va=None, X_te=None)
    fcfg_on = load_feature_config({
        "features": {
            "f05_target_encoding": {
                "enabled": True,
                "smoothing": [10.0, 50.0, 200.0],
                "inner_n_splits": 5,
                "include_numeric_exact": True,
                "include_interactions": False,
            }
        }
    })
    tr_a, inva_a, va_a, te_a = Phase5FeaturePipeline(fcfg_on).fit_transform_fold(
        df.iloc[:80], y[:80], df.iloc[80:100], None, None, fold_seed=42
    )
    assert va_a is None and te_a is None
    assert len(tr_a) == 80 and len(inva_a) == 20

    # Parity vs passing X_va explicitly
    tr_b, inva_b, va_b, te_b = Phase5FeaturePipeline(fcfg_on).fit_transform_fold(
        df.iloc[:80], y[:80], df.iloc[80:100], df.iloc[100:], None, fold_seed=42
    )
    assert va_b is not None and len(va_b) == 20 and te_b is None
    pd.testing.assert_frame_equal(tr_a, tr_b)
    pd.testing.assert_frame_equal(inva_a, inva_b)

    # Disabled fast-path: X_va=None, X_te=None
    fcfg_off = load_feature_config({"features": {}})
    tr_c, inva_c, va_c, te_c = Phase5FeaturePipeline(fcfg_off).fit_transform_fold(
        df.iloc[:80], y[:80], df.iloc[80:100], None, None, fold_seed=42
    )
    assert va_c is None and te_c is None
    assert list(tr_c.columns) == ALL_RAW_FEATURES
    assert len(inva_c) == 20


def test_generated_main_end_to_end_synthetic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Execute the ACTUAL generated main.py end-to-end on synthetic data (zero real data)."""
    import hashlib
    import json

    import numpy as np
    import pandas as pd

    from heart_disease_2026.features import ALL_RAW_FEATURES
    from heart_disease_2026.phase5_pilot import encode_dev_folds_payload

    rng = np.random.default_rng(123)
    n_total = 300
    n_dev = 250
    df = pd.DataFrame({
        "id": np.arange(n_total, dtype=np.int64),
        "Age": rng.integers(30, 75, size=n_total),
        "Sex": rng.integers(0, 2, size=n_total),
        "Chest pain type": rng.integers(1, 5, size=n_total),
        "BP": rng.integers(100, 180, size=n_total),
        "Cholesterol": rng.integers(150, 350, size=n_total),
        "FBS over 120": rng.integers(0, 2, size=n_total),
        "EKG results": rng.integers(0, 3, size=n_total),
        "Max HR": rng.integers(80, 190, size=n_total),
        "Exercise angina": rng.integers(0, 2, size=n_total),
        "ST depression": rng.uniform(0.0, 4.0, size=n_total).round(1),
        "Slope of ST": rng.integers(1, 4, size=n_total),
        "Number of vessels fluro": rng.integers(0, 4, size=n_total),
        "Thallium": rng.choice([3, 6, 7], size=n_total),
    })
    # Meaningful synthetic signal so CatBoost learns & ranks non-trivially
    logit = 0.04 * (df["Age"] - 52) + 0.9 * df["Exercise angina"] + 0.6 * df["ST depression"] - 0.02 * (df["Max HR"] - 140)
    probs = 1.0 / (1.0 + np.exp(-logit))
    y_bin = rng.binomial(1, probs)
    df["Heart Disease"] = np.where(y_bin == 1, "Presence", "Absence")
    # Poison sentinel labels on excluded "holdout" rows (must be skipped by two-pass loader!)
    df.loc[df["id"] >= n_dev, "Heart Disease"] = "POISON_HOLDOUT_SENTINEL"

    comp_dir = tmp_path / "comp"
    out_dir = tmp_path / "out"
    comp_dir.mkdir()
    out_dir.mkdir()
    train_csv = comp_dir / "train.csv"
    df[["id", *ALL_RAW_FEATURES, "Heart Disease"]].to_csv(train_csv, index=False)
    train_sha = hashlib.sha256(train_csv.read_bytes()).hexdigest().upper()

    dev_folds = pd.DataFrame({
        "id": np.arange(n_dev, dtype=np.int64),
        "fold": np.arange(n_dev, dtype=np.int8) % 5,
    })
    builder_root = _build_synthetic_builder_root(tmp_path, dev_folds, n_holdout=n_total - n_dev)

    cfg = _load_b1_cfg()
    cfg["n_trials"] = 4  # Trial 0 default + 3 tuned trials
    cfg["fixed_params"]["iterations"] = 20
    cfg["fixed_params"]["early_stopping_rounds"] = 5
    cfg["fixed_params"]["thread_count"] = 2
    cfg["n_jobs"] = 2
    cfg["n_startup_trials"] = 2

    src = build_phase8a_tuning_script(builder_root, cfg, "9b0206f9e40a9d79c894d142c9f15ee29e87be3f")
    monkeypatch.setenv("HD2026_OUTPUT_DIR", str(out_dir))

    import importlib.util
    import sys

    script_path = tmp_path / "main.py"
    script_path.write_text(src, encoding="utf-8")
    mod_name = "phase8a_synth_test_mod"
    spec = importlib.util.spec_from_file_location(mod_name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
        mod.EXPECTED_TRAIN_SHA256 = train_sha
        mod.resolve_comp_dir = lambda slug="playground-series-s6e2": comp_dir
        mod.main()
    finally:
        sys.modules.pop(mod_name, None)

    res_path = out_dir / cfg["results_filename"]
    db_path = out_dir / cfg["study_db_filename"]
    manifest_path = out_dir / "artifact_manifest.json"
    assert res_path.exists() and db_path.exists() and manifest_path.exists()

    res = json.loads(res_path.read_text(encoding="utf-8"))
    assert res["status"] == "complete"
    assert res["two_pass_id_first_loader"] is True
    assert res["holdout_rows_included"] == 0
    assert res["outer_fold_val_accessed"] is False
    assert res["n_outer_train_rows"] == 200
    assert res["n_outer_val_rows_dropped"] == 50
    assert res["n_inner_train_rows"] == 180
    assert res["n_inner_val_rows"] == 20
    assert res["n_trials_recorded"] == 4
    assert len(res["trials"]) == 4
    assert res["trials"][0]["is_default_comparator"] is True
    assert all(t["state"] == "COMPLETE" for t in res["trials"])
    assert all(0.0 <= t["inner_val_auc"] <= 1.0 for t in res["trials"])
    assert all(t["best_iteration"] >= 1 for t in res["trials"])

    presel = res["frozen_preselection"]
    assert presel["selection_metric"] == "inner_val_roc_auc"
    assert presel["outer_fold_used"] is False
    assert presel["primary"] is not None
    assert presel["primary"]["is_default_comparator"] is False
    assert presel["primary"]["number"] in {1, 2, 3}

    # Verify artifact_manifest.json SHA-256 matches actual bytes on disk
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for fname, meta in manifest["artifacts"].items():
        actual_sha = hashlib.sha256((out_dir / fname).read_bytes()).hexdigest().upper()
        assert actual_sha == meta["sha256"], f"Hash mismatch for {fname}"

    # Verify persisted SQLite DB contains all 4 completed trials
    study = optuna.load_study(
        study_name=cfg["study_name"],
        storage=f"sqlite:///{db_path.as_posix()}",
    )
    assert len(study.trials) == 4
    assert all(tr.state.name == "COMPLETE" for tr in study.trials)

