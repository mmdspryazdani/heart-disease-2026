"""End-to-end synthetic regression tests for Stage 8A five-fold confirmation scripts (DEC-020)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from heart_disease_2026.config import load_yaml_config
from heart_disease_2026.features import ALL_RAW_FEATURES
from heart_disease_2026.holdout_guard import sha256_canonical_json, sha256_file
from heart_disease_2026.kaggle_runner import KaggleSafetyError
from heart_disease_2026.phase8a_confirm import build_phase8a_confirm_script, validate_phase8a_confirm_config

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


def _load_cfgs() -> tuple[dict, dict]:
    t5 = load_yaml_config(ROOT / "configs/phase8a_catboost_confirm_t5_primary.yaml")
    t4 = load_yaml_config(ROOT / "configs/phase8a_catboost_confirm_t4_exploratory.yaml")
    return t5, t4


def test_confirm_configs_match_frozen_preselection_and_caps() -> None:
    t5, t4 = _load_cfgs()
    validate_phase8a_confirm_config(t5)
    validate_phase8a_confirm_config(t4)
    frozen = json.loads((ROOT / "outputs/reports/phase8a_frozen_preselection.json").read_text(encoding="utf-8"))
    assert t5["model_params"] == frozen["primary"]["model_params"]
    assert t4["model_params"] == frozen["exploratory"]["model_params"]
    assert t5["timeout_seconds"] == 3000 and t5["soft_cutoff_seconds"] == 2700
    assert t4["timeout_seconds"] == 3000 and t4["soft_cutoff_seconds"] == 2700
    assert t5["role"] == "primary" and t5["source_trial_number"] == 5
    assert t4["role"] == "exploratory" and t4["source_trial_number"] == 4

    with pytest.raises(KaggleSafetyError):
        validate_phase8a_confirm_config(dict(t5, timeout_seconds=3600))
    with pytest.raises(KaggleSafetyError):
        validate_phase8a_confirm_config(dict(t5, soft_cutoff_seconds=2800))
    with pytest.raises(KaggleSafetyError):
        validate_phase8a_confirm_config(dict(t5, folds=[0, 1, 2]))


@pytest.mark.parametrize(
    "cfg_path,expected_role,expected_trial",
    [
        ("configs/phase8a_catboost_confirm_t5_primary.yaml", "primary", 5),
        ("configs/phase8a_catboost_confirm_t4_exploratory.yaml", "exploratory", 4),
    ],
)
def test_generated_confirm_main_end_to_end_synthetic(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cfg_path: str,
    expected_role: str,
    expected_trial: int,
) -> None:
    rng = np.random.default_rng(420 + expected_trial)
    n_total, n_dev = 300, 250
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
    logit = 0.04 * (df["Age"] - 52) + 0.9 * df["Exercise angina"] + 0.6 * df["ST depression"]
    probs = 1.0 / (1.0 + np.exp(-logit))
    df["Heart Disease"] = np.where(rng.binomial(1, probs) == 1, "Presence", "Absence")
    df.loc[df["id"] >= n_dev, "Heart Disease"] = "POISON_HOLDOUT_SENTINEL"

    comp_dir = tmp_path / "comp"
    out_dir = tmp_path / "out"
    comp_dir.mkdir()
    out_dir.mkdir()
    train_csv = comp_dir / "train.csv"
    df[["id", *ALL_RAW_FEATURES, "Heart Disease"]].to_csv(train_csv, index=False)
    train_sha = hashlib.sha256(train_csv.read_bytes()).hexdigest().upper()

    dev_folds = pd.DataFrame({"id": np.arange(n_dev, dtype=np.int64), "fold": np.arange(n_dev, dtype=np.int8) % 5})
    builder_root = _build_synthetic_builder_root(tmp_path, dev_folds, n_holdout=n_total - n_dev)

    cfg = load_yaml_config(ROOT / cfg_path)
    cfg["fixed_params"]["iterations"] = 20
    cfg["fixed_params"]["early_stopping_rounds"] = 5
    cfg["fixed_params"]["thread_count"] = 2
    cfg["n_jobs"] = 2

    src = build_phase8a_confirm_script(builder_root, cfg, "9b0206f9e40a9d79c894d142c9f15ee29e87be3f")
    monkeypatch.setenv("HD2026_OUTPUT_DIR", str(out_dir))

    script_path = tmp_path / "main.py"
    script_path.write_text(src, encoding="utf-8")
    mod_name = f"phase8a_confirm_test_{expected_trial}"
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
    oof_path = out_dir / cfg["oof_filename"]
    manifest_path = out_dir / "artifact_manifest.json"
    assert res_path.exists() and oof_path.exists() and manifest_path.exists()

    res = json.loads(res_path.read_text(encoding="utf-8"))
    assert res["status"] == "complete"
    assert res["role"] == expected_role
    assert res["source_trial_number"] == expected_trial
    assert res["folds_completed"] == [0, 1, 2, 3, 4]
    assert res["two_pass_id_first_loader"] is True
    assert res["holdout_rows_included"] == 0
    assert res["external_data_used"] is False
    assert res["test_predictions_generated"] is False
    assert res["full_5fold_descriptive"]["n_rows"] == n_dev
    assert res["folds_1_4_descriptive_in_tuning"]["n_rows"] == 200
    assert all(fm["best_iteration"] >= 1 for fm in res["fold_metrics"])

    oof = pd.read_parquet(oof_path)
    pred_col = res["pred_col"]
    assert len(oof) == n_dev
    assert np.array_equal(oof["id"].to_numpy(dtype=np.int64), np.arange(n_dev, dtype=np.int64))
    assert np.array_equal(oof["fold"].to_numpy(dtype=np.int8), dev_folds["fold"].to_numpy(dtype=np.int8))
    assert oof[pred_col].notna().all() and np.isfinite(oof[pred_col]).all()
    assert ((oof[pred_col] > 0.0) & (oof[pred_col] < 1.0)).all()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for fname, meta in manifest["artifacts"].items():
        actual_sha = hashlib.sha256((out_dir / fname).read_bytes()).hexdigest().upper()
        assert actual_sha == meta["sha256"]
