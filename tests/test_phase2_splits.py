"""Phase 2 split integrity, determinism, and holdout isolation safety tests (synthetic fixtures)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from heart_disease_2026.holdout_guard import (
    HoldoutViolationError,
    assert_path_permitted_for_development,
    filter_to_development_rows,
    load_development_dataset,
    verify_dev_folds_table,
)
from heart_disease_2026.smoke import make_synthetic_heart_dataset
from heart_disease_2026.splits import create_frozen_splits_from_dataframes


def _make_output_paths(base: Path) -> dict[str, Path]:
    return {
        "development_parquet": base / "processed" / "development.parquet",
        "restricted_holdout_parquet": base / "restricted" / "holdout.parquet",
        "restricted_holdout_ids_parquet": base / "restricted" / "holdout_ids.parquet",
        "restricted_holdout_manifest": base / "restricted" / "holdout_manifest.json",
        "dev_folds_parquet": base / "splits" / "dev_folds.parquet",
        "split_manifest_json": base / "splits" / "split_manifest.json",
    }


def test_frozen_split_determinism_coverage_and_class_balance(tmp_path: Path) -> None:
    df = make_synthetic_heart_dataset(n_rows=500, seed=2026)
    df["Heart Disease"] = df["Heart Disease"].map({0: "Absence", 1: "Presence"})
    test_ids = np.arange(500, 600, dtype=np.int64)

    paths1 = _make_output_paths(tmp_path / "run1")
    paths2 = _make_output_paths(tmp_path / "run2")

    m1 = create_frozen_splits_from_dataframes(df, test_ids, paths1, "testsha", "T1", "T2")
    m2 = create_frozen_splits_from_dataframes(df, test_ids, paths2, "testsha", "T1", "T2")

    # Deterministic reproduction
    assert m1["combined_split_checksum"] == m2["combined_split_checksum"]
    assert m1["dev_ids_sha256"] == m2["dev_ids_sha256"]
    assert m1["holdout_ids_sha256"] == m2["holdout_ids_sha256"]
    assert m1["n_dev"] == 450
    assert m1["n_holdout"] == 50
    assert m1["pilot_fold"] == 0

    # Complete coverage & zero overlap
    dev_folds = pd.read_parquet(paths1["dev_folds_parquet"])
    holdout_ids = pd.read_parquet(paths1["restricted_holdout_ids_parquet"])
    assert len(dev_folds) == 450
    assert dev_folds["id"].is_unique
    assert set(dev_folds["fold"].unique()) == {0, 1, 2, 3, 4}
    assert set(dev_folds["id"]).isdisjoint(set(holdout_ids["id"]))
    assert set(dev_folds["id"]).isdisjoint(set(test_ids))

    # Class proportions preserved across folds
    rates = [v["presence_rate"] for v in m1["dev_fold_summary"].values()]
    assert max(rates) - min(rates) < 0.03


def test_holdout_isolation_deliberate_failure_suite(tmp_path: Path) -> None:
    df = make_synthetic_heart_dataset(n_rows=200, seed=2026)
    test_ids = np.arange(200, 250, dtype=np.int64)
    paths = _make_output_paths(tmp_path / "safe")
    create_frozen_splits_from_dataframes(df, test_ids, paths, "testsha", "T1", "T2")

    # 1. Unauthorized regeneration of frozen splits must fail
    with pytest.raises(HoldoutViolationError, match="already exists"):
        create_frozen_splits_from_dataframes(df, test_ids, paths, "testsha", "T1", "T2", allow_overwrite=False)

    # 2. Loading unrestricted raw or restricted paths through dev entry point must fail
    with pytest.raises(HoldoutViolationError, match="refused restricted/raw"):
        assert_path_permitted_for_development(Path("data/raw/train.csv"))
    with pytest.raises(HoldoutViolationError, match="refused restricted/raw"):
        load_development_dataset(
            paths["restricted_holdout_parquet"],
            paths["dev_folds_parquet"],
            paths["split_manifest_json"],
        )

    # 3. Accidental holdout evaluation flag must fail
    with pytest.raises(HoldoutViolationError, match="forbidden from evaluating"):
        load_development_dataset(
            paths["development_parquet"],
            paths["dev_folds_parquet"],
            paths["split_manifest_json"],
            allow_holdout_evaluation=True,
        )

    # 4. Missing split manifest must fail
    with pytest.raises(HoldoutViolationError, match="Missing frozen split manifest"):
        verify_dev_folds_table(paths["dev_folds_parquet"], tmp_path / "nonexistent.json")

    # 5. Valid dev dataset loads cleanly
    loaded = load_development_dataset(
        paths["development_parquet"],
        paths["dev_folds_parquet"],
        paths["split_manifest_json"],
    )
    assert len(loaded) == 180

    # 6. Accidental holdout ID inclusion in dev dataset must fail
    holdout_df = pd.read_parquet(paths["restricted_holdout_parquet"])
    tampered_dev = pd.concat([loaded.iloc[:-1], holdout_df.iloc[[0]].assign(fold=0)], ignore_index=True)
    tampered_path = tmp_path / "safe" / "processed" / "tampered_dev.parquet"
    tampered_dev.to_parquet(tampered_path, index=False)
    with pytest.raises(HoldoutViolationError, match="ID mismatch"):
        load_development_dataset(tampered_path, paths["dev_folds_parquet"], paths["split_manifest_json"])

    # 7. Tampered dev_folds checksum must fail
    bad_manifest = tmp_path / "safe" / "splits" / "bad_manifest.json"
    m = json.loads(paths["split_manifest_json"].read_text(encoding="utf-8"))
    m["dev_folds_parquet_sha256"] = "0" * 64
    bad_manifest.write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(HoldoutViolationError, match="Invalid combined_split_checksum"):
        verify_dev_folds_table(paths["dev_folds_parquet"], bad_manifest)

    # 7b. Tampered combined_split_checksum alone must fail directly in load_and_verify_split_manifest
    from heart_disease_2026.holdout_guard import load_and_verify_split_manifest

    bad_combined = tmp_path / "safe" / "splits" / "bad_combined.json"
    m_comb = json.loads(paths["split_manifest_json"].read_text(encoding="utf-8"))
    m_comb["combined_split_checksum"] = "F" * 64
    bad_combined.write_text(json.dumps(m_comb), encoding="utf-8")
    with pytest.raises(HoldoutViolationError, match="Invalid combined_split_checksum"):
        load_and_verify_split_manifest(bad_combined)

    # 8. Invalid fold number in dev_folds must fail (even if both checksums are recomputed)
    bad_folds = pd.read_parquet(paths["dev_folds_parquet"])
    bad_folds.loc[0, "fold"] = 9
    bad_folds_path = tmp_path / "safe" / "splits" / "bad_folds.parquet"
    bad_folds.to_parquet(bad_folds_path, index=False)
    from heart_disease_2026.config import sha256_canonical_json, sha256_file

    m2 = json.loads(paths["split_manifest_json"].read_text(encoding="utf-8"))
    m2["dev_folds_parquet_sha256"] = sha256_file(bad_folds_path)
    m2["combined_split_checksum"] = sha256_canonical_json(
        {
            "dev_folds_parquet_sha256": m2["dev_folds_parquet_sha256"],
            "dev_ids_sha256": m2["dev_ids_sha256"],
            "holdout_ids_sha256": m2["holdout_ids_sha256"],
            "holdout_seed": m2["holdout_seed"],
            "cv_seed": m2["cv_seed"],
            "cv_n_splits": m2["cv_n_splits"],
        }
    )
    bad_manifest2 = tmp_path / "safe" / "splits" / "bad_manifest2.json"
    bad_manifest2.write_text(json.dumps(m2), encoding="utf-8")
    with pytest.raises(HoldoutViolationError, match="Invalid fold numbers"):
        verify_dev_folds_table(bad_folds_path, bad_manifest2)

    # 9. filter_to_development_rows works with parquet-backed manifest
    filtered = filter_to_development_rows(
        df,
        paths["split_manifest_json"],
        dev_folds_parquet=paths["dev_folds_parquet"],
    )
    assert len(filtered) == 180
