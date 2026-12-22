"""Offline safety tests for Kaggle private kernel orchestration and recovery."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from heart_disease_2026.config import sha256_file
from heart_disease_2026.kaggle_runner import (
    KaggleSafetyError,
    assert_bundle_safe,
    build_kernel_metadata,
    check_duplicate_job,
    parse_canonical_slug_from_push_output,
    resolve_kaggle_competition_dir,
    validate_kernel_metadata,
    verify_downloaded_artifacts,
)


def test_kernel_metadata_enforces_private_and_cpu_defaults() -> None:
    meta = build_kernel_metadata(
        username="example_user",
        kernel_slug="hd2026-phase0-smoke",
        title="HD2026 Phase 0 Smoke",
        code_file="main.py",
    )
    assert meta["is_private"] is True
    assert meta["enable_gpu"] is False
    assert meta["enable_tpu"] is False
    assert meta["enable_internet"] is False
    assert meta["competition_sources"] == ["playground-series-s6e2"]

    with pytest.raises(KaggleSafetyError, match="public Kaggle kernel"):
        validate_kernel_metadata({**meta, "is_private": False})

    with pytest.raises(KaggleSafetyError, match="GPU execution requires explicit approval"):
        validate_kernel_metadata({**meta, "enable_gpu": True}, allow_gpu=False)

    with pytest.raises(KaggleSafetyError, match="TPU execution is disabled"):
        validate_kernel_metadata({**meta, "enable_tpu": True})


def test_bundle_scanner_blocks_raw_data_and_secrets(tmp_path: Path) -> None:
    clean_dir = tmp_path / "clean"
    clean_dir.mkdir()
    (clean_dir / "main.py").write_text("print('ok')\n", encoding="utf-8")
    (clean_dir / "kernel-metadata.json").write_text("{}\n", encoding="utf-8")
    assert assert_bundle_safe(clean_dir) == ["kernel-metadata.json", "main.py"]

    bad_secret = tmp_path / "bad_secret"
    bad_secret.mkdir()
    (bad_secret / "kaggle.json").write_text("{}", encoding="utf-8")
    with pytest.raises(KaggleSafetyError, match="Forbidden filename"):
        assert_bundle_safe(bad_secret)

    bad_raw = tmp_path / "bad_raw"
    (bad_raw / "raw").mkdir(parents=True)
    (bad_raw / "raw" / "train.csv").write_text("id\n1\n", encoding="utf-8")
    with pytest.raises(KaggleSafetyError, match="Forbidden directory"):
        assert_bundle_safe(bad_raw)


def test_duplicate_job_protection() -> None:
    registry = {
        "jobs": {
            "run_001": {
                "kernel_slug": "example_user/hd2026-phase0-smoke",
                "config_sha256": "AAA",
                "code_sha256": "BBB",
                "status": "submitted",
            }
        }
    }
    with pytest.raises(KaggleSafetyError, match="Duplicate run_id"):
        check_duplicate_job(registry, "run_001", "u/s", "X", "Y")

    with pytest.raises(KaggleSafetyError, match="Duplicate remote job"):
        check_duplicate_job(registry, "run_002", "example_user/hd2026-phase0-smoke", "AAA", "BBB")


def test_artifact_sha256_verification_detects_tampering(tmp_path: Path) -> None:
    artifact = tmp_path / "result.json"
    artifact.write_text('{"auc": 0.91}\n', encoding="utf-8")
    manifest = {
        "run_id": "test_run",
        "artifacts": {
            "result.json": {
                "size_bytes": artifact.stat().st_size,
                "sha256": sha256_file(artifact),
            }
        },
        "remote_metadata": {"python_version": "3.12.0"},
    }
    (tmp_path / "artifact_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    ok = verify_downloaded_artifacts(tmp_path)
    assert ok["verified_artifacts"]["result.json"]["verified"] is True

    # Corrupt artifact and verify mismatch is caught
    artifact.write_text('{"auc": 0.99}\n', encoding="utf-8")
    with pytest.raises(KaggleSafetyError, match="SHA-256 mismatch"):
        verify_downloaded_artifacts(tmp_path)


def test_parse_canonical_slug_from_push_output() -> None:
    out = (
        "Kernel version 1 successfully pushed.  Please check progress at "
        "https://www.kaggle.com/code/example_user/hd2026-phase-0-private-cpu-smoke"
    )
    assert (
        parse_canonical_slug_from_push_output(out, "example_user/fallback")
        == "example_user/hd2026-phase-0-private-cpu-smoke"
    )
    assert parse_canonical_slug_from_push_output("no url here", "u/fallback") == "u/fallback"


def test_duplicate_job_matches_requested_slug_after_canonicalization() -> None:
    registry = {
        "jobs": {
            "run_001": {
                "kernel_slug": "example_user/hd2026-phase-0-private-cpu-smoke",
                "requested_kernel_slug": "example_user/hd2026-phase0-cpu-smoke",
                "config_sha256": "AAA",
                "code_sha256": "BBB",
                "status": "fetched_verified",
            }
        }
    }
    with pytest.raises(KaggleSafetyError, match="Duplicate remote job"):
        check_duplicate_job(
            registry,
            "run_002",
            "example_user/hd2026-phase0-cpu-smoke",
            "AAA",
            "BBB",
        )


def test_resolve_kaggle_competition_dir_supports_new_and_legacy_paths(tmp_path: Path) -> None:
    new_path = tmp_path / "competitions" / "playground-series-s6e2"
    new_path.mkdir(parents=True)
    assert resolve_kaggle_competition_dir("playground-series-s6e2", input_root=tmp_path) == new_path

    legacy_root = tmp_path / "legacy"
    legacy_path = legacy_root / "playground-series-s6e2"
    legacy_path.mkdir(parents=True)
    assert resolve_kaggle_competition_dir("playground-series-s6e2", input_root=legacy_root) == legacy_path

    empty_root = tmp_path / "empty"
    empty_root.mkdir()
    assert resolve_kaggle_competition_dir("playground-series-s6e2", input_root=empty_root) is None


