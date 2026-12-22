"""Private Kaggle Kernel orchestration with safety guardrails and recovery.

Enforces Protocol v3.0 + Hybrid Local-Cloud rules:
- Always private (is_private=True); public kernels are blocked.
- Default CPU-only (enable_gpu=False, enable_tpu=False, enable_internet=False).
- Never bundles raw/restricted datasets, virtual environments, or credentials.
- Prevents duplicate launches via outputs/logs/kaggle_jobs.json.
- Never auto-retries failed remote jobs.
- Supports status monitoring, log retrieval, and SHA-256 verified artifact downloads.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from heart_disease_2026.config import load_yaml_config, sha256_canonical_json, sha256_file
from heart_disease_2026.logging_utils import atomic_write_json, utc_now_iso

FORBIDDEN_BUNDLE_PARTS = {
    ".venv",
    "venv",
    ".kaggle",
    ".git",
    "__pycache__",
    "raw",
    "restricted",
    "external",
}

FORBIDDEN_FILENAME_TOKENS = (
    "kaggle.json",
    ".env",
    "token",
    "secret",
    "credential",
    "train.csv",
    "test.csv",
    "sample_submission.csv",
)


class KaggleSafetyError(RuntimeError):
    """Raised when a Kaggle operation violates privacy, data, or duplicate guardrails."""


def validate_kernel_metadata(metadata: dict[str, Any], allow_gpu: bool = False, allow_internet: bool = False) -> None:
    """Validate kernel-metadata.json before any Kaggle push."""
    if metadata.get("is_private") is not True:
        raise KaggleSafetyError("Refusing to create a public Kaggle kernel: is_private MUST be True.")
    if metadata.get("enable_tpu") is True:
        raise KaggleSafetyError("TPU execution is disabled by policy.")
    if metadata.get("enable_gpu") is True and not allow_gpu:
        raise KaggleSafetyError("GPU execution requires explicit approval (allow_gpu=True).")
    if metadata.get("enable_internet") is True and not allow_internet:
        raise KaggleSafetyError("Internet access in Kaggle kernel requires explicit approval.")
    if not metadata.get("id") or "/" not in str(metadata["id"]):
        raise KaggleSafetyError("kernel-metadata.json 'id' must be '<username>/<kernel-slug>'.")
    if not metadata.get("code_file"):
        raise KaggleSafetyError("kernel-metadata.json must specify 'code_file'.")


def assert_bundle_safe(bundle_dir: str | Path) -> list[str]:
    """Scan a staging directory and reject raw datasets, secrets, or virtual environments."""
    root = Path(bundle_dir)
    if not root.exists():
        raise KaggleSafetyError(f"Staging directory does not exist: {root}")

    bundled_files: list[str] = []
    for p in root.rglob("*"):
        rel = p.relative_to(root)
        parts_lower = {part.lower() for part in rel.parts}
        forbidden_hit = parts_lower & FORBIDDEN_BUNDLE_PARTS
        if forbidden_hit:
            raise KaggleSafetyError(f"Forbidden directory/path in Kaggle bundle: {rel} ({sorted(forbidden_hit)})")
        if p.is_file():
            name_lower = p.name.lower()
            for tok in FORBIDDEN_FILENAME_TOKENS:
                if tok in name_lower:
                    raise KaggleSafetyError(f"Forbidden filename in Kaggle bundle: {rel} (matched '{tok}')")
            bundled_files.append(str(rel).replace("\\", "/"))
    return sorted(bundled_files)


def load_job_registry(registry_path: str | Path) -> dict[str, Any]:
    path = Path(registry_path)
    if not path.exists():
        return {"jobs": {}}
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict) or "jobs" not in data:
        raise KaggleSafetyError(f"Corrupted job registry: {path}")
    return data


def save_job_registry(registry_path: str | Path, registry: dict[str, Any]) -> None:
    atomic_write_json(registry_path, registry)


def check_duplicate_job(
    registry: dict[str, Any],
    run_id: str,
    kernel_slug: str,
    config_sha256: str,
    code_sha256: str,
) -> None:
    """Prevent accidentally launching duplicate remote Kaggle jobs."""
    jobs = registry.get("jobs", {})
    if run_id in jobs:
        existing_status = jobs[run_id].get("status", "unknown")
        raise KaggleSafetyError(
            f"Duplicate run_id '{run_id}' already exists in registry with status='{existing_status}'. "
            "Use 'status' or 'fetch' to recover, or choose a new run_id."
        )
    for existing_id, rec in jobs.items():
        slug_match = kernel_slug in {rec.get("kernel_slug"), rec.get("requested_kernel_slug")}
        if (
            slug_match
            and rec.get("config_sha256") == config_sha256
            and rec.get("code_sha256") == code_sha256
            and rec.get("status") in {"submitted", "running", "complete", "fetched_verified"}
        ):
            raise KaggleSafetyError(
                f"Duplicate remote job detected: identical slug/config/code already recorded under "
                f"run_id='{existing_id}' (status='{rec.get('status')}')."
            )


def build_kernel_metadata(
    username: str,
    kernel_slug: str,
    title: str,
    code_file: str,
    competition_slug: str = "playground-series-s6e2",
    enable_gpu: bool = False,
    enable_internet: bool = False,
    dataset_sources: list[str] | None = None,
    kernel_sources: list[str] | None = None,
) -> dict[str, Any]:
    """Construct a safe, private kernel-metadata.json payload."""
    meta = {
        "id": f"{username}/{kernel_slug}",
        "title": title,
        "code_file": code_file,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": bool(enable_gpu),
        "enable_tpu": False,
        "enable_internet": bool(enable_internet),
        "dataset_sources": list(dataset_sources or []),
        "competition_sources": [competition_slug],
        "kernel_sources": list(kernel_sources or []),
    }
    validate_kernel_metadata(meta, allow_gpu=enable_gpu, allow_internet=enable_internet)
    return meta


def verify_downloaded_artifacts(output_dir: str | Path, manifest_filename: str = "artifact_manifest.json") -> dict[str, Any]:
    """Verify SHA-256 checksums of downloaded artifacts against the remote manifest."""
    out = Path(output_dir)
    manifest_path = out / manifest_filename
    if not manifest_path.exists():
        raise KaggleSafetyError(f"Missing remote artifact manifest: {manifest_path}")

    with manifest_path.open("r", encoding="utf-8") as fh:
        manifest = json.load(fh)

    artifacts = manifest.get("artifacts", {})
    if not isinstance(artifacts, dict) or not artifacts:
        raise KaggleSafetyError("Remote artifact manifest contains no artifact entries.")

    verified: dict[str, dict[str, Any]] = {}
    for rel_name, expected in artifacts.items():
        local_file = out / rel_name
        if not local_file.exists():
            raise KaggleSafetyError(f"Expected artifact missing after download: {local_file}")
        actual_sha = sha256_file(local_file)
        expected_sha = str(expected["sha256"]).upper()
        if actual_sha != expected_sha:
            raise KaggleSafetyError(
                f"SHA-256 mismatch for {rel_name}: expected {expected_sha}, got {actual_sha}"
            )
        verified[rel_name] = {
            "size_bytes": local_file.stat().st_size,
            "sha256": actual_sha,
            "verified": True,
        }
    return {
        "manifest_sha256": sha256_file(manifest_path),
        "verified_artifacts": verified,
        "remote_metadata": manifest.get("remote_metadata", {}),
    }


def resolve_kaggle_competition_dir(
    competition_slug: str = "playground-series-s6e2",
    input_root: str | Path = "/kaggle/input",
) -> Path | None:
    """Locate a mounted Kaggle competition directory across legacy and newer mount paths."""
    root = Path(input_root)
    candidates = [
        root / "competitions" / competition_slug,
        root / competition_slug,
    ]
    for cand in candidates:
        if cand.exists() and cand.is_dir():
            return cand
    if root.exists():
        for child in root.rglob(competition_slug):
            if child.is_dir():
                return child
    return None


def parse_canonical_slug_from_push_output(push_stdout: str, fallback_slug: str) -> str:
    """Extract canonical '<owner>/<slug>' from Kaggle CLI push output URL when present."""
    match = re.search(r"https://www\.kaggle\.com/code/([A-Za-z0-9_-]+/[A-Za-z0-9_-]+)", push_stdout)
    if match:
        return match.group(1)
    return fallback_slug


def _run_kaggle_cli(args: list[str], timeout: int = 120) -> subprocess.CompletedProcess[str]:
    cmd = ["kaggle", *args]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)


def build_phase0_smoke_script(run_id: str, git_commit: str, config_sha256: str, seed: int = 2026) -> str:
    """Generate the self-contained, synthetic-only Phase 0 remote CPU smoke test script.

    Strictly read-only visibility check of /kaggle/input/playground-series-s6e2/
    (lists file names and sizes ONLY; never opens or parses competition CSVs).
    """
    return f'''"""Phase 0 Private Kaggle CPU Smoke Test (synthetic data only)."""
import datetime as dt
import hashlib
import importlib.metadata
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

SEED = {int(seed)}
RUN_ID = {run_id!r}
GIT_COMMIT = {git_commit!r}
CONFIG_SHA256 = {config_sha256!r}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def get_ram_gb() -> dict:
    try:
        import psutil
        vm = psutil.virtual_memory()
        return {{
            "ram_total_gb": round(vm.total / (1024**3), 2),
            "ram_available_gb": round(vm.available / (1024**3), 2),
        }}
    except Exception:
        return {{"ram_total_gb": None, "ram_available_gb": None}}


def main() -> None:
    started_at = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
    t0 = time.perf_counter()

    pkgs = [
        "numpy", "pandas", "scipy", "scikit-learn", "lightgbm",
        "xgboost", "catboost", "optuna", "matplotlib", "pyarrow",
        "pytest", "joblib", "torch", "psutil",
    ]
    pkg_versions = {{}}
    for p in pkgs:
        try:
            pkg_versions[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            pkg_versions[p] = None

    # Read-only visibility check of competition directory (NO CSV parsing!)
    comp_dir = Path("/kaggle/input/playground-series-s6e2")
    comp_files = {{}}
    if comp_dir.exists():
        for entry in sorted(comp_dir.iterdir()):
            if entry.is_file():
                comp_files[entry.name] = {{
                    "size_bytes": entry.stat().st_size,
                    "readable": os.access(entry, os.R_OK),
                }}

    # Minimal synthetic-data binary classification test (200 rows, 13 features)
    X, y = make_classification(
        n_samples=200,
        n_features=13,
        n_informative=6,
        n_redundant=2,
        random_state=SEED,
    )
    skf = StratifiedKFold(n_splits=2, shuffle=True, random_state=SEED)
    scores = {{}}
    for name, clf_fn in [
        ("logistic_regression", lambda: LogisticRegression(max_iter=200, random_state=SEED)),
        ("lightgbm", lambda: LGBMClassifier(n_estimators=25, random_state=SEED, n_jobs=2, verbose=-1)),
    ]:
        oof = np.zeros(len(y), dtype=np.float64)
        for tr, va in skf.split(X, y):
            clf = clf_fn()
            clf.fit(X[tr], y[tr])
            oof[va] = clf.predict_proba(X[va])[:, 1]
        scores[name] = round(float(roc_auc_score(y, oof)), 6)

    runtime_sec = round(time.perf_counter() - t0, 3)
    completed_at = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()

    hardware = {{
        "os": platform.platform(),
        "cpu_logical_cores": os.cpu_count(),
        **get_ram_gb(),
    }}

    result = {{
        "run_id": RUN_ID,
        "git_commit": GIT_COMMIT,
        "config_sha256": CONFIG_SHA256,
        "seed": SEED,
        "started_at": started_at,
        "completed_at": completed_at,
        "runtime_sec": runtime_sec,
        "python_version": platform.python_version(),
        "package_versions": pkg_versions,
        "hardware": hardware,
        "competition_dir_exists": comp_dir.exists(),
        "competition_files_readonly_listing": comp_files,
        "synthetic_roc_auc": scores,
        "status": "success",
    }}

    out_dir = Path("/kaggle/working")
    result_path = out_dir / "phase0_remote_smoke_result.json"
    result_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\\n", encoding="utf-8")

    manifest = {{
        "run_id": RUN_ID,
        "generated_at": completed_at,
        "artifacts": {{
            result_path.name: {{
                "size_bytes": result_path.stat().st_size,
                "sha256": sha256_file(result_path),
            }}
        }},
        "remote_metadata": {{
            "python_version": result["python_version"],
            "hardware": hardware,
            "started_at": started_at,
            "completed_at": completed_at,
        }},
    }}
    manifest_path = out_dir / "artifact_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    print("PHASE0_REMOTE_SMOKE_COMPLETE", json.dumps({{"scores": scores, "runtime_sec": runtime_sec}}))


if __name__ == "__main__":
    main()
'''


def push_private_kernel(
    project_root: str | Path,
    run_id: str,
    kernel_slug: str,
    title: str,
    script_source: str,
    git_commit: str,
    config_payload: dict[str, Any],
    timeout_seconds: int = 300,
    enable_gpu: bool = False,
    enable_internet: bool = False,
) -> dict[str, Any]:
    """Stage, safety-check, register, and push a single private Kaggle kernel."""
    root = Path(project_root)
    defaults = load_yaml_config(root / "configs" / "kaggle_defaults.yaml")
    username = defaults["kaggle_username"]
    competition_slug = defaults["competition_slug"]
    max_timeout = int(defaults.get("max_timeout_seconds", 3600))

    if timeout_seconds <= 0 or timeout_seconds > max_timeout:
        raise KaggleSafetyError(f"Requested timeout {timeout_seconds}s exceeds policy limit {max_timeout}s.")

    registry_path = root / "outputs" / "logs" / "kaggle_jobs.json"
    registry = load_job_registry(registry_path)

    config_sha = sha256_canonical_json(config_payload)
    code_sha = sha256_canonical_json({"script_source": script_source})
    full_slug = f"{username}/{kernel_slug}"

    check_duplicate_job(registry, run_id=run_id, kernel_slug=full_slug, config_sha256=config_sha, code_sha256=code_sha)

    staging_dir = root / "outputs" / "kaggle_staging" / run_id
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    code_file = "main.py"
    (staging_dir / code_file).write_text(script_source, encoding="utf-8")
    meta = build_kernel_metadata(
        username=username,
        kernel_slug=kernel_slug,
        title=title,
        code_file=code_file,
        competition_slug=competition_slug,
        enable_gpu=enable_gpu,
        enable_internet=enable_internet,
    )
    (staging_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    bundled = assert_bundle_safe(staging_dir)

    cmd = ["kernels", "push", "-p", str(staging_dir), "-t", str(int(timeout_seconds))]
    if enable_gpu:
        cmd.extend(["--accelerator", "NvidiaTeslaT4"])

    proc = _run_kaggle_cli(cmd, timeout=120)
    canonical_slug = parse_canonical_slug_from_push_output(proc.stdout, full_slug)
    record = {
        "run_id": run_id,
        "git_commit": git_commit,
        "kernel_slug": canonical_slug,
        "requested_kernel_slug": full_slug,
        "config_sha256": config_sha,
        "code_sha256": code_sha,
        "timeout_seconds": int(timeout_seconds),
        "enable_gpu": bool(enable_gpu),
        "enable_internet": bool(enable_internet),
        "is_private": True,
        "bundled_files": bundled,
        "submitted_at": utc_now_iso(),
        "push_exit_code": proc.returncode,
        "push_stdout": proc.stdout.strip(),
        "push_stderr": proc.stderr.strip(),
        "status": "submitted" if proc.returncode == 0 else "push_failed",
    }
    registry["jobs"][run_id] = record
    save_job_registry(registry_path, registry)
    return record


def poll_kernel_status(
    project_root: str | Path,
    run_id: str,
    poll_interval_sec: int = 10,
    max_wait_sec: int = 360,
) -> dict[str, Any]:
    """Poll remote Kaggle kernel status until terminal state or local monitor timeout."""
    root = Path(project_root)
    registry_path = root / "outputs" / "logs" / "kaggle_jobs.json"
    registry = load_job_registry(registry_path)
    if run_id not in registry["jobs"]:
        raise KaggleSafetyError(f"Unknown run_id: {run_id}")

    rec = registry["jobs"][run_id]
    slug = rec["kernel_slug"]
    deadline = time.monotonic() + max_wait_sec
    last_raw = ""

    while True:
        try:
            proc = _run_kaggle_cli(["kernels", "status", slug], timeout=60)
            last_raw = (proc.stdout + "\n" + proc.stderr).strip()
        except subprocess.TimeoutExpired:
            last_raw = "LOCAL_CLI_STATUS_TIMEOUT"
        lower = last_raw.lower()
        rec["last_status_check_at"] = utc_now_iso()
        rec["last_status_raw"] = last_raw

        if "kernelworkerstatus.complete" in lower or '"complete"' in lower:
            rec["status"] = "complete"
            rec["completed_at"] = utc_now_iso()
            break
        if any(
            tok in lower
            for tok in (
                "kernelworkerstatus.error",
                "kernelworkerstatus.cancel_acknowledged",
                "kernelworkerstatus.cancel_requested",
                '"error"',
                '"cancel',
            )
        ):
            rec["status"] = "failed"
            rec["completed_at"] = utc_now_iso()
            break
        if time.monotonic() >= deadline:
            rec["status"] = "monitor_timeout_check_remote"
            break
        time.sleep(poll_interval_sec)

    save_job_registry(registry_path, registry)
    return rec


def fetch_kernel_outputs(project_root: str | Path, run_id: str) -> dict[str, Any]:
    """Download Kaggle kernel outputs and logs, then verify SHA-256 checksums."""
    root = Path(project_root)
    registry_path = root / "outputs" / "logs" / "kaggle_jobs.json"
    registry = load_job_registry(registry_path)
    if run_id not in registry["jobs"]:
        raise KaggleSafetyError(f"Unknown run_id: {run_id}")

    rec = registry["jobs"][run_id]
    slug = rec["kernel_slug"]
    out_dir = root / "outputs" / "logs" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # Always attempt to save remote logs for auditability
    log_proc = _run_kaggle_cli(["kernels", "logs", slug], timeout=120)
    (out_dir / "kaggle_remote.log").write_text(
        f"EXIT_CODE={log_proc.returncode}\n--- STDOUT ---\n{log_proc.stdout}\n--- STDERR ---\n{log_proc.stderr}\n",
        encoding="utf-8",
    )

    out_proc = _run_kaggle_cli(["kernels", "output", slug, "-p", str(out_dir), "-o"], timeout=180)
    rec["fetch_exit_code"] = out_proc.returncode
    rec["fetch_stdout"] = out_proc.stdout.strip()
    rec["fetch_stderr"] = out_proc.stderr.strip()
    rec["artifact_dir"] = str(out_dir)

    if out_proc.returncode == 0 and (out_dir / "artifact_manifest.json").exists():
        verification = verify_downloaded_artifacts(out_dir)
        rec["artifact_verification"] = verification
        rec["status"] = "fetched_verified"
    else:
        rec["status"] = "fetch_incomplete"

    save_job_registry(registry_path, registry)
    return rec


def main() -> None:
    parser = argparse.ArgumentParser(description="Manage private Kaggle runs.")
    parser.add_argument("action", choices=["list", "status", "fetch"])
    parser.add_argument("--run-id", type=str, default="")
    parser.add_argument("--project-root", type=str, default=".")
    args = parser.parse_args()

    root = Path(args.project_root).resolve()
    registry_path = root / "outputs" / "logs" / "kaggle_jobs.json"
    if args.action == "list":
        print(json.dumps(load_job_registry(registry_path), indent=2))
    elif args.action == "status":
        print(json.dumps(poll_kernel_status(root, args.run_id, max_wait_sec=1), indent=2))
    elif args.action == "fetch":
        print(json.dumps(fetch_kernel_outputs(root, args.run_id), indent=2))


if __name__ == "__main__":
    main()
