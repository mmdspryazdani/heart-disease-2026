"""Structured experiment logging, atomic writes, and RAM/environment tracking."""

from __future__ import annotations

import csv
import datetime as dt
import json
import os
import platform
import tempfile
from pathlib import Path
from typing import Any

import psutil
import warnings

EXPERIMENT_LOG_FIELDS: list[str] = [
    "run_id",
    "git_commit",
    "timestamp",
    "data_hash",
    "split_hash",
    "seed",
    "model",
    "feature_blocks",
    "external_data",
    "config_path",
    "fold_auc",
    "mean_auc",
    "sd_auc",
    "pooled_oof_auc",
    "delta_vs_baseline",
    "runtime",
    "peak_memory",
    "status",
    "artifact_paths",
    "decision",
    "notes",
]


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def get_memory_snapshot(warn_below_gb: float = 1.0) -> dict[str, float]:
    """Return current process RSS and system RAM stats in MB/GB, warning if free RAM is low."""
    vm = psutil.virtual_memory()
    proc = psutil.Process(os.getpid())
    avail_gb = round(vm.available / (1024**3), 2)
    if avail_gb < warn_below_gb:
        warnings.warn(
            f"Low system RAM: {avail_gb:.2f} GB available (< {warn_below_gb:.2f} GB threshold). "
            "Avoid concurrent jobs and keep heavy workloads on Kaggle.",
            ResourceWarning,
            stacklevel=2,
        )
    return {
        "process_rss_mb": round(proc.memory_info().rss / (1024 * 1024), 2),
        "system_total_gb": round(vm.total / (1024**3), 2),
        "system_available_gb": avail_gb,
        "system_percent_used": round(float(vm.percent), 1),
    }


def get_hardware_summary() -> dict[str, Any]:
    """Return basic CPU/RAM/OS hardware metadata."""
    vm = psutil.virtual_memory()
    return {
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "ram_total_gb": round(vm.total / (1024**3), 2),
        "ram_available_gb": round(vm.available / (1024**3), 2),
    }


def atomic_write_json(path: str | Path, payload: dict[str, Any]) -> Path:
    """Atomically write a JSON file using a temporary file in the same directory."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.write("\n")
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise
    return target


def append_experiment_row(csv_path: str | Path, row: dict[str, Any]) -> None:
    """Append a single validated row to experiments.csv."""
    path = Path(csv_path)
    unknown = set(row.keys()) - set(EXPERIMENT_LOG_FIELDS)
    if unknown:
        raise ValueError(f"Unexpected experiment log fields: {sorted(unknown)}")

    normalized = {field: row.get(field, "") for field in EXPERIMENT_LOG_FIELDS}
    if not normalized["timestamp"]:
        normalized["timestamp"] = utc_now_iso()

    write_header = not path.exists() or path.stat().st_size == 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=EXPERIMENT_LOG_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(normalized)
