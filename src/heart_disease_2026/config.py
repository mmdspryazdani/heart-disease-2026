"""YAML configuration loader and deterministic hashing utilities."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file and validate it is a mapping."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {cfg_path}, got {type(data).__name__}")
    return data


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute streaming SHA-256 hex digest of a file without loading it fully into RAM."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().upper()


def sha256_canonical_json(obj: Any) -> str:
    """Compute SHA-256 hex digest of a canonicalized JSON-serializable object."""
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest().upper()
