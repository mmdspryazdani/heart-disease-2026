"""Synthetic-fixture smoke test verifying core ML stack and deterministic ROC-AUC.

Never touches real competition CSVs in data/raw/.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

# Enforce 4-thread guardrail before importing numeric/boosting libraries where possible
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "4")

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from heart_disease_2026.config import load_yaml_config
from heart_disease_2026.logging_utils import get_hardware_summary, get_memory_snapshot

NUMERIC_COLS = ["Age", "BP", "Cholesterol", "Max HR", "ST depression"]
CATEGORICAL_COLS = [
    "Sex",
    "Chest pain type",
    "FBS over 120",
    "EKG results",
    "Exercise angina",
    "Slope of ST",
    "Number of vessels fluro",
    "Thallium",
]
ALL_FEATURES = NUMERIC_COLS + CATEGORICAL_COLS


def make_synthetic_heart_dataset(n_rows: int = 200, seed: int = 2026) -> pd.DataFrame:
    """Create a small synthetic dataset matching the 13-predictor schema."""
    rng = np.random.default_rng(seed)
    age = rng.integers(30, 80, size=n_rows)
    sex = rng.integers(0, 2, size=n_rows)
    cp = rng.choice([1, 2, 3, 4], size=n_rows)
    bp = rng.normal(130, 15, size=n_rows).clip(90, 200)
    chol = rng.normal(240, 40, size=n_rows).clip(130, 420)
    fbs = rng.integers(0, 2, size=n_rows)
    ekg = rng.choice([0, 1, 2], size=n_rows)
    max_hr = rng.normal(150, 20, size=n_rows).clip(80, 210)
    ex_angina = rng.integers(0, 2, size=n_rows)
    st_dep = np.abs(rng.normal(1.0, 0.9, size=n_rows)).round(2)
    slope = rng.choice([1, 2, 3], size=n_rows)
    vessels = rng.choice([0, 1, 2, 3], size=n_rows)
    thallium = rng.choice([3, 6, 7], size=n_rows)

    logits = (
        0.04 * (age - 55)
        + 0.7 * (cp == 4)
        + 0.9 * ex_angina
        + 0.6 * st_dep
        + 0.5 * vessels
        + 0.8 * (thallium == 7)
        - 0.02 * (max_hr - 150)
        + rng.normal(0, 0.6, size=n_rows)
    )
    probs = 1.0 / (1.0 + np.exp(-logits))
    target = (probs > 0.5).astype(int)

    return pd.DataFrame(
        {
            "id": np.arange(n_rows, dtype=np.int64),
            "Age": age.astype(np.float32),
            "Sex": sex.astype(np.int32),
            "Chest pain type": cp.astype(np.int32),
            "BP": bp.astype(np.float32),
            "Cholesterol": chol.astype(np.float32),
            "FBS over 120": fbs.astype(np.int32),
            "EKG results": ekg.astype(np.int32),
            "Max HR": max_hr.astype(np.float32),
            "Exercise angina": ex_angina.astype(np.int32),
            "ST depression": st_dep.astype(np.float32),
            "Slope of ST": slope.astype(np.int32),
            "Number of vessels fluro": vessels.astype(np.int32),
            "Thallium": thallium.astype(np.int32),
            "Heart Disease": target.astype(np.int32),
        }
    )


def _build_model(name: str, seed: int, n_jobs: int) -> Any:
    n_jobs = min(int(n_jobs), 4)
    if name == "logistic_regression":
        pre = ColumnTransformer(
            [
                ("num", StandardScaler(), NUMERIC_COLS),
                ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
            ]
        )
        return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=300, random_state=seed))])
    if name == "lightgbm":
        return LGBMClassifier(
            n_estimators=25,
            learning_rate=0.1,
            num_leaves=15,
            random_state=seed,
            n_jobs=n_jobs,
            verbose=-1,
        )
    if name == "xgboost":
        return XGBClassifier(
            n_estimators=25,
            learning_rate=0.1,
            max_depth=3,
            tree_method="hist",
            eval_metric="logloss",
            random_state=seed,
            n_jobs=n_jobs,
        )
    if name == "catboost":
        return CatBoostClassifier(
            iterations=25,
            learning_rate=0.1,
            depth=4,
            random_seed=seed,
            thread_count=n_jobs,
            verbose=0,
            allow_writing_files=False,
        )
    raise ValueError(f"Unsupported smoke model: {name}")


def run_synthetic_smoke(
    n_rows: int = 200,
    seed: int = 2026,
    n_jobs: int = 4,
    models: list[str] | None = None,
) -> dict[str, Any]:
    """Run 2-fold CV on synthetic data for each requested model family."""
    t0 = time.perf_counter()
    df = make_synthetic_heart_dataset(n_rows=n_rows, seed=seed)
    X = df[ALL_FEATURES]
    y = df["Heart Disease"].to_numpy()
    skf = StratifiedKFold(n_splits=2, shuffle=True, random_state=seed)

    model_list = models or ["logistic_regression", "lightgbm", "xgboost", "catboost"]
    scores: dict[str, float] = {}

    for model_name in model_list:
        oof = np.zeros(len(df), dtype=np.float64)
        for tr_idx, va_idx in skf.split(X, y):
            clf = _build_model(model_name, seed=seed, n_jobs=n_jobs)
            clf.fit(X.iloc[tr_idx], y[tr_idx])
            oof[va_idx] = clf.predict_proba(X.iloc[va_idx])[:, 1]
        scores[model_name] = round(float(roc_auc_score(y, oof)), 6)

    elapsed = round(time.perf_counter() - t0, 3)
    return {
        "seed": seed,
        "n_rows": n_rows,
        "n_jobs": min(int(n_jobs), 4),
        "scores": scores,
        "runtime_sec": elapsed,
        "memory": get_memory_snapshot(),
        "hardware": get_hardware_summary(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 0 synthetic smoke test.")
    parser.add_argument("--config", type=str, default="configs/phase0_smoke.yaml")
    args = parser.parse_args()
    cfg = load_yaml_config(args.config)
    result = run_synthetic_smoke(
        n_rows=int(cfg.get("n_rows", 200)),
        seed=int(cfg.get("seed", 2026)),
        n_jobs=int(cfg.get("n_jobs", 4)),
        models=list(cfg.get("models", ["logistic_regression", "lightgbm", "xgboost", "catboost"])),
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
