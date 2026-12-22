# Heart Disease 2026 — Reproducible Tabular ML Portfolio

[![Tests](https://github.com/mmdspryazdani/heart-disease-2026/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/mmdspryazdani/heart-disease-2026/actions/workflows/tests.yml)

A leakage-controlled, retrospective educational machine learning pipeline built for **Kaggle Playground Series S6E2** (`playground-series-s6e2`), predicting binary heart disease presence (`Absence=0`, `Presence=1`) evaluated by **ROC-AUC**.

> **Disclaimer:** Trained strictly on a **synthetic competition dataset**. This repository is an educational portfolio project only and is **NOT a clinical diagnostic, screening, or risk-stratification tool**.

---

## Research Question

Given 13 synthetic tabular predictors (demographics, symptoms, vitals, ECG/stress-test, and imaging fields), how accurately can a leakage-free, reproducible modeling pipeline rank binary heart disease presence under strict holdout isolation — and does a frozen three-model rank ensemble meaningfully outperform a single untuned gradient-boosted tree model with cross-fitted target encoding?

---

## Results & Uncertainty

Metrics strictly separate **development 5-fold CV**, the **one-time independent holdout**, and the **unscored full-data refit**:

| Stage | Rows | Scope | Model | AUROC | LogLoss | Brier | Notes |
|---|---:|---|---|---:|---:|---:|---|
| Phase 3 Baseline | 567,000 | Dev 5-fold CV | `lgbm` (raw 13) | 0.955276 | 0.268497 | 0.081379 | Primary raw reference |
| Phase 3 Baseline | 567,000 | Dev 5-fold CV | `catboost` (raw 13) | 0.955372 | 0.267902 | 0.081236 | Best raw baseline |
| Phase 5B Features | 567,000 | Dev 5-fold CV | `lgbm + F05` (52 feats) | 0.955490 | 0.267956 | 0.081164 | +0.000214 vs raw (5/5 folds) |
| Phase 7B Diversity | 567,000 | Dev 5-fold CV | `catboost_f05` (untuned) | **0.955675** | **0.266998** | **0.080925** | Best single 5-fold model |
| Phase 9 Ensemble | 567,000 | Nested-weight dev est. | `e3_rank_cb_lgbm_lr_w70` | 0.955694 | *(rank)* | *(rank)* | 70% CB / 15% LGBM / 15% LR |
| **Phase 10B Holdout** | **63,000** | **One-time holdout (1×)** | **`catboost_f05` (untuned)** | **0.95561021** | **0.26705615** | **0.08065221** | `ECE_10bin = 0.00321601` |
| **Phase 10B Holdout** | **63,000** | **One-time holdout (1×)** | **`e3_rank_cb_lgbm_lr_w70`** | **0.95560105** | *(rank)* | *(rank)* | `Δ = -0.00000917` |
| **Phase 11 Refit** | **630,000** | **Unscored final refit** | **`catboost_f05` (untuned)** | *Unscored* | *N/A* | *N/A* | No new score claimed |

- **Uncertainty on holdout:** Paired bootstrap (B=500, seed=42) for `e3_rank_cb_lgbm_lr_w70 − catboost_f05` yielded `ΔAUROC = -0.00000917`, 95% CI **`[-0.00003310, +0.00001218]`**, spanning zero.
- **Model selection (no superiority claim):** Original untuned `catboost_f05` (with nested 5-fold inner-OOF smoothed target encoding `F05`, `smoothing=[10, 50, 200]`) was chosen for Phase 11 strictly for **simplicity** (single model family vs three-model empirical-CDF rank blending) and **native probability output**.
- **Unscored full-data refit:** Phase 11 refits `catboost_f05` across 5 stratified folds on all 630,000 labeled rows. Because all labeled rows participate, **no new independent validation or holdout score is claimed**. The resulting `270,000`-row prediction distribution (mean `0.4501` vs train prevalence `0.4483`) is archived locally as aggregate histogram statistics only; no row-level predictions are included here.

### Key Visualizations
- [Model Progression (Dev CV vs. One-Time Holdout)](outputs/reports/phase11_model_progression.png)
- [Phase 10B One-Time Holdout Comparison & Paired 95% CI](outputs/reports/phase11_holdout_comparison.png)
- [Phase 11 Final Prediction Distribution (Aggregate Histogram)](outputs/reports/phase11_submission_distribution.png)

---

## Synthetic Data Limitations & Provenance

- **Data Source:** Kaggle Playground Series S6E2 (`playground-series-s6e2`), 630,000 train rows × 15 columns and 270,000 test rows × 14 columns. **Raw datasets are excluded from this repository.**
- **Upstream Provenance:** The competition's linked upstream source dataset returned HTTP 404 during Phase 4A provenance research. This project ran on the synthetic-only active path.
- **Synthetic Artifacts:** Deep-learning-generated tabular data exhibits exact-value spikes (e.g., `ST depression == 0.0` in ~50% of rows) and discrete frequency patterns. `F05` target encoding likely captures generator artifacts rather than causal physiology.
- **No Clinical Validity:** Downstream diagnostic/imaging variables are used without prospective prediction-time framing, external hospital cohort validation, or clinical fairness auditing.
- **Holdout Exhaustion:** The 10% stratified holdout (`63,000` rows, seed=2026) was evaluated once (preceded by one aborted feature-only attempt prior to label loading). Any future iteration requires a new independent evaluation dataset.

---

## Setup & Synthetic Test Suite

Requires **Python 3.12** (`>=3.12,<3.13`). No real datasets, Kaggle credentials, or network access are required for the standalone test suite.

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation --no-deps -e .

# Run full standalone synthetic test suite (97/97 tests)
pytest -v
```

> **Note:** Stage 8A script-builder tests (`tests/test_phase8a_confirm.py` and `tests/test_phase8a_tuning.py`) construct temporary synthetic `dev_folds.parquet` and matching `split_manifest.json` fixtures under `pytest` `tmp_path` so every test passes standalone without real competition splits or datasets.

### Regenerating Aggregate Portfolio Plots

```bash
python -m heart_disease_2026.phase11_plots
```

---

## Reproduction Boundaries & Package Contents

### Included
- `src/heart_disease_2026/` — Complete modeling, leakage-guard, feature-engineering, ensembling, holdout-evaluation, final-refit, and plotting source package.
- `tests/` — Synthetic unit, safety, leakage-guard, and end-to-end regression tests.
- `configs/` — Portable YAML experiment configurations (private usernames and machine-specific paths redacted).
- `outputs/reports/` & `outputs/splits/split_manifest.json` — Public-safe aggregate JSON/Markdown reports, PNG charts, and split metadata (zero row IDs or row-level outputs).
- [model_card.md](model_card.md) — Concise model card documenting scope, metrics, and limitations.
- `.gitattributes` — Portable LF line-ending rules.
- `SHA256SUMS` — SHA-256 digests of the exact packaged bytes in this release.

### Excluded
- Raw/external/processed datasets (`data/`), row-level splits (`dev_folds.parquet`), out-of-fold predictions (`outputs/oof/`), test predictions (`outputs/predictions/`), and submission CSVs (`outputs/submissions/`).
- Trained model binaries, Optuna databases, Kaggle staging bundles, job logs, internal governance/review transcripts, and Git history (`.git/`).
- Credentials, API tokens, private usernames, and machine-specific paths.

### Environment & Integrity Notes
- **Environment Drift:** Final local refit ran on Python `3.12.13` with exact matching `catboost==1.2.10` and `xgboost==3.4.1`, while six packages differed from remote Kaggle Phase 5B/7 training (Python `3.13.18`): `lightgbm` (`4.7.0` vs `4.6.0`), `numpy` (`2.5.5` vs `2.1.3`), `pandas` (`3.1.2` vs `2.3.3`), `psutil` (`7.2.2` vs `5.9.5`), `pyarrow` (`26.0.1` vs `23.0.1`), and `scikit-learn` (`1.10.0` vs `1.6.1`).
- **Hash Note:** `SHA256SUMS` records SHA-256 digests for the exact LF-normalized, sanitized files packaged here. Historical SHA-256 digests embedded inside archived JSON reports refer to pre-sanitization workspace files and are preserved for scientific audit context only.

---

## Licensing & Redistribution

The original software and associated documentation are licensed under the [MIT License](LICENSE). Competition data is excluded and remains subject to Kaggle competition rules. Third-party components retain their own licenses.
