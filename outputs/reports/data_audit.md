# Phase 1 Data Audit Report — Kaggle Heart Disease 2026 (S6E2)

**Run ID:** `phase1_data_audit_001` | **Git Commit:** `0ecc4ef` | **Environment:** Kaggle CPU (`Python 3.13.18`, `4` cores, `31.35 GB` RAM, `8.12s` runtime, `527.27 MB` peak RSS)  
**Scope:** Strictly label-free audit per Protocol v3.0 Section 5 (only aggregate target class balance verified; zero feature-target correlations, subgroup rates, or holdout splits).

---

## 1. Dataset Integrity & Schema Verification

All three competition CSVs were located at `/kaggle/input/competitions/playground-series-s6e2` and cryptographically verified via read-only streaming SHA-256 against local `data/raw/` (`DEC-004`) in `phase1_integrity_check_001`:

| File | Shape | Size (Bytes) | Local & Remote SHA-256 Match |
|---|---|---|---|
| `train.csv` | `630,000 × 15` | `31,664,227` | Exact match (`B462C43A...9855DC`) |
| `test.csv` | `270,000 × 14` | `11,336,861` | Exact match (`6A43F65F...1E7510`) |
| `sample_submission.csv` | `270,000 × 2` | `2,430,017` | Exact match (`FEB4ECCC...EE61384`) |

- **IDs:** `train` IDs `0..629,999` (unique), `test` IDs `630,000..899,999` (unique, `0` overlap with train, exact 1:1 order match with `sample_submission.csv`).
- **Target (`Heart Disease`):** String-encoded (`"Absence"` = `347,546` / `55.166%`, `"Presence"` = `282,454` / `44.834%`), `0` missing or invalid values.

---

## 2. Potential Data Quality Issues

| Finding | Severity | Evidence | Impact & Planned Handling |
|---|---|---|---|
| **String target encoding (`"Absence"`/`"Presence"`)** | Info | `Heart Disease` dtype is `object` | Map explicitly to `0`/`1` in Phase 2/3 pipeline; assert no other strings. |
| **Rare category levels (`EKG results == 1`, `Thallium == 6`)** | Low | `EKG=1`: `1,322` (`0.21%`) train, `585` (`0.22%`) test; `Thallium=6`: `10,966` (`1.74%`) train | Stratification & smoothed target encoding (`m >= 50`) prevent noisy estimates. |
| **Heavy zero-inflation & rounding spikes** | Info | `ST depression == 0.0` in `314,939` (`50.0%`) train rows; `BP` spikes at `120/130/140` | Synthetic generation artifact; retain as-is, test exact-value/zero-indicator features in Phase 5. |
| **Missingness / infinities / unexpected codes** | None | `0` missing, `0` infinities, `0` unexpected codes across all 13 predictors | No imputation or code-cleaning needed for raw competition data. |
| **Exact duplicate predictor profiles** | None | `630,000` unique train profiles, `270,000` unique test profiles, `0` overlap | Ordinary stratified 10% holdout + 5-fold CV is clean without group-splitting. |
| **Unlabeled train/test univariate shift** | None | Numeric KS p-values `0.164–0.855` (KS `0.0014–0.0026`); ID Spearman `[-0.0015, +0.0022]` | Distributions match closely; confirm multivariate shift via adversarial validation in Phase 2. |

---

## 3. Potential Future Modeling Opportunities

| Opportunity | Supporting Phase 1 Evidence | Target Phase |
|---|---|---|
| **Exact-value & frequency encodings (`F02`)** | `Age`, `BP`, `Cholesterol`, `Max HR` are 100% integer-valued with sharp spikes (`BP=120/130/140`, `Cholesterol=234/269`) | Phase 5 |
| **Zero-ST-depression & clinical-ratio features (`F01`)** | `50.0%` of rows have `ST depression == 0.0`; `ST depression` & `Slope of ST` correlate (`r=0.4583`) | Phase 5 |
| **Discrete interaction & smoothed target encoding (`F04`, `F05`)** | Strongest predictor-pair correlations involve `Thallium`, `Exercise angina`, `Chest pain type`, `Number of vessels fluro` (`r=0.31–0.36`) | Phase 5 |
| **Original source-data comparison (`Phase 4 / 6`)** | Synthetic spikes & `EKG=1` rarity likely reflect the deep-learning generator's training distribution | Phase 4 & 6 |

---

## 4. Distribution Plots (Label-Free)
- [data_audit_plots_numeric.png](data_audit_plots_numeric.png)
- [data_audit_plots_categorical.png](data_audit_plots_categorical.png)
