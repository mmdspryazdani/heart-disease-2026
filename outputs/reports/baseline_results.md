# Phase 3 Baseline Models & First Submission Report — Kaggle Heart Disease 2026

**Git Commit:** `8232c9443f86d338f83635869b513084a78a4df0` | **Split Checksum:** `DBCF04AEF5036E21AF6466EA11FD2BDFB32F0FFA52666EF2A96D0E48B8D71F1A`  
**Environment:** Kaggle CPU (`Python 3.13.18`, `4` cores, `31.35 GB` RAM, `0.00h` GPU/TPU; `3/6` authorized CPU jobs used, `34.9 min` script / `37.0 min` wall vs. `240 min` budget)  
**Machine-Readable Results:** [baseline_results.json](baseline_results.json)  
**Plots:** [baseline_model_comparison.png](baseline_model_comparison.png) · [baseline_oof_correlation.png](baseline_oof_correlation.png)

---

## 1. Consolidated 5-Fold Baseline Comparison (`n = 567,000` Dev Rows, `0` Holdout Rows)

All models used **only the 13 original predictors**, identical frozen 5-fold stratified splits (`seed=42`), and **inner 10% stratified validation strictly inside each outer training fold** for early stopping (outer validation labels never influenced stopping iterations).

| Model | Mean 5-Fold AUROC (± SD) | Pooled OOF AUROC | Delta vs. Primary LightGBM (95% Paired Bootstrap CI*) | Pooled Log Loss | Pooled Brier | Best Iters (Folds 0–4) | Wall Time (CPU) |
|---|---:|---:|---:|---:|---:|---|---:|
| **`catboost`** *(Best Baseline)* | **`0.955375`** (± `0.000709`) | **`0.955372`** | **`+0.000096`** (`[+0.000060, +0.000125]`) | **`0.267902`** | **`0.081236`** | `1238, 989, 729, 892, 1067` | `1397.5s` |
| **`lgbm`** *(Primary Reference)* | **`0.955280`** (± `0.000687`) | **`0.955276`** | `0.000000` *(reference)* | `0.268497` | `0.081379` | `742, 711, 647, 702, 687` | `92.8s` |
| **`lgbm_native_cat`** *(Controlled)* | `0.955266` (± `0.000704`) | `0.955262` | `-0.000014` (`[-0.000031, -0.000001]`) | `0.268550` | `0.081394` | `596, 700, 648, 719, 685` | `96.4s` |
| **`xgb`** *(CPU Hist)* | `0.955262` (± `0.000709`) | `0.955259` | `-0.000017` (`[-0.000046, +0.000009]`) | `0.268380` | `0.081356` | `847, 717, 685, 693, 713` | `74.9s` |
| **`logreg`** *(Statistical Baseline)* | `0.952931` (± `0.000717`) | `0.952928` | `-0.002348` (`[-0.002441, -0.002244]`) | `0.275102` | `0.083504` | `20, 20, 20, 20, 19` *(L-BFGS)* | `10.8s` |

*\*Paired bootstrap 95% CIs (`200` resamples, `seed=2026`) are conditional on the fixed OOF predictions on identical observations and do not capture full training/model-selection variance.*

---

## 2. Fold-Level AUROC Breakdown

| Fold | `catboost` | `lgbm` (Primary) | `lgbm_native_cat` | `xgb` | `logreg` |
|---|---:|---:|---:|---:|---:|
| **Fold 0** *(Pilot)* | `0.955245` | `0.955172` | `0.955126` | `0.955143` | `0.952678` |
| **Fold 1** | `0.954454` | `0.954391` | `0.954373` | `0.954360` | `0.951989` |
| **Fold 2** | `0.955056` | `0.954984` | `0.954950` | `0.954927` | `0.952765` |
| **Fold 3** | `0.956289` | `0.956209` | `0.956218` | `0.956215` | `0.953890` |
| **Fold 4** | `0.955829` | `0.955645` | `0.955663` | `0.955667` | `0.953331` |

*(Notice: `catboost` beat every other model on **all 5 folds independently**, showing genuine fold-consistent superiority rather than a single-fold fluke.)*

---

## 3. OOF Prediction Correlation Matrix (Ensemble Diversity Preview)

| Model | `lgbm` | `lgbm_native_cat` | `xgb` | `catboost` | `logreg` |
|---|---:|---:|---:|---:|---:|
| **`lgbm`** | `1.0000` | `0.9999` *(r)* / `0.9998` *(ρ)* | `0.9995` / `0.9993` | `0.9992` / `0.9989` | `0.9935` / `0.9909` |
| **`xgb`** | `0.9995` / `0.9993` | `0.9995` / `0.9993` | `1.0000` | `0.9992` / `0.9987` | `0.9929` / `0.9903` |
| **`catboost`** | `0.9992` / `0.9989` | `0.9992` / `0.9989` | `0.9992` / `0.9987` | `1.0000` | `0.9942` / `0.9928` |
| **`logreg`** | `0.9935` / `0.9909` | `0.9936` / `0.9909` | `0.9929` / `0.9903` | `0.9942` / `0.9928` | `1.0000` |

*(Values shown as Pearson `r` / Spearman `ρ`. No ensemble weights were optimized in Phase 3.)*

---

## 4. Validated Local Submission Files (NOT Submitted to Kaggle)

1. **Predeclared Primary Baseline (`submission.csv`, from 5-fold `lgbm`):**
   - Path: `outputs/submissions/submission.csv` (`270,000` rows, exact `sample_submission.csv` columns & ID order, `0` NaN/Inf, range `[0.000635, 0.999680]`, mean `0.449779`)
   - SHA-256: `D1EA8D8F2B315BB95845E005F0990D94BEA81400F2687D0259034D4FA7B24ADF`
2. **Best-Baseline Candidate (`candidate_catboost_submission.csv`, from 5-fold `catboost`):**
   - Path: `outputs/submissions/candidate_catboost_submission.csv` (`270,000` rows, exact ID/order match, range `[0.000098, 0.999957]`, mean `0.449614`)
   - SHA-256: `C7958CEC58E94E7FAB2FBBC98CE26653A37BF2EA333C0D87027827DEDC341EFA`
