# Phase 7 Stage 7B Five-Fold Confirmation CV Results (`DEC-017`)

- **Date:** `2026-12-20`
- **Scope:** Full 5-fold (`567,000` dev rows) confirmation assembling Stage 7B folds `1–4` (`453,600` rows) with verified Stage 7A `fold=0` (`113,400` rows) and Phase 5B `LightGBM (F05)` 5-fold predictions. **Zero Phase 8 jobs launched; optional test predictions deferred.**
- **Isolation & Integrity (`fetched_verified`):** All 3 Stage 7B jobs ran private, CPU-only (`4` threads), internet off, `$0`, `two_pass_id_first_loader: true`, `holdout_rows_included: 0`, `external_data_used: false`, **`0` warnings** across every model and fold.
  - `phase7b_catboost_f05_f1_4_001` (`680.41s`, peak RSS `1802.31 MB`, manifest `586F3C2D24BDA4D424E39E40DCF7EE57C52ABFD0051E1D6511669B4373D68CD2` — see `outputs/logs/kaggle_jobs.json` for full manifest & artifact hashes)
  - `phase7b_xgb_logreg_f05_f1_4_001` (`268.477s`, peak RSS `1551.25 MB`, manifest `E8DF4FB5...652F`)
  - `phase7b_mlp_cpu_f05_f1_4_001` (`986.624s`, peak RSS `1669.64 MB`, manifest `D6452286...250B`)
  - Assembled OOF: `outputs/oof/oof_5fold_phase7b_all_models.parquet` (`567,000` rows, SHA-256 `8B8C5572D115DBEAD8CB583E02F3522F2A62F3772351EDAE42297C614FCBBDC7`).
  - Exact ID, fold, and target alignment verified against `outputs/splits/dev_folds.parquet` and `outputs/oof/oof_5fold_phase5b.parquet`.

---

## 1. Full 5-Fold CV Summary (`567,000` rows, observed prevalence `0.448340`)

| Model | Fold AUROCs (`0, 1, 2, 3, 4`) | Mean ± SD | Pooled OOF AUROC (8dp) | LogLoss | Brier | Mean Pred (Δ vs Prev) | Δ vs `catboost_f05` (CI95) | Δ vs `lgbm_f05` (CI95) | Best Iters / Epochs | Warnings |
|---|---|---|---|---|---|---|---|---|---|---|
| **`catboost_f05`** | `[0.955582, 0.954817, 0.955305, 0.956647, 0.956051]` | **`0.955680 ± 0.000701`** | **`0.95567455`** | **`0.266998`** | **`0.080925`** | `0.448702` (`+0.000362`) | `0.000000` (leader) | **`+0.000185` `[+0.000145, +0.000221]`** | `[483, 541, 386, 363, 364]` | `0` |
| `lgbm_f05` *(Phase 5B reused)* | `[0.955457, 0.954575, 0.955165, 0.956432, 0.955842]` | `0.955494 ± 0.000699` | `0.95548983` | `0.267956` | `0.081164` | `0.448350` (`+0.000009`) | `-0.000185` `[-0.000223, -0.000147]` | `0.000000` (ref) | `282.1s` *(5B)* | `0` |
| `xgb_f05` | `[0.955334, 0.954576, 0.955118, 0.956381, 0.955807]` | `0.955443 ± 0.000686` | `0.95543669` | `0.267950` | `0.081189` | `0.447331` (`-0.001009`) | `-0.000238` `[-0.000275, -0.000199]` | `-0.000053` `[-0.000081, -0.000028]` | `[358, 358, 305, 307, 297]` | `0` |
| `enhanced_logreg_f05` | `[0.955181, 0.954434, 0.954902, 0.956340, 0.955667]` | `0.955305 ± 0.000731` | `0.95530253` | `0.268182` | `0.081251` | `0.448212` (`-0.000129`) | `-0.000372` `[-0.000419, -0.000327]` | `-0.000187` `[-0.000251, -0.000130]` | `[73, 72, 64, 71, 72]` | `0` |
| `mlp_cpu_f05` | `[0.954995, 0.954380, 0.954821, 0.956307, 0.955641]` | `0.955229 ± 0.000754` | `0.95512445` | `0.268745` | `0.081421` | `0.447783` (`-0.000558`) | `-0.000550` `[-0.000606, -0.000498]` | `-0.000365` `[-0.000428, -0.000305]` | `[7, 12, 14, 9, 22]` | `0` |

*(Paired bootstrap: `B=500` exact weighted Mann-Whitney resamples, `seed=42` vs `catboost_f05`, `seed=59` vs `lgbm_f05`.)*
*(Model runtimes: `catboost_f05` `165.1s` f0 + `557.0s` f1–4 = `722.1s`; `lgbm_f05` `282.1s` f0–4; `xgb_f05` `20.2s` f0 + `78.5s` f1–4 = `98.7s`; `enhanced_logreg_f05` `14.2s` f0 + `58.9s` f1–4 = `73.1s`; `mlp_cpu_f05` `128.0s` f0 + `981.5s` f1–4 = `1109.5s`.)*

---

## 2. Unscreened Folds `1–4` Separately (`453,600` rows, `prev=0.448340`)

| Model | Mean ± SD (`1–4`) | Pooled AUROC (8dp) | LogLoss | Brier | Δ vs `catboost_f05` (CI95) | Δ vs `lgbm_f05` (CI95) |
|---|---|---|---|---|---|---|
| **`catboost_f05`** | **`0.955705 ± 0.000807`** | **`0.95569932`** | **`0.266899`** | **`0.080855`** | `0.000000` (leader) | **`+0.000200` `[+0.000162, +0.000240]`** |
| `lgbm_f05` | `0.955503 ± 0.000807` | `0.95549972` | `0.267886` | `0.081106` | `-0.000200` `[-0.000242, -0.000160]` | `0.000000` (ref) |
| `xgb_f05` | `0.955471 ± 0.000789` | `0.95546410` | `0.267827` | `0.081117` | `-0.000235` `[-0.000278, -0.000194]` | `-0.000036` `[-0.000066, -0.000004]` |
| `enhanced_logreg_f05` | `0.955336 ± 0.000841` | `0.95533302` | `0.268069` | `0.081187` | `-0.000366` `[-0.000417, -0.000315]` | `-0.000167` `[-0.000234, -0.000103]` |
| `mlp_cpu_f05` | `0.955287 ± 0.000857` | `0.95517698` | `0.268557` | `0.081335` | `-0.000522` `[-0.000582, -0.000466]` | `-0.000323` `[-0.000385, -0.000252]` |

---

## 3. Equal-Weight Blends (Full 5-Fold & Unscreened Folds `1–4`)

| Blend | Full 5-Fold AUROC (8dp) | LogLoss | Δ vs `catboost_f05` (CI95) | Δ vs `lgbm_f05` (CI95) | Folds `1–4` AUROC (8dp) | Folds `1–4` Δ vs `catboost_f05` (CI95) |
|---|---|---|---|---|---|---|
| **`catboost_plus_lgbm`** | **`0.95565546`** | `0.267181` | **`-0.000019` `[-0.000038, -0.000001]`** | `+0.000166` `[+0.000145, +0.000185]` | `0.95567288` | `-0.000026` `[-0.000047, -0.000007]` |
| `catboost_lgbm_logreg` | `0.95566014` | **`0.267126`** | `-0.000014` `[-0.000034, +0.000004]` | `+0.000170` `[+0.000137, +0.000201]` | `0.95568189` | `-0.000017` `[-0.000041, +0.000003]` |
| `catboost_lgbm_xgb` | `0.95561710` | `0.267332` | `-0.000057` `[-0.000080, -0.000035]` | `+0.000127` `[+0.000108, +0.000145]` | `0.95563741` | `-0.000062` `[-0.000087, -0.000036]` |
| `catboost_lgbm_mlp` | `0.95561348` | `0.267270` | `-0.000061` `[-0.000086, -0.000040]` | `+0.000124` `[+0.000094, +0.000153]` | `0.95563965` | `-0.000060` `[-0.000085, -0.000036]` |
| `all_5_equal` | `0.95563242` | `0.267224` | `-0.000042` `[-0.000063, -0.000022]` | `+0.000143` `[+0.000110, +0.000172]` | `0.95566008` | `-0.000039` `[-0.000065, -0.000017]` |

---

## 4. Correlations (Full 5-Fold, `567,000` rows)

**Pearson:**

| | `catboost_f05` | `lgbm_f05` | `xgb_f05` | `enhanced_logreg_f05` | `mlp_cpu_f05` |
|---|---|---|---|---|---|
| `catboost_f05` | `1.000000` | `0.999115` | `0.999198` | `0.998733` | `0.998464` |
| `lgbm_f05` | `0.999115` | `1.000000` | `0.999515` | `0.997802` | `0.997730` |
| `xgb_f05` | `0.999198` | `0.999515` | `1.000000` | `0.997845` | `0.997828` |
| `enhanced_logreg_f05` | `0.998733` | `0.997802` | `0.997845` | `1.000000` | `0.998210` |
| `mlp_cpu_f05` | `0.998464` | `0.997730` | `0.997828` | `0.998210` | `1.000000` |

**Spearman:**

| | `catboost_f05` | `lgbm_f05` | `xgb_f05` | `enhanced_logreg_f05` | `mlp_cpu_f05` |
|---|---|---|---|---|---|
| `catboost_f05` | `1.000000` | `0.998725` | `0.998853` | `0.998224` | `0.997304` |
| `lgbm_f05` | `0.998725` | `1.000000` | `0.999324` | `0.996675` | `0.996360` |
| `xgb_f05` | `0.998853` | `0.999324` | `1.000000` | `0.996750` | `0.996492` |
| `enhanced_logreg_f05` | `0.998224` | `0.996675` | `0.996750` | `1.000000` | `0.996577` |
| `mlp_cpu_f05` | `0.997304` | `0.996360` | `0.996492` | `0.996577` | `1.000000` |

---

## 5. Key Findings & Limitations
- **`catboost_f05` is the clear 5-fold leader** (`0.95567455` pooled, `0.955680 ± 0.000701` mean, best LogLoss `0.266998`, best Brier `0.080925`), outperforming `lgbm_f05` on **all `5/5` folds** and `+0.000185` overall (CI95 `[+0.000145, +0.000221]`).
- **Equal-weight blends do NOT beat `catboost_f05` alone:** `catboost_plus_lgbm` (`0.95565546`) is `-0.000019` below `catboost_f05` (CI95 `[-0.000038, -0.000001]`). Weighted/logit/rank blending in Phase 9 (after Phase 8 tuning!) is the proper place to test whether `catboost_f05` + `lgbm_f05` + `enhanced_logreg_f05` yields a positive gain.
- **`enhanced_logreg_f05`** jumped **`+0.002375`** over Phase 3 raw `logreg` (`0.952928` → `0.95530253`) and is the best non-tree diversity candidate (`73s` total 5-fold CPU, well-calibrated `calib_diff=-0.000129`).
- **`mlp_cpu_f05`** shows a notable mean-vs-pooled gap (`0.955229` vs `0.95512445`) consistent with cross-fold calibration shifts from differing early-stopping epochs (`[7, 12, 14, 9, 22]`).
- **Deferred items:** Optional test predictions are deferred; no hyperparameter tuning has been run yet (Phase 8).
