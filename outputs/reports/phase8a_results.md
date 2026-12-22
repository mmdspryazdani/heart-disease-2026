# Phase 8 Stage 8A Closeout Report — `CatBoost (F05)` Tuning & Five-Fold Confirmation (`DEC-018`–`DEC-021`)

- **Date:** `2026-12-20`
- **Verdict / Decision:** **NEITHER `Trial 5` (PRIMARY) NOR `Trial 4` (EXPLORATORY) QUALIFIES.** **Retain original untuned Phase 7 `catboost_f05`** (`0.95567455` pooled 5-fold; `0.95558160` outer `fold=0`, `LogLoss=0.26739251`).
- **Machine-Readable Summary:** [phase8a_summary.json](phase8a_summary.json) · **Frozen Preselection:** [phase8a_frozen_preselection.json](phase8a_frozen_preselection.json)

---

## 1. Verified Artifacts & Checksums (`fetched_verified`)

| Run ID | Role / Status | Manifest SHA-256 | OOF Parquet / DB SHA-256 | Results JSON SHA-256 |
|---|---|---|---|---|
| `phase8a_catboost_tune_b1_001` | Failed (`35.614s`, slot spent, `0` trials) | — | — | `kaggle_remote.log` archived |
| `phase8a_catboost_tune_b1_002` | Tuning (`complete`, `8/8` trials, `1697.12s`) | `AF2508CCA4009A67858774B024C0A064101512447BDF6BB1013884CAF8A53D01` | `optuna_catboost_f05.db`: `530841706142951769EDF2159E0C22146A37364BBB046F88FC55B986B3A3A5A6` | `81B158A2F5E2E5D55CF602343D449845C89F21FADDFE188498AA3CDCAAAB4199` |
| `phase8a_catboost_confirm_t5_primary_001` | **Primary** (`complete`, `5/5` folds, `921.646s`) | `6E95895260B798A16DD659E8DCEAC5EB48F8B63D6A017BD8EA14B63DE9C902C6` | `C2BC47183E8F5E2E4FE266282D2BF2F614F9432209FAB0B10460EAA42A9438A6` *(archived to `outputs/oof/`)* | `CA7FF4428F7483EAECBC407BC7C42B997504C45EEF336A38CD0601C84077F70D` |
| `phase8a_catboost_confirm_t4_exploratory_001` | Exploratory (`complete`, `5/5` folds, `950.816s`) | `2B83F30FD1E91A33F86FBAE59C9FD33321BB6C18753D35DD8D4AFEF49EEF7F72` | `18D098CCBA37E517B2F2DB8A22BFE24AD3079A89FAE11055DCF769B4EF7D46A1` *(archived to `outputs/oof/`)* | `5D37E21A9ABBDAD25376151201E359E9A6319DC51FA2943F642D3B1860E7982B` |

- Both confirmations: `two_pass_id_first_loader: true`, `holdout_rows_included: 0`, `external_data_used: false`, `test_predictions_generated: false`, `0` model warnings across all folds, exact `model_params` and `config_sha256` match vs `phase8a_frozen_preselection.json`.
- Exact ID, fold, and target alignment verified against `outputs/splits/dev_folds.parquet` (`567,000` rows, `0` NaN/Inf, strictly in `(0, 1)`).

---

## 2. Primary Evaluation: Outer `fold=0` (`113,400` rows, Observed Prev `0.44834215`)

*(Caveat: Outer `fold=0` is the **only** tuning-independent comparison fold, but was previously reused in Phase 5 pilot and Phase 7A pilot screening — **NOT pristine validation**. Only the locked `63,000`-row holdout in Phase 10 is pristine.)*

| Model | AUROC | ΔAUROC vs Phase 7 CB (`B=500`, `seed=42` CI95) | LogLoss (`Δ`) | Brier (`Δ`) | Mean Pred (`Δ vs Prev`) | ECE (10-bin) | Disc Win? | Calib Win? | Qualifies? |
|---|---:|---|---:|---:|---:|---:|:---:|:---:|:---:|
| **`catboost_f05` (Phase 7 Ref)** | **`0.95558160`** | `0.00000000` *(ref)* | **`0.26739251`** | **`0.08120574`** | `0.44697414` (`-0.00136801`) | `0.00293852` | — | — | **RETAIN** |
| `Trial 5` (**Primary**, `d=4`) | `0.95553750` | **`-0.00004410`** `[-0.00008093, -0.00000703]` | `0.26749905` (`+0.00010654`) | `0.08121257` (`+0.00000683`) | `0.44728771` (`-0.00105445`) | `0.00281713` | `False` | `False` | **`False`** |
| `Trial 4` (Exploratory, `d=5`) | `0.95554956` | **`-0.00003204`** `[-0.00007509, +0.00000296]` | `0.26746756` (`+0.00007505`) | `0.08122894` (`+0.00002320`) | `0.44729697` (`-0.00104518`) | `0.00281992` | `False` | `False` | **`False`** |

- Promotion thresholds (`docs/phase08-plan.md` Sec 7):
  - **Discrimination win:** `ΔAUROC >= +0.000020` AND CI95 lower bound `> 0.0` (with `ΔLogLoss <= +0.00020`, `|calib_diff| <= 0.005`). **Both failed.**
  - **Calibration win:** CI95 lower bound `>= -0.000010` AND `ΔLogLoss <= -0.00010` AND `ΔBrier <= -0.00005`. **Both failed** (both had worse LogLoss and worse Brier!).

---

## 3. Descriptive Summaries (IN-TUNING DATA — NOT Validation)

*(Caveat: Folds `1–4` literally comprised the `fold=0` outer training partition used during Optuna tuning. Full 5-fold and folds `1–4` numbers are **descriptive only**.)*

| Partition / Model | AUROC (Pooled 8dp) | LogLoss | Brier | Mean Pred (`Δ vs Prev`) | ECE (10-bin) | Best Iters (`0..4`) |
|---|---:|---:|---:|---:|---:|---|
| **Full 5-Fold (`567,000`) — Phase 7 Ref** | `0.95567455` | `0.26699791` | `0.08092550` | `0.44870201` (`+0.00036162`) | `0.00132887` | `[483, 541, 386, 363, 364]` |
| **Full 5-Fold (`567,000`) — Trial 5** | `0.95567673` | `0.26699480` | `0.08092180` | `0.44854453` (`+0.00020415`) | `0.00154067` | `[753, 876, 634, 576, 731]` |
| **Full 5-Fold (`567,000`) — Trial 4** | `0.95566950` | `0.26701831` | `0.08094016` | `0.44870863` (`+0.00036824`) | `0.00131925` | `[579, 629, 629, 707, 658]` |
| **Folds `1–4` (`453,600`) — Phase 7 Ref** | `0.95569932` | `0.26689926` | `0.08085544` | `0.44913397` (`+0.00079403`) | `0.00126383` | — |
| **Folds `1–4` (`453,600`) — Trial 5** | `0.95571199` | `0.26686873` | `0.08084910` | `0.44885874` (`+0.00051879`) | `0.00162316` | — |
| **Folds `1–4` (`453,600`) — Trial 4** | `0.95570023` | `0.26690600` | `0.08086796` | `0.44906154` (`+0.00072160`) | `0.00132861` | — |

- **Per-Fold AUROCs (`0, 1, 2, 3, 4`):**
  - Phase 7 Ref: `[0.95558160, 0.95481651, 0.95530526, 0.95664690, 0.95605060]`
  - Trial 5 (Primary): `[0.95553750, 0.95480181, 0.95530494, 0.95666115, 0.95609653]`
  - Trial 4 (Exploratory): `[0.95554956, 0.95481283, 0.95529440, 0.95664283, 0.95605874]`
- **Full 5-Fold Correlations:** `T5 vs Phase 7 CB`: `r=0.999839` / `ρ=0.999787`; `T4 vs Phase 7 CB`: `r=0.999817` / `ρ=0.999763`; `T5 vs T4`: `r=0.999846` / `ρ=0.999807`; `T5 vs lgbm_f05`: `r=0.999031` / `ρ=0.998599`.

---

## 4. Stage 8A Budget Reconciliation (Including Failed Slot)

| Job | Outcome | External Cap | Actual Script Runtime | Cost / GPU |
|---|---|---:|---:|---|
| `phase8a_catboost_tune_b1_001` | `failed` (`NoneType.columns`, `0` trials, slot spent) | `2700s` (`45 min`) | `35.614s` (`0.59 min`) | `$0` / `0.00h` |
| `phase8a_catboost_tune_b1_002` | `fetched_verified` (`8/8` trials) | `2700s` (`45 min`) | `1,697.120s` (`28.29 min`) | `$0` / `0.00h` |
| `phase8a_catboost_confirm_t5_primary_001` | `fetched_verified` (`5/5` folds) | `3000s` (`50 min`) | `921.646s` (`15.36 min`) | `$0` / `0.00h` |
| `phase8a_catboost_confirm_t4_exploratory_001` | `fetched_verified` (`5/5` folds) | `3000s` (`50 min`) | `950.816s` (`15.85 min`) | `$0` / `0.00h` |
| **Stage 8A TOTAL (`4/4` slots committed)** | **`0` remaining** | **`11,400s` (`190 min`)** | **`3,605.196s` (`60.09 min`)** | **`$0` / `0.00h`** |

---

## 5. Scientific Takeaway & Next Owner Decision
- The shallow tuned trees (`Trial 5` `depth=4`, `Trial 4` `depth=5`) gained slightly on the `inner_val` (`45,360` rows) split used for Optuna selection (`+0.000058` / `+0.000045` vs `trial 0`), **but did not generalize to tuning-independent outer `fold=0`** (`-0.000044`, CI95 `[-0.000081, -0.000007]`; `-0.000032`, CI95 `[-0.000075, +0.000003]`).
- Retaining the untuned Phase 7 `catboost_f05` baseline avoids promoting overfitting/selection noise.
- **Next decision for owner:** Choose either:
  1. **Option A (Recommended):** **Skip Stage 8B** (`LGBM + XGB` tuning, unapproved, `40` trials / `3` jobs / `140 min` CPU) and proceed directly to **Phase 9 Ensemble Development** planning (using the strong untuned Phase 7 `F05` family lineup: `catboost_f05`, `lgbm_f05`, `xgb_f05`, `enhanced_logreg_f05`, `mlp_cpu_f05` — note zero extra training cost for OOF blending!), **OR**
  2. **Option B:** Separately approve **Stage 8B** (`LightGBM F05` + `XGBoost F05` tuning & confirmation, `40` trials / `3` jobs / `140 min` hard cap, `$0` / `0.00h` GPU/TPU) per Phase 8 plan (internal archive).
