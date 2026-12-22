# Phase 7 Stage 7A Pilot Results (`fold=0`, `DEC-016`)

- **Date:** `2026-12-20`
- **Scope:** Pilot-fold (`fold=0`, `113,400` validation rows) model-diversity screen only. **Zero Stage 7B runs launched.**
- **Isolation & Integrity:** Both jobs used the remediated **two-pass ID-first fail-closed loader** (`two_pass_id_first_loader: true`, `holdout_rows_included: 0`, `external_data_used: false`, `synthetic_only: true`, `enable_gpu: false`, `enable_internet: false`).
  - `phase7a_trees_logreg_fold0_001` (`233.509s`, peak RSS `2103.0 MB`): manifest `FD0421ED60DA79C3FCB0191738BAABA4F514A49FDAF776388FFCE98372C20D4A`
    - `oof_fold0_phase7a_trees_logreg.parquet` (`3,892,800` B): `82C4123D5811ADE56DC3C037459A7E4DF64203AD39FDACD5A382060EE410E438` (archived to `outputs/oof/`)
    - `phase7a_trees_logreg_results.json` (`3,292` B): `493BE52550EC99AF643E0A66B4F46C17886C2A54F67D001F9F39627534B60E1A`
  - `phase7a_mlp_cpu_fold0_001` (`175.496s`, peak RSS `1508.32 MB`, `torch 2.11.0+cpu`): manifest `864ACDDD399E6E4A1E9347CEA3C4E5339AA56921161464ED44CA76E512FFEAA5`
    - `oof_fold0_phase7a_mlp_cpu.parquet` (`1,604,710` B): `B9419E61D07ACA5BFB57BA73ECA4F86490B14017785EE6BAA6196A63EDA96D8F` (archived to `outputs/oof/`)
    - `phase7a_mlp_cpu_results.json` (`4,339` B): `05AD514C674ADA5B2FC826147D543E91F17B17F8A747B49DEC8E41FB4B795C09`
- **Alignment:** All `113,400` fold-0 IDs and targets match `outputs/splits/dev_folds.parquet` and Phase 5B `outputs/oof/oof_5fold_phase5b.parquet` identically.

---

## 1. Individual Fold-0 Metrics (Shared `408,240` Inner-Train / `45,360` Inner-Val / `113,400` Val)

| Model | Features | Best Iter / Epoch | Fold-0 AUROC | LogLoss | Brier | Δ vs `lgbm_f05` | Δ vs `catboost_f05` | Time (s) | Peak RSS (MB) | Warnings |
|---|---|---|---|---|---|---|---|---|---|---|
| **`catboost_f05`** | `52` (8 native cats) | `483` | **`0.955582`** | **`0.267393`** | **`0.081206`** | **`+0.000125`** | `0.000000` (leader) | `165.097` | `1456.66` | `0` |
| `lgbm_f05` *(Phase 5B reused)* | `52` | `397` | `0.955457` | `0.268236` | `0.081394` | `0.000000` (ref) | `-0.000125` | `73.989` *(5B pilot)* | `1083.23` | `0` |
| `xgb_f05` | `52` | `358` | `0.955334` | `0.268443` | `0.081481` | `-0.000123` | `-0.000247` | `20.177` | `1456.66` | `0` |
| `enhanced_logreg_f05` | `112` (splines+inter+OHE) | `73` | `0.955181` | `0.268633` | `0.081505` | `-0.000276` | `-0.000400` | `14.176` | `2103.00` | `0` |
| `mlp_cpu_f05` (`torch 2.11.0+cpu`) | `67` (OHE+scaled+F05) | `7 / 12` | `0.954995` | `0.269494` | `0.081762` | `-0.000462` | `-0.000587` | `127.959` | `1508.32` | `0` |

*(MLP small pilot probe: `20,000` rows, `3` epochs in `2.532s`, best inner val AUROC `0.953531`, projected `17.23s/ep` → scaled cleanly to full fold 0, actual `~10.6s/ep`, peak RSS `1508.32 MB`.)*
*(Notable comparison vs Phase 3 raw fold 0: `catboost_f05` `+0.000337` over `0.955245`; `enhanced_logreg_f05` **`+0.002503`** over raw `logreg` `0.952678`; `xgb_f05` `+0.000191` over `0.955143`.)*

---

## 2. Prediction Correlations (Fold 0, `113,400` rows)

**Pearson:**

| | `lgbm_f05` | `catboost_f05` | `xgb_f05` | `enhanced_logreg_f05` | `mlp_cpu_f05` |
|---|---|---|---|---|---|
| `lgbm_f05` | `1.000000` | `0.999077` | `0.999482` | `0.997763` | `0.997763` |
| `catboost_f05` | `0.999077` | `1.000000` | `0.999175` | `0.998748` | `0.998511` |
| `xgb_f05` | `0.999482` | `0.999175` | `1.000000` | `0.997801` | `0.997757` |
| `enhanced_logreg_f05` | `0.997763` | `0.998748` | `0.997801` | `1.000000` | `0.998346` |
| `mlp_cpu_f05` | `0.997763` | `0.998511` | `0.997757` | `0.998346` | `1.000000` |

**Spearman:**

| | `lgbm_f05` | `catboost_f05` | `xgb_f05` | `enhanced_logreg_f05` | `mlp_cpu_f05` |
|---|---|---|---|---|---|
| `lgbm_f05` | `1.000000` | `0.998805` | `0.999324` | `0.996753` | `0.996689` |
| `catboost_f05` | `0.998805` | `1.000000` | `0.998846` | `0.998263` | `0.997682` |
| `xgb_f05` | `0.999324` | `0.998846` | `1.000000` | `0.996689` | `0.996736` |
| `enhanced_logreg_f05` | `0.996753` | `0.998263` | `0.996689` | `1.000000` | `0.997033` |
| `mlp_cpu_f05` | `0.996689` | `0.997682` | `0.996736` | `0.997033` | `1.000000` |

---

## 3. Equal-Weight Fold-0 Blends

| Blend | AUROC | LogLoss | Δ vs `lgbm_f05` | Δ vs `catboost_f05` |
|---|---|---|---|---|
| **`lgbm_f05 + catboost_f05`** | **`0.955592`** | `0.267525` | **`+0.000134`** | **`+0.000010`** *(tiny!)* |
| `lgbm_f05 + enhanced_logreg_f05` | `0.955513` | `0.267781` | `+0.000056` | `-0.000068` |
| `lgbm_f05 + catboost_f05 + enhanced_logreg_f05` | `0.955576` | **`0.267508`** | `+0.000119` | `-0.000005` |
| `lgbm_f05 + catboost_f05 + xgb_f05` | `0.955541` | `0.267723` | `+0.000084` | `-0.000040` |
| `lgbm_f05 + catboost_f05 + mlp_cpu_f05` | `0.955510` | `0.267721` | `+0.000053` | `-0.000072` |
| `lgbm_f05 + catboost_f05 + xgb_f05 + mlp_cpu_f05` | `0.955508` | `0.267754` | `+0.000051` | `-0.000073` |
| `all 5 equal` | `0.955522` | `0.267677` | `+0.000065` | `-0.000060` |
| `lgbm_f05 + xgb_f05` | `0.955439` | `0.268202` | `-0.000018` | `-0.000143` |
| `lgbm_f05 + mlp_cpu_f05` | `0.955402` | `0.268160` | `-0.000055` | `-0.000179` |
| `catboost_f05 + enhanced_logreg_f05` | `0.955499` | `0.267649` | `+0.000042` | `-0.000083` |
| `catboost_f05 + mlp_cpu_f05` | `0.955413` | `0.267958` | `-0.000044` | `-0.000168` |

---

## 4. Interpretation & Pilot Limitations
- **Distinction — `catboost_f05` alone vs tiny blend gain:** Nearly all of the headline equal-blend gain over `lgbm_f05` (`+0.000134`) comes from **`catboost_f05` itself (`+0.000125`)**; the 50/50 blend `lgbm_f05 + catboost_f05` (`0.955592`) adds only a **tiny `+0.000010` over `catboost_f05` alone** (`0.955582`). Equal-weight blends containing weaker models (`xgb_f05`, `enhanced_logreg_f05`, `mlp_cpu_f05`) do not beat `catboost_f05` alone on fold-0 AUROC, though `lgbm + catboost + enhanced_logreg` slightly improves LogLoss (`0.267508`).
- **Pilot limitations:** Single fold (`fold=0`, previously screened in Phase 5 pilot), **no 5-fold confirmation**, **no test predictions**, **no hyperparameter tuning**, no uncertainty intervals on the fold-0 blends yet, and very high pairwise correlations across all 5 models (`Pearson >= 0.997763`, `Spearman >= 0.996689`).
- **Implication for Stage 7B (pending separate owner approval):** `catboost_f05` is the strongest priority for 5-fold confirmation (`~14–16 min` CPU total est.), alongside fast `enhanced_logreg_f05` (`~1.5 min` 5-fold) and `xgb_f05` (`~2 min` 5-fold), plus `lgbm_f05` test predictions if needed for Phase 9/11. `mlp_cpu_f05` (`~11–13 min` 5-fold CPU, `0.954995`) is viable on CPU if neural diversity is desired after tuning/weighted blending.
