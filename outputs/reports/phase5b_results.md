# Phase 5B Five-Fold Confirmation CV Results (`phase5b_5fold_cv_001`)

- **Date:** `2026-12-19` (`DEC-014`, `DEC-015`)
- **Kernel:** `<kaggle-user>/hd2026-phase5b-5fold-cv` (v1, private, CPU-only, 4 threads, internet off, zero retries)
- **Model:** Unchanged Phase 3 primary `LightGBM` (`configs/baseline_lgbm.yaml`: `n_estimators=3000`, `learning_rate=0.03`, `num_leaves=31`, `subsample=0.8`, `subsample_freq=1`, `colsample_bytree=0.8`, `min_child_samples=20`, `seed=42`, `inner_val_fraction=0.10`, `early_stopping_rounds=50`)
- **Runtime / Memory:** `1760.979s` (`29.35 min`) | Peak RSS: **`1255.03 MB`** | Hardware: Kaggle Linux CPU (`4` logical cores, `31.35 GB` RAM, Python `3.13.18`, `lightgbm 4.6.0`)
- **Integrity & Parity Verification:**
  - Manifest SHA-256 verified (`outputs/logs/phase5b_5fold_cv_001/artifact_manifest.json`).
  - `oof_5fold_phase5b.parquet`: `22,072,749` B, SHA-256 `F5EB5FFAE14AE8C1CDEC024A4E6FD98147EA2E5B2420AFB2E0E34E75825CE4E0` (archived to `outputs/oof/oof_5fold_phase5b.parquet`).
  - `phase5b_5fold_results.json`: `43,310` B, SHA-256 `64CEFBD13AA2724E20A9D285F469D3D101FD4F6C86F5BA75D4FE1082E6453644`.
  - Exact `567,000` frozen development IDs and folds match `outputs/splits/dev_folds.parquet` (`0` holdout rows in fitting/scoring).
  - **Bit-exact reproducibility checks:**
    - `raw_control` vs Phase 3 `outputs/oof/oof_baseline_lgbm.parquet`: max abs diff = **`0.0`**
    - Fold 0 `raw_control` vs `phase5_pilot_fold0_001`: max abs diff = **`0.0`**
    - Fold 0 `f05_target_encoding` vs `phase5_pilot_fold0_001`: max abs diff = **`0.0`**
    - Fold 0 `f02_exact_values` vs `phase5_pilot_fold0_001`: max abs diff = **`0.0`**

---

## 1. Full 5-Fold CV Summary (`567,000` rows, folds `0–4`)

| Arm | Features | Fold AUROCs (`0, 1, 2, 3, 4`) | Mean ± SD | Pooled OOF AUROC | LogLoss | Brier | Δ vs Raw (CI95) | Δ vs Best Single `F05` (CI95) | Runtime (s) | Decision |
|---|---|---|---|---|---|---|---|---|---|---|
| `raw_control` | `13` | `[0.955172, 0.954391, 0.954984, 0.956209, 0.955645]` | `0.955280 ± 0.000687` | **`0.955276`** | `0.268497` | `0.081379` | `0.000000` (ref) | `-0.000214` | `118.886` | Matched control |
| **`f05_target_encoding`** | **`52`** | **`[0.955457, 0.954575, 0.955165, 0.956432, 0.955842]`** | **`0.955494 ± 0.000699`** | **`0.955490`** | **`0.267956`** | **`0.081164`** | **`+0.000214` `[+0.000163, +0.000258]`** | **`0.000000` (best single)** | `282.112` | **Accepted primary (`DEC-015`)** |
| `f02_exact_values` | `43` | `[0.955287, 0.954466, 0.955017, 0.956297, 0.955744]` | `0.955362 ± 0.000698` | `0.955361` | `0.268331` | `0.081302` | `+0.000085` `[+0.000045, +0.000125]` | `-0.000129` `[-0.000174, -0.000085]` | `173.880` | Logged; subordinate to `F05` |
| `f05_plus_f02` | `82` | `[0.955457, 0.954589, 0.955180, 0.956413, 0.955869]` | `0.955502 ± 0.000690` | `0.955497` | `0.267920` | `0.081150` | `+0.000221` `[+0.000169, +0.000272]` | `+0.000007` `[-0.000013, +0.000026]` | `400.999` | Not promoted (CI spans zero vs `F05`) |

---

## 2. Unscreened Folds `1–4` Separately (`453,600` rows; fold `0` screened in pilot)

| Arm | Mean ± SD (`1–4`) | Pooled AUROC (`1–4`) | LogLoss | Brier | Δ vs Raw (CI95) | Δ vs Best Single `F05` (CI95) | Runtime (s) |
|---|---|---|---|---|---|---|---|
| `raw_control` | `0.955307 ± 0.000790` | `0.955303` | `0.268375` | `0.081305` | `0.000000` (ref) | `-0.000197` | `93.799` |
| **`f05_target_encoding`** | **`0.955503 ± 0.000807`** | **`0.955500`** | `0.267886` | `0.081106` | **`+0.000197` `[+0.000148, +0.000261]`** | `0.000000` (ref) | `223.606` |
| `f02_exact_values` | `0.955381 ± 0.000804` | `0.955380` | `0.268226` | `0.081241` | `+0.000077` `[+0.000033, +0.000113]` | `-0.000120` `[-0.000171, -0.000069]` | `139.772` |
| `f05_plus_f02` | `0.955513 ± 0.000796` | `0.955509` | `0.267844` | `0.081095` | `+0.000206` `[+0.000153, +0.000275]` | `+0.000009` `[-0.000012, +0.000028]` | `318.074` |

*(Paired bootstrap uses `B=200` resamples, `seed=42` for raw comparisons and `seed=59` for best-single comparisons.)*

---

## 3. Acceptance & Historical Materialization Disclosure
- **Accepted primary Phase 5 recipe (`DEC-015`):** **`raw_13 + F05`** (`52` features, nested 5-fold inner OOF target encoding). Improves AUROC on **every single fold (`5/5`)** over `raw_control` (`+0.000181` to `+0.000285`) and stays strongly positive on unscreened folds `1–4` (`+0.000197`, CI95 `[+0.000148, +0.000261]`).
- **`F05+F02`:** Not promoted as default because the incremental delta over `F05` alone (`+0.000007` full 5-fold; `+0.000009` folds `1–4`) has a 95% CI spanning zero while adding `30` extra features and `+42%` runtime (`401s` vs `282s`).
- **Prior full-CSV materialization disclosure:** Historical executed Kaggle scripts (`phase3_pilot_fold0_001`, `phase5_pilot_fold0_001`, `phase5b_5fold_cv_001`) called `pd.read_csv(train_path)` in memory before filtering `raw_df["id"].isin(dev_id_set)` and mapping target labels. Zero holdout rows entered model fitting, early stopping, or scoring. Historical executed evidence is preserved untouched. All **active** loaders (`holdout_guard.py:load_development_csv_id_filtered`, `phase5_pilot.py`, `phase5b_cv.py`) have been remediated to use a **two-pass ID-first fail-closed loader** (`usecols=["id"]` → `skiprows` excluded rows before parsing labels/features).
