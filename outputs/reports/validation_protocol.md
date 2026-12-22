# Validation Protocol — Kaggle Heart Disease 2026 (S6E2)

**Status:** **FROZEN** (`2026-12-17T16:38:33+00:00`)  
**Split-Generation Code Commit:** `0ae479a5cd6a850b50631323daee1f2c92608f20`  
**Config:** [configs/phase2_splits.yaml](../../configs/phase2_splits.yaml) | **Manifest:** [outputs/splits/split_manifest.json](../../outputs/splits/split_manifest.json)

---

## 1. Scientific Justification & Target Mapping

- **Primary Metric:** ROC-AUC evaluated on predicted probabilities (not thresholded class labels).
- **Explicit Binary Target Mapping:** `"Absence" -> 0`, `"Presence" -> 1`.
- **Stratification Method:** Ordinary stratification (`train_test_split` + `StratifiedKFold`). Justified by Phase 1's finding of `0` exact duplicate predictor profiles across all `630,000` training observations and `0` profile overlap with Kaggle test. *(Note: Zero exact duplicate predictor profiles supports ordinary stratification, but does not guarantee complete absence of all forms of data leakage.)*

---

## 2. Frozen Partitions & Cryptographic Fingerprints

| Partition | Rows | Positive Rate | Seed / Policy | Storage Location |
|---|---|---|---|---|
| **Original `train.csv`** | `630,000` | `0.448340` | Read-only source (`B462C43A...9855DC`) | `data/raw/train.csv` (gitignored) |
| **Development (`90%`)** | `567,000` | `0.448340` | Stratified holdout `seed=2026` | `data/processed/development.parquet` (gitignored) |
| **Restricted Holdout (`10%`)** | `63,000` | *Restricted* | Stratified holdout `seed=2026` | `data/restricted/holdout.parquet` (local only, gitignored) |
| **5-Fold Dev CV** | `113,400 / fold` | `0.448333–0.448342` | `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` | `outputs/splits/dev_folds.parquet` (gitignored) |

- **Preselected Pilot Fold:** **`fold = 0`** (`113,400` validation rows, `453,600` training rows), selected *before* any predictive modeling (never chosen based on predictive performance).
- **Cryptographic Checksums:**
  - `dev_folds.parquet` SHA-256: `B840A0C316F1614167090A1B7ED09CCF03C543229862E897604924D259703D3C`
  - `dev_ids_sha256` (sorted int64): `AA7EF2000791E2216FF4A1CB0C913C76BF89A2571A92170473B5507B05E40B7B`
  - `holdout_ids_sha256` (sorted int64): `7125CCEA006C10B0224CF99A179016BBF62CC14F61DA434DF8F240E930253612`
  - `combined_split_checksum`: `DBCF04AEF5036E21AF6466EA11FD2BDFB32F0FFA52666EF2A96D0E48B8D71F1A`

---

## 3. Holdout Isolation & Limitations Disclosure

### Local Enforcement (`src/heart_disease_2026/holdout_guard.py`)
Verified by automated deliberate-failure unit tests in [tests/test_phase2_splits.py](../../tests/test_phase2_splits.py):
1. Refuses to load `data/raw/*` or `data/restricted/*` through development entry points.
2. Refuses to regenerate or overwrite existing `split_manifest.json` (`allow_overwrite=False`).
3. Refuses missing split manifests, tampered `dev_folds.parquet` SHA-256 checksums, duplicate/missing IDs, invalid fold numbers, accidental holdout ID inclusion, and `allow_holdout_evaluation=True`.

### Remote Kaggle Software-Enforced Isolation (Explicit Limitation)
When Kaggle mounts `playground-series-s6e2` at `/kaggle/input/competitions/playground-series-s6e2/train.csv`, the mounted file contains all `630,000` rows. Kaggle does not provide OS-level filesystem permissions to hide the `63,000` holdout rows inside that mounted CSV. Therefore, on Kaggle, holdout isolation is **software- and manifest-enforced**:
- Restricted holdout files (`data/restricted/*`) are **never** bundled into Kaggle kernels.
- Routine Kaggle kernels carry only the compressed `dev_ids` / `dev_folds` list, verify `dev_ids_sha256 == AA7EF200...0B7B`, immediately filter `train.csv` to those exact `567,000` IDs, and immediately delete the unfiltered dataframe (`del raw_train`).
- No holdout evaluation logic is included in routine development kernels; holdout evaluation is reserved for a single authorized Phase 10 command.

---

## 4. Leakage Prevention Rules for All Future Phases (Phases 3–11)
- Fit all learned preprocessing (scalers, imputers, quantile bins, group stats) inside each outer training fold only.
- Cross-fit all supervised encoders (target encoding, likelihood ratios) using **inner cross-fitting** on outer training rows, then fit a fresh encoder on all outer training rows to transform validation/test.
- Never select hyperparameters, features, or ensemble weights using holdout labels.
