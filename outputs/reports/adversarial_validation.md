# Phase 2 Adversarial Validation Report — Development vs. Kaggle Test

**Run ID:** `phase2_adversarial_validation_001` | **Git Commit:** `0ae479a5cd6a850b50631323daee1f2c92608f20`  
**Split Checksum:** `DBCF04AEF5036E21AF6466EA11FD2BDFB32F0FFA52666EF2A96D0E48B8D71F1A`  
**Environment:** Kaggle CPU (`Python 3.13.18`, `lightgbm 4.6.0`, `scikit-learn 1.6.1`, `4` cores, `31.35 GB` RAM, `101.29s` runtime, `650.9 MB` peak RSS, `0.00h` GPU/TPU)  
**Machine-Readable Output:** [adversarial_validation.json](adversarial_validation.json)

---

## 1. Setup & Leakage Verification
- **Samples:** `567,000` frozen development rows (membership label `0`) + `270,000` Kaggle test rows (membership label `1`) = **`837,000` total rows**.
- **Excluded Columns/Rows:** `id`, `Heart Disease` (`target_column_loaded: false`), all `63,000` holdout rows (`holdout_rows_included: 0`), fold numbers, and row-order metadata.
- **Model & CV:** 5-fold `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` using `LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.8, colsample_bytree=0.8, n_jobs=4)`.

---

## 2. Results

| Metric | Measured Value |
|---|---|
| **Fold 0 AUROC** | `0.499579` |
| **Fold 1 AUROC** | `0.503331` |
| **Fold 2 AUROC** | `0.502827` |
| **Fold 3 AUROC** | `0.501734` |
| **Fold 4 AUROC** | `0.500885` |
| **Mean Fold AUROC (± SD)** | **`0.501671` (± `0.001507`)** |
| **Pooled OOF AUROC** | **`0.501653`** |
| **95% Bootstrap CI (200 resamples)** | **`[0.500582, 0.502862]`** |

### Top Features by Mean Gain (Noise-Level Discrimination)
1. `Cholesterol` (`mean_gain=8930.87`, `mean_split=1750.6`)
2. `Max HR` (`mean_gain=7908.38`, `mean_split=1545.4`)
3. `Age` (`mean_gain=6857.76`, `mean_split=1367.0`)
4. `BP` (`mean_gain=5896.35`, `mean_split=1183.6`)
5. `ST depression` (`mean_gain=5814.41`, `mean_split=1155.8`)

---

## 3. Interpretation & Methodological Decision
- **Statistical vs. Practical Significance:** A pooled OOF AUROC of `0.501653` is only `0.0017` above a coin flip (`0.5000`). Because `N = 837,000` is very large, the 95% bootstrap interval (`[0.5006, 0.5029]`) is narrow enough to sit slightly above `0.5000`, yet the magnitude of discrimination is practically negligible. The highest-gain features are simply the 5 highest-cardinality numeric predictors (which trees naturally split on most frequently when fitting near-noise).
- **Bootstrap Limitation Note:** The 95% confidence interval (`[0.500582, 0.502862]`) was computed via unstratified resampling over pooled OOF predictions (`200` resamples); it is conditional on the fixed OOF predictions and does not capture model-training variance or fold-level dependence (the fold SD of `0.001507` provides complementary fold-to-fold variability).
- **Critical Limitation:** An adversarial AUROC near `0.50` suggests negligible detectable **covariate shift** in predictor distributions $P(X)$, **but does not prove the absence of conditional/concept shift** $P(Y \mid X)$ or subtle unmodeled shifts.
- **Action Taken:** Retain all 13 predictors, apply no sample reweighting, and keep the frozen validation design unchanged.
