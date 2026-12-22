# Phase 2 Development-Only Target-Dependent EDA — Kaggle Heart Disease 2026

**Run ID:** `phase2_development_eda_001` | **Git Commit:** `0ae479a5cd6a850b50631323daee1f2c92608f20`  
**Partition:** Frozen Development Partition ONLY (`n = 567,000`, `holdout_rows_included = 0`, `dev_ids_sha256 = AA7EF200...0B7B`)  
**Environment:** Kaggle CPU (`Python 3.13.18`, `4` cores, `31.35 GB` RAM, `4.54s` runtime, `399.52 MB` peak RSS, `0.00h` GPU/TPU)  
**Machine-Readable Output:** [development_eda.json](development_eda.json)

> [!CAUTION]
> **Scientific & Clinical Interpretation Boundaries:**
> 1. All associations below come from a **synthetic competition dataset**, not a prospective clinical cohort. Do **not** interpret them as causal or generalizable clinical rules.
> 2. These full-development exploratory summaries are for scientific understanding **only**—never use them as precomputed target-encoded features. All future supervised encodings (Phase 5) must be **nested cross-fitted** strictly inside outer training folds.
> 3. Exploratory comparisons across many strata carry multiple-testing risk; always consider group sample sizes (`n`) and 95% Wilson confidence intervals.

---

## 1. Categorical & Discrete Predictors (with 95% Wilson CIs)

| Feature | Level | `n` (Dev) | Presence Rate | 95% Wilson CI | Notes |
|---|---|---:|---:|---|---|
| **Sex** | `0` / `1` | `161,681` / `405,319` | `17.85%` / `55.60%` | `[17.66, 18.04]` / `[55.45, 55.75]` | Strong separation (`+37.8 pp`) |
| **Chest pain type** | `1` / `2` / `3` / `4` | `25.8k` / `67.4k` / `177.5k` / `296.4k` | `10.72%` / `16.12%` / `19.06%` / **`69.76%`** | `[69.60, 69.93]` (level `4`) | Level `4` dominates positive rate (inherited dataset coding) |
| **FBS over 120** | `0` / `1` | `521,602` / `45,398` | `44.35%` / `50.41%` | `[44.21, 44.48]` / `[49.95, 50.87]` | Modest univariate effect (`+6.1 pp`) |
| **EKG results** | `0` / `1` / `2` | `288.3k` / **`1,198`** / `277.5k` | `34.14%` / `35.31%` / `55.98%` | `[32.65, 38.06]` (rare `1`) | **Rare level (`1`, `0.21%`)**: wide CI overlaps level `0` |
| **Exercise angina** | `0` / `1` | `411,712` / `155,288` | `31.33%` / **`80.63%`** | `[31.19, 31.48]` / `[80.43, 80.82]` | Very strong predictor (`+49.3 pp`) |
| **Slope of ST** | `1` / `2` / `3` | `322.6k` / `230.4k` / `14.0k` | `26.22%` / `69.22%` / `72.37%` | `[71.63, 73.11]` (level `3`) | Big jump from `1 -> 2`; smaller `2 -> 3` |
| **Vessels fluro** | `0` / `1` / `2` / `3` | `401.3k` / `96.2k` / `49.0k` / `20.6k` | `30.31%` / `72.93%` / `89.72%` / **`90.03%`** | `[89.62, 90.44]` (level `3`) | Steep rise `0 -> 2`, then plateau `2 -> 3` |
| **Thallium** | `3` / `6` / `7` | `335.1k` / **`9,839`** / `222.1k` | `19.82%` / `68.73%` / **`81.52%`** | `[67.80, 69.64]` (level `6`) | Strongest single categorical separation (`+61.7 pp`) |

---

## 2. Numeric Predictors, Nonlinearity & Exact-Value Patterns

- **Max HR (Strong inverse monotonic trend):** Drops steadily from **`83.58%`** in `(71, 126]` (`n=73,148`) to **`13.49%`** in `(173, 202]` (`n=56,021`).
- **ST depression (Sharp zero spike + monotonic rise):** Exactly `0.0` (`n=283,417`, `50.0%` of dev) has **`26.94%`** prevalence vs. `>0.0` (`n=283,583`) at **`62.72%`**, rising to **`89.36%`** for `(3.0, 7.0]` (`n=14,445`).
- **Age (Nonlinear plateau/dip at extremes):** Flat around `28.6%–30.4%` for ages `25–45`, rises steeply through `55–70` (`54.15%–57.15%`), then dips slightly in `(70, 80]` (`53.96%`, `n=6,175`).
- **Cholesterol (Moderate nonlinear rise):** Increases from `36.35%` in `(126, 204]` to `52.03%` in `(269, 286]`, then dips slightly to `49.52%` in `(286, 564]`.
- **BP (Flat in quantiles, sharp jumps at exact values):** Across all 8 quantiles, BP prevalence barely moves (`42.86%–46.57%`). However, among the top 10 most frequent exact values, **`BP = 138` (`n=16,663`) has `38.34%` prevalence while `BP = 140` (`n=89,709`) has `48.08%`**—a **`+9.7 pp` jump across 2 mmHg**. *(Hypothesis for Phase 5: exact-value categorical/frequency or cross-fitted target encodings may capture synthetic-data patterns missed by smooth monotonic features.)*

---

## 3. Clinically Motivated Interactions (Zero Small-Sample Cells `n < 100`)

| Interaction | Min Cell Rate (`n`) | Max Cell Rate (`n`) | Key Pattern |
|---|---:|---:|---|
| **`Thallium × Vessels fluro`** | `13.64%` (`3 × 0`, `n=281,093`) | **`96.76%`** (`7 × 3`, `n=14,832`) | Extreme combined risk stratification (`83.1 pp` spread) |
| **`Chest pain × Exercise angina`** | `7.29%` (`1 × 0`, `n=22,705`) | **`90.78%`** (`4 × 1`, `n=116,875`) | Exercise angina elevates prevalence across all 4 chest pain types |
| **`Age group × Max HR group`** | `8.96%` (`n=25,207`) | **`88.28%`** (`n=7,574`) | Low Max HR carries high prevalence across all age strata |
| **`Age group × Sex`** | `9.87%` (`(25,45] × 0`, `n=38,773`) | **`66.50%`** (`(65,80] × 1`, `n=34,347`) | Sex gap persists across every age stratum |
| **`ST zero spike × Slope of ST`** | `20.57%` (`n=217,801`) | **`79.56%`** (`n=10,646`) | Positive ST depression compounds elevated risk of flat/downsloping ST |

---

## 4. Development-Only EDA Plots
- [dev_eda_categorical_rates.png](dev_eda_categorical_rates.png)
- [dev_eda_numeric_nonlinear.png](dev_eda_numeric_nonlinear.png)
- [dev_eda_interactions.png](dev_eda_interactions.png)
