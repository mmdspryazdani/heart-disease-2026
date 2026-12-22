# Phase 10 Holdout Evaluation Report

- **Run ID:** `phase10_holdout_eval_retry_001`
- **Mode:** `real_holdout_once`
- **Completed (UTC):** `2026-12-22T18:18:38+00:00`
- **Git Commit:** `0b049f651c3dcbf8347f7d855d8960af9f46cc6c` (dirty=False)
- **Frozen Recipe SHA-256:** `AB74436CFD2F6E3BE8947D4DFADFF173FF90CEABBA309375F673C04C4065A721`
- **Authorization Ref:** `DEC-027` (approved by `owner` at `2026-12-22 11:58 America/Chicago`)
- **Holdout Rows:** `63000` (zero overlap with `567000` dev rows)

## Primary Comparison (Same ID-Sorted Holdout Rows)

| Model | Space | Holdout AUROC | LogLoss | Brier | ECE (10-bin) |
|---|---|---:|---:|---:|---:|
| `catboost_f05` (comparator) | probability | 0.95561021 | 0.26705615 | 0.08065221 | 0.00321601 |
| `e3_rank_cb_lgbm_lr_w70` (frozen E3) | rank (AUROC-only) | 0.95560105 | N/A | N/A | N/A |

- **Delta AUROC (E3 - CatBoost):** `-0.00000917`
- **Paired Bootstrap 95% CI (B=500, seed=42):** `[-0.00003310, +0.00001218]`

## Caveats

- E3 rank scores are **AUROC-only**, not calibrated probabilities.
- Holdout evaluation is **one-time only**; do not tune or retry based on these results.
- Runtime package drift vs remote Phase 5B/7 training env: `7` package(s).
