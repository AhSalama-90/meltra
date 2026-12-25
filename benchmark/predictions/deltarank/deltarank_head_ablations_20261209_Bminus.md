# Δrank-head ablation B-minus — which Meltra output carries the signal? (450K, test-529)

**Date:** 2026-12-09. **Runtime:** 558.7 s (feature load ~6 min + 2 HistGB fits).
**Checkpoint:** `best_val.pt` MD5 verified `6cb1ca062df86fc62a9314e5576486ad` before training.

## Question

Production head: corrected median **0.6747**, paired gain **+0.1362**, capture **29.3%**.
Ablation A (rank-only prior): 0.4856 / 0.0000 / −19.2% — rejected.
Ablation B (truth-320K head, full 71 features): 0.5626 / +0.0446 / +0.6% — only
~33% of the production gain, so the signal is in Meltra's own outputs, not true
baseline flexibility. Open question: **which** Meltra outputs carry it?

## Design

B-minus = B's 71-feature HistGB head, minus **every** feature derived from Meltra's
own predicted temperature response (pred[450K] vs pred[320K]) — 7 features, 64 kept:

| Dropped | What it is |
|---|---|
| `predT` | Meltra predicted RMSF at 450K |
| `pred_delta` | predT − pred320 |
| `pred_ratio` | predT / pred320 |
| `pred_drank` | rank_frac(predT) − rank_frac(pred320) |
| `pred_abs_drank` | \|pred_drank\| — same signal unsigned |
| `dom_mean_predT` | domain mean of predT |
| `dom_mean_pred_delta` | domain mean of pred_delta |

The task named the first four. The last three are the **same signal in different
form** and were removed as well: keeping `pred_abs_drank` or the domain-mean
aggregates would leave the very channel under test inside the model and break the
decision rule. Kept: everything else from B, **including** the true-320K features
(`true320`, `win_true320`, `dom_mean_true320`, `dom_median_true320`) and pred320 /
`win_pred320` / `dom_mean_pred320` — so B vs B-minus isolates the
temperature-response contribution only.

Protocol identical to A/B: train on the same 4,319 train domains, test-529 at 450K
only, HistGB (max_iter=500, lr=0.1, 31 leaves, min_samples_leaf=20, seed 0),
same 500-domain inner holdout (seed 0), same `downstream_eval`. Reference
constants: oracle 0.5603, headroom 0.3901, base pred320 median 0.4851.

## Headline results (450K, test-529, n=529)

| Head | Features | Corrected median | Paired gain vs pred320 | Capture |
|---|---|---|---|---|
| Production | 67 (realistic) | 0.6747 | +0.1362 (p=1.95e-55) | +29.3% |
| A (rank-only prior) | 2 | 0.4856 | 0.0000 (p=0.163, n.s.) | −19.2% |
| B (truth-320K, full 71) | 71 | 0.5626 | +0.0446 (p=9.62e-11) | +0.6% |
| **B-minus** | **64** | **0.553** | **+0.0282 (p=6.36e-09)** | **−1.9%** |

B-minus detail: corrected mean 0.5203; paired gain mean +0.0981, frac positive
0.5369; gain vs predT median +0.0288 (p=3.85e-07). Inner val (500-domain holdout):
signed-Δrank R² train 0.5219 / val 0.4605, Spearman train 0.6644 / val 0.6201
(B: R² val 0.4708, Spearman val 0.6282 — barely moved). Full fit n_iter = 500.

## Interpretation — the temperature-response features are NOT the carrier

B-minus stays near B and far above A:

- Corrected median cost of removing **all 7** temperature-response features:
  0.5626 → 0.553, only **−0.0096**.
- Paired gain cost: +0.0446 → +0.0282, only **−0.0164**. B-minus retains **63%**
  of B's paired gain (0.0282/0.0446) and 21% of production's (+0.0282/+0.1362).
- Capture: (0.553 − 0.5603)/0.3901 = **−1.9%** (B: +0.6%) — still essentially at
  the oracle, not below it the way A is (−19.2%).

Per the pre-stated decision rule (fall to ~A ⇒ temp-response features are the
carrier; stay near B ⇒ carrier is elsewhere), the verdict is: **the carrier is
elsewhere — in the remaining 64 features: structural features, pred320 (and its
window/domain aggregates), and/or the true-320K features that B and B-minus
share.** Meltra's predicted temperature response contributes almost nothing to
what B captures.

Two refinements for the paper:

1. **"Elsewhere" includes the true-320K features.** B-minus keeps `true320` /
   `win_true320` / `dom_mean_true320` / `dom_median_true320`, so part of the
   surviving 0.553 could ride on true baseline flexibility rather than on
   Meltra's outputs. The task's shorthand ("structural features / pred320
   itself") is incomplete without this.
2. **B-minus tests B's dependence, not production's directly.** B ≠ production:
   B has the 4 true-320K features production lacks, and B (0.5626) sits 0.1121
   below production (0.6747) *despite* having them — consistent with the
   true-320K features crowding out the signal on test-529 (B fits train Δrank
   better than production, inner-val R² 0.4708 vs 0.3036, yet generalises worse).
   Since B has the temp-response features and still only reaches 0.5626, they
   cannot explain production's 0.6747 either. The direct test of production's
   own dependence would be a 60-feature ablation (realistic 67 minus the same 7)
   — not run here.

## Verification (independent re-derivation)

- Capture arithmetic from the JSON's own numbers: (0.553−0.5603)/0.3901 = −0.0187 ✓
- Saved `.pkl`: 64 features, **none** of the 7 dropped present; true-320K features
  present; n_iter 500 ✓
- Saved `.npz` (62,149 residues, 529 domains) re-run through a fresh feature load
  + `downstream_eval`: corrected median **0.553**, mean 0.5203, paired gain **0.0282**,
  p=6.36e-09, oracle 0.5603, base pred320 0.4851 — reproduces exactly ✓
- No existing file modified.

## Files

- `results/full/deltarank_head_ablations_20261209_Bminus.md` (this file)
- `results/full/deltarank_head_ablations_20261209_Bminus.json`
- `results/full/deltarank_head_ablations_Bminus_train.py` (new driver; reuses
  `deltarank_head_ablations_train.run_ablation` and `deltarank_head_train`)
- `results/full/deltarank_head_ablationBminus_450.pkl`
- `results/full/deltarank_head_ablationBminus_450_test_pred.npz`
- `results/full/deltarank_head_ablations_Bminus_20261209.log`
