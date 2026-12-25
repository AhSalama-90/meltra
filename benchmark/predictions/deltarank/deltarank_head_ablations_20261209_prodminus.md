# Δrank-head ablation PROD-MINUS (450K, test-529) — final direct test

**Date:** 2026-12-09. **Author:** subagent run (parent: Meltra main agent).
**Question:** does the PRODUCTION head's 0.6747 depend on its own
temperature-response features? B-minus (0.553) tested B's dependence,
not production's — B carries 4 true-320K features production lacks and
still only reaches 0.5626. This run removes the same 7
temperature-response features from the production realistic set itself.

## Method

- **PROD-MINUS = production 67-feature realistic set minus 7
  temperature-response features = 60 features.**
  Dropped (11 total): the 4 true-320K features production already drops
  (`true320`, `win_true320`, `dom_mean_true320`, `dom_median_true320`)
  plus `predT`, `pred_delta`, `pred_ratio`, `pred_drank`,
  `pred_abs_drank` (= |pred_drank|), `dom_mean_predT`,
  `dom_mean_pred_delta` (domain aggregates of predT / pred_delta).
  Kept set verified by set difference = production 67 minus the 7
  temp-response features.
- Same protocol as production and A/B/B-minus: train on 4,319 train
  domains, test-529, 450K only, HistGradientBoosting
  (max_iter=500, lr=0.1, 31 leaves, min_samples_leaf=20, seed 0),
  same 500-domain inner holdout (seed 0), same `downstream_eval`.
- Frozen checkpoint: `best_val.pt` MD5 verified
  `6cb1ca062df86fc62a9314e5576486ad` before training.
- Reference constants: oracle (true-320K vs true-450K median) 0.5603,
  headroom 0.3901, base pred320 median 0.4851, pred450 median 0.4850.
- Driver: `deltarank_head_ablations_prodminus_train.py` (adapted from
  the B-minus driver). Elapsed 671.6 s. No existing file modified.
- **Recovery note:** the first launch died at ~3,000/4,319 train
  domains (176 s in) when the runtime restarted; no output files
  existed, so the run was relaunched cleanly from the same script.
  Deterministic and idempotent — no partial outputs were reused.

## Results (450K, test-529, n=529)

| Head | Features | Corrected median | Corrected mean | Paired gain vs pred320 (median) | Wilcoxon p | Capture |
|---|---|---|---|---|---|---|
| **Production** | 67 | **0.6747** | 0.6408 | **+0.1362** | 1.95e-55 | **29.3%** |
| **PROD-MINUS** | **60** | **0.6641** | 0.6327 | **+0.1302** | 1.03e-53 | **26.6%** |
| B (truth-320K) | 71 | 0.5626 | — | +0.0446 | — | +0.6% |
| B-minus | 64 | 0.553 | — | +0.0282 | — | −1.9% |
| A (rank-only prior) | 2 | 0.4856 | — | 0.0000 | — | −19.2% |
| Oracle (true-320K) | — | 0.5603 | 0.4979 | — | — | 0% by def. |
| Base pred320 | — | 0.4851 | — | — | — | — |

Prod-minus detail: paired gain mean +0.2105, frac positive 0.7996
(423/529 domains improve); capture numerator 0.6641 − 0.5603 = 0.1038
over headroom 0.3901. Inner val (3,819 train / 500 val domains,
68,856 val residues): signed-Δrank R² train 0.3577 / val 0.2920,
Spearman train 0.534 / val 0.480. Full fit used all 500 iterations.

## Interpretation — the temp-response channel is definitively NOT the carrier

Removing the 7 temperature-response features from the production head
costs almost nothing:

- Corrected median: 0.6747 → 0.6641 (drop **0.0106**)
- Paired gain: +0.1362 → +0.1302 (**95.6% retained**)
- Capture: 29.3% → 26.6% (**90.8% retained**)

The temp-response channel accounts for only ~0.011 of median Spearman
and ~9% of capture. The carrier of the production head's gain is the
**structural features / pred320 itself** (CATH, per-residue pred320
and its window/domain aggregates, pred450-side structural features —
everything that survives the drop). Combined with B-minus (removing
the same features from B cost 0.5626 → 0.553, i.e. nothing), the
inference now holds in BOTH directions: the temperature-response
features carry the gain in neither head.

Prod-minus (0.6641) still beats the oracle (0.5603) by 0.1038 median
and sits far above B (0.5626), B-minus (0.553) and A (0.4856) — the
production head's advantage over the truth-320K head is not a
temperature-response artifact either.

## What this closes

The ablation series is now complete and decisive at 450K:

- A (rank-only prior): rejected — 0.4856, no gain.
- B (truth-320K, full 71): only 0.5626 — the signal is in Meltra's own
  outputs, not true baseline flexibility.
- B-minus: temp-response features are not B's carrier.
- **Prod-minus: temp-response features are not production's carrier
  either (95.6% of gain retained without them).**

The remaining carrier is the structural / pred320 feature block. The
head's 29.3% capture at 450K is a real, retrievable signal from
Meltra's own outputs — and it does not come from the model "knowing"
its own predicted temperature response.

## Files

- `results/full/deltarank_head_ablations_20261209_prodminus.json` (this
  run's numbers + full downstream + inner-val)
- `results/full/deltarank_head_ablationProdminus_450.pkl` (fitted head,
  60 features listed inside)
- `results/full/deltarank_head_ablationProdminus_450_test_pred.npz`
  (test-529 predicted signed Δrank)
- `results/full/deltarank_head_ablations_prodminus_train.py` (driver)
- `results/full/deltarank_head_ablations_20261209_prodminus.md` (this file)

No existing files were modified.
