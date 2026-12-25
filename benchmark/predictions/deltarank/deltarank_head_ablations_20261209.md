# Δrank-head ablations: population prior or network signal? — 450K verdicts

**Date:** 2026-12-09 (run 00:36–01:43 EET) · **CPU-only, no GPU, no Meltra retraining**
**Scripts:** `results/full/deltarank_head_ablations_train.py` (+ `..._sanity.py`, `..._calibrate.py`)
**Numbers:** `results/full/deltarank_head_ablations_20261209.json`
**Heads:** `results/full/deltarank_head_ablation{A,B}_450.pkl`
**Production reference:** `results/full/deltarank_head_20261207.md` / `.json`
**Model:** `sklearn` 1.9.1 `HistGradientBoostingRegressor`
(max_iter=500, lr=0.1, 31 leaves, min_samples_leaf=20, seed 0) — identical
to the production head. Frozen `best_val.pt` untouched
(MD5 `6cb1ca062df86fc62a9314e5576486ad`, verified before and after).

## 0. The question

Meltra is near-separable, so a head on its outputs may only learn a
**population prior** ("residues with baseline flexibility/rank x rise
in rank by y at 450K"), not domain-specific re-ranking. Two ablations
decide it, same train/test split (4,319 train / test-529), same
hyperparams, identical downstream code path
(`deltarank_head_train.downstream_eval`, score =
rank_frac(pred320) + predicted signed Δrank, per domain).

## 1. Verdicts (450K, test-529, n=529)

| | Corrected median (mean) | Paired gain vs pred320, median (p) | Capture (corr − oracle)/0.3901 |
|---|---|---|---|
| Production head (67 realistic feats) | **0.6747 (0.6408)** | **+0.1362 (1.95e-55)** | **29.3%** |
| **Ablation A — rank-only prior** | 0.4856 (0.4222) | 0.0000 (p=0.163, ns) | −19.2% |
| **Ablation B — truth-320K, full 71 feats** | 0.5626 (0.5292) | +0.0446 (9.62e-11) | +0.6% |
| Baselines: Meltra pred320 0.4851 (0.4222); Meltra pred450 0.4850 (0.4537); oracle true320 0.5603 (0.4979) | | | |

- **Ablation A verdict: PRIOR REJECTED as the (sole) explanation.**
  The rank-only head recovers ~0% of the production head's gain
  (paired median gain 0.0000 vs +0.1362; mean −0.0001; 42.5% of
  domains improve; p=0.163, not significant). It does not even beat
  Meltra's own pred450 (gain vs predT −0.0091, p=0.0101) and sits
  below the true320 oracle (capture −19.2%).
- **Ablation B verdict: NOT A TRUE-320K SHORTCUT — NETWORK SIGNAL.**
  The head WITH the true-320K features does **not** match the
  production head: corrected 0.5626 vs 0.6747, a gap of **+0.1121**
  median in favour of the realistic head. It recovers only ~33% of
  the production gain (+0.0446 of +0.1362) and barely clears the
  oracle (capture +0.6% vs 29.3%). The signal is therefore **not**
  "true baseline flexibility", and it is not a rank prior either.
  What remains is Meltra's own outputs — the production head's edge
  over the truth-feature head must come from Meltra's predicted
  temperature response (predT / pred_delta / pred_ratio / pred_drank)
  and the structural/window features, used in a way that transfers
  across the superfamily split. (Which of those outputs carries it is
  not isolated by this ablation; see §4.)

**Net:** the head is a genuine network-output signal, not a
population prior and not a true-320K shortcut. The reviewer's
"prior" framing should not be used; the §6→§7 unification
("separability ⇒ ~0% capture; the head retrieves signal outside the
separable form") stands, with "signal" now specified as signal in
Meltra's own predicted temperature response, not a rank prior.

## 2. Ablation A — rank-only prior (2 features)

**Features:** `rank_frac_pred320` (per-residue rank fraction of Meltra
pred-320K within its domain) + `temperature` (constant 450 for this
head). No other Meltra outputs, no CATH class, no domain features.

| | A | Production (for reference) |
|---|---|---|
| Inner-val signed-Δrank R² (500 held-out train domains) | 0.0863 | 0.3036 |
| Inner-val Spearman | 0.2735 | 0.4898 |
| Full-fit n_iter (early stopping) | 55 | 500 |
| Test-529 corrected median (mean) | 0.4856 (0.4222) | 0.6747 (0.6408) |
| Paired gain vs pred320, median (mean, frac+, p) | 0.0000 (−0.0001, 42.5%, 0.163) | +0.1362 (+0.2186, 81.1%, 1.95e-55) |

**Why the inner R² is nonzero but the downstream gain is zero.**
The rank→Δrank mapping is real but small (inner-val Spearman 0.27:
high-rank residues do tend to move in a predictable direction).
Downstream it contributes nothing, for a structural reason: the
corrected score is rank_frac(pred320) + f(rank_frac(pred320)) — a
function of rank_frac alone — and Spearman is invariant to monotone
transformations of the score. Only the non-monotone wiggle in f can
re-rank, and it buys nothing (p=0.163). The head stopped early
(n_iter=55): there is nothing more to learn from rank alone.
This is exactly why the reviewer's "prior" intuition is
understandable (the mapping exists) but wrong downstream (it cannot
move the ranking).

## 3. Ablation B — truth-320K head (full 71 features)

**Features:** all 71 — the 67 realistic features **plus**
`true320`, `win_true320`, `dom_mean_true320`,
`dom_median_true320` (the four the realistic set drops). Full sorted
list in the JSON (`T450.ablation_B_truth320_full71.features`).

| | B | Production (for reference) |
|---|---|---|
| Inner-val signed-Δrank R² (500 held-out train domains) | **0.4708** | 0.3036 |
| Inner-val Spearman | **0.6282** | 0.4898 |
| Full-fit n_iter | 500 | 500 |
| Test-529 corrected median (mean) | 0.5626 (0.5292) | **0.6747 (0.6408)** |
| Paired gain vs pred320, median (mean, frac+, p) | +0.0446 (+0.107, 55.6%, 9.62e-11) | +0.1362 (+0.2186, 81.1%, 1.95e-55) |
| Paired gain vs predT, median (p) | +0.0347 (7.71e-09) | +0.1428 (1.92e-54) |
| Capture (corr − oracle)/0.3901 | +0.6% | 29.3% |

**The paradox — and what it means.** B predicts the Δrank target
far better than the production head on held-out *train* domains
(inner-val R² 0.4708 vs 0.3036, Spearman 0.6282 vs 0.4898), yet its
test-529 downstream is far worse (0.5626 vs 0.6747). Two readings,
both paper-relevant:

1. **Shortcut-feature crowding.** The true320 features are the most
   predictive of Δrank on train, so the greedy booster splits on
   them first and crowds out Meltra's own temperature-response
   features (predT/pred_delta/pred_drank) — the features that carry
   the transferable signal. B learns the train-distribution
   true320→Δrank mapping, which does not transfer as well across
   the CATH-superfamily split to test-529.
2. **Calibration mismatch.** B's predicted Δrank is calibrated to
   correct *true320's* ranking, but the downstream score adds it to
   *Meltra pred320's* ranking. The production head's Δrank is
   calibrated to correct Meltra's own ranking, so it applies cleanly.

Either way, the realistic head generalises better than the
oracle-feature head — a strong result for the paper: the head's
value is not borrowed from truth.

## 4. What is still NOT isolated

- Which of Meltra's own outputs carries the transferable signal
  (predT vs pred_delta/pred_ratio/pred_drank vs windows/contacts)?
  A leave-one-group-out ablation would answer it; not run here.
- Whether the B head's shortfall is (1) shortcut crowding, (2)
  calibration mismatch, or both. A decisive test: train B's 71-feature
  head but *drop predT/pred_delta/pred_ratio/pred_drank* — if it
  falls to ~A's level, the temperature-response features are the
  carrier. Not run here.
- 413K/379K ablations: not run (see §5).

## 5. Scope: 413K/379K not run

The job was stopped after the 450K block (01:43 EET, during the
413K train feature load). Reason: HistGB fits on 612,793 residues
take ~15–25 min each on this 1.5-core VM under load (the 450K block
alone took 3,765.7 s); 413K + 379K would have taken ~2 more hours.
The production gains at 413K (+0.0184) and 379K (+0.0031) are tiny,
so there is almost no gain for the ablations to explain there —
450K is the decisive temp, and it is complete. A calibration run
confirmed fits are slow on this box (a 62k-row, 71-col fit takes
minutes); the main job was behaving normally, not stuck.

## 6. Method (identical to production except the feature sets)

- Train pred dump: `results/full/model/train_pred_dump/` (4,319 .npz);
  test pred dump: `results/full/model/test529_pred_dump/` (529 .npz).
  Same splits (`gate3_full/splits_clean.json`), same CATH map.
- Feature builder: `deltarank_head_train.build_domain_features_T`
  (71 features, t_idx=4 for 450K). Ablation A reuses the loader and
  builds its 2 features from `pred320_list` (rankdata per domain +
  constant T). Ablation B keeps all 71 columns.
- Heads: `HistGradientBoostingRegressor(max_iter=500,
  learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=20,
  random_state=0)`. Inner-val: same 500-domain holdout, seed 0, as
  production. Final heads on all 4,319 train domains (612,793
  residues); evaluated on test-529 (62,149 residues) with the
  production `downstream_eval` code path, unmodified.
- Target (both ablations and production): TRUE signed Δrank
  (320K→450K) per residue, recomputed from mdCATH true RMSF.
  Median per-domain mean |Δrank|: train 0.2001, test 0.2131
  (matches production exactly — same loader, same targets).
- Capture denominator: true headroom at 450K, 0.3901 (established
  headroom analysis); capture = (corrected median − oracle median) /
  0.3901. Oracle median at 450K = 0.5603.

## 7. Verification

- **Sanity PASS (before ablations):** the saved production
  `deltarank_head_450.pkl` reloaded and re-evaluated through the
  production loader + `downstream_eval` reproduces corrected median
  **0.6747**, mean 0.6408, paired gain +0.1362, p=1.95e-55 — every
  number exact (`deltarank_head_ablations_sanity.py`).
- Base/oracle medians reproduce production exactly in both
  ablations (pred320 0.4851, pred450 0.4850, oracle 0.5603) — same
  loader, same test set, no leakage.
- `best_val.pt` MD5 `6cb1ca062df86fc62a9314e5576486ad` — unchanged.
  Production files untouched (450 pkl `a333b5db…`, 20261207.json
  `dea2be2b…`, features.json `10e77936…` — MD5s match the production
  report).
- No existing file was modified. New files only (this report, the
  JSON, the two scripts, the two .pkl + two test-pred .npz, the log).

## 8. Files

- `results/full/deltarank_head_ablations_20261209.md` (this report)
- `results/full/deltarank_head_ablations_20261209.json`
- `results/full/deltarank_head_ablations_train.py`
- `results/full/deltarank_head_ablations_sanity.py`
- `results/full/deltarank_head_ablations_calibrate.py` (diagnostic; killed early)
- `results/full/deltarank_head_ablations_20261209.log`
- `results/full/deltarank_head_ablationA_450.pkl` (243 KB) +
  `results/full/deltarank_head_ablationA_450_test_pred.npz`
- `results/full/deltarank_head_ablationB_450.pkl` (1.9 MB) +
  `results/full/deltarank_head_ablationB_450_test_pred.npz`
