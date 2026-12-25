# Production Δrank correction head on frozen Meltra — v2 fix

**Date:** 2026-12-07/08 · **CPU-only, no GPU, no Meltra retraining**
**Scripts:** `results/full/deltarank_head_train.py` (+ `..._verify.py`),
`scripts/93_dump_train_predictions.py` (train pred dump)
**Numbers:** `results/full/deltarank_head_20261207.json`
**Heads:** `results/full/deltarank_head_{450,413,379}.pkl`
**Model:** `sklearn` 1.9.1 `HistGradientBoostingRegressor`
(max_iter=500, lr=0.1, 31 leaves, min_samples_leaf=20),
from `~/workspace/tools/esm-venv`.

## 0. What this is

The probe (`thermal_reranking_probe_20261207.md`) showed a
gradient-boosting head predicting per-residue signed Δrank (320K→450K)
from Meltra's own predictions beats Meltra's own 450K prediction on
held-out domains — but it was trained on only 423 test-529 domains.
This is the **production** head: same method, same realistic
(no-true320) features, trained on the **4,319 training domains** and
evaluated on **test-529 (n=529, never trained on)**. One head per
target temp (450/413/379K). Frozen `best_val.pt` untouched
(MD5 `6cb1ca062df86fc62a9314e5576486ad`, verified before and after).

**Design rule (probe, not violated):** the head is trained on
Meltra's own predictions, not on truth. No true-320K RMSF in any
feature. Target = TRUE signed Δrank (320K→T) per residue, recomputed
from mdCATH true RMSF. Correction: score = rank_frac(Meltra pred320)
+ predicted signed Δrank.

## 1. Headline: test-529 downstream (n=529, median Spearman vs true T)

| Target | Meltra pred320 | Meltra predT | Oracle true320 | **Corrected (head)** |
|---|---|---|---|---|
| 450K | 0.4851 (mean 0.4222) | 0.4850 (mean 0.4537) | 0.5603 (mean 0.4979) | **0.6747 (mean 0.6408)** |
| 413K | 0.7099 (mean 0.6134) | 0.6778 (mean 0.6060) | 0.8075 (mean 0.7182) | **0.7285 (mean 0.6715)** |
| 379K | 0.7697 (mean 0.7052) | 0.7507 (mean 0.6925) | 0.8992 (mean 0.8484) | **0.7733 (mean 0.7155)** |

Paired gains of the correction (median, n=529):

| Target | vs pred320 | vs Meltra predT |
|---|---|---|
| 450K | **+0.1362** (mean +0.2186, 81.1% improve, p=1.95e-55) | **+0.1428** (mean +0.1871, 81.1%, p=1.92e-54) |
| 413K | +0.0184 (mean +0.0580, 69.4%, p=7.99e-25) | +0.0377 (mean +0.0655, 79.6%, p=1.67e-47) |
| 379K | +0.0031 (mean +0.0102, 56.5%, p=3.72e-05) | +0.0159 (mean +0.0230, 76.6%, p=3.86e-40) |

**Reading:** at 450K the head is a large, robust win — it lifts
Meltra's ranking from 0.4850 (below the true320 oracle 0.5603) to
0.6747 (well above it), on all 529 test domains. The gain shrinks at
lower temps because there is less headroom to capture (less
re-ranking happens at 379K/413K), but the head still beats Meltra's
own predT at every temp, and every paired gain is highly significant.
Sanity: base pred320/predT medians reproduce the known values exactly
(TEST B 0.4851/0.4850 at 450K; F18 test-529 medians 0.7507 at 379K,
0.6778 at 413K).

## 2. Inner validation (500 held-out TRAIN domains, seed 0)

Signed-Δrank head, trained on 3,819 train domains, evaluated on the
500 held-out train domains (68,856 residues):

| Target | R² train | R² val | Spearman train | Spearman val |
|---|---|---|---|---|
| 450K | 0.3844 | **0.3036** | 0.5540 | **0.4898** |
| 413K | 0.2553 | **0.1664** | 0.4287 | **0.3503** |
| 379K | 0.1802 | **0.0752** | 0.3478 | **0.2361** |

The 450K inner-val R² (0.3036) beats the probe's held-out R² (0.2437),
as expected from 10× more training data. R² falls with temperature
because the re-ranking signal itself shrinks (median per-domain mean
|Δrank|: train 0.2001 at 450K, 0.1321 at 413K, 0.0877 at 379K).

## 3. Comparison vs the probe (held-out, n=106/split)

| | Probe (423 train domains) | Production (4,319 train domains) |
|---|---|---|
| 450K corrected median | 0.6679 / 0.6344 (two splits) | **0.6747** (full test-529, n=529) |
| 450K paired gain vs pred320 | +0.0856 / +0.1109 | **+0.1362** |
| 450K inner/held-out R² | 0.2437 | **0.3036** (inner-val) |

The production head beats the probe on every comparable number, as
the probe predicted ("these numbers are a lower bound"). The probe's
numbers were computed on 106 held-out test domains; the production
numbers on all 529 test domains, a harder and larger evaluation.

## 4. Transfer test: 450K head correcting 379K/413K (n=529)

| Target | Per-temp head | 450K head transferred | Meltra predT |
|---|---|---|---|
| 413K | 0.7285 | 0.7128 (gain vs pred413 +0.0264, p=1.28e-18) | 0.6778 |
| 379K | 0.7733 | 0.7503 (gain vs pred320 −0.0129, p=1.06e-07) | 0.7507 |

The 450K head **partially transfers** to 413K (still beats pred413,
but worse than the per-temp head) and **does not transfer** to 379K
(it makes the ranking significantly *worse* than pred320, and is no
better than pred379, p=0.717). **Per-temp heads are required** — one
head per target temperature, not a single 450K head.

## 5. Method

1. **Train pred dump (script 93).** No train pred dump existed, so
   Meltra inference was run on all 4,319 training domains with the
   frozen checkpoint (CPU-only). Script 93 is script 71 with a
   `--split` option; identical dump format (same keys, units,
   triu_order), plus a lightweight verify against the extracted true
   RMSF. Result: 4,319/4,319 dumped, 0 failed, verify PASS
   (train-set mean Spearman 0.8069/0.7919/0.7556/0.6807/0.5253,
   MAE 0.7331/0.8971/1.2333/1.9207/2.7908 Å at 320–450K — higher
   than test, as expected: the model trained on these domains).
2. **Lean loader (the fix that made the dump feasible).**
   `idea3.data.load_domain` calls `npz_member()` twice per domain
   (aniso320/dccm320 aux targets), each a sequential scan of the
   12 GB BackFlip tarball: measured 33 s for one `tar -xOf`,
   `load_domain` 50.8 s (12asA00) / 28.3 s (153lA00) — the full dump
   would have taken ~30 h. Script 93 uses `_load_domain_lean`,
   which replicates `load_domain` lines 194–213 verbatim (same PDB
   parsing, frames, sequence mapping) and skips the aux blocks the
   dump never uses. **Equivalence check:** (seq_idx, R, t) are
   bit-identical to `load_domain`'s on both checked domains, while
   the lean loader takes 0.04 s / 0.02 s. Dump rate after the fix:
   ~0.5–0.8 s/domain; full dump ~35 min + a resume.
   The first dump process was killed externally mid-run (no error in
   the log, 0 FAILED); the script's resume skipped the 1,238 valid
   dumps and finished the remaining 3,081.
3. **Features/targets.** `deltarank_head_train.py` generalises the
   probe's `build_domain_features` to a target-temp index (t_idx);
   71 features, realistic set = 67 (drops true320, win_true320,
   dom_mean_true320, dom_median_true320). Two target-temp features
   renamed vs the probe: pred450 → predT, dom_mean_pred450 →
   dom_mean_predT (same values at 450K). CATH class from
   `data/mdcath/cath_superfamily_map.json` (agrees with the probe's
   test-529 rows file 529/529). Targets recomputed from raw true
   RMSF (median per-domain mean |Δrank|: train 0.2001 / test 0.2131
   at 450K — matches the diagnostic's 0.2131 on test).
4. **Pipeline validation (before production).** `--mode validate`
   reproduced the probe's realistic seed-0 downstream test
   bit-for-bit on test-529: signed R² test 0.2437, Spearman 0.4591,
   corrected median 0.6679, paired gain +0.0856, p=2.6e-11 — every
   number exact. Only then was the production run launched.
5. **Training.** Per temp: inner-val head on 3,819 train domains
   (500 held out, seed 0) for the overfitting check, then the final
   head on all 4,319 train domains (612,793 residues). Same
   HistGradientBoosting hyperparams as the probe.
6. **Independent verification.** `deltarank_head_verify.py`
   re-derives all test-529 downstream numbers from the saved test
   predictions + test dump + true RMSF with a different code path:
   **21/21 checks MATCH exactly** (corrected/base/oracle medians and
   means, both paired gains, per temp), plus frac-positive and
   p-values. The transfer test was re-derived the same way (load the
   450K pickle, apply to 413K/379K test features): **both MATCH**.

## 6. What this does NOT do (caveats)

- The head corrects the **ranking** only. It does not change Meltra's
  predicted RMSF magnitudes (MAE) — those are Meltra's own, unchanged.
- 58% of signed-Δrank variance (probe) remains unexplained; the head
  captures the structured, visible part of the signal. New inputs
  (rotamers, H-bond networks, multi-conformer) are still the path to
  the residual.
- The head is a post-hoc correction on frozen Meltra, not a new
  Meltra. Its 450K gain (+0.1362 median) is real and large, but the
  corrected ranking (0.6747) is still far from the oracle-correction
  ceiling (0.857 in the probe) — there is headroom left.
- Per-domain headroom-capture ratios are noise-dominated; do not quote
  a single % (same caveat as the probe). The paired gain is the robust
  headline.
- Downstream evaluation is test-529 only (n=529), at 379/413/450K.
  The 348K temp was not given a head (headroom there is small and the
  probe covered 450K only); a 348K head is a one-line extension if
  wanted.
- The train dump (128 MB) and the three heads are new files; nothing
  existing was modified. `best_val.pt`, the multi-temp aSAMt run, and
  Seed 3 were untouched.

## 7. Files

- `results/full/deltarank_head_450.pkl` — MD5 `a333b5dbbc133ad12eec889fd8938084` (1.8 MB)
- `results/full/deltarank_head_413.pkl` — MD5 `c772cb3e9129028dc3852d8e4d902523`
- `results/full/deltarank_head_379.pkl` — MD5 `535d3aa33ac816c9f992c6f64b362d5b`
- `results/full/deltarank_head_features.json` — MD5 `10e7793609da90f3d90b594fb0564f74` (67 realistic features)
- `results/full/deltarank_head_20261207.json` — MD5 `dea2be2b859f77f5caa9d8374f524122`
- `results/full/deltarank_head_validate_20261207.json` — MD5 `06eccb55395ed9e9413241b1af9f349c`
- `results/full/deltarank_head_verify.py` — MD5 `c7e0d82732192bc2eeab9d1bdbbc5066`
- `results/full/deltarank_head_train.py` — MD5 `ce265beb7d9e7fdd175a1f445bf1e314`
- `results/full/deltarank_head_{450,413,379}_test_pred.npz` — MD5 `f23cdf8651abc938b6c307cf05371c55` / `ed31068b210d6abd55a0173689b190d9` / `2167c36b9ddcc002c91b7fd03b80eba3`
- `scripts/93_dump_train_predictions.py` — MD5 `62a9e760c62b3712e220fd3ee2a869d9`
- `results/full/model/train_pred_dump/` — 4,319 .npz (128 MB), MANIFEST MD5 `de848b512d42de94719000df4839994e`
- `results/full/model/train_pred_dump.log` — MD5 `b3d09604c8959536d8924a6952c83e06`
- `results/full/deltarank_head_production.log` — MD5 `602493e3c9c242f3e2c89817a1744fcf`
- `best_val.pt` — MD5 `6cb1ca062df86fc62a9314e5576486ad` (unchanged, verified before and after)
