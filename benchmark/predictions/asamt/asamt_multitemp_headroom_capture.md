# aSAMt multi-temperature — headroom capture on the pre-specified n=25 slice

**Date:** 2026-12-09. **Status: COMPLETE and VERIFIED.**
**Verdict first: aSAMt captures ~1% of the 320K→450K thermal headroom — statistically
zero. The field-wide claim stands: neither temperature-conditioned model captures
thermal re-ranking.**

## Delivery verification (0 problems)

- Source: two zips from the Drive folder Ahmed shared (uploaded 2026-12-09 ~04:14–04:15 EET):
  `asamt_320K_all25.zip` (33,409 B, MD5 `a2adc467fb2fb7d8fe5c2437154ba60f`),
  `asamt_450K_all25.zip` (32,886 B, MD5 `24e4134d2b8daf9de44d9c9b2412b47c`).
  Downloaded sizes match Drive exactly.
- Contents: 25 `.npz` at 320K + 25 at 450K = **50/50**. The run that stalled at
  24/50 (320K 11/25, 450K 13/25) is finished.
- Domain set == the pre-specified slice25 exactly
  (`results/full/asamt_stage1/asamt_multitemp_slice25.json`, seed 0, length-stratified);
  per-domain n_res match the slice lengths.
- Every `.npz`: loads, has the 8 expected keys, `domain` matches the filename,
  `temp_K` matches the folder, `n_res == len(rmsf_A)`, all RMSF finite and > 0,
  `n_frames = 250`, `batch_used = 8` for all 50 files.
- Cross-check: the stored `true_median_A` in each `.npz` matches the median of our
  ground-truth replica-mean RMSF to max |diff| 9.98e-07 Å — the Kaggle truth source
  is the same ground truth used here. No mismatched-truth risk.
- Script: `verify_asamt_multitemp.py` → `verify_asamt_multitemp.json` (0 problems).

## Method (identical estimators to Meltra's TEST B)

Per domain at 450K, for each model M in {aSAMt, Meltra}:
`acc_450 = Spearman(M@450K, true@450K)`, `static320 = Spearman(M@320K, true@450K)`,
`oracle = Spearman(true@320K, true@450K)`,
`headroom = sqrt(r5_450) − oracle` (r5 from the 10 pairwise single-replica Spearmans
at 450K, Fisher-z mean, Spearman-Brown) — same code as
`results/full/headroom_379_413_450/headroom_379_413_450.py`.
Truth = replica-mean RMSF from `data/mdcath/extracted/<d>/<d>_RMSF_allT.npz`.
Meltra = frozen Meltra (seed 42) from `results/full/model/test529_pred_dump`
(checkpoint field confirms `best_val.pt`, epoch 19 = epoch 20/30).

Paper capture (shortfall) = (median acc_450 − median oracle) / median headroom.
Paired gain = median(acc_450 − static320). Bootstrap CIs: 2000 resamples, seed 20261209.
Script: `asamt_multitemp_headroom_capture.py` →
`asamt_multitemp_headroom_capture.json` (full precision per-domain values).
Independent verification: `asamt_multitemp_headroom_capture_verify.py` — manual
rank-Spearman (no scipy) on 3 domains × 5 quantities (worst diff 4.9e-07, = JSON
6-decimal rounding), headroom recomputed from raw replicas for 2 domains,
aggregates recomputed from the JSON per-domain values. **All checks passed.**

## Results — aSAMt, n=25 (medians; 95% bootstrap CI in brackets)

| quantity | median | mean |
|---|---|---|
| acc @320K (Spearman vs true 320K) | **0.9272** [0.874, 0.948] | 0.8827 [0.841, 0.920] |
| acc @450K (Spearman vs true 450K) | **0.6976** [0.579, 0.854] | 0.6553 [0.546, 0.753] |
| static320 @450K (aSAMt@320K vs true 450K) | 0.7459 [0.464, 0.810] | 0.6481 |
| oracle @450K (true320 vs true450) | 0.6937 [0.456, 0.763] | 0.5811 |
| headroom @450K, slice | 0.2847 [0.168, 0.530] | 0.3767 |
| MAE @320K (Å) | 0.4544 [0.280, 0.718] | 0.8873 |
| MAE @450K (Å) | 2.1096 [1.448, 2.713] | 2.3198 |

- **Capture (shortfall): +1.4%** with the slice headroom as denominator,
  **+1.0%** with the test-529 headroom (0.3901) as denominator. Both ≈ 0.
- **Paired gain: −0.0026** (−0.9% of slice headroom, −0.7% of 0.3901) — the 450K
  prediction is *worse* than the model's own 320K prediction used at 450K.
  acc450 beats static320 in only **12/25** domains.
- **Wilcoxon acc450 vs oracle: p = 0.474** — aSAMt at 450K is statistically
  indistinguishable from the static-truth baseline (just using true 320K).
- Temperature conditioning *hurts* ranking at 450K for aSAMt on this slice, the
  same pattern Meltra shows.

## Same-25 comparison — Meltra (frozen Meltra, seed 42)

| quantity | Meltra median | aSAMt median |
|---|---|---|
| acc @320K | 0.8071 [0.743, 0.840] | 0.9272 |
| acc @450K | 0.5266 [0.322, 0.648] | 0.6976 |
| static320 @450K | 0.5906 | 0.7459 |
| MAE @320K (Å) | 0.6016 (mean 0.8537) | 0.4544 (mean 0.8873) |
| MAE @450K (Å) | 3.4704 (mean 3.2356) | 2.1096 (mean 2.3198) |
| capture (shortfall), slice denom | −58.7% | **+1.4%** |
| capture (shortfall), 529 denom | −42.8% | **+1.0%** |
| paired gain | −0.0068 | −0.0026 |

Paired tests (Wilcoxon, n=25): acc450 aSAMt vs Meltra median diff **+0.1227, p = 0.059**
(not significant); acc320 median diff +0.1108, **p = 0.0001** (aSAMt wins);
MAE450 median diff −0.714 Å, **p = 0.034** (aSAMt wins on this slice);
MAE320 median diff −0.165 Å, **p = 0.264** (tie — and the mean favours Meltra,
0.8537 vs 0.8873 Å, so the median MAE320 edge is not a win).

## Caveats — read before quoting any number

1. **n = 25, and the slice is length-stratified, NOT headroom-stratified.** The
   slice re-ranks less than test-529 on average: slice oracle median 0.6937 vs
   test-529 0.5603; slice headroom median 0.2847 vs test-529 0.3901 (range on the
   slice 0.0616–0.9454, none ≤ 0). Slice captures are therefore NOT the test-529
   captures. The aSAMt verdict (~0%) is robust to the denominator choice
   (+1.4% vs +1.0%); the Meltra slice numbers (−59%/−43%) are slice-specific and
   must NOT replace the paper's test-529 Meltra capture (~0%, range −33% to +12%
   across seeds/estimators).
2. **Difference-of-medians and per-domain-ratio are NOT reported for aSAMt.**
   Their denominator (median oracle − median static320) is negative here
   (0.6937 − 0.7459): aSAMt's own 320K prediction beats the oracle, so the ratio
   of two negatives (DoM = +0.92) would read as a capture it is not. The
   per-domain ratio has n = 3 after the > 0.02 filter. Shortfall and paired gain
   are the interpretable estimators here.
3. **CIs are wide (n = 25).** acc450 CI [0.579, 0.854]; the capture is a point
   estimate near zero with a wide interval — the claim is "no capture detected",
   not "capture is exactly zero".
4. At 300K (stage-1, n = 49, ATLAS) Meltra won MAE decisively (0.74 vs 1.53 Å);
   on this mdCATH slice aSAMt wins MAE450 (p = 0.034) and MAE320 is a tie.
   Different sets, different temperatures — do not mix the two MAE verdicts.
5. aSAMt is temperature-conditioned; only the *evaluation* temperatures differ.
   Never call it single-temperature.

## What this decides

Per the pre-registered plan in `docs/kaggle_asamt_multitemp_cells.md`: aSAMt also
fails the headroom → **the field-wide claim stands** — no temperature-conditioned
model tested captures the 320K→450K re-ranking — and Nature Methods
Analysis/Resource is in reach. The paper needs one new row: aSAMt multi-temp
(n = 25, acc450 median 0.6976, capture ~+1%, Wilcoxon vs oracle p = 0.474), with
the slice caveat (1) stated. The journal-route call (Nat Commun first vs NM
Analysis) is Ahmed's decision; this result removes the "aSAMt might capture it"
objection to the field-wide framing.

## Files

- `results/full/door1/asamt_multitemp/asamt_320K_all25.zip` (MD5 a2adc467fb2fb7d8fe5c2437154ba60f)
- `results/full/door1/asamt_multitemp/asamt_450K_all25.zip` (MD5 24e4134d2b8daf9de44d9c9b2412b47c)
- `results/full/door1/asamt_multitemp/320K/` + `450K/` (25 `.npz` each, extracted)
- `results/full/door1/asamt_multitemp/verify_asamt_multitemp.py` + `.json`
- `results/full/door1/asamt_multitemp/asamt_multitemp_headroom_capture.py` + `.json`
- `results/full/door1/asamt_multitemp/asamt_multitemp_headroom_capture_verify.py`
- This report: `results/full/door1/asamt_multitemp/asamt_multitemp_headroom_capture.md`
