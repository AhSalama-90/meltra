# Unified benchmark split — Meltra vs BackFlip-2 (n=139) and DynaMode (n=82)

**Date:** 2026-12-05 · **Task 2** · CPU-only VM · New files only, no existing result modified.

## Verdict (300 K, per-protein RMSF Pearson unless stated)

| Set (exact) | Metric (aggregation) | Meltra | Competitor | Difference | Call |
|---|---|---|---|---|---|
| FlexPert test, **n=139** | Pearson, **mean** | **0.8125** [0.788, 0.837] | BackFlip-2 **0.87** | −0.0575 | **BackFlip-2 wins** (one-sample t vs 0.87: t=−4.62, p=8.6e-06; 63/139 Meltra proteins above 0.87) |
| FlexPert test, **n=139** | MAE, **mean** (Å) | **0.8822** [0.772, 1.012] | BackFlip-2 **0.58** | +0.30 Å | **BackFlip-2 wins** (54/139 Meltra proteins below 0.58 Å) |
| FlexPert test, **n=139** | Pearson, median | 0.8584 [0.840, 0.877] | — | — | context only (BackFlip-2 reports mean here) |
| MDGen/AlphaFlow test, **n=82** | Pearson, **median** | **0.8496** [0.808, 0.881] | DynaMode **0.734** | **+0.1156** | **Meltra wins decisively** (65/82 proteins above 0.734; sign test p=9.0e-08) |
| MDGen/AlphaFlow test, **n=82** | Pearson, median | 0.8496 | BackFlip-2 (Tab. 2) **0.89** | −0.0404 | **BackFlip-2 wins** (28/82 Meltra proteins above 0.89; 0.89 sits just above Meltra's median 95% CI) |
| MDGen/AlphaFlow test, **n=82** | MAE, median (Å) | **0.5973** [0.525, 0.688] | BackFlip-2 (Tab. 2) **0.35** | +0.25 Å | **BackFlip-2 wins** (10/82 Meltra proteins below 0.35 Å) |

Brackets are bootstrap 95% CIs (10,000 resamples, seed 20261205). MAE in Ångstrom, model-native
— no ×10 conversion anywhere.

**One-line summary:** on the identical sets, Meltra crushes DynaMode (+0.116 median Pearson,
p=9.0e-08) but loses to BackFlip-2 on both sets — by 0.058 mean Pearson and 0.30 Å mean MAE
on the 139-set, and by 0.040 median Pearson and 0.25 Å median MAE on the 82-set. Meltra's
edge over both competitors is temperature dependence (320–450 K) plus directionality, neither
of which is scored here; at 300 K RMSF alone, BackFlip-2 is ahead.

## Meltra numbers (full detail, 300 K)

| Set | n | Pearson mean | Pearson median | Spearman mean | Spearman median | MAE mean (Å) | MAE median (Å) |
|---|---|---|---|---|---|---|---|
| FlexPert-139 | 139 | 0.8125 | 0.8584 | 0.7715 | 0.8041 | 0.8822 | 0.6351 |
| MDGen/AlphaFlow-82 | 82 | 0.8122 | 0.8496 | 0.7441 | 0.7711 | 0.8422 | 0.5973 |
| Full ATLAS (ref) | 1,938 | 0.8142 | 0.8523 | 0.7689 | 0.7975 | 0.8668 | 0.6123 |
| Strict OOD (ref) | 866 | 0.8293 | 0.8646 | 0.7756 | 0.8021 | 0.9081 | 0.6583 |

Meltra is consistent across sets: the 139- and 82-set means/medians sit within ~0.01 of the
full-ATLAS values. The 139-set is 77/139 (55%) Strict-OOD for Meltra; the 82-set is 38/82 (46%).

## Context on the same exact sets (other published models)

- **82-set, median Pearson** (DynaMode Table 2, verified from primary text this session):
  TEMPO **0.890**, BackFlip-2 (Tab. 2) 0.89, **Meltra 0.8496**, AlphaFlow-MD 0.600,
  MDGen 0.500, Oracle (held-out MD replica) 0.910. Meltra beats AlphaFlow-MD by +0.25 and
  MDGen by +0.35, trails TEMPO by −0.04.
- **139-set, mean Pearson** (BackFlip-2 Table 1 / FlexPert paper): BackFlip-2 0.87,
  BackFlip-1 0.84, FlexPert-3D 0.83, **Meltra 0.8125**, Pegasus 0.75. Meltra trails
  FlexPert-3D by −0.018 and BackFlip-1 by −0.028, beats Pegasus by +0.063.

## How the exact sets were recovered (no guessing, no closest-set fallback needed)

Both exact lists were recovered from the authors' own public repos (cloned 2026-12-05):

1. **FlexPert test, n=139** — `KoubaPetr/Flexpert`, `data/atlas_splits.json`, key `"test"`,
   139 entries (`4cdp.A` format → `4cdp_A`). The repo README states this file reproduces the
   paper's reported results (`predict.py --splits_file data/atlas_splits.json --split test`).
   Train/val/test = 1112/139/139 = 1,390 ATLAS proteins. This is the set of BackFlip-2
   Table 1 (BackFlip-2 repo README: dataset ships "data splits as in FlexPert" with
   `flexpert_test.csv`).
2. **MDGen/AlphaFlow test, n=82** — `HPuntu/DynaMode`, `splits/ATLAS/test_ids.txt`, 82 entries
   (`6o2v_A` format), identical to `splits/ATLAS/atlas_test.csv` in the same repo, and
   **set-identical (82/82) to `bjing2016/mdgen` `splits/atlas_test.csv`** — an independent
   repo, same split lineage. The MDGen paper defines it: "split … into 1265 training,
   39 validation, and 82 test proteins by PDB release date following Jing et al. (2024)"
   (AlphaFlow). `test_ids_no_mdcath.txt` in the DynaMode repo is the same 82 IDs in a
   different order (set-equal, verified). This is the set of DynaMode Table 2 and (per the
   project record) BackFlip-2 Table 2.

The two sets overlap in only **24 proteins** — they are largely different benchmarks and must
not be conflated. All 139 + all 82 IDs matched Meltra rows (0 missing in either set).

## Methods

- Meltra rows: `results/full/model/atlas_eval.jsonl` (script 57 output), 1,938 rows, one per
  ATLAS chain. Checkpoint `best_val.pt` MD5 verified: `6cb1ca062df86fc62a9314e5576486ad`.
- Metrics per protein at 300 K: Pearson r, Spearman ρ, MAE (Å) of predicted vs ATLAS MD RMSF.
  Aggregations are means/medians **over proteins** (per-target), matching the competitors'
  aggregations (BackFlip-2 Table 1 reports means; DynaMode Table 2 reports medians).
- Analysis: `unified_split_analysis.py`; independent re-derivation:
  `verify_unified_split.py` (pandas, separate code path) — all checks passed, see
  `PEER_REVIEW_1.md`. Per-set rows: `meltra_rows_*.csv`; exact ID lists: `ids_*.txt`.
- Head-to-head tests treat the published competitor constants as fixed (competitor
  per-protein values are not published), so the t-test (139-set) and sign test (82-set) test
  Meltra's distribution against a fixed benchmark, not a paired difference. No p-value is
  exactly 0.0; tiny values are reported exactly (8.6e-06, 9.0e-08).

## Caveats (not smoothed over)

1. **BackFlip-2 Table 2 (n=82: median Pearson 0.89, median MAE 0.35 Å) was NOT re-verified
   from primary text in this session.** It is taken from the project record (MEMORY.md,
   2026-12-02, verified from the paper that session). Partial corroboration: an AI extraction
   of the paper lists MAE 0.35 Å as the baseline of the noise ablation on the "ATLAS test
   (AlphaFlow split)". The arXiv PDF fetch timed out once and was not retried. If Table 2
   turns out to be medians on a different 82 proteins, the 82-set BackFlip-2 comparison must
   be redone — the Meltra-on-82 numbers themselves are unaffected.
2. **BackFlip-2 Table 1 (mean 0.87, MAE 0.58 Å)** likewise not re-fetched from the PDF this
   session; corroborated by two independent secondary summaries (bio.rodeo, scime) and the
   project record. The 0.87/0.58 values are consistent with the paper's abstract-level claims.
3. **DynaMode 0.734 VERIFIED from primary text this session** (arXiv:2607.04134 PDF full text,
   Table 2 caption "Values are medians over test targets", row DYNAMODE Global RMSF r 0.734).
   Residual ambiguity: the column header reads "GLOBAL RMSF r" while the appendix defines
   both a per-target Pearson (median reported) and a pooled global correlation. The caption
   ("medians over test targets") plus the appendix definition support the median-per-target
   reading used here; if 0.734 were the pooled value, the median comparison would be invalid.
   Same caveat covers the TEMPO/AlphaFlow-MD/MDGen context numbers from that table.
4. **MAE comparability is weaker than correlation comparability.** MAE depends on the exact
   ground-truth RMSF construction (which replicas/frames pooled, alignment). Meltra script 57
   and the competitors all use ATLAS 300 K MD RMSF, but pooling details may differ; a 0.25–0.30 Å
   MAE gap should be read as "BackFlip-2 is better calibrated in magnitude", not as an exact
   physical difference. Pearson/Spearman are robust to such scale differences.
5. **mdCATH overlap (leakage check, chain level).** Meltra trained on mdCATH; ATLAS chains
   present in mdCATH at all: 144/1,938. On the 139-set, 5 chains have an mdCATH domain
   (4 in Meltra's train: 1ctf_A, 1juv_A, 2b3y_A, 3dan_A; 1 in Meltra's test: 2hnu_A).
   Sensitivity, excluding all 5 (n=134): Pearson mean 0.8176 (vs 0.8125), median 0.8607
   (vs 0.8584); MAE mean 0.8960 (vs 0.8822), median 0.6618 (vs 0.6351). The overlap does NOT
   inflate Meltra's numbers — the verdict vs BackFlip-2 is unchanged.
   On the **82-set, overlap is 0/82** — the DynaMode comparison is fully clean / zero-shot
   for Meltra at chain level.
6. **What this benchmark does not test.** All numbers here are 300 K RMSF only. Meltra's
   claimed advantages — temperature dependence (320–450 K), calibrated Å magnitudes across
   temperatures, directionality (Σ) — are not scored by either competitor table. Losing at
   300 K RMSF does not erase those; it does mean the paper cannot claim best 300 K RMSF.
7. **Paper-text discrepancy (minor).** MDGen's paper says 1,265 train; its repo split files
   give 1,266 train (1,387 total vs 1,390 ATLAS). The test set is exactly 82 in both. No
   impact on this task.

## Sources

- BackFlip-2: Viliuga et al., arXiv:2609.08474 (8 Sep 2026); code/data:
  https://github.com/graeter-group/backflip
- DynaMode: Phipps et al., arXiv:2607.04134v1 (5 Jul 2026); code/splits:
  https://github.com/HPuntu/DynaMode (cloned 2026-12-05, commit 2887c41)
- FlexPert: Kouba et al., arXiv:2412.18275 (ICLR 2025); code/splits:
  https://github.com/KoubaPetr/Flexpert (cloned 2026-12-05, commit 66c5adb)
- MDGen: Jing et al., arXiv:2409.17808 (NeurIPS 2024); splits:
  https://github.com/bjing2016/mdgen (cloned 2026-12-05, commit 81482a4)
- Meltra inputs: `results/full/model/atlas_eval.jsonl`, `results/full/model/atlas_eval.json`,
  `results/full/model/best_val.pt`, `results/full/gate3_full/splits_clean.json`

## Files in this directory

- `unified_split_report.md` — this report
- `unified_split_results.json` — all numbers (machine-readable)
- `unified_split_analysis.py` — analysis script (seed 20261205)
- `verify_unified_split.py` — independent re-derivation (pandas)
- `meltra_rows_flexpert139_backflip2_table1.csv` — Meltra rows, 139-set
- `meltra_rows_dynamode82.csv` — Meltra rows, 82-set
- `ids_flexpert139_backflip2_table1.txt`, `ids_dynamode82.txt` — exact ID lists
- `PEER_REVIEW_1.md` — peer-review note
