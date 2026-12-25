# aSAMt stage-1 comparison at n=49 (script 85)

- **Command:** `scripts/85_asamt_stage1_compare.py --meltra-jsonl results/full/asamt_stage1/meltra50.jsonl --asamt-dir results/full/asamt_stage1/asamt --atlas-root <atlas_full/full> --list results/full/asamt_stage1/asamt49.txt --out results/full/asamt_stage1/compare49.json` (CPU-only, no `--meltra` re-run; script 85 MD5 `b678ea3e6b11a93857e76719a608a106`, F21/F22 version)
- **Domain set:** 49 = the n=48 set + `3ip4_A` (485 res, 250 frames, batch 8, 300K). `5kdw_B` (885 aa) is MISSING — failed again on retry2 (OOM batch 8, timeout 21600 s at batch 4); retry deferred by Ahmed 2026-12-07. List file `asamt49.txt` = asamt50 minus 5kdw_B (verified set-wise).
- **3ip4_A verified:** `3ip4_A_asamt_rmsf.npz`, shape (485,), 0 NaN, RMSF 0.5826–7.1714 Å, temp 300K, true median 0.59 Å, aSAMt median 1.2298 Å, ratio 2.08×. All 49 `.npz` files present.
- **Frozen files untouched:** `compare48.json` MD5 `83c52c2230a4178fd2309780fca4c696` (unchanged); `meltra50.jsonl` MD5 `8848a2f28c586187e3e69f1f70e32a60`.

## Headline: n=49 verdict (all n=49, 300K)

| Metric (mean / median) | Meltra | aSAMt | Paired (Meltra − aSAMt) |
|---|---|---|---|
| Spearman | 0.7895 / 0.7986 | **0.8788 / 0.8871** | mean diff −0.0893, Wilcoxon p = 2.96e-08, aSAMt wins 40/49 |
| Pearson | 0.8496 / 0.8872 | **0.8896 / 0.9143** | mean diff −0.0400, Wilcoxon p = 9.55e-05, aSAMt wins 34/49 |
| MAE (Å) | **0.7412 / 0.6364** | 1.5222 / 0.9961 | mean diff −0.7810, Wilcoxon p = 2.21e-05, Meltra wins 34/49 |

- Calibration (median predicted RMSF, Å): Meltra 1.3866, aSAMt 1.7060, true 1.1683. Per-protein median aSAMt/true ratio 1.68× (n=48: 1.66×).
- `n_by_metric`: all 49/49 for both models, all metrics. `n_zero_var`: none (no None values).

## 3ip4_A follows the same split pattern

- Spearman: aSAMt 0.8905 vs Meltra 0.8348 (aSAMt wins ranking).
- Pearson: aSAMt 0.7490 vs Meltra 0.6814 (aSAMt wins).
- MAE: Meltra 0.7621 Å vs aSAMt 0.9300 Å (Meltra wins magnitude).
- aSAMt median 1.2298 Å vs true 0.59 Å (2.08× overestimation — the largest per-domain ratio in the set, same direction as the n=48 pattern).

## n=48 → n=49: nothing changed

- **Split decision UNCHANGED: aSAMt wins ranking, Meltra wins magnitude.** All three paired p-values stay highly significant and move slightly smaller (Spearman 4.56e-08 → 2.96e-08; Pearson 1.61e-04 → 9.55e-05; MAE 2.73e-05 → 2.21e-05).
- Largest aggregate move: Meltra Pearson median 0.8988 → 0.8872 (−0.0116); all other mean moves ≤ 0.0124 Å / 0.0035 in correlation.
- Win counts: Spearman aSAMt 39/48 → 40/49; Pearson aSAMt 33/48 → 34/49; MAE Meltra 33/48 → 34/49. 3ip4_A adds one aSAMt win (Spearman, Pearson) and one Meltra win (MAE).

## Independent verification (separate pass, raw files)

- Recomputed all 49 aSAMt per-domain Spearman/Pearson/MAE from the raw `.npz` files + ATLAS replica-mean TSVs: **0 mismatches** vs `compare49_rows.jsonl` (tolerance 5e-4).
- Checked all 49 Meltra per-domain values in `compare49_rows.jsonl` against the `meltra50.jsonl` source: **exact match**.
- Recomputed all aggregates, paired Wilcoxon p-values, win counts, and calibration medians independently: **all match `compare49.json` exactly** (to the 4-dp rounding the file carries).
- No p=0.0 anywhere. All numbers labelled mean/median with n=49.

## Files

- `results/full/asamt_stage1/compare49.json` — MD5 `e22451cf4d9c2bf1cd164f22136f17a8`
- `results/full/asamt_stage1/compare49_rows.jsonl` — MD5 `1cbbb3e0af8b7cdbe6a2390cadab86e6`
- `results/full/asamt_stage1/asamt49.txt` — MD5 `02b8ef1102cdeca6da0e12f9c4ca2659`
- `results/full/asamt_stage1/compare49_summary.md` — this file
- Script: `scripts/85_asamt_stage1_compare.py` — MD5 `b678ea3e6b11a93857e76719a608a106`

## Caveat (unchanged from n=48)

- The 49-set is still biased toward shorter proteins: the two largest domains (3ip4_A 485 aa, now included; 5kdw_B 885 aa, still missing) — n=48 excluded both; n=49 excludes only 5kdw_B. The verdict is stable, but a clean 50/50 still needs 5kdw_B.
- Evaluation at 300K only; multi-temperature aSAMt (320K/450K, n=25) is running separately on Kaggle.
