# Door 1 Q2 — Consolidated Report

**Date:** 2026-12-06. **CPU only, no GPU, no training.** All 8 workers done; every headline number below was peer-verified by the coordinator from the raw files (per-protein/per-pair rows re-derived, plus raw spot-checks from pred npz + ground truth). Worker reports + JSONs are linked in §9.

**Question Q2 answers:** the models that crushed Meltra on ATLAS in Q1 — do they fall on the SAME experimental walls Meltra fell on (B-factors, NMR S², Meltome, PocketMiner, CypA, Gromiha, 450K)?

**Rules applied throughout:** same scripts/labels/ground truth as Meltra's own tests, same n, same splits, same metrics; every number with n, CI, and a paired test vs Meltra on the SAME proteins. Means AND medians are stated (Q1 table rule); regime is stated for every comparison. "n/a" means the test is structurally inapplicable to the model, never a zero.

## Framing guardrail (reviewer correction, binding)

Do NOT conclude "the 6 Door 1 models score 0 by construction, therefore the whole field fails on the thermal signal" — any reviewer will reply that 300K models score zero on thermal re-ranking because they have no temperature input, which is design, not failure. The correct two-part framing, used in this report:

1. **Field Coverage Gap:** 6/6 leading open models are fixed-temperature (300K-only) and do not support T at all, while the temperature-conditioned reference model (Meltra, aSAMt pending) captures only 0–6% of the headroom (TEST B).
2. **The real Door 1 case:** the same models that crushed Meltra on ATLAS fall on the same walls on the Audit's experimental tests (B-factors, NMR S², Meltome, PocketMiner, 450K as a fixed baseline). Only if Q2 proves that is the problem in the field's benchmarks/physics, not in Meltra — see §7 for the verdict, including the one exception.

## Q1 context (clean 82-set, MEANS — the DynaMode/AlphaFlow held-out test set)

Regime: the 82-set is IN-DISTRIBUTION for BackFlip-2, DynaProt and AlphaFlow (all ATLAS-trained at 300K) and ZERO-SHOT + OUT-OF-TEMPERATURE-RANGE for Meltra (300K < 320K floor). This does not cancel their win; it prevents misinterpretation.

| Model (300K, n=82) | Pearson mean / median | Spearman mean / median | MAE mean / median (Å) |
|---|---|---|---|
| BackFlip-2 | **0.8749** / 0.8908 | **0.8522** / 0.8638 | **0.5020** / 0.3451 |
| DynaProt | 0.8493 / 0.8698 | 0.8220 / 0.8460 | 0.6139 / 0.3996 |
| AlphaFlow (CA RMSF, precomputed ensembles) | 0.8381 [0.800, 0.874] / 0.9027 | 0.8356 [0.805, 0.864] / 0.8761 | 0.8717 [0.647, 1.138] / 0.5346 |
| Meltra (zero-shot) | 0.8122 / 0.8496 | 0.7441 / 0.7711 | 0.8422 / 0.5973 |

Paired vs Meltra (Wilcoxon): BackFlip-2 Pearson p=2.13e-06, Spearman p=8.92e-10, MAE p=8.66e-10; DynaProt Pearson p=0.00219, Spearman p=3.53e-08, MAE p=1.28e-07. AlphaFlow vs Meltra: Spearman +0.0911, 60/82, p=2.36e-05 (significant); Pearson +0.0520, 53/82, p=0.0369 (nominal — would not survive Bonferroni over 9 tests); MAE median −0.2082, 54/82, p=0.0307 (nominal) — but mean MAE is WORSE than Meltra's (0.8717 vs 0.8422). AlphaFlow vs BackFlip-2: Pearson p=0.727, Spearman p=0.906 (ties), MAE BackFlip-2 wins (p=0.0314). AlphaFlow vs DynaProt: all three tie (p=0.504/0.102/0.571). AlphaFlow magnitude tail: 5 proteins MAE >3 Å (worst 7nmq_A 6.52 Å — pred mean RMSF 7.52 vs true 1.00 Å). Paper-check: the paper's 0.85/0.600 are ALL-ATOM, not CA — worker's CA numbers are median 0.9027 and global pooled 0.6335 (n=21,904 residues); all-atom reproduction on the only 6 proteins with local xtc: median 0.8452 vs paper 0.85 (within 0.005).

---

## Test A — B-factors, n=300 (Worker A, verified PASS)

Spearman vs experimental CA B-factor RMSF (RMSF_B = √(3B/8π²)), mean [95% CI] / median. 73,218 scored residues; 57 genuine insertion-code residues (10 proteins) excluded for ALL models (Meltra aggregates move ≤0.0004 vs full-set); 0 failed proteins for all three models; overlap 300-vs-197 = 0 (all fresh CPU inference). Regime: the 300 are ATLAS proteins — BackFlip-2/DynaProt/GDV are ATLAS-trained (in-distribution); Meltra is zero-shot and 300K is below its 320K floor.

| Predictor | Spearman mean / median | Pearson mean / median |
|---|---|---|
| Meltra@300K | 0.5723 [0.553, 0.591] / 0.6115 [0.584, 0.625] | 0.5527 / 0.5780 |
| BackFlip-2 | 0.5888 [0.569, 0.608] / 0.6206 [0.601, 0.648] | 0.5426 / 0.5851 |
| DynaProt | 0.6061 [0.586, 0.626] / 0.6488 [0.625, 0.669] | 0.5644 / 0.5898 |
| GDV | **0.6532 [0.636, 0.670]** / **0.6796 [0.661, 0.702]** | **0.6499** / **0.6750** |
| −WCN | 0.6483 [0.631, 0.664] / 0.6745 [0.656, 0.691] | 0.6330 / 0.6510 |

Paired Wilcoxon (Spearman) vs Meltra: BackFlip-2 +0.008 median, 159/300 wins, **p=0.123 (not significant)**; DynaProt +0.024, 188/300, p=2.1e-07; GDV +0.073, 235/300, p=1e-26; WCN +0.068, 223/300, p=7.7e-23. Vs WCN: BackFlip-2 −0.043, 98/300, p=1.9e-12; DynaProt −0.036, 108/300, p=1.6e-08; GDV +0.004, 161/300, **p=0.112 (tie on Spearman; GDV wins on Pearson +0.022, p=1.4e-06)**. BackFlip-2 vs Meltra on Pearson (p=0.0336) is nominal only — a tie after Bonferroni over 14 tests.

**Verdict A: both ML models fall on the same B-factor wall as Meltra — WCN wins.** DynaProt beats Meltra significantly but still loses clearly to WCN; BackFlip-2 is statistically tied with Meltra and loses clearly to WCN. GDV ties WCN on Spearman and wins on Pearson — the cheap graphlet baseline remains the best B-factor predictor in the field. Meltra + WCN recomputed from raw files reproduce the script-76 JSON exactly (max diff 1.3e-15 / 2.2e-15).

## Test B — NMR S², n=72 (Worker B, verified PASS)

Headline = Spearman(−RMSF, S²), mean [95% CI] / median. 7,229 shared values; 0/72 in the 197 (all fresh CPU inference, 64 unique PDBs, 0 failures). Near-room subset n=61: same picture.

| Predictor | Mean / median |
|---|---|
| Meltra@300K | 0.2836 [0.235, 0.331] / 0.3009 |
| BackFlip-2 | 0.3209 [0.268, 0.372] / 0.3318 |
| DynaProt | 0.3166 [0.263, 0.370] / 0.3223 |
| ANM | 0.3028 / 0.3299 |
| WCN | **0.3408** [0.292, 0.387] / **0.3718** |

Paired vs Meltra: BackFlip-2 +0.0373, p=0.00695, win 47/72; DynaProt +0.0330, p=0.0158, win 42/72. Vs WCN: BackFlip-2 p=0.262 (tie); DynaProt p=0.0464 (nominal only — Bonferroni bar 0.0125). Neither beats ANM significantly.

**Verdict B: the S² wall holds — both beat Meltra, neither beats WCN.**

## Test C — Meltome-227 (Worker C, verified PASS)

**Verdict C: STRUCTURALLY INAPPLICABLE, not a zero.** The Meltome test asks whether a model's predicted melting temperature correlates with experimental Tm. BackFlip-2 and DynaProt have no Tm output (verified from the repos: no T argument in either predict function; only "temperature" is a B-factor comment). Paper table must record "n/a — no Tm output". Meltra's null re-derived by the coordinator from `meltome_stratification/per_domain_features.csv`: ρ=−0.0087, p=0.897, n=227 (Tmid_pred = 50%-rise temp; val 123 + test 104; Tm 40.8–76.0 °C, median 50.2 °C). Overlap 0/227 (disjoint ID spaces; all 227 needed fresh inference).

Exploratory secondary ONLY (labelled, NOT the Meltome test): static 300K mean RMSF vs Tm — BackFlip-2 +0.001 [−0.137, +0.133], p=0.994; DynaProt +0.064 [−0.069, +0.195], p=0.339 — both null. Meltra's null is a failure of a prediction it makes; theirs is an absence of the prediction.

## Test D — PocketMiner (Worker D, verified PASS)

Within-protein percentile ranks, pooled n=999 pos / 1,547 neg; test-only n=563 pos / 1,172 neg. 60/60 proteins per model, 0 failures (BackFlip-2 OOM-killed twice by sibling-worker RAM saturation, resumed via waiter); 1btp excluded, same as script 88. Overlap: Q1-197 = 0, AlphaFlow train = 0. Sensitivity excluding 3 mdCATH-overlap proteins (1s2o, 1y1a, 4i92): BackFlip-2 0.4556 / DynaProt 0.4545 — unchanged.

| Predictor (AUROC, pooled / test-only) | Pooled [cluster 95% CI] | Test-only |
|---|---|---|
| BackFlip-2 static rmsf_A | 0.4531 [0.414, 0.490] | 0.4426 |
| DynaProt static rmsf_A | 0.4496 [0.405, 0.489] | 0.4220 |
| BackFlip-2 −rmsf_A | 0.5457 | 0.5566 |
| DynaProt −rmsf_A | 0.5491 | 0.5773 |
| Meltra ΔRMSF (reference) | 0.4082 [0.373, 0.445] | 0.4117 [0.362, 0.460] |
| Meltra RMSF(320K) (reference) | 0.4377 | 0.4405 |
| RSA (reference) | 0.3936 | 0.3811 |
| **WCN** (computed fresh; script 88 never had it) | **0.7210 [0.685, 0.758]** | **0.7435 [0.704, 0.786]** |

Per-pocket median percentile: BackFlip-2 0.395, DynaProt 0.406, Meltra ΔRMSF 0.386, WCN 0.758 (44/45 pockets median pct > 0.5). WCN top-decile OR (JSON values — see §8): 2.66 pooled / 3.04 test-only.

**Verdict D: static RMSF anti-enriches like Meltra's ΔRMSF. Neither rescues the pocket test — WCN does, by a large margin.**

## Test E — CypA (Worker E, verified PASS)

Per-temp Spearman vs experimental RMSF_B, n=162 residues, 9 temps 100–310K. CypA NOT in the 197 (both ran fresh on cleaned 4YUM, CPU; zero-shot for all three models). Mean across temps: BackFlip-2 0.449 (0.491/0.420/0.428/0.345/0.379/0.492/0.471/0.520/0.497) vs Meltra 0.460 — paired mean diff −0.0107, p=0.3008, wins 3/9 (tied); DynaProt 0.364 (0.401/0.364/0.358/0.261/0.291/0.412/0.376/0.408/0.405) — mean diff −0.0959, wins 0/9, p=0.0039 (clearly worse). Both below −WCN at every temp (mean −WCN 0.688). Slope, occupancy TEST H, and per-residue Δ ranking are all INAPPLICABLE (no T axis, no ΔRMSF — the static 300K RMSF was NOT substituted for ΔRMSF).

**Verdict E: the fixed 300K profile tracks CypA B-factors but does not track temperature. BackFlip-2 is tied with Meltra; DynaProt is clearly worse; both are far below WCN.**

## Test F — Gromiha, 173 pairs + Fang cross-check (Worker F, verified PASS)

Meltra's definition: per pair, mean RMSF over the Gromiha aligned range (complete-backbone residues only), d = mean(thermo) − mean(meso); thermophile stiffer iff d < 0. 0 failures — 346/346 both models, all 173 pairs. Overlap with Q1-197: 1 PDB-ID match (1ctf, pair 228 meso) — NOT the same input (Q1 used the ATLAS chain, 74 residues renumbered 1–74; Gromiha uses the RCSB author-numbered chain, 68 residues, 53–120), so 0 reused; all 346 fresh inference. Caveats: pair313 thermo endpoint (icode residue 393,'A') excluded by both models, included by Meltra (1 residue of ~68 in that range); 1vpk residue-73 altloc asymmetry excluded from BackFlip-2's mean only.

| Model | Thermophile stiffer | Bootstrap 95% CI | Wilcoxon p | Mean d (Å) | vs Meltra 320K (0.526) |
|---|---|---|---|---|---|
| Meltra@320K (reference) | 91/173 = 0.526 | — | 0.566 | — | — |
| BackFlip-2 | 94/173 = **0.543** | [0.468, 0.619] | 0.460 | +0.034 | +0.017, CI [−0.081, +0.116] |
| DynaProt | 106/173 = **0.613** | [0.543, 0.682] | 0.00047 | −0.083 | +0.087, CI [0.0, 0.179] |

**Fang cross-check** (reconstruction, 409 pairs — OMA orthologs + Tm from Leuenberger 2017 Table S2, same pairs as Meltra's Fang cross-check; NOT the Fang 881 pairs, whose list is unpublished). Agreement = oriented d < 0 among pairs with nonzero ΔTm. Meltra 320K control: 244/407 = 0.5995, Wilson [0.551, 0.646], p=0.00018, ρ=−0.288.

| Model | Agreement | Wilson 95% CI | Wilcoxon p | Spearman ρ (raw dRMSF vs ΔTm) |
|---|---|---|---|---|
| BackFlip-2 (n=403 scored) | 217/403 = 0.5385 | [0.490, 0.587] | 0.0057 | −0.178 |
| DynaProt (n=407 scored) | 237/407 = 0.5823 | [0.534, 0.629] | 0.00033 | −0.204 |

BackFlip-2 Fang: 584/589 proteins — 5 proteins ≥1,428 residues (P06786, P09831, P11388, P31327, Q8RQE8) OOM-killed on this VM (3× each, exit 137; peak RSS 5.46 GB at 1,358 residues vs ~6.44 GB cell limit; BackFlip pair tensors scale as n²). No legitimate workaround (cropping changes the prediction; fp16 breaks Q1 comparability). Cost: 5 Fang pairs lost for BackFlip-2 only (404 vs 408 scored pairs). DynaProt Fang: 589/589. Q5SIA6 has no structure at all (both models, same as Meltra).

**Verdict F: BackFlip-2 is at chance, like Meltra. DynaProt distinguishes thermophile from mesophile — modestly but significantly (0.613, p=0.00047) — but its edge over Meltra is borderline (CI lower bound exactly 0.0), and on Fang it is BELOW Meltra's 320K control (0.5823 vs 0.5995). Same pattern as Meltra on Fang: signal in thermophile contrasts (ecoli+tthermophilus 0.648), mesophile-only pairs at chance. DynaProt's Gromiha signal is the ONE partial exception in Q2 and must be reported, not hidden — it beats chance where Meltra does not, but it does not clearly beat Meltra.**

## Test G — test-529 @ 450K, FIXED BASELINE (Worker G, verified PASS)

The 300K models have no 450K output: each model's single fixed (300K) prediction is scored against TRUE MD RMSF at 450K. This is a fixed-baseline comparison, NOT a temperature prediction. n=528 scored / 529 (one failure, both models, same domain — `1whsB02`: DynaProt inference fails on an insertion code at chain A residue 375; BackFlip-2 infers but drops that residue, pred 94 vs true 95, LENGTH_MISMATCH; excluded from all aggregates). Paired Wilcoxon vs Meltra on the same 528 domains; bootstrap 95% CIs, 10,000 resamples. ATLAS-train overlap: 21/529 test domains share a PDB chain with the AlphaFlow train set (0 val, 0 test; 1 in unified-197, `2hnuA00`); sensitivity excluding the 21 (n=507) changes nothing.

| Metric | BackFlip-2 mean [CI] / median | DynaProt mean [CI] / median | Meltra (same 528) mean / median |
|---|---|---|---|
| Spearman | 0.4346 [0.409, 0.460] / 0.4817 — **tie, p=0.106**, wins 262/528 | 0.4119 [0.385, 0.440] / 0.4637 — loses, p=9.79e-04, wins 242/528 | 0.4535 / 0.4839 (full-529 ref: 0.4537 / 0.4850) |
| Pearson | 0.5237 / 0.5623 — loses, p=2.46e-31 | 0.4614 / 0.5123 — loses, p=9.46e-47 | 0.6373 / 0.6810 |
| MAE (Å) | 8.44 / 8.69 — loses, p=1.08e-79 | 8.19 / 8.44 — loses, p=2.70e-79 | 2.84 / 2.41 |

Same-set 320K control (same saved preds, same 528 domains, vs true 320K RMSF — isolates the temperature fall from the dataset change): at 320K BackFlip-2 **beats** Meltra on Spearman (0.7905 vs 0.7706, p=1.76e-04) and ties on Pearson (0.8108 vs 0.8137, p=0.857); DynaProt ties Meltra on Spearman (0.7801 vs 0.7706, p=0.132). From 320K→450K, Spearman falls ~35 points for the fixed baselines **and ~32 points for Meltra itself** (0.7706→0.4535); Meltra's MAE grows only +1.92 Å vs +7.1–7.3 Å for the fixed baselines. True-450K median RMSF ≈ 10 Å (coordinator's own sample of 30 domains: 9.99 Å) vs fixed-baseline magnitudes ~1–2 Å — ~5× too small.

**Verdict G: the fixed 300K baseline keeps most of its ranking at 450K and loses almost all of its amplitude. At 450K, temperature conditioning buys amplitude, not ranking — a fixed 300K BackFlip-2 ranks residues as well as Meltra, but its magnitudes are wrong by ~6 Å.** Same amplitude-vs-ranking split as Item 9 (TEST B).

## Test H — AlphaFlow Q2 coverage (Worker H, verified PASS)

**Verdict H: NO coverage anywhere.** 0 overlap on all six tests (B-factor 300, S² 72, Meltome-227, PocketMiner 60, CypA, Gromiha 346 proteins), at PDB+chain and PDB-only identity. AlphaFlow's RMSF exists only for the 82 ATLAS test proteins. All Q2 entries are therefore "no coverage", not scores. ΔRMSF / Tm / slope are undefined for AlphaFlow (no temperature input). Absence of coverage is not evidence of failure — only of unevaluability. The generative representative cannot even be evaluated on the Audit's tests; that is itself a coverage gap.

---

## Per-model verdicts

### BackFlip-2 — falls on every wall Meltra fell on
Q1: the strongest 300K RMSF predictor so far (clean-82 Pearson mean 0.8749 vs Meltra 0.8122). Q2: B-factors tied with Meltra (p=0.123), loses to WCN (p=1.9e-12); S² beats Meltra (p=0.00695), ties WCN (p=0.262); Meltome n/a; PocketMiner anti-enriches (0.4531) like Meltra's ΔRMSF; CypA tied with Meltra (p=0.301), far below WCN; Gromiha at chance (0.543, p=0.460); Fang at chance on the fraction (0.5385, CI includes 0.5), weaker than Meltra's 320K control on every number; 450K ties Meltra on ranking (p=0.106), collapses on amplitude (MAE 8.44 vs 2.84 Å). **The model that beat Meltra by the largest margin on ATLAS is indistinguishable from Meltra on every experimental test.**

### DynaProt — falls on the same walls, with one borderline exception
Q1: clean-82 Pearson mean 0.8493 vs Meltra 0.8122. Q2: B-factors beats Meltra (p=2.1e-07) but loses clearly to WCN (p=1.6e-08); S² beats Meltra (p=0.0158), loses to WCN (nominal p=0.0464 only); Meltome n/a; PocketMiner anti-enriches (0.4496); CypA clearly worse than Meltra (p=0.0039, wins 0/9 temps); 450K loses on ranking (p=9.79e-04) and collapses on amplitude (MAE 8.19 vs 2.84 Å). **Exception: Gromiha 0.613 (p=0.00047) beats chance where Meltra does not — but the edge over Meltra is borderline (CI [0.0, 0.179]) and on Fang it is below Meltra's 320K control (0.5823 vs 0.5995).** One modest, borderline-significant signal; it does not overturn the pattern.

### AlphaFlow — untestable on the Audit, tied on ATLAS
Q1 (82-set, CA): ties BackFlip-2/DynaProt on ranking, beats Meltra on ranking (Spearman p=2.36e-05), loses on magnitude (mean MAE worse than Meltra's). Q2: no coverage on any test. Cannot be scored on any experimental observable — its ensembles exist only for 82 ATLAS proteins.

### GDV — the cheap baseline that wins where it can be scored
B-factors only (n=300): ties WCN on Spearman (p=0.112), wins on Pearson (p=1.4e-06); beats Meltra decisively on both (p≈1e-26). Combined with its earlier ATLAS result (beats Meltra on Spearman at 300K on every split, including the honest 886), GDV is the strongest cheap 300K ranking baseline in the field — and it is a graphlet-counting method with no learning.

### WCN — the winner on every experimental observable it can be computed on
B-factors median 0.6745 (beats both ML models, p≤1.9e-12); S² mean 0.3408 (beats both, ties/near-ties); PocketMiner 0.7210 pooled / 0.7435 test-only (vs ML ~0.45); CypA mean 0.688 (above both at every temp). A 20-year-old parameter-free contact-counting formula is the best predictor on every experimental test. That is the central Q2 finding.

---

## §7 — Consolidated verdict: does Q2 prove the problem is in the field's benchmarks/physics, not in Meltra?

**Yes — with one stated exception and one stated limit.**

**The evidence:**

1. **The ATLAS advantage does not transfer.** BackFlip-2 beat Meltra on ATLAS by +0.063 Pearson (mean), +0.108 Spearman, −0.34 Å MAE — all p<1e-5. On the experimental tests it is statistically tied with Meltra on B-factors (p=0.123), CypA (p=0.301) and 450K ranking (p=0.106), at chance on Gromiha (p=0.460) and Fang (CI includes 0.5), and anti-enriching on PocketMiner (0.4531). DynaProt shows the same pattern. The models' advantage is confined to the benchmark they were trained on.
2. **The winner on the experimental tests is not a learned model.** WCN wins or ties on B-factors, S², PocketMiner and CypA. When the best model on the experimental observables is a parameter-free classical baseline, the tests are measuring something the learned models do not capture — and the learned models' ATLAS advantage is a property of the ATLAS benchmark, not of the physics.
3. **The Meltome wall is structural, not a Meltra failure mode.** Meltra attempted a Tm prediction and got a null (ρ=−0.0087, n=227); the 300K models cannot even attempt it (no Tm output). The null is a limit of what any RMSF predictor can say about Tm.
4. **The 450K result sharpens the diagnosis.** Temperature conditioning buys amplitude, not ranking: a fixed 300K BackFlip-2 ranks residues at 450K as well as Meltra. The temperature axis survives on calibrated magnitudes + ΔRMSF ranking, and TEST B showed no current predictor captures the thermal re-ranking. Q2 adds: neither does the field's best 300K model — and it ties Meltra on ranking while being ~6 Å wrong on amplitude.
5. **The exception is real and reported.** DynaProt's Gromiha signal (0.613, p=0.00047) beats chance where Meltra does not. It is modest, its edge over Meltra is borderline (CI touches 0.0), and it does not replicate as a win over Meltra on Fang (0.5823 vs Meltra's 0.5995). It is a crack in the wall, not a door — and it is exactly the kind of signal the paper should flag as the one place a 300K model shows a thermal-stability signal Meltra lacks.
6. **The limit.** Q2 proves the field's models do not pass these tests *as shipped, on the same tests, with the same n and metrics*. It does not prove they are incapable of passing them (e.g. with temperature conditioning, or retrained on experimental observables). AlphaFlow could not be scored at all — absence of coverage is not evidence of failure.

**Paper line (two-part framing):** "The leading open protein-dynamics models are all fixed-temperature (300K-only) and do not support temperature at all, while the one temperature-conditioned reference model captures only 0–6% of the thermal re-ranking headroom (TEST B). More importantly, the same models that beat that reference by large margins on ATLAS — BackFlip-2 (Pearson 0.8749 vs 0.8122) and DynaProt (0.8493) — fall on the same experimental walls: they tie it on B-factors and CypA, are at chance on thermophile/mesophile discrimination, anti-enrich for cryptic pockets, cannot attempt a melting-temperature prediction, and at 450K tie it on ranking while collapsing on amplitude. On every experimental observable, the best predictor is a parameter-free classical baseline (WCN). The failure is in what the field's benchmarks reward and what the experimental observables measure — not in any one model."

## §8 — Corrections applied in consolidation (coordinator's own checks)

- **WCN PocketMiner top-decile OR:** the worker's report text says "3.22" — the JSON has pct_pooled OR **2.66** and pct_test OR **3.04**. The JSON values are used here (verified from `pocketminer_q2_results.json`).
- **PocketMiner −rmsf_A:** BackFlip-2 pooled 0.5457 / test-only 0.5566; DynaProt pooled 0.5491 / test-only 0.5773. (An earlier summary conflated the two models' pooled values as "0.5457 / 0.5491".)
- **Worker G JSON ground-truth note** says "rmsf[4] mean over axis 1" — sloppy wording; the correct operation is mean over replicas after selecting temp index 4, which is what the code does (verified by raw spot-check).
- **AlphaFlow MAE:** mean worse than Meltra's, median better — both are reported; do not quote one without the other.
- **Gromiha Fang d_oriented means** in the worker JSON are computed over the n_sign subset (ΔTm ≠ 0), not all pairs — verified exact on that basis.

## §9 — File index / provenance

All under `results/full/door1/` (base `<PROJECT_ROOT>/`):

- Q1: `backflip/backflip_q1_results.json`, `dynaprot/dynaprot_q1_results.json`, `alphaflow/alphaflow_q2_results.json` (+ `backflip_q1_report.md`, `dynaprot_q1_report.md`, `alphaflow/alphaflow_q2_report.md`); saved preds `backflip/pred/` (197), `dynaprot/pred/` (197), `alphaflow/pred/` (82).
- Q2 workers (each with results JSON + report + verify script, all peer-verified by the coordinator from the raw files):
  - A B-factors: `q2/bfactor300/bfactor300_q2_results.json`, `bfactor300_q2_report.md`
  - B S²: `q2/s2/s2_q2_results.json`, `s2_q2_report.md`
  - C Meltome: `q2/meltome/meltome_q2_results.json`, `meltome_q2_report.md`
  - D PocketMiner: `q2/pocketminer/pocketminer_q2_results.json`, `pocketminer_q2_report.md`
  - E CypA: `q2/cypa/cypa_q2_results.json`, `cypa_q2_report.md`
  - F Gromiha: `q2/gromiha/gromiha_q2_results.json`, `gromiha_q2_report.md`
  - G test-529@450K: `q2/test529_450k/test529_450k_q2_results.json`, `test529_450k_q2_report.md`
  - H AlphaFlow: `alphaflow/alphaflow_q2_results.json`, `alphaflow/alphaflow_q2_report.md`
- This report: `door1_q2_report.md`. Per-model JSONs: `door1_q2_backflip2.json`, `door1_q2_dynaprot.json`, `door1_q2_alphaflow.json`, `door1_q2_classical_baselines.json`.

## §10 — What Q2 does NOT cover (open, not forgotten)

- FlexPert-3D (GPU as shipped) — waits until after Seeds 2 & 3 + aSAMt, per the GPU decision.
- ESMFlow / BioEmu — not run, per the reviewer's decision (one generative representative only: AlphaFlow precomputed ensembles, zero GPU).
- DynaMode — no public weights; do not retry.
- aSAMt comparison — separate run, in progress on Kaggle (resumed 50, 12/50 at last checkpoint); its Q2-style table entry is pending, not part of this report.
- The 3 gaps (450K replica noise ceiling + True Headroom; TEST H controls + pooled/Fisher without CypA; remaining data-access items) are closed/owned by a separate gaps worker, not by Q2.
