# Door 1 — BackFlip-2 Q1 report (unified split, 197 proteins, 300K RMSF)

**Date:** 2026-12-06. **Checkpoint:** `backflip-2.1` (ATLAS), `best_atlas.ckpt`
(11,880,984 B, MD5 `5ccb7a95d30afaee071253cd5c84cfa4`) + `config.yaml` (4,101 B),
downloaded from MPDL Keeper (HEAD/Range-verified by the availability subagent).
**Model:** 965K params, SE(3)-equivariant, inputs = backbone frames + one-hot AA
type only. **Inference:** CPU-only VM, esm-venv (torch 2.15.0+cpu, backflip
installed editable), one model load, 197/197 proteins in 576 s (~3 s/protein
mean, 0.1 s for the smallest). **Ground truth:** ATLAS replica-mean RMSF @300K
(same as Meltra script 57) — validated: median matches Meltra's `true_median_A`
EXACTLY (max |diff| = 0.00e+00) for all 197 proteins. **RMSF derivation:** the
paper's own eval path — `batched_rmsf_from_covar(per_res_covariance)` =
sqrt(trace Σ), in Angstrom (units check: MAE mean 0.427 Å over 197 — in the
paper's 0.35–0.58 Å range, not nm). **Peer review:** `verify_backflip_q1.py`
(independent plain-numpy re-derivation from the raw npz files) — **PASS, all
checks within tolerance** (per-protein max diff <1e-9, aggregates, clean
subsets, contamination counts, Table 2 reproduction, units).

## The headline (read this first)

**BackFlip-2 is the strongest 300K RMSF predictor in Door 1 so far — and it is
a REAL, clean win, not a contaminated one.** On held-out ATLAS proteins it beats
Meltra on Pearson, Spearman, AND MAE, all significant. This is different from
DynaProt, whose 139-set win evaporated to a tie on clean data. BackFlip-2 keeps
its win on clean data.

**Caveat that must travel with the headline:** BackFlip-2 was trained on ATLAS
(in-distribution); Meltra is zero-shot on ATLAS. The win is therefore expected
in one sense — an in-distribution model beating a zero-shot one at 300K is not
surprising. The honest paper line is: *"on held-out ATLAS proteins, the
ATLAS-trained BackFlip-2 beats the zero-shot Meltra at 300K on all three
metrics"* — not *"BackFlip-2 is better than Meltra"* without the qualifier.

## The contamination (the result that matters most for how to cite it)

The released `backflip-2.1` checkpoint was trained on the **AlphaFlow split**
(`train_csv = alphaflow_train.csv`, 1,266 chains — confirmed from the
checkpoint's own `hyper_parameters`), NOT the FlexPert split. Consequences:

| Set | n | in AlphaFlow TRAIN | in VAL | in TEST | in neither |
|---|---|---|---|---|---|
| FlexPert 139 (Table 1 set) | 139 | **107** | 8 | 24 | 0 |
| DynaMode 82 (Table 2 set) | 82 | **0** | 0 | **82** | 0 |

- **139-set: CONTAMINATED (107/139 in train, 8 more in val).** The 139-set
  headline (Pearson mean 0.9412, MAE mean 0.4063 Å) must NEVER be reported as
  a clean win — it is 77% training-set proteins. (Same pattern as DynaProt:
  107/139 in train, 8 in val, 24 in test — identical counts, because both
  models were trained on the AlphaFlow split.)
- **82-set: CLEAN (0/82 in train/val).** It is the AlphaFlow held-out test set
  for this checkpoint. The 82-set numbers below are the clean BackFlip-2
  result — and they reproduce the paper's Table 2 exactly (see §3).
- **Paper Table 1 is NOT reproducible from the released weights.** The paper's
  Table 1 (mean Pearson 0.87, MAE 0.58 Å) is for a FlexPert-split-trained
  model; the released checkpoint is AlphaFlow-split-trained. Reproducing
  Table 1 would need retraining on the FlexPert split — a training job, out of
  scope for Door 1 (inference-only, no retraining). Do not cite my 139-set
  numbers as the paper's Table 1, and do not cite the paper's 0.87 as the
  released checkpoint's number. They are different models.

## Q1 results (bootstrap 95% CIs, 10,000 resamples, seed 20261206)

### 82-set — CLEAN (n=82, AlphaFlow held-out test; the trustworthy headline)

| Metric | BackFlip-2 mean [CI] | median [CI] | Meltra mean / median | Paired median diff | Wins | Wilcoxon p |
|---|---|---|---|---|---|---|
| Pearson | 0.8749 [0.857, 0.893] | 0.8908 [0.865, 0.910] | 0.8122 / 0.8496 | +0.0432 | 61/82 | 2.13e-06 |
| Spearman | 0.8522 [0.834, 0.869] | 0.8638 [0.853, 0.886] | 0.7441 / 0.7711 | +0.1053 | 66/82 | 8.92e-10 |
| MAE (Å) | 0.5020 [0.419, 0.591] | 0.3451 [0.311, 0.375] | 0.8422 / 0.5973 | −0.2189 | 68/82 | 8.66e-10 |

**Verdict: BackFlip-2 wins all three metrics on clean data, all significant.**
Paper Table 2 reproduction: median Pearson 0.8908 vs paper 0.89; median MAE
0.3451 vs paper 0.35 Å — exact match (within 0.01).

### 139-set — CONTAMINATED (n=139; do not cite as a clean win)

| Metric | BackFlip-2 mean [CI] | median [CI] | Meltra mean / median | Paired median diff | Wins | Wilcoxon p |
|---|---|---|---|---|---|---|
| Pearson | 0.9412 [0.931, 0.951] | 0.9604 | 0.8125 / 0.8584 | +0.0929 | 129/139 | 2.99e-22 |
| Spearman | 0.9173 [0.903, 0.929] | 0.9410 | 0.7715 / 0.8041 | +0.1307 | 131/139 | 2.59e-22 |
| MAE (Å) | 0.4063 [0.331, 0.492] | 0.2207 | 0.8822 / 0.6351 | −0.3689 | 128/139 | 5.07e-20 |

### 139-set clean subsets (the honest 139 numbers)

| Subset | n | Pearson mean [CI] / median | Spearman mean / median | MAE mean / median | vs Meltra |
|---|---|---|---|---|---|
| clean32 (excl. AlphaFlow train) | 32 | 0.8919 [0.867, 0.915] / 0.9031 | 0.8748 / 0.8797 | 0.5089 / 0.3289 | Pearson +0.0303, wins 24/32, p=0.00155; Spearman +0.0650, wins 25/32, p=0.000256; MAE −0.2261, wins 29/32, p=2e-06 |
| clean24 (AlphaFlow test only, strictly held out) | 24 | 0.8984 [0.874, 0.922] / 0.9031 | 0.8740 / 0.8760 | 0.5637 / 0.3289 | Pearson +0.0303, wins 18/24, p=0.0059; Spearman +0.0650, wins 18/24, p=0.00225; MAE −0.2261, wins 21/24, p=0.000127 |

**Unlike DynaProt, BackFlip-2 KEEPS its win on clean data.** DynaProt's
clean32 Pearson was a tie (0.8306 vs Meltra 0.8372, p=0.846); BackFlip-2's
clean32 Pearson is a win (0.8919 vs 0.8372, p=0.00155), and the strictly-held-out
clean24 confirms it (0.8984 vs 0.8481, p=0.0059). All three metrics win on both
clean subsets, all significant.

## How it compares to DynaProt (the other Door 1 model with Q1 done)

| | DynaProt (public ckpt) | BackFlip-2 (released ckpt) |
|---|---|---|
| 82-set (clean for both) | Pearson 0.8493, Spearman 0.8220, MAE 0.6139 Å | **Pearson 0.8749, Spearman 0.8522, MAE 0.5020 Å** |
| 139 clean32 | Pearson 0.8306 (TIE vs Meltra), Spearman 0.8200, MAE 0.6606 | **Pearson 0.8919 (WIN), Spearman 0.8748, MAE 0.5089** |
| Training | ATLAS (AlphaFlow split) | ATLAS (AlphaFlow split) |
| Params | 11.5M + 45.9M (M+J) | 965K |
| Inference | CPU ~0.1–2.1 s/protein | CPU ~0.1–7.7 s/protein (mean ~3 s) |

BackFlip-2 beats DynaProt on the clean sets too, with 12× fewer parameters.
Both are ATLAS-trained (in-distribution); Meltra is zero-shot on both sets
(0/82 mdCATH overlap on the 82-set; 5/139 chain overlap on the 139-set,
sensitivity n=134 unchanged).

## Temperature / headroom

**No temperature input** (verified: no T argument in the model/config/scripts;
trained on ATLAS MD at 300K). Headroom capture = **0 by construction** (single-
temperature model). The 300K win does not extend to the thermal question — that
is the paper's point, not a contradiction: BackFlip-2 is the best 300K RMSF
predictor in Door 1, and it still cannot capture the 0.4397 headroom, because
no current predictor takes temperature.

## Setup notes (for reproducibility)

- BackFlip was already installed in the esm-venv (`~/workspace/tools/esm-venv`:
  torch 2.15.0+cpu, torch_scatter 2.1.2, pytorch-lightning 2.6.6, biotite 2.0.0)
  from the Nov 27 work — no new venv needed.
- **Bug fixed in-turn (blank chain id):** ATLAS PDBs carry a BLANK chain id;
  `frames_from_pdb_tite` KeyErrors on `''` (same blank-chain issue as DynaProt,
  which omitted `--chain`). All 197 files are single-chain, so the PDB is
  copied with chain id stamped `'A'` in column 22 (`backflip/pdb_chainA/`),
  structure unchanged; the exact inputs are preserved for audit.
- **Shape fix in-turn:** `batched_rmsf_from_covar` returns (1, N) for a single
  protein; flatten with `.reshape(-1)` before scoring (the first smoke run
  scored a length-1 array and failed — caught by the smoke test, no result
  affected).
- The local clone already had ONLY the mdcath checkpoint
  (`models/backflip-2.1-mdcath/backflip-2.1-mdcath.ckpt`, 11,892,712 B); the
  ATLAS `backflip-2.1` checkpoint was downloaded (11,880,984 B, exact size
  match to the HEAD-verified value) — the mdcath variant is the WRONG variant
  for Tables 1/2 and was not used.
- License caveat: the `LICENSE` file text is MIT but GitHub reports
  NOASSERTION — treat as MIT-with-caveat; do not assert a clean MIT SPDX tag.

## Files

- `backflip_run.py` (batch runner, resume-safe), `backflip_analysis.py`,
  `backflip_clean_subset.py`, `verify_backflip_q1.py` (peer review, PASS),
  `backflip_smoke.py`, `backflip_gt_check.py`, `backflip_interreplica.py`
- `backflip/backflip_rows_union197.csv` (197 rows),
  `backflip/backflip_q1_results.json` (139/82 + clean32/clean24 + contamination),
  `backflip/backflip_run.log`, `backflip/pred/<domain>_rmsf.npz` (197; rmsf_A +
  per_res_covariance + sequence + residue_index), `backflip/pdb_chainA/` (197
  chain-'A'-stamped inputs)

## Q2 next for BackFlip-2

Same saved per-residue RMSF + covariance files (`backflip/pred/*.npz`), no
re-inference needed for the 300K tests: B-factor n=300, S² n=72, Meltome-227,
PocketMiner, CypA, Gromiha — using the same scripts/labels Meltra used. The
covariance files also enable the Σ-based Q2 tests (Frobenius/PAC vs ANM) that
DynaProt's RMSF-only files cannot do.
