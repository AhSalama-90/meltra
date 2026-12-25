# Door 1 — DynaProt Q1 (unified split): REPORT

**Date:** 2026-12-06 · **Model:** DynaProt-M, PUBLIC checkpoint (AlphaFlow-split,
HF `mihirbafna/dynaprot`, manifest commit `e80ece9`, frozen 2026-07-30).
**Checkpoint used:** `dynaprot-M/model.ckpt` (11,549,592 B, SHA-256
`419227e9…ebf42c2c` — matches the HF manifest). Joint model NOT used (RMSF only).
**Run:** CPU-only VM, `results/full/door1/dynaprot_run.py`, 197/197 proteins predicted
(143 s total), per-protein outputs in `dynaprot/pred/`.
**Ground truth:** ATLAS replica-mean RMSF @300K (same construction as Meltra script 57).
Validation: median of the constructed ground truth matches Meltra's `true_median_A`
EXACTLY (max |diff| = 0.00e+00) for all 197 proteins.
**Peer review:** `verify_dynaprot_q1.py` (independent plain-numpy re-derivation) — PASS,
all aggregates match `dynaprot_q1_results.json` to <1e-9; overlaps confirmed.

## Headline (read the caveat before the numbers)

| Set | Metric | DynaProt | Meltra | Paired diff (median) | Wilcoxon p | Call |
|---|---|---|---|---|---|---|
| FlexPert 139 (n=139) | Pearson mean | 0.8706 [0.852, 0.888] | 0.8125 | +0.0430 | 2.07e-09 | **CONTAMINATED — see below** |
| FlexPert 139 (n=139) | Spearman mean | 0.8764 | 0.7715 | +0.0921 | 1.49e-17 | **CONTAMINATED** |
| FlexPert 139 (n=139) | MAE mean (Å) | 0.5535 | 0.8822 | −0.2864 | 8.69e-16 | **CONTAMINATED** |
| DynaMode 82 (n=82) | Pearson mean | 0.8493 [0.825, 0.872] | 0.8122 | +0.0272 | 0.00219 | **DynaProt wins (clean)** |
| DynaMode 82 (n=82) | Spearman mean | 0.8220 | 0.7441 | +0.0587 | 3.53e-08 | **DynaProt wins (clean)** |
| DynaMode 82 (n=82) | MAE mean (Å) | 0.6139 | 0.8422 | −0.1448 | 1.28e-07 | **DynaProt wins (clean)** |

Brackets are bootstrap 95% CIs (10,000 resamples, seed 20261206). Medians: 139-set
Pearson DynaProt 0.9027 vs Meltra 0.8584; 82-set Pearson DynaProt 0.8698 vs Meltra 0.8496.
MAE medians: 139-set 0.2955 vs 0.6351 Å; 82-set 0.3996 vs 0.5973 Å.

## The contamination (the result that matters most)

The public DynaProt checkpoint is the **AlphaFlow-split** model (trained on 1,266 ATLAS
chains). The FlexPert 139 test proteins overlap its training set:

- **107/139 in the AlphaFlow TRAIN set**, 8/139 in val, 24/139 in test — 0/139 in neither.
  (Computed from the repo's own `.npy` chain lists; identity checks pass: 139/139 in
  the FlexPert test list, 82/82 in the AlphaFlow test list.)
- The 82-set is clean for this checkpoint: **0/82 in the AlphaFlow train set**
  (the 82 are its held-out test set).

Clean-subset comparison on the 139 (excluding the 107 in train, n=32):

| Metric | DynaProt (n=32) | Meltra (n=32) | Paired median diff | Wilcoxon p |
|---|---|---|---|---|
| Pearson mean | 0.8306 | 0.8372 | −0.0077 | 0.846 (n.s.) |
| Pearson median | 0.8848 | 0.8719 | — | — |
| Spearman mean | 0.8200 | 0.7851 | +0.0372 | 0.0358 (nominal only) |
| MAE mean (Å) | 0.6606 | 0.8626 | −0.1332 | 0.014 (nominal only) |

**Verdict:** on clean data the 139-set Pearson win EVAPORATES (tie, p=0.846). DynaProt
keeps a real MAE advantage (0.66 vs 0.86 Å, p=0.014) and a nominal Spearman edge
(p=0.0358, n=32 — would not survive Bonferroni). The headline "0.8706 vs 0.8125"
must NEVER be reported as a clean win — it is 77% training-set proteins.

## Asymmetry that must be stated wherever DynaProt is cited

- DynaProt was **trained on ATLAS** (in-distribution for the AlphaFlow split; the
  82-set is its held-out test). Meltra is **zero-shot** on both sets (0/82 mdCATH
  overlap on the 82-set; 5/139 chain overlap on the 139-set, sensitivity n=134
  unchanged). A DynaProt win on the 82-set is a win by a model trained on the same
  distribution; a Meltra win would have been a zero-shot win.
- The paper's 0.865 (FlexPert 139, median) was produced by a **separate FlexPert-split
  checkpoint that is NOT published**. The public checkpoint scores median 0.9027 on the
  same 139 — HIGHER than the paper's number — because 107/139 were in its training
  set. Do not present the public checkpoint's 139-set number as the paper's 0.865.
- DynaProt has **no temperature input** (verified: no T argument in the CLI or the
  paper's model). Headroom capture = **0 by construction**. It cannot be the model
  that captures the headroom.
- DynaProt's RMSF is Cα-only, single-chain, from a static PDB. It predicts one fixed
  dynamics distribution; the "300K" label is inferred from the ATLAS convention, not
  stated in the DynaProt paper.

## What this means for Door 1

- DynaProt is the strongest 300K RMSF model re-run so far (clean 82-set win on all
  three metrics; clean-32 MAE win) — but it does NOT capture the headroom (0 by
  construction) and it does NOT fall in the Meltome/PocketMiner traps yet (Q2 not
  run — next step).
- The 139-set comparison is a cautionary tale for the paper: a naive "DynaProt 0.87
  vs Meltra 0.81" table would be WRONG. The paper must report the overlap (107/139)
  and the clean-32 numbers alongside any 139-set number.
- Next for DynaProt: Q2 experimental tests (B-factor 300, S² 72, Meltome-227,
  PocketMiner, CypA, Gromiha) using the same saved per-residue RMSF files
  (`dynaprot/pred/*.npz` — no re-inference needed for the 300K tests).

## Files

- `dynaprot/dynaprot_rows_union197.csv` — per-protein rows (197)
- `dynaprot/pred/<domain>_rmsf.npz` — per-residue RMSF (197)
- `dynaprot/dynaprot_q1_results.json` — aggregates + CIs + paired tests
- `dynaprot/dynaprot_run.log` — run log (incl. the fixed TSV seq-column bug)
- `dynaprot_run.py`, `dynaprot_analysis.py`, `verify_dynaprot_q1.py`
- `dynaprot/` — the cloned repo (MIT); venv `~/workspace/tools/dynaprot-venv`
  (Python 3.12.3, torch CPU). Install note: the first install failed with
  "No space left on device" because pip used /tmp (512 MB tmpfs); fixed with
  `TMPDIR=~/workspace/.tmp pip install --no-cache-dir -e .` (no `[hub]` extra —
  it does not exist).
- Smoke-test bug notes (both worked around, no result affected): (1) ATLAS PDBs
  carry a BLANK chain ID, so `--chain A` featurizes 0 residues — omit `--chain`
  (all 197 files have exactly 1 chain id). (2) The ensemble writer fails on the
  reference PDB (0 Cα found) — irrelevant here: `--outputs rmsf -n 0` skips the
  ensemble and DynaProt-J entirely.
