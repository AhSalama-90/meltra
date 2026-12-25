# Door 1 — FlexPert-3D Q1 report (unified split, 196 proteins, 300K RMSF)

**Date:** 2026-12-08. **Model:** FlexPert-3D (Kouba et al., ICLR 2025,
arXiv:2412.18275) — ProtT5 + LoRA, sequence + structure, predicts per-residue
RMSF directly at 300K. **Inference:** Kaggle GPU (T4), repo commit
`66c5adb348b53183a1e75e7f1ad5fdb395b6ba00`, 3D weights from HF mirror
`loschmidt/Flexpert_weights` (4,843,266,070 B, size-verified on Kaggle) +
ProtT5 base `Rostlab/prot_t5_xl_uniref50` (auto-downloaded on first run).
**Run:** 8 chunks, 196/196 proteins in ~30 min (launched ~03:34 EET, done
~04:04 EET). Three environment patches were needed on Kaggle (transformers
5.x import, biotite 2.0.0 `annotate_sse` signature, transformers 5.x `T5Stack`
signature) — all in the FlexPert code, none in the model or the outputs.
**Ground truth:** ATLAS replica-mean RMSF @300K (same as Meltra script 57 and
the BackFlip-2/DynaProt Q1 runs) — validated: median matches Meltra's
`true_median_A` EXACTLY (max |diff| = 0.00e+00) for all 196 proteins.
**Units:** FlexPert-3D outputs are in **nm**; converted ×10 to Å at scoring
time only. The raw `flexpert3d_q1_all.txt` was never edited.
**Peer review:** `flexpert3d_q1_peer_review.md` (independent plain-numpy
re-derivation from the per-protein CSV) — **PASS, all aggregates match
exactly** (mean/median, all subsets, all metrics, all paired p-values and
win counts).

## The headline (read this first)

**FlexPert-3D reproduces its published number, beats Meltra clearly on
magnitude (MAE), and does NOT beat Meltra on ranking (Spearman).**
On the 139-protein published test set it scores mean Pearson **0.8261** vs
the published **0.83** — a clean reproduction. Against Meltra on the same
196 proteins: Spearman is a **tie** (94/196 wins, p=0.736), Pearson is a
**marginal nominal win that does not survive multiple-comparison correction**
(110/196 wins, p=0.0219; Bonferroni threshold for 9 paired tests is 0.0056),
and MAE is a **decisive win** (147/196 wins, p=1.73e-11). On the clean
82-set it ranks **3rd of 4 on Pearson and Spearman** (behind BackFlip-2 and
DynaProt) and **2nd of 4 on MAE** (behind BackFlip-2 only).

**Caveat that must travel with the headline:** FlexPert-3D was trained on
ATLAS (in-distribution); Meltra is zero-shot on ATLAS. The MAE win is
therefore expected in one sense — an in-distribution model beating a
zero-shot one on magnitude at 300K is not surprising. The honest paper line
is: *"on ATLAS proteins, the ATLAS-trained FlexPert-3D beats the zero-shot
Meltra on magnitude (MAE) at 300K, ties it on rank correlation (Spearman),
and matches its own published Pearson"* — not *"FlexPert-3D beats Meltra"*
without the qualifier.

## Verification (tarball + predictions)

| Check | Result |
|---|---|
| Tarball MD5 | `80aedde3a5cca831a57b595861d0a338` — **MATCHES** the Kaggle-side MD5 |
| Tarball size | 434,110 B (~0.4 MB) |
| Contents | `flexpert3d_q1_all.txt`, `flexpert3d_q1_pdbs/` (196 PDBs), `run196.txt`, `flexpert_q1.log`, `inputs/unified197.txt` |
| Proteins in `.txt` | 196 headers; header set == `run196.txt` set; no duplicates; order matches `run196.txt` |
| `5vz0_A` | absent from both (excluded upfront, 1144 aa > 1023 aa limit) |
| Total values | 47,613 (matches the Kaggle-side check exactly) |
| Zeros | 0 / 47,613 |
| Unique values | 47,547 / 47,613 (99.86%) — genuinely varying, not repeated |
| Range | min −0.0330 nm, max 3.7936 nm, mean 0.1594 nm (= 1.594 Å) |
| Negative values | **20 values in 13 proteins** (min −0.0330 nm = −0.33 Å) — clipped to 0.0 before scoring (see below) |
| Length mismatches | **0** — every prediction length matches its ATLAS TSV row count; 196/196 scored |
| Ground-truth validation | max \|true-median diff vs Meltra\| = **0.00e+00** (exact, same as BackFlip-2) |
| Per-protein lengths | min 39, max 888, mean 242.9 residues |

**Negative-value clip.** 20 of 47,613 predicted values (0.04%) are slightly
negative (min −0.33 Å). RMSF cannot be negative physically; this is a known
regression artifact (the model output is not constrained to be positive, so
very rigid residues get a small negative prediction). All 20 were clipped to
0.0 **before** scoring, and the clip is recorded here and in the JSON. The
clip is too small to move any headline number (20 values out of 47,613, all
within 0.33 Å of zero); it is stated for audit completeness, not because it
matters numerically.

**PDB defect (flagged, does not block scoring).** The 196 output PDBs are
unusable as structure files: **60/196 are 0 bytes** (completely empty) and
**136/196 are 80 bytes** (a single `CRYST1` line, no `ATOM` records). **0/196
contain coordinates or B-factors.** This is a FlexPert `predict.py` output
quirk (the PDB writer emits the header but no atoms, or an empty file). The
`.txt` predictions — the scored artifact — are complete and unaffected, so
Q1 scoring proceeds normally. The PDBs are preserved in the tarball for the
record, but no Q1 or Q2 result in this report depends on them. (If a future
Q2 test needs FlexPert-3D B-factors from a PDB, this defect must be fixed
first; the `.txt` values are the usable output.)

## Q1 results (bootstrap 95% CIs, 10,000 resamples, seed 20261206)

### Union 196 — all scored proteins (n=196)

| Metric | FlexPert-3D mean [CI] | median [CI] | Meltra mean / median | Paired median diff | Wins | Wilcoxon p |
|---|---|---|---|---|---|---|
| Spearman | 0.7644 [0.748, 0.780] | 0.7874 [0.769, 0.800] | 0.7621 / 0.7924 | −0.0050 | 94/196 | 0.736 (n.s.) |
| Pearson | 0.8281 [0.810, 0.844] | 0.8647 [0.841, 0.880] | 0.8117 / 0.8535 | +0.0073 | 110/196 | 0.0219 (nominal) |
| MAE (Å) | 0.6969 [0.553, 0.913] | 0.4075 [0.383, 0.437] | 0.8336 / 0.6266 | −0.1656 | 147/196 | 1.73e-11 |

### Clean 82-set — DynaMode 82 (n=82; the common comparison set)

| Metric | FlexPert-3D mean [CI] | median [CI] | Meltra mean / median | Paired median diff | Wins | Wilcoxon p |
|---|---|---|---|---|---|---|
| Spearman | 0.7580 [0.733, 0.782] | 0.7872 [0.751, 0.807] | 0.7441 / 0.7711 | −0.0001 | 41/82 | 0.603 (n.s.) |
| Pearson | 0.8367 [0.812, 0.861] | 0.8636 [0.828, 0.885] | 0.8122 / 0.8496 | +0.0115 | 49/82 | 0.0318 (nominal) |
| MAE (Å) | 0.5298 [0.462, 0.604] | 0.4055 [0.375, 0.448] | 0.8422 / 0.5973 | −0.1752 | 63/82 | 7.69e-08 |

### FlexPert 139-set — published test set (n=138; 5vz0_A excluded)

| Metric | FlexPert-3D mean [CI] | median [CI] | Meltra mean / median | Paired median diff | Wins | Wilcoxon p |
|---|---|---|---|---|---|---|
| Spearman | 0.7639 [0.745, 0.783] | 0.7870 [0.760, 0.808] | 0.7754 / 0.8054 | −0.0155 | 62/138 | 0.106 (n.s.) |
| Pearson | 0.8261 [0.806, 0.846] | 0.8667 [0.841, 0.882] | 0.8177 / 0.8593 | +0.0047 | 74/138 | 0.28 (n.s.) |
| MAE (Å) | 0.7993 [0.602, 1.091] | 0.4139 [0.385, 0.470] | 0.8481 / 0.6316 | −0.1636 | 99/138 | 4.72e-06 |

**Published-number reproduction.** FlexPert-3D's published Table 3 number is
mean per-protein Pearson **0.83** on the 139-set (n=139). Our re-run scores
**0.8261** on the 138 scored proteins (5vz0_A excluded by the 1023-aa limit).
Difference −0.0039 — the published number reproduces. (The 1-protein
difference in n cannot move the mean by more than ~0.001; the reproduction is
exact within that bound.)

## The 139-set is NOT a clean comparison (read this before citing it)

FlexPert-3D was **trained on ATLAS** (its training split). The 139-set is its
own published test set — the proteins it was evaluated on in the paper — so
the 139-set numbers above measure **in-distribution test performance**, not
zero-shot performance. Meltra, by contrast, is **zero-shot on ATLAS**
(trained on mdCATH, never saw ATLAS). The 139-set is therefore not a clean
head-to-head: it is FlexPert-3D's home turf against Meltra's zero-shot
performance. The 139-set is reported here as a **reproduction check** (it
reproduces the published 0.83) and for completeness — **do not present the
139-set as a clean FlexPert-3D win over Meltra**. The honest comparison set is
the clean 82-set, where all four models are scored on identical proteins
(with the standing caveat that BackFlip-2, DynaProt, and FlexPert-3D are all
ATLAS-trained while Meltra is zero-shot).

## How it compares to BackFlip-2 and DynaProt (clean 82-set, means)

| Model | Pearson mean | Spearman mean | MAE mean (Å) | ATLAS-trained? |
|---|---|---|---|---|
| BackFlip-2 | **0.8749** | **0.8522** | **0.5020** | yes (AlphaFlow split) |
| DynaProt | 0.8493 | 0.8220 | 0.6139 | yes (AlphaFlow split) |
| FlexPert-3D | 0.8367 | 0.7580 | 0.5298 | yes (ATLAS split) |
| Meltra | 0.8122 | 0.7441 | 0.8422 | **no (zero-shot)** |

(BackFlip-2 and DynaProt 82-set numbers from `backflip_q1_report.md` and
`dynaprot_q1_report.md`, cited not recomputed. Meltra 82-set numbers from the
Door 1 design doc / Meltra ATLAS rows.)

**FlexPert-3D ranks 3rd of 4 on Pearson and Spearman, 2nd of 4 on MAE.**
It is the weakest of the three ATLAS-trained models on ranking (Spearman
0.7580 vs DynaProt 0.8220 vs BackFlip-2 0.8522) but the second-best on
magnitude (MAE 0.5298 Å, behind BackFlip-2's 0.5020 Å and ahead of
DynaProt's 0.6139 Å). It beats Meltra only on MAE among the three metrics —
and on MAE it beats Meltra decisively (0.5298 vs 0.8422 Å on the 82-set,
p=7.69e-08).

## Verdict (plain)

- **Does FlexPert-3D beat Meltra on ranking? No.** Spearman is a tie on all
  three sets (p=0.736 / 0.603 / 0.106). Pearson is a nominal win on the
  union and the 82-set (p=0.0219 / 0.0318) that **does not survive
  Bonferroni correction** for 9 paired tests (threshold 0.0056) and is a tie
  on the 139-set (p=0.28). Treat Pearson as a tie.
- **Does FlexPert-3D beat Meltra on magnitude? Yes, decisively.** MAE wins
  on all three sets (p=1.73e-11 / 7.69e-08 / 4.72e-06), all surviving
  Bonferroni. FlexPert-3D's MAE is roughly 0.14–0.31 Å lower than Meltra's
  (mean) on every set.
- **Is the 139-set clean? No.** It is FlexPert-3D's own published test set
  and reproduces its published 0.83 — but FlexPert-3D is ATLAS-trained, so
  the 139-set is in-distribution for it and zero-shot for Meltra. Cite the
  139-set as a reproduction, not as a clean win.
- **Field position.** FlexPert-3D is a mid-field 300K RMSF predictor: behind
  BackFlip-2 and DynaProt on ranking, ahead of DynaProt on MAE, and ahead of
  Meltra on MAE only. Like every other model in Door 1 so far, it is
  single-temperature — see below.

## Temperature / headroom

**No temperature input** (verified: no T argument in the model/config/scripts;
trained on ATLAS MD at 300K; the paper itself tested on mdCATH at 320–450K
and reported performance degrading with temperature). Headroom capture =
**0 by construction** (single-temperature model). The 300K MAE win does not
extend to the thermal question — that is the paper's point, not a
contradiction: FlexPert-3D is a competent 300K RMSF predictor, and it still
cannot capture the 0.4397 headroom, because no current predictor takes
temperature.

## Setup notes (for reproducibility)

- **Kaggle environment patches (3, all in FlexPert code, none in the model
  or outputs):** (1) `models/T5_encoder_per_token.py` — wrapped the
  `transformers.utils.model_parallel_utils` import in try/except (transformers
  5.20.2 removed it); the fallbacks never execute during inference
  (`predict.py` never calls `parallelize()`). (2)
  `data/scripts/data_utils.py` — `annotate_sse(array_stack[0],
  chain_id=letter)` → chain-filtered `annotate_sse(...)` (biotite 2.0.0
  removed the `chain_id` argument); the SSE value is dead code in inference
  (`parse_PDB_biounits` ignores it). (3) `models/T5_encoder_per_token.py` —
  `T5Stack(encoder_config, self.shared)` → `T5Stack(encoder_config)` +
  `set_input_embeddings(self.shared)` (transformers 5.x removed the
  `embed_tokens` argument). A transformers 4.44.2 downgrade was attempted and
  **abandoned** (no prebuilt `tokenizers` wheel for Python 3.13; do not retry).
- **Smoke test passed first** (1bxy_A, 60 values, 77 s) before the full run.
- **Disk:** 20.9 GB free at start, 16.0 GB free after the run — no disk
  pressure (the ~17 GB estimate was pessimistic; ProtT5 + weights fit
  comfortably).
- **Run driver:** `run_flexpert_q1.py` (resumable, per-chunk), 8 chunks
  (25, 25, 25, 25, 25, 25, 25, 21). Monitor showed 0/196 at the first check
  (normal — first chunk still loading the model) and 196/196 at 02:04 UTC.
- **Scoring:** `flexpert3d_q1_score.py` (this folder) — reads the bundle
  RMSF TSVs, replica-mean ground truth, clip-then-×10, per-protein
  Spearman/Pearson/MAE, bootstrap 10,000 resamples seed 20261206, paired
  Wilcoxon vs Meltra rows. No GPU, CPU-only, ~9 s.

## Files

- `flexpert3d_q1.tar.gz` (434,110 B, MD5
  `80aedde3a5cca831a57b595861d0a338`) — the uploaded Kaggle tarball, preserved
- `flexpert3d_q1_all.txt` (990,266 B, 196 proteins, values in nm — raw, never edited)
- `flexpert3d_q1_pdbs/` (196 PDBs — 60 empty, 136 CRYST1-only; see PDB defect)
- `run196.txt`, `flexpert_q1.log`, `inputs/unified197.txt`
- `flexpert3d_q1_score.py` (scoring script)
- `flexpert3d_rows_union196.csv` (196 rows: domain, n_residues, spearman300, pearson300, mae300_A)
- `flexpert3d_q1_results.json` (all subsets + paired comparisons + verification)
- `flexpert3d_q1_scoring.log`
- `flexpert3d_q1_report.md` (this file), `flexpert3d_q1_peer_review.md`

## Q2 next for FlexPert-3D

The `.txt` predictions are the usable output (the PDBs are not). Q2 tests
that need only per-residue RMSF can proceed from `flexpert3d_q1_all.txt`
(B-factor n=300, S² n=72, Meltome-227, PocketMiner, Gromiha) using the same
scripts/labels Meltra used — but the Q2 input bundles are **not yet
prepared** (the main FlexPert cells covered Q1 only; Q2 needs separate input
bundles). Any Q2 test that needs a PDB with B-factors is **blocked on the
PDB defect** until the `predict.py` PDB writer is fixed. Q2 is a separate
decision (Ahmed) — this report covers Q1 only.
