# Protocol 02 — ATLAS 300K (RMSF ranking + magnitude, zero-shot)

**Question:** does the model predict per-residue RMSF at 300K on ATLAS
proteins it was not trained on?

**Set:** ATLAS n=1,938 proteins at 300K (full set, supplementary) and
Strict OOD n=866 (headline). Strict OOD = no MMseqs2 hit ≥30% AND no Foldseek
hit with TM ≥0.5 against the Meltra train set. Masks:
`splits/atlas_masks.json`. Leakage: `leakage/atlas_leakage_check.json`.

**Ground truth:** ATLAS MD RMSF @300K (replica-mean). Packaged per-domain
scores: `predictions/meltra/atlas_eval.jsonl` (1,938 rows). Raw RMSF
(~3.5 GB): see `ground_truth/POINTERS.md` + `ground_truth/extract_ground_truth.py`.

**Model predictions:** Meltra frozen checkpoint `weights/best_val.pt`,
evaluated at 300K (extrapolation below its 320K training floor — declare it).
Competitors on the Q1 unified split (197 proteins = FlexPert 139 + DynaMode 82,
24 overlap): BackFlip-2, DynaProt, FlexPert-3D (see `predictions/`).
Unified-split IDs: `splits/ids_flexpert139.txt`, `splits/ids_dynamode82.txt`.

**Scoring:** per-protein Spearman and Pearson, MAE in Angstrom; mean AND
median; bootstrap 95% CI (10,000 resamples). Match each baseline on ITS
aggregation (TABLE RULE): report Meltra mean and median side by side; footnote
n + in-distribution vs zero-shot. Paired Wilcoxon where the same proteins are
scored. Never write p=0.0.

**Headline results:**
- Meltra ATLAS full n=1,938 (supplementary): Spearman mean/median
  **0.7689/0.7975**, Pearson **0.8142/0.8523**, MAE **0.8668/0.6123 A**.
- Meltra Strict OOD n=866 (headline): Spearman **0.7756/0.8021**, Pearson
  **0.8293/0.8646**, MAE **0.9081/0.6583 A**. MAE is WORSE on Strict OOD —
  never say "better on every metric".
- Q1 clean 82-set (means): BackFlip-2 Pearson 0.8749 / Spearman 0.8522 /
  MAE 0.5020 A; DynaProt 0.8493 / 0.8220 / 0.6139 A; FlexPert-3D 0.8367 /
  0.7580 / 0.5298 A; Meltra 0.8122 / 0.7441 / 0.8422 A.
  FlexPert-3D reproduces its published 0.83 on the 139-set (0.8261, n=138).
- The 139-set headlines for BackFlip-2/DynaProt are CONTAMINATED (107/139 in
  their AlphaFlow-split training) — never cite them as clean.

**Limitations:** MMseqs2 recorded hits ≥30% only, so 1,427 domains are "no hit
at ≥30%", not measured identities below 30%. 36 ATLAS domains have no Foldseek
hit; 34 land in Strict OOD by the missing-hit default, not measured TM<0.5.
Sensitivity (measured-TM-only Strict OOD, n=832): Spearman 0.7830/0.8066,
MAE 0.8402/0.6440 A — the 34 missing-hit domains LOWER the headline.
Non-OOD domains are 1,072/1,938 = 55.3% homologous to train.
