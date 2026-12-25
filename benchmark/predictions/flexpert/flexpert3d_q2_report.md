# FlexPert-3D Q2 B-factors — results (n=300, scored 2026-12-10)

Source tarball: `flexpert3d_q2.tar.gz` (12.5 MB, MD5 a997f26b4b51327d6b61b603e2a3319a),
uploaded by Ahmed 2026-12-10 02:21 EET. MD5 verified on receipt. Extracted to
`q2_run300/`. Scorer: `flexpert3d_q2_score.py` (n=300, updated 2026-12-10).
Verification: merged .txt checked independently — 300 proteins, 0 bad lengths,
0 bad values, 75,429 values total (8ak3_A 294, 5r63_A 211, 2oc5_A 222).
Headline Spearman/Pearson re-derived independently from the rows CSV — exact match.

## Headline (per-protein Spearman vs B-factor-derived RMSF, blank-icode residues only)

| model | Spearman mean | median | 95% CI mean | 95% CI median |
|---|---|---|---|---|
| FlexPert-3D | 0.5223 | 0.5434 | [0.5031, 0.5409] | [0.5233, 0.5578] |
| Meltra | 0.5723 | 0.6115 | [0.5534, 0.5907] | [0.5844, 0.6250] |
| BackFlip-2 | 0.5888 | 0.6206 | [0.5688, 0.6080] | [0.6009, 0.6476] |
| DynaProt | 0.6061 | 0.6488 | [0.5856, 0.6261] | [0.6246, 0.6688] |
| GDV | 0.6532 | 0.6796 | [0.6358, 0.6700] | [0.6614, 0.7020] |
| WCN | 0.6483 | 0.6745 | — | — |

FlexPert-3D Pearson: mean 0.5340, median 0.5594.

## Paired Spearman vs FlexPert-3D (n=300, Wilcoxon)

| comparator | median diff | mean diff | FlexPert wins | p |
|---|---|---|---|---|
| Meltra | −0.0528 | −0.0500 | 97/300 | 9.2e-11 |
| BackFlip-2 | −0.0674 | −0.0665 | 83/300 | 1.1e-17 |
| DynaProt | −0.0846 | −0.0838 | 59/300 | 9.0e-24 |
| GDV | −0.1243 | −0.1309 | 34/300 | 8.2e-39 |
| WCN | −0.1144 | −0.1260 | 51/300 | 6.4e-36 |

Paired Pearson: FlexPert ties Meltra (median diff −0.0061, p=0.075) and
BackFlip-2 (p=0.481); loses to DynaProt (p=0.0025), GDV (p=3.3e-33), WCN (p=8.0e-27).

## Verdict

FlexPert-3D falls on the SAME wall as the other learned models on B-factors:
it does NOT beat the cheap baselines (WCN/GDV) — it loses to them decisively
on ranking (p≈1e-36 / 1e-39) — and Meltra beats it on ranking (p=9.2e-11).
On Pearson it ties Meltra and BackFlip-2. This strengthens the paper's
field-wide claim: on single-temperature experimental observables (B-factors),
the cheap physics baselines beat every learned model tested (Meltra,
BackFlip-2, DynaProt, FlexPert-3D). Q1 (MD-RMSF target, n=196) was different:
FlexPert tied Meltra on ranking and won MAE — the B-factor target is harder
for learned models. Note: this Q2 scorer reports Spearman + Pearson only
(no MAE); the Q1 MAE win is a separate result and is NOT contradicted by Q2.

## Scoring details

- n_scored 300/300, n_skipped 0. Alignment: ca_keys 178, span 122 (as expected).
- 79 negative values (0.10% of 75,429) in 57 proteins, clipped to 0 at scoring
  (same rule as Q1, where 20 values / 0.04% were clipped).
- 73,218 scored residues total (blank-icode only).
- Units: FlexPert raw outputs are nm; clipped to 0, x10 to Angstrom at scoring.
- Headroom capture = 0 by construction (no temperature input).
