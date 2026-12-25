# Protocol 03 — B-factors (n=300, experimental)

**Question:** does the model's predicted flexibility track experimental
crystallographic B-factors (CA atoms)?

**Set:** 300 proteins (PDB CA B-factors; 14 CIFs among the 300).
Ground truth: PDB B-factors. Packaged scores:
`benchmark/predictions/q2/bfactor_expansion_300.json` and
`benchmark/predictions/q2/door1_q2_classical_baselines.json`.

**Model predictions:** Meltra evaluated at 300K (extrapolation below its 320K
floor — declare it). Competitors: BackFlip-2, DynaProt, FlexPert-3D (300K
predictions), WCN and GDV (classical baselines). WCN/GDV are zero-parameter /
cheap baselines, not learned models.

**Scoring:** per-protein Spearman between predicted RMSF and CA B-factors;
median AND mean across the 300 proteins; paired Wilcoxon vs Meltra.
Never pool residues into a p-value.

**Headline results (medians):** WCN **0.6745**, GDV **0.6796**, Meltra@300K
**0.6115**, BackFlip-2 0.6206, DynaProt 0.6488. GDV is numerically highest;
WCN vs GDV is a tie (p=0.112). WCN beats Meltra (p=7.7e-23, Q2 file;
note: `bfactor_expansion_300.json` records 8.81e-23 for the same comparison —
the draft uses 7.7e-23 from the Q2 consolidated file). DynaProt beats Meltra
(p=2.1e-07). **The zero-parameter WCN and the cheap GDV beat all three
learned models on this observable.**

**Why (physics, not description):** the thermal-vibration fraction of the
B-factor is small (<10% at low temperature / low resolution, up to ~60% only
at high resolution + room temperature) and nearly protein-independent
(Na 2021, DOI 10.1002/prot.26165); the temperature coefficient is nearly
uniform across Cα, side chains, water and ligand, and normalised B has no
significant temperature dependence (de Sá Ribeiro & Lima 2025, DOI
10.1021/acsomega.5c04454). The B-factor measures packing more than dynamics —
so WCN wins because it measures what the observable actually measures.
(Standalone section: `paper/wcn_physics_section.md`.)

**Limitations:** B-factors conflate static disorder, crystal packing, and
dynamics; they are not a pure dynamics observable. Meltra@300K is an
extrapolation.
