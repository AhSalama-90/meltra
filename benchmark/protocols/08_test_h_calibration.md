# Protocol 08 — TEST H / calibration (4 systems, experimental)

**Question:** does the model's temperature-dependent flexibility change
predict rotamer redistribution (a temperature-specific experimental signal),
and can simulation temperature be mapped to experimental temperature?

**Set (TEST H):** 4 systems, n=721 residues, 142 positives: CypA (n=122,
49 pos), Proteinase K (n=279, 31 pos), PTP1B (n=267, 37 pos), DHFR (n=53,
25 pos). Ground truth: multiconformer occupancies / rotamer redistribution
(Keedy 2015/2019, Du 2023, Thompson 2023).
Packaged scores: `predictions/test_h/test_h_consolidated_verdict.json`
(+ `predictions/q2/door1_q2_*.json` for the competitor controls).

**Model predictions:** Meltra ΔRMSF predictor P1 (−|ΔRMSF|) and the fixed
single-temperature control −Meltra RMSF(320K); RSA and WCN controls; −ANM
control; −BackFlip-2 control (CypA only).

**Scoring:** per-system AUROC with block-bootstrap 95% CI; pooled by
fixed-effect inverse-variance pooling on the logit scale (SE from the
block-bootstrap CI width, back-transformed). DESCRIPTIVE summary, not a formal
meta-analysis: the four systems use different windows and PK uses the
all-shared secondary. The four point estimates and their range are the
primary evidence. Random-effects sensitivity (DerSimonian–Laird): pooled
0.6225 [0.5648, 0.6769], Q=0.190, df=3, tau²=0, I²=0% — with k=4, I²=0% does
not prove homogeneity.

**Headline result — replicated weak positive, reframed as STATIC flexibility,
not temperature-specific:** pooled P1 AUROC **0.6224 [0.5659, 0.6757]**,
p=2.955e-05, Fisher p=0.00059. Per-system: CypA 0.6374, Proteinase K 0.6041,
PTP1B 0.6199, DHFR 0.6286 (range 0.604–0.637). Fixed control −Meltra
RMSF(320K): **0.6091** — essentially matching P1; the thermal component adds
nothing. RSA 0.5033 and WCN 0.5186 are null. Pooled −ANM 0.5338 is null.
−BackFlip-2 is CypA-only: 0.6016 [0.4699, 0.7199], p=0.0567, n=122,
49 positives — not significant.

**Do NOT put TEST H in the abstract as an experimental win.** It is an honest
secondary result. The system-selection list (proving no cherry-picking) is
still open in the draft.

**Calibration (separate leg):** fitted slopes b of T_sim = a + b·T_exp for
five legs (CypA 1.302, Proteinase K 0.776, trypsin 1.521, GlnBP bound 2.696,
GlnBP free 1.738 [null, CI includes identity]). The slopes and offsets
disagree; the disagreement IS the diagnostic. Frame as "Diagnostic of the
Simulation-to-Experiment Temperature Offset", never as a general calibration
function. Multi-temperature ADP anisotropy growth does not replicate
generally; scope ADP claims to T≥300K.
