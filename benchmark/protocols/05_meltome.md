# Protocol 05 — Meltome (n=227, experimental, NULL)

**Question:** does the model's predicted melting temperature (Tmid) track
cellular melting temperatures (Tm) from the Meltome atlas?

**Set:** 227 mdCATH domains unseen in training/validation (Meltome-unseen
after quarantine). Ground truth: cellular Meltome Tm (°C).
Packaged scores: `predictions/q2/meltome_baselines.json` and
`predictions/q2/meltome_bf2_dp.json`.

**Model predictions:** Meltra Tmid (predicted from the RMSF(T) curve);
BackFlip-2 and DynaProt Tmid analogues (same protocol, their 300K predictions).

**Scoring:** Spearman between predicted Tmid and cellular Tm across the 227
domains; bootstrap 95% CI; stratification tests (27 tests, Bonferroni).

**Headline result — NULL (field-wide):** Meltra Tmid Spearman **−0.008**
(95% CI [−0.145, +0.127], p=0.897; the re-analysis value −0.0087 is kept as
a footnote). BackFlip-2 **−0.0016** (p=0.980), DynaProt **+0.0669**
(p=0.315). **0/4 tests pass the signal rule.** The Meltome null is not
Meltra-specific — no model passes it.

**Rule (iron):** no rescue after failure. A null is reported as a null with
its CI — never smoothed over, never re-framed as a win.

**Limitations:** cellular Tm conflates stability, abundance, and
complex-formation; it is not a pure flexibility observable. The old
"−0.0108 true-MD" Meltome figure is NOT used (its source is unlocated and
it must not be cited).
