# Protocol 04 — NMR S² (n=72, experimental)

**Question:** does the model's predicted flexibility track experimental NMR
order parameters (S², BMRB)?

**Set:** 72 proteins, 7,229 residues. Ground truth: BMRB S².
Packaged scores: `predictions/q2/bmrb_s2_comparison.json`.
Minimum shared values = 15 per protein.

**Model predictions:** Meltra evaluated at 300K (extrapolation below its 320K
floor — declare it). Competitors: WCN, ANM, BackFlip-2, DynaProt.

**Scoring:** per-protein Spearman between predicted RMSF (or −RMSF, since
high S² = rigid) and S²; **MEANS, not medians** (the packaged JSON reports
means). Paired Wilcoxon vs Meltra.

**Headline results (means):** WCN **0.3408**, Meltra **0.2836**, ANM 0.3028,
BackFlip-2 **0.3209**, DynaProt **0.3166**. WCN wins (p=2.38e-05);
BackFlip-2 and DynaProt both beat Meltra (p=0.00695 / 0.0158).
Meltra ties ANM (p=0.184).

**Limitations:** S² is a fast-timescale (ps–ns) order parameter; it does not
measure the same motion as microsecond RMSF. Means are reported here (not
medians) — do not mix the two when comparing with the B-factor protocol.
