# Protocol 07 — Gromiha (173 pairs, experimental, NULL)

**Question:** are thermophile proteins predicted stiffer than their
mesophile partners (a thermostability signal)?

**Set:** 173 clean thermophile/mesophile pairs. Funnel: 373 raw → 373
validation → 241 MaxSub>85 → 180 thermo OGT≥60 → 180 meso filter → 173 Pfam
dedup. Ground truth: OGT + pair labels.
Packaged scores: `predictions/q2/gromiha_comparison.json`.

**Model predictions:** Meltra predicted RMSF at 320/348/379/413K;
BackFlip-2, DynaProt (300K predictions).

**Scoring:** per-pair difference in predicted RMSF (thermo − meso);
fraction of pairs where the thermophile is predicted stiffer; Wilcoxon
signed-rank per temperature.

**Headline result — NULL for Meltra:** thermophile predicted stiffer in only
52.6–54.3% of pairs (chance), Wilcoxon n.s. at all 4 temperatures.
320K mean d(RMSF thermo−meso) −0.0103 A, Wilcoxon p=0.566.
**Sole Q2 exception:** DynaProt on Gromiha 106/173 = 0.613, p=0.00047, vs
Meltra 0.526 — a crack, not a door (the edge CI lower bound is exactly 0.0,
a genuine discrete bootstrap percentile).

**Rule (iron):** no rescue after failure. A null is reported as a null.
