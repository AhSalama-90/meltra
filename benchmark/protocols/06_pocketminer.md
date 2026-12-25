# Protocol 06 — PocketMiner (60 proteins, experimental)

**Question:** does the model's temperature-dependent flexibility change
(ΔRMSF) or its static flexibility enrich for cryptic pockets?

**Set:** 60 proteins (45 pocket + 15 negative; 999 positive / 1,547 negative
residues, pooled). Ground truth: PocketMiner cryptic-pocket labels.
Packaged scores: `predictions/q2/pocketminer_enrichment.json`.

**Model predictions:** Meltra ΔRMSF (450−320K) and static −Meltra RMSF(320K);
WCN, BackFlip-2, DynaProt (their 300K RMSF as the analogue — a single-T model
has no ΔRMSF; score it and state the asymmetry explicitly).

**Scoring:** AUROC (pooled and per-split). Cluster bootstrap 95% CI.
Report the label set for every number: the TEST split is n=563 pockets /
1,172 confirmed negatives; the pooled set is n_pos 999 / n_neg 1,547.
Do not mix the two.

**Headline results:** Meltra ΔRMSF AUROC **0.4117** (anti-enrichment, below
0.5). Static −Meltra RMSF(320K) **0.5595** [0.515, 0.608], p=5.85e-05.
WCN **0.7435**; BackFlip-2 0.5566; DynaProt 0.5773. WCN wins by 0.184 with
non-overlapping cluster CIs.

**Limitations (design):** no protein carries both labels 1 and 0, so
per-protein AUROC is impossible; the pooled 0.4117 cannot fully separate
anti-enrichment from different rank distributions. State this in every
table that cites the number.
