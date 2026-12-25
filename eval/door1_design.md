# Door 1 — Field-wide comparison (Nature Methods Analysis test): DESIGN

**Ordered:** Ahmed, 2026-12-06. **Status:** DESIGN + availability gate running (6 checks in parallel).
**Question:** does the WHOLE protein-dynamics field fall in the same traps as Meltra,
or does some model capture the headroom Meltra misses?
**Meltra reference:** headroom = median per-domain (ceiling − oracle) = **0.3901** on
test-529 (n=529); Meltra captures **~0–7%** of it (TEST B: Meltra@450K median 0.4850
vs Meltra@320K 0.4851 on true 450K — essentially equal).
**Rules:** inference-only with published weights — NO retraining. No model is promised
before its weights are verified available. DynaMode is KNOWN-BLOCKED (no public weights,
do not retry). aSAMt is NOT re-run here (its split sample is decided separately).
**Peer review:** re-derive every headline number from raw files; state n and CIs;
never smooth over a null; never write p=0.0.

## 1. The three questions (do not conflate them)

| Q | Question | Set | Ground truth | Who can play |
|---|---|---|---|---|
| Q1 | 300 K RMSF ranking + magnitude | Unified split, 197 proteins (FlexPert 139 + DynaMode 82, 24 overlap) | ATLAS MD RMSF @300K | ALL models (single-T and thermal) |
| Q2 | Experimental observables | B-factor n=300; NMR S² n=72; Meltome n=227; PocketMiner 60 proteins; CypA multi-temp; Gromiha 173 pairs | PDB B-factors / BMRB S² / cellular Tm / PocketMiner labels / Keedy CypA / thermophile pairs | ALL models (300K predictions; thermal models also at their floor) |
| Q3 | **Headroom capture (KEY NEW TEST)** | mdCATH test-529 (n=529) | True MD RMSF @320K and @450K | Thermal models only in the strict sense; single-T models score 0 by construction (see §4) |

## 2. Q1 — Unified split (already built, do not rebuild)

- IDs: `results/full/unified_split/ids_flexpert139_backflip2_table1.txt` (139),
  `results/full/unified_split/ids_dynamode82.txt` (82). Overlap 24; union 197.
- Meltra rows (script 57, best_val.pt MD5 `6cb1ca062df86fc62a9314e5576486ad`):
  `meltra_rows_flexpert139_backflip2_table1.csv`, `meltra_rows_dynamode82.csv`.
- Meltra reference (300K, verified 2026-12-05, bootstrap 95% CIs):
  - 139-set: Pearson mean 0.8125 [0.788, 0.837], MAE mean 0.8822 Å [0.772, 1.012];
    Spearman mean 0.7715, median 0.8041.
  - 82-set: Pearson median 0.8496 [0.808, 0.881], MAE median 0.5973 Å [0.525, 0.688];
    Spearman mean 0.7441, median 0.7711.
- Published competitor constants on the SAME sets (for context until re-run):
  BackFlip-2 139-set mean Pearson 0.87, MAE 0.58 Å; 82-set median Pearson 0.89,
  MAE 0.35 Å (Table 2 NOT re-verified from primary text — verify during this task).
  DynaProt 139-set median Pearson 0.865 (arXiv:2509.01038 Table 1).
  DynaMode 82-set median Pearson 0.734 (verified from arXiv:2607.04134 Table 2).
  Context on the 82-set (DynaMode Table 2, same caveat): TEMPO 0.890, AlphaFlow-MD 0.600,
  MDGen 0.500, Oracle 0.910.
- Metric rule (TABLE RULE, binding): report Meltra-style mean AND median side by side;
  match each baseline on ITS aggregation; footnote n + in-distribution vs zero-shot.
- Leakage note: 139-set has 5/139 chains with an mdCATH domain (4 in Meltra train);
  sensitivity excluding all 5 (n=134): Pearson mean 0.8176, MAE 0.8960 — verdict
  unchanged. 82-set overlap 0/82 — fully clean for Meltra. For EACH competitor, record
  its training set and flag any overlap with the 139/82 sets (chain level first,
  sequence level if data allows).

## 3. Q2 — Experimental tests (same tests Meltra was run on, same scoring code)

For each test, the competitor's per-residue prediction is scored by the SAME script /
labels Meltra used. Inputs are the PDB files the test already uses (no new structures).

| Test | n | Ground truth (file) | Meltra headline (verified) | Scoring script / labels |
|---|---|---|---|---|
| B-factors | 300 proteins | PDB CA B-factors (14 CIFs among the 300; list `research_notes/bfactor_pdb_list_300.txt`) | Meltra@300K Spearman median 0.6115, mean 0.5725 (WCN 0.6745 median — WCN wins, p=8.8e-23) | script 76 (`model/bfactor_expansion_300.json`) |
| NMR S² | 72 proteins, 7,229 residues | BMRB S² (script 79) | Meltra@300K mean Spearman 0.2836 (WCN 0.3408 — WCN wins, p=2.38e-05; Meltra ties ANM, p=0.184) | script 79 (`model/bmrb_s2_comparison.json`) |
| Meltome | 227 domains | Cellular Meltome Tm (°C) | Tmid_pred vs Tm Spearman −0.0087, 95% CI [−0.147, +0.127], p=0.897 — NULL (0/27 stratification tests pass Bonferroni) | `meltome_stratification/` (script 90 inference + 91 stratify) |
| PocketMiner | 60 proteins (45 pocket + 15 negative; 999 pos / 1,547 neg residues) | PocketMiner cryptic-pocket labels | ΔRMSF AUROC ≈ 0.41, cluster 95% CI [0.37, 0.45] — anti-enrichment (below 0.5) | `pocketminer/` (`pocketminer_enrichment.json`, RSA check alongside) |
| CypA multi-temp | 1 protein, 9 temps 100–310K (Keedy 2015) | CA B-factors + multiconformer occupancies | Global slope >240K calibrated (0.00202 vs 0.00212 Å/K) is the win; per-residue 0.135 n.s.; multiconformer −0.32 (p=3.3e-05, anti-correlation); TEST H (calibration): −\|ΔRMSF\| AUROC 0.6374 [0.5224, 0.7214], p=0.0097 — weak positive, does NOT survive Bonferroni | script 85 (`cypa/cypa_results.json`); calibration `results/full/calibration/` |
| Gromiha | 173 clean thermophile/mesophile pairs | OGT + pair labels | NULL — thermophile predicted stiffer in only 52.6–54.3% (chance), Wilcoxon n.s. at all 4 temps | script 89 (`gromiha/results.json`, `clean_pairs.json`) |

Notes:
- Single-temperature competitors predict at 300K (their only temperature). Meltra's
  300K numbers on B-factor/S² are curve extrapolations below its 320K floor — state
  that wherever Meltra@300K is compared to a native-300K model.
- PocketMiner uses Meltra ΔRMSF (450−320K). A single-T competitor has no ΔRMSF; its
  analogue is its 300K RMSF (or |RMSF| ranking) against the same labels — score it
  and state the asymmetry explicitly. Do NOT invent a Δ for a model that has none.
- CypA/Gromiha/Meltome are the tests where a model could in principle show a
  temperature-specific or thermostability signal; a single-T model can only show a
  static-flexibility signal there. Report which one each number is.
- WCN and GDV stay in the table as the cheap classical baselines (WCN wins B-factor
  and S²; GDV wins ATLAS-300K Spearman on the honest n=886 split, 0.7684 vs 0.7398).

## 4. Q3 — Headroom capture (KEY NEW TEST, pre-registered here)

**Definition.** On mdCATH test-529 (n=529, 62,149 residues):
- headroom = median per-domain (ceiling − oracle) = **0.3901**
  (means: 0.4574). True RMSF = replica-mean from
  `data/mdcath/extracted/<d>/<d>_RMSF_allT.npz` (already used for Task 7 + self-rerank).
- For a model M: A = median per-protein Spearman(M@450K, true@450K);
  B = median per-protein Spearman(M@320K, true@450K);
  captured = (A − B) / headroom. Also report the mean version.
- Meltra reference (verified 2026-12-05, self-rerank check): A median 0.4850, B median
  0.4851 → captured ≈ 0 (median); means A 0.4537, B 0.4222 → captured ≈ 7%.
- **Single-temperature models:** they have no T input, so M@450K ≡ M@300K ≡ M@320K
  (the same prediction evaluated against true@450K). Captured = 0 BY CONSTRUCTION.
  Report it as "0 (by construction — no temperature input)", not as a measured zero.
  The informative comparison is whether ANY thermal model (or temperature-conditioned
  generative model) scores captured >> 0.
- **Generative models (BioEmu / AlphaFlow / ESMFlow):** captured is computable ONLY if
  the model accepts temperature as a sampling/input parameter. If it does: generate
  ensembles at 320K and at 450K (same sample count and protocol at both temps),
  compute CA RMSF per residue from each ensemble (alignment + pooling exactly as
  ATLAS RMSF is built — state the protocol), then A/B/captured as above.
  If it does not accept temperature: captured = 0 by construction (same as single-T).
- **Sample-count rule for ensembles:** fix ONE sample count per model before running
  (paper-recommended count if stated, else n=250 snapshots like the aSAMt protocol),
  and use the SAME count at both temperatures. Report the count and the RMSF
  convergence check (split-half Spearman of the ensemble RMSF) — an unconverged
  ensemble RMSF is not a measurement.
- **What decides the NM Analysis claim:** if every model (including any thermal one)
  captures ~0% of the 0.3901 headroom AND the field also falls in the Q2 traps
  (WCN/GDV competing at 300K, nulls on Meltome/PocketMiner), the paper's claim is
  "the field's benchmark is misleading" — a field-wide result. If ANY model captures
  a substantial fraction (pre-registered bar: captured ≥ 25% with the median version),
  the claim narrows to "Meltra misses it, but model X captures it" — and that model
  becomes the positive control the paper must explain, not hide.

## 5. Per-model status (availability gate — FILLED AS CHECKS LAND)

| Model | Weights | Code | Thermal? (T input) | Verdict | Next step |
|---|---|---|---|---|---|
| BackFlip-2 | MPDL Keeper, public ungated, HEAD/Range-verified (2.1 ATLAS 11,880,984 B, MD5 5ccb7a95d30afaee071253cd5c84cfa4; mdcath 11,892,712 B; joint 11,904,316 B; config 4,101 B). Downloaded to `models/backflip-2.1/` (exact size match). | github.com/graeter-group/backflip (last commit 887c6a7, 2026-09-09). License: MIT text but GitHub reports NOASSERTION — treat as MIT-with-caveat. | **NO** — no T argument; single-T (300K). ATLAS MD 300K. | **AVAILABLE — Q1 DONE 2026-12-06** (see `backflip_q1_report.md`; peer review PASS) | CPU-ok, 965K params, 197/197 in 576 s. **82-set CLEAN (n=82, its held-out test): wins all 3 metrics** (Pearson 0.8749 vs Meltra 0.8122, p=2.13e-06; Spearman 0.8522 vs 0.7441; MAE 0.5020 vs 0.8422 Å) — reproduces paper Table 2 exactly (median 0.8908 vs 0.89; MAE 0.3451 vs 0.35 Å). **139-set CONTAMINATED (107/139 in AlphaFlow train — the released ckpt was trained on the AlphaFlow split, NOT FlexPert)**: headline 0.9412/0.4063 must NEVER be cited as a clean win; clean32 Pearson 0.8919 (WIN, p=0.00155, unlike DynaProt's tie), clean24 0.8984 (p=0.0059). **Paper Table 1 (0.87/0.58) is NOT reproducible from the released weights** (FlexPert-split-trained model, not released — would need retraining). Headroom capture = 0 by construction. Q2 next (saved RMSF + covariance files, no re-inference). |
| DynaProt | HF mihirbafna/dynaprot, public ungated, HEAD-verified (M 11.5 MB + J 45.9 MB, MIT; manifest SHA-256s recorded) | github.com/MihirBafna/dynaprot (last push 2026-08-23) | **NO** — no T argument; single-temperature | **AVAILABLE — Q1 DONE 2026-12-06** (see `dynaprot_q1_report.md`) | `dynaprot predict <pdb> -o out/ --num-samples 250 --device cpu` (CPU-ok, ~0.02 s/protein, no ESMFold/AF dep). **Q1 result:** 82-set (clean, its held-out test) DynaProt wins all 3 metrics (Pearson mean 0.8493 vs Meltra 0.8122, p=0.00219; Spearman 0.8220 vs 0.7441; MAE 0.6139 vs 0.8422 Å). 139-set headline (0.8706 vs 0.8125) is **CONTAMINATED: 107/139 in its train set** — clean n=32: Pearson TIE (0.8306 vs 0.8372, p=0.846), MAE win (0.6606 vs 0.8626, p=0.014). Headroom capture = 0 by construction. Paper: arXiv:2509.01038 v2 (ICLR 2026); Table 2 median 0.865 / 75th pct 0.930 on FlexPert 139 (FlexPert-split checkpoint NOT published — do not present the public ckpt's 139 number as 0.865). Q2 next (same saved RMSF files, no re-inference). |
| BioEmu | HF microsoft/bioemu, public ungated, HEAD 200 (v1.0 125 MB, v1.1 default 125 MB = Science paper, v1.2 143 MB). First run ALSO auto-downloads ~3.5 GB AlphaFold2 weights. | github.com/microsoft/bioemu (MIT, 899 stars) — **ARCHIVED 2026-10-21, no longer maintained** (superseded by BioEmu2; do not substitute BioEmu2 numbers). | **NO** — zero occurrences of "temperature" in sample.py / MODEL_CARD; samples a single ~300K equilibrium. | **AVAILABLE — GPU-only, expensive** | `pip install bioemu[cuda]`; `python -m bioemu.sample --sequence <SEQ> --num_samples 1000 --model_name bioemu-v1.1`. GPU effectively required (A100 80GB reference; no min VRAM stated). Input: sequence, monomers only. Output: backbone ensembles (topology.pdb + samples.xtc); RMSF computed from xtc. Samples: 1,000 practical minimum (paper used 10,000). Compute: ~50 GPU-h for 82 proteins at ~300 aa (1,000 samples). **CORRECTION: the BioEmu paper reports NO RMSF correlation** — the "0.886–0.904" range is third-party (Mac-Diff SI median 0.905, n=12 fast-folders; CoMoFlow ATLAS n=82: r=0.83, MAE 1.29 Å, median RMSF 2.34 vs MD 1.48 Å — systematic overestimation). BioEmu's own numbers: free-energy MAE 0.91 kcal/mol (n=17 CATH). Headroom capture = 0 by construction. |
| AlphaFlow | HF bjing-mit/alphaflow, public ungated, HEAD-checked (md_base 381,805,175 B; distilled same; templates 390 MB; 12l 125 MB). No separate AlphaFold download for inference. Precomputed ensembles zip (770 MB, 250×82) also live — Table 1 reproducible WITHOUT inference. | github.com/bjing2016/alphaflow (MIT, 550 stars, last commit 2026-03-22). | **NO** — no T argument in predict.py; trained on ATLAS MD at 300K only. | **AVAILABLE — GPU-only, MSA needed** | `python predict.py --mode alphafold --input_csv <csv> --msa_dir <dir> --weights <pt> --samples 250 --outpdb <dir>`. Needs MSAs (not shipped; generate via mmseqs_query/ColabFold). Deps: Python 3.9, torch 1.12.1+cu113 (stale pins — setup friction). GPU required (≥16 GB floor, 24 GB safe — estimate). Output: ensemble PDBs only; RMSF via `scripts.analyze_ensembles`. Compute: ~4 GPU-s/sample full / ~0.9 distilled → 250×82 ≈ 23 GPU-h full / ~5 GPU-h distilled. Cheapest path: download the precomputed-ensembles zip, run analyze_ensembles only (zero GPU). **CORRECTION: the 0.600 is the GLOBAL RMSF Pearson (pooled across all residues/targets), NOT a median of per-target correlations** — the per-target median is 0.85 (Full) / 0.81 (distilled). DynaMode Table 2's "medians" caption is loose for this column. Like-for-like vs Meltra's per-target median Pearson (0.8523) is 0.85 — effectively TIED, not 0.600 vs 0.8523. Do not quote 0.600 as a per-target median. AlphaFlow is NOT zero-shot on ATLAS (trained on the ATLAS train split). Headroom capture = 0 by construction. |
| ESMFlow | HF bjing-mit/alphaflow/params/, public ungated, HEAD-checked (6 files, each ~2.78 GB: pdb/md/md_templates base + distilled). No separate ESMFold weights needed (the .pt bundles ESM-2). Stale Google-storage links are DEAD (404) — use HF only. Pre-sampled ensembles on HF under samples/. | Lives INSIDE the AlphaFlow repo (github.com/bjing2016/alphaflow, `--mode esmfold`). No standalone repo. Paper arXiv:2402.04845 (same as AlphaFlow, ICML 2024). | **NO** — no T argument (`--tmax` is flow-matching time, NOT physical temperature). MD variants trained on ATLAS at 300K only. | **AVAILABLE — GPU-only, heavy** | `python predict.py --mode esmfold --input_csv <csv> --weights esmflow_md_base_202402.pt --samples 250 --outpdb <dir>`. Sequence only, no MSA. Output: multi-model PDB per protein; RMSF computed from ensemble. Deps: Python 3.9, torch 1.12.1+cu113 (old pins). GPU mandatory; VRAM undocumented — estimate ≥24 GB (3B ESMFold trunk fp32), A100 40GB safe. Compute (AlphaFlow timing as proxy): 250×82 ≈ 216 GPU-h base / ~22 GPU-h distilled. Prefer distilled MD+Templates if template PDBs available (best numbers, 10× faster). Published (Table 4, App C.2, n=82): ESMFlow-MD per-target RMSF Pearson 0.76 (full) / 0.74 (distilled); MD+Templates 0.90 / 0.87. All-atom RMSF 2.16 Å vs truth 1.70 (MD — overestimates). Headroom capture = 0 by construction. |
| FlexPert-3D | CTU server, public ungated, HEAD 200 + Range 206 (3D 4,843,266,070 B; seq 4,842,603,885 B) + HF mirror loschmidt/Flexpert_weights (byte-identical). Plus ProtT5 base (Rostlab/prot_t5_xl_uniref50) from HF on first run. Total ~9.7 GB + ProtT5. | github.com/KoubaPetr/Flexpert (MIT, last commit 66c5adb, 2026-03-24). | **NO** — no T argument anywhere; trained on ATLAS at 300K. Paper tested on mdCATH (320–450K) and performance degrades with T (App F). | **AVAILABLE — GPU as shipped** | `python3 predict.py --modality 3D --input_file <...> --splits_file data/atlas_splits.json --split test` (flags verified). Deps: torch (unpinned), transformers, peft, ProDy, Bio, biotite, datasets, scipy, sklearn. GPU as shipped (cuda:0 hard-coded; CPU needs a config edit, not verified). Sequences >1023 aa are skipped. Outputs: per-residue RMSF .txt + PDB with B-factor column. **UNITS CAVEAT: FlexPert trained in nm; raw outputs are nm** — compare against ATLAS RMSF in nm (or ×10 to Å); do not mix units. Published (Table 3, §5.1, n=139): mean per-protein Pearson 0.83 (verified from arXiv:2412.18275v2); FlexPert-Seq 0.78; inter-replica bound 0.88. Headroom capture = 0 by construction. |
| DynaMode | NO public weights (known) | repo exists, splits used | n/a | **BLOCKED — do not retry** | use its published Table 2 constants only |
| aSAMt | (separate decision) | — | — | EXCLUDED from Door 1 | — |

## 6. Inference plan template (one block per model, filled when AVAILABLE)

- Inputs: exact PDB/sequence list (unified split 197 + Q2 test inputs), where they live.
- Command: exact entry point + flags + environment (deps, GPU type, VRAM).
- Outputs: per-protein prediction files (naming + format), stored under
  `results/full/door1/<model>/`.
- Scoring: the same scripts as §3 (no new metric code unless the model's output
  format forces an adapter — and any adapter gets its own peer-review note).
- Compute: where it runs (VM CPU vs Kaggle/Colab GPU) and the time estimate with its
  basis (measured on 1 protein, not guessed).
- Checkpointing: per-protein outputs written as they land (a dead session must not
  lose completed proteins); a run log with the model version/weights MD5.

## 7. Reporting rules (binding)

- Per model: n, mean AND median, 95% CI (bootstrap, 10,000 resamples, seed stated),
  paired test vs Meltra where the same proteins are scored (Wilcoxon signed-rank on
  per-protein values; never pool residues into a p-value).
- Never write p=0.0. Never report a pooled-residue p as a per-protein p.
- A null is reported as a null with its CI — never smoothed over, never re-framed as
  a win. A model that cannot run a test is "not run (reason)", never a silent zero.
- Every headline number re-derived from the raw prediction files by a second pass
  (different script or independent re-derivation), per the peer-review rule.
- Progress is reported per model as results land; a model that turns out BLOCKED is
  reported immediately with the evidence, not held for the batch.
