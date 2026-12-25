# Ground truth — what is packaged and what is pointed to

Two ground-truth sets are **packaged in full** (small enough to ship):

| Set | Location in this package | Source | Size |
|---|---|---|---|
| mdCATH test-529 true RMSF (replica-mean, 5 temps) | `ground_truth/test529_rmsf/` (529 `.npz`) | `data/mdcath/extracted/<d>/<d>_RMSF_allT.npz` | ~7.7 MB |
| ATLAS Q1 unified-split RMSF TSVs (R1/R2/R3, 300K) | `ground_truth/flexpert_q1_rmsf_tsv/` (197 `.tsv`) | `results/full/door1/flexpert_q1_bundle.zip` | ~1 MB |
| Q1 input bundle (197 PDBs + 197 TSVs + unified197.txt) | `predictions/flexpert/flexpert_q1_bundle.zip` | (same) | 10.7 MB |

Two ground-truth sets are **too large to ship** and are provided as pointers
plus an extraction script (`extract_ground_truth.py` in this directory):

| Set | Size | Location (project) | How to get it |
|---|---|---|---|
| ATLAS full ground truth (1,938 proteins, replica RMSF @300K) | ~3.5 GB | `<PROJECT_ROOT>/data/atlas_full/full/` | BackFlip mdCATH/ATLAS release; see `extract_ground_truth.py --atlas`. The per-domain ATLAS *scores* are already packaged (`predictions/meltra/atlas_eval.jsonl`, 1,938 rows) — the raw RMSF is only needed to re-derive them from scratch. |
| mdCATH full extracted RMSF (5,398 domains, 5 replicas x 5 temps) | ~12 GB | `data/mdcath/extracted/` | BackFlip mdCATH release (`data/mdcath/`); see `extract_ground_truth.py --mdcath`. Only the 529 test domains are packaged here; the full set is needed to retrain or to re-derive the train/val numbers. |

## True-RMSF file formats

- mdCATH `*_RMSF_allT.npz`: keys `rmsf` (shape `(temps, replicas, n_res)` —
  **axis 0 is temps, axis 1 is replicas**), `temps` (5,), `seq`.
  Replica-mean true RMSF = `rmsf.mean(axis=1)`.
  **Do not average over axis 0** — that averages over temperatures and flattens
  the temperature trend (this exact mistake was caught during meltra-bench
  verification: axis=0 gives flat ~0.64-0.69 per-temp Spearman; axis=1
  reproduces the stored 0.7704/0.7487/0.6925/0.6060/0.4537 exactly).
- ATLAS Q1 TSVs: tab-separated, columns include `RMSF_R1`, `RMSF_R2`, `RMSF_R3`
  (per-residue, Angstrom). Replica-mean = mean of the three columns.
- ATLAS full: per-protein directories with replica RMSF files; see
  `extract_ground_truth.py` for the exact layout.
