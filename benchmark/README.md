# meltra-bench (Organized Clean Release)

Clean, organized benchmark package for **temperature-dependent protein flexibility prediction**
with all real datasets, ground truth, predictions, splits, leakage checks, scripts, protocols,
and the frozen Meltra checkpoint.

**Removed from this clean package:**
- `benchmark/predictions/flexpert/flexpert_q1_bundle.zip` (197 empty/80-byte stub PDBs with zero ATOM records)
- Internal workflow notes (`PUBLISH.md`, `_assemble.py`) and local user-home paths (`/home/...`)

## Directory Layout

- `benchmark/expanded_analysis_results.json` — Expanded analysis results
- `eval/` — Model training (`24_train_idea3.py`) and train-set prediction dump
- `eval/` — Benchmark CLI (`meltra_bench.py`) and all per-test evaluation scripts
- `eval/` — Delta-rank correction head training, ablations (`A`, `B`, `B-minus`, `PROD-MINUS`), and probes
- `eval/` — TEST H multiconformer rotamer redistribution scripts
- `benchmark/leakage/` and `benchmark/splits/` — Split verification, ATLAS leakage, frozen-model leakage, and parent-PDB overlap checks
- `benchmark/splits/` — fold-novelty clean splits (`train 4,319 / val 533 / test 529 + 17 quarantined`), ATLAS masks, Q1 ID lists
- `benchmark/ground_truth/` — Real test-529 mdCATH RMSF `.npz` (529 domains) and FlexPert Q1 RMSF TSVs (197 proteins)
- `benchmark/predictions/` — Real model predictions (`meltra`, `asamt`, `backflip`, `dynaprot`, `flexpert`, `deltarank`, `headroom`, `loto`, `ablation`, `q2`, `test_h`)
- `benchmark/leakage/` — Leakage check reports and JSON outputs
- `eval/numbers_registry.json` — Canonical numbers registry (241 entries)
- `benchmark/protocols/` — 8 documented benchmark protocols + Door 1 design doc
- `weights/` — Frozen Meltra checkpoint (`best_val.pt`, seed 42) and `meltra_main.yaml`
