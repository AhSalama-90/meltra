# Protocol 01 — mdCATH test-529 (home turf, RMSF(T))

**Question:** does the temperature-conditioned reference model predict per-residue
RMSF as a function of temperature on held-out protein families?

**Set:** mdCATH test-529 (n=529 domains, 62,149 residues). fold-novelty split:
train 4,319 / val 533 / test 529 + 17 quarantined, CATH-superfamily separated,
split seed 42. Split file: `benchmark/splits/splits_clean.json`. Quarantine:
`benchmark/splits/gate3_exclusions.json`. Leakage: `benchmark/leakage/` (all intersections zero;
parent-PDB overlap declared: test 73/529 share a PDB code with train).

**Ground truth:** true MD RMSF at 320/348/379/413/450K, replica-mean over 5
replicas. Packaged: `benchmark/ground_truth/test529_rmsf/` (529 `.npz`, keys `rmsf`
(shape `(temps, replicas, n_res)` — axis 0 is temps, axis 1 is replicas),
`temps`, `seq`). Replica-mean = `rmsf.mean(axis=1)`.
Full set (12 GB): see `benchmark/ground_truth/POINTERS.md`.

**Model predictions:** Meltra frozen checkpoint `weights/best_val.pt`
(epoch 20 of 30, seed 42, 4,847,914 params). Packaged predictions:
`benchmark/predictions/meltra/test529_pred_dump/` (529 `.npz`, `rmsf_at_temps`).
To re-run inference: `eval/48_posttrain_eval.py --checkpoint weights/best_val.pt`
(CPU-only; see the script's `--help`).

**Scoring:** per-domain Spearman (and Pearson, MAE in Angstrom) between
predicted and true RMSF at each temperature; mean AND median across the 529
domains; bootstrap 95% CI (10,000 resamples). Zero-variance domains are
skipped and counted (n=0 in the frozen run). Never pool residues into a
p-value. Never write p=0.0.

**Headline result (frozen seed 42):** test-529 overall mean Spearman **0.6543**
(per-temp means 0.7704 / 0.7487 / 0.6925 / 0.6060 / 0.4537 at
320/348/379/413/450K; medians 0.8097 / 0.7933 / 0.7507 / 0.6778 / 0.4850).
Validation-533 mean 0.6539 (the selection metric). Source:
`benchmark/predictions/meltra/test_eval.json`, `benchmark/predictions/meltra/test529_eval_f18.json`.
Reproduce with: `python eval/meltra_bench.py` (section 1).

**Seed band (n=3, same test-529):** seed 42 test 0.6543, seed 43 test 0.6084,
seed 44 test 0.5971. Test mean **0.6199, SD 0.0303**, spread 0.0572.
Seed 42 is the highest, not the average — report the band alongside the
frozen-seed numbers. (Seed checkpoints are NOT in this package; see the
project `results/full/seeds/`.)

**Disclosure:** primary is test-529 (0.6543, zero exclusions). Clean-456
(no PDB overlap) 0.6578; overlap-73 0.6318; difference −0.026, bootstrap 95% CI
[−0.0689, +0.0162], Mann–Whitney p=0.188. The overlap domains score LOWER.

**Limitations:** evaluation at 300K is extrapolation below the 320K training
floor (declare it). LOTO-450 (450K held out): overall mean 0.5956, held-out
450K 0.3703 — interpolation only, no temperature extrapolation
(`benchmark/predictions/loto/`).
