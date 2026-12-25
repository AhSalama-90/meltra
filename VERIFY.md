# VERIFY: meltra-bench verification note

Last verified 2026-12-25 against the manuscript
"Temperature-dependent re-ranking headroom in protein flexibility prediction:
a noise-ceiling audit with a leakage-controlled multi-temperature benchmark"
(Salama, Ahmed, Elabed (corresponding), Omran), prepared
Bioinformatics. Earlier verification rounds: 2026-12-08 and 2026-12-11.

## Checks run 2026-12-25

- **Benchmark CLI `python eval/meltra_bench.py`: VERDICT ALL CHECKS PASS.**
  Meltra test-529 per-temperature mean Spearman recomputed from the packaged
  predictions and ground truth (529/529 domains, 0 skipped):
  0.7704 / 0.7487 / 0.6925 / 0.6060 / 0.4537 at 320/348/379/413/450 K,
  overall 0.6542 against the stored 0.6543 (tolerance 0.001; the stored
  overall is the mean of the rounded per-temperature means, the recomputed
  overall is the mean of full-precision means). FlexPert-3D unified-196:
  Spearman mean 0.7644, median 0.7874, Pearson mean 0.8281, MAE mean
  0.6969 Angstrom, all matching the packaged results file.
- **Smoke tests `tests/test_smoke.py`: 4/4 pass** (layout, checkpoint
  present, numbers registry parses, no secret file names).
- **Manuscript cross-check:** every number in README.md, MODEL_CARD.md and
  CITATION.cff traces to the manuscript or to a packaged file. Headline
  values: test-529 mean Spearman 0.6543 headline seed, three-seed mean
  0.6199 (SD 0.0303), median 450 K headroom 0.3901, correction head
  67 features, 450 K median 0.6747, capture 29.3% (exploratory
  recoverability estimate), FlexPert split contamination 107/139,
  rotamer pooled AUROC 0.6224 versus static control 0.6091, strictly
  unseen folds 0.6345 versus seen folds 0.6895.
- **Authors and affiliations** match the manuscript exactly, including the
  corresponding author email seifeldin25@science.helwan.edu.eg.
- **Checkpoint:** `weights/best_val.pt`, 19,443,324 bytes, MD5
  6cb1ca062df86fc62a9314e5576486ad, 4,847,898 learnable parameters.
- **Manifest:** MANIFEST.md and `_manifest.json` regenerated 2026-12-25;
  every listed file matches its recorded MD5 and size (see MANIFEST.md
  header for counts). The two manifest files themselves are excluded from
  the table.
- **Secrets scan:** no API keys, private keys, tokens, passwords, .env or
  .pem files in the package.
- **Declared placeholders (only these):** GitHub account `<user>` in the
  README clone URL, author ORCIDs and the archive DOI in CITATION.cff,
  to be filled at publication.

## Known source-file discrepancy (flagged, not hidden)

- **B-factor Meltra-versus-WCN p-value:** the manuscript and
  `benchmark/predictions/q2/bfactor_expansion_300.json` record p = 8.8e-23; an older
  consolidated file (`benchmark/predictions/q2/door1_q2_classical_baselines.json`)
  records 7.7e-23 for the same comparison. The manuscript value is the
  reported one; both files are packaged.

## What this verification does not cover

- Seed-band checkpoints (seeds 43/44, test means 0.6084/0.5971) are not in
  this package; the frozen headline checkpoint (seed 42) is packaged.
- ATLAS per-domain scores are read from the packaged
  `benchmark/predictions/meltra/atlas_eval.jsonl` (1,938 rows), not re-derived from
  raw ATLAS RMSF (about 3.5 GB; see `benchmark/ground_truth/POINTERS.md`).
- Experimental-observable numbers (B-factors, NMR S2, melting temperature,
  cryptic pockets, thermophile-mesophile pairs, rotamer redistribution) are
  read from the packaged result files; the scoring scripts are in `eval/`.
- Full mdCATH ground truth (about 12 GB) is not packaged; the 529 test
  domains are. See `benchmark/ground_truth/POINTERS.md`.
