# Meltra

**Temperature-Dependent Re-ranking Headroom in Protein Flexibility Prediction: A Noise-Ceiling Audit with a Leakage-Controlled Multi-Temperature Benchmark**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25637140.svg)](https://doi.org/10.5281/zenodo.25637140)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)](https://pytorch.org/)

> Status: Manuscript in preparation | Code: this repository | Area: Computational Biology / Protein Flexibility / Benchmarking
> Keywords: protein flexibility, RMSF, molecular dynamics, temperature dependence, benchmark, noise ceiling, data leakage, B-factor

## Overview

Flexibility rankings change with temperature, yet predictors are evaluated almost exclusively at 300 K. Meltra defines the re-ranking headroom between a static 320 K profile and the replica noise ceiling at temperature T, and audits temperature-conditioned models against it on a leakage-controlled mdCATH benchmark (320-450 K). Median headroom at 450 K is 0.3901; current models capture almost none of it.

## Background and Motivation

A predictor that reproduces the 320 K flexibility ranking can score well at every temperature without capturing any thermal re-ranking, because the static profile itself correlates strongly with higher-temperature profiles. Single-temperature benchmarks cannot distinguish these two behaviours. We therefore measure how much re-ranking signal exists above the static reference (headroom), cap it by the replica noise ceiling, and report every model against both, on a CATH-superfamily-separated split with fold-novelty auditing.

## Key Designs

1. Headroom audit: replica noise ceiling (square root of split-half reliability, Spearman-Brown corrected) minus the Spearman correlation between the static 320 K profile and the profile at temperature T.
2. Leakage-controlled benchmark: CATH-superfamily split (train 4,319 / validation 533 / test 529), with strictly unseen folds (0.6345) reported separately from seen folds (0.6895), plus a contamination audit of competitor test splits.
3. Frozen reference model: Meltra, an eight-layer SE(3)-inspired frame message-passing network (4,847,898 parameters), shipped as a frozen checkpoint with per-model predictions for Meltra, BackFlip-2, DynaProt, aSAMt and baselines.

## Key Experimental Results

mdCATH test-529 (529 domains, 320-450 K, five replicas each):

| Model | Test-529 mean Spearman | 450 K median |
|---|---|---|
| Static 320 K oracle | - | 0.5603 |
| Meltra (headline seed) | 0.6543 | 0.4850 |
| Meltra + correction head | - | 0.6747 |
| aSAMt (25-domain slice) | - | 0.6976 |
| WCN (zero-parameter) | - | - |

Meltra three-seed mean is 0.6199 (SD 0.0303; seeds 0.6543, 0.6084, 0.5971), and its median falls below the static reference at 348-450 K. aSAMt recovers about 1% of headroom (slice oracle 0.6937).

Ablation: a supervised 67-feature correction head on frozen Meltra predictions reaches 0.6747 at 450 K, capturing 29.3% of headroom. Its features were developed on test-domain diagnostics, so this is a recoverability estimate, not expected performance.

Contamination audit: 107 of 139 FlexPert test proteins sit in the AlphaFlow training split behind the released BackFlip-2/DynaProt checkpoints. A zero-parameter weighted contact number (WCN) beats learned predictors on B-factors and NMR S2.

## Method

**Re-ranking headroom at temperature T:**

```math
H(T) = C(T) - \rho\big(\mathrm{RMSF}_{320}, \mathrm{RMSF}_{T}\big)
```

Here $C(T)$ is the replica noise ceiling at temperature T and $\rho$ is the Spearman correlation between the static 320 K RMSF profile and the profile at T. Median headroom at 450 K is 0.3901 (95% bootstrap interval 0.3583-0.4293). A model captures headroom only to the extent that its ranking at T exceeds the static 320 K reference, up to the ceiling $C(T)$.

## Availability and requirements

- **Project name:** Meltra
- **Project home page:** https://github.com/AhSalama-90/meltra
- **Operating system(s):** Platform independent
- **Programming language:** Python 3.10+
- **Other requirements:** NumPy, SciPy, scikit-learn for benchmark scoring; PyTorch (CPU) only for the demo. No GPU and no training are needed.
- **License:** MIT (code and checkpoint); CC BY 4.0 (benchmark data files)
- **Any restrictions to use by non-academics:** None

## Installation

git clone https://github.com/AhSalama-90/meltra.git
cd meltra
pip install -r requirements.txt
pip install -r demo/requirements.txt

Or with conda: `conda env create -f environment.yml`.

## Usage

python eval/meltra_bench.py
python demo/run_meltra_demo.py

The first command reproduces the headline benchmark table on CPU in minutes; the second runs the frozen checkpoint on two example domains.

## Repository Structure

```
meltra/
  demo/            frozen-checkpoint demo (CPU)
  eval/            evaluation scripts, numbers registry
  benchmark/ground_truth/    test-529 RMSF arrays, pointers to full data
  benchmark/leakage/         leakage detectors and audit results
  benchmark/predictions/     Meltra, BackFlip-2, DynaProt, aSAMt, baselines
  benchmark/protocols/       the eight evaluation protocols
  benchmark/splits/          split definitions and verifier
  tests/           smoke tests
  weights/         frozen Meltra checkpoint (best_val.pt, 19 MB)
```

## Limitations

Meltra is one architecture with one hyperparameter set, and its median ranking falls below the static 320 K reference at 348-450 K. The correction head is exploratory (see above). Full protocol, findings and limitations: [`MODEL_CARD.md`](MODEL_CARD.md), [`VERIFY.md`](VERIFY.md) and `benchmark/protocols/`. Benchmark archive DOI: 10.5281/zenodo.25637140.

## Citation

If you use this software, please cite:

```bibtex
@article{salama2026meltra,
  title   = {Temperature-dependent re-ranking headroom in protein flexibility
             prediction: a noise-ceiling audit with a leakage-controlled
             multi-temperature benchmark},
  author  = {Salama, Ahmed and Ahmed, Sara and Elabed, Seifeldin and
             Omran, Mohamed Mostafa},
  year    = {2026},
  note    = {Manuscript in preparation; DOI 10.5281/zenodo.25637140}
}
```

See also `CITATION.cff`. Acknowledgements: open-access support by STDF with the Egyptian Knowledge Bank (EKB); compute by The Cyprus Institute HPC Facility, project 342.

## License

MIT - see LICENSE. Benchmark data files: CC BY 4.0.
