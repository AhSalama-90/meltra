# Model card: Meltra

Companion to: Temperature-dependent re-ranking headroom in protein flexibility
prediction: a noise-ceiling audit with a leakage-controlled multi-temperature
benchmark. Ahmed Salama, Sara Ahmed, Seifeldin Elabed (corresponding author),
Mohamed Mostafa Omran. Manuscript in preparation.

- **Architecture:** eight-layer SE(3)-inspired frame message-passing network,
  hidden dimension 288, 16 nearest neighbours, 4,847,898 learnable parameters
  (4,847,914 state entries including 16 fixed radial-basis centres).
- **Input:** amino-acid sequence and static backbone frames. No MD, B-factor,
  or language-model input.
- **Output:** per-residue RMSF(T) via a sigmoid curve head (b, A, Tm50, w),
  a replica-spread estimate, and per-residue covariance Sigma(T).
- **Training data:** mdCATH training partition (4,319 domains, 320-450 K,
  five replicas each), CATH-superfamily separated from validation (533) and
  test (529) partitions.
- **Checkpoint:** `weights/best_val.pt`, epoch 20 of 30, validation mean
  Spearman 0.6539. Headline seed of three (test-529 means 0.6543 / 0.6084 /
  0.5971; mean 0.6199, SD 0.0303). Strictly unseen folds: 0.6345; seen folds:
  0.6895.
- **Correction head:** supervised 67-feature histogram gradient-boosted
  regressor on frozen Meltra predictions plus structural context; 450 K median
  Spearman 0.6747, capturing 29.3% of the 0.3901 median headroom. Exploratory:
  features were developed on test-domain diagnostics, so this is a
  recoverability estimate, not expected performance.
- **Intended use:** benchmarking temperature-dependent flexibility ranking
  against a static 320 K persistence reference and a replica noise ceiling.
- **Limitations:** median ranking falls below the static 320 K reference at
  348-450 K; the curve head reorders residues only weakly because predicted
  midpoints couple to baseline flexibility. One architecture, one
  hyperparameter set. See README Limitations and the manuscript.
- **Funding:** open-access support by STDF with the Egyptian Knowledge Bank
  (EKB); HPC resources by The Cyprus Institute, project ID 342.
- **License:** MIT.
