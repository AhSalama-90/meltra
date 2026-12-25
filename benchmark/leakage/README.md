# Leakage detector — how to run it on a new split

This directory contains the three leakage checks that guard the paper's
splits. Run them **before** training on any new split, and **before** reporting
any number on a new test set.

## The three checks

| Check | Script | Output (packaged) | What it proves |
|---|---|---|---|
| Frozen-model leakage v2 | `frozen_model_leakage_check.py` | `frozen_model_leakage_check.json` + `.md` | All intersections zero: train ∩ quarantine_17, train ∩ test_529, train ∩ val_533, val ∩ test. Pins the frozen `best_val.pt` MD5 (`6cb1ca062df86fc62a9314e5576486ad`), `splits_clean.json`, `data.py`, `meltra_main.yaml`. |
| ATLAS leakage | `atlas_leakage_check.py` | `atlas_leakage_check.json` | Strict OOD definition (MMseqs2 ≥30% or Foldseek TM ≥0.5 = homologous); Strict OOD n=866. |
| Parent-PDB leakage (full 5,398) | `parent_pdb_leak_full.py` (script 92) | `parent_pdb_leak_full.json` | `parent_pdb_leak: true`; test shares parent PDB code with train 73/529, chain 51/529; val 72/533, chain 43/533; n_parent_pdb_codes 4,897. **Supersedes** the pilot-scope leak fields in `idea3_peer_review_checks.json` (which used 105 domains). |

## Running on a new split

```bash
# 1. Put your split file where the scripts expect it (see the --help of each script).
#    The scripts take a splits JSON in the splits_clean.json format:
#    {"train": [...], "val": [...], "test": [...], "quarantined": [...], "masks": {...}}
# 2. Frozen-model check (verifies no train/test/val/quarantine overlap):
python benchmark/leakage/frozen_model_leakage_check.py --splits <your_splits.json> --checkpoint weights/best_val.pt
# 3. Parent-PDB check (full set, seed 42, quarantine applied):
python benchmark/leakage/parent_pdb_leak_full.py --splits <your_splits.json>
# 4. ATLAS check (only if you add ATLAS domains):
python benchmark/leakage/atlas_leakage_check.py --atlas-masks benchmark/splits/atlas_masks.json
```

## Rules (binding, from the paper)

- A split is **rejected** if any of: train ∩ test, train ∩ val, val ∩ test,
  or train ∩ quarantine is non-empty (domain level, CATH-superfamily separated).
- **PDB-entry overlap is declared, not hidden**: 73/529 test domains share a PDB
  code with train (51 the same chain). Report the clean-456 (0.6578) and
  overlap-73 (0.6318) sensitivity alongside the primary test-529 (0.6543).
  The overlap domains score LOWER (difference −0.026, bootstrap 95% CI
  [−0.0689, +0.0162], Mann–Whitney p=0.188) — evidence is the sign, not the size.
- Sequence identity above 30%: 0/529 test and 0/533 validation (MMseqs2).
- The training script asserts split sizes 4,319/533/529 — a wrong split dies
  before training. Do not bypass the assert.
