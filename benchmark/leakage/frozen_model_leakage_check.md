# Frozen-model (Meltra) leakage check — supplementary note (v2)

**Epoch convention (fixed v2): epochs are 1-indexed everywhere in this file.
The frozen model is epoch 20 of 30 (stored as index 19 in
`val_history.jsonl` and `best_val.pt`).**

## Result: the frozen model trained on a clean split

| Intersection | n |
|---|---|
| train(frozen) ∩ quarantine_17 | **0** |
| train(frozen) ∩ test_529 | **0** |
| train(frozen) ∩ val_533 | **0** |
| val_533 ∩ test_529 (control) | **0** |

Clean split sizes: train 4,319 / val 533 / test 529. Union = 5,398 domains.
4,319 + 533 + 529 + 17 = 5,398.

## How it was verified (not inferred)

1. **The run's own record** — `configs/meltra_main.yaml`: seed **42**, splits
   {train: 4319, val: 533, test: 529}, quarantined 17. The frozen model is
   Meltra: `best_val.pt` MD5 `6cb1ca062df86fc62a9314e5576486ad`, and its
   `val_history.jsonl` (30 rows) has best epoch 20, mean Spearman 0.6539.
   The seed is in the run's own config file — it is **not** inferred from
   seed 2 (43) / seed 3 (44).
2. **Recomputed from the actual code** — `build_splits` from
   `src/idea3/data.py` (MD5 `cb2a1fb699ab7b23e032158a19b60d6d`), run with
   seed 42 on `data/mdcath/mdCATH_domains.txt` (5,398 domains) and
   `data/mdcath/cath_superfamily_map.json`, reproduces the recorded raw
   split **set-for-set** (train/val/test all exactly equal, not just sizes).
3. **Quarantine removal applied** — the 17 quarantined domains sit 0 in
   train, 7 in val, 10 in test (raw val 540 → 533, raw test 539 → 529).
   `quarantine_17.txt` matches the `quarantined` list in
   `splits_clean.json` and the `masks` flags exactly.
4. **Clean sets cross-checked** — the quarantine-removed recomputed splits
   equal `splits_clean.json`'s train/val/test lists exactly.

## The split-seed bug, and why it does not touch the frozen model

`build_splits` shuffles superfamily groups with `random.Random(seed)`, so the
split is seed-dependent — seed 43 puts 9 quarantined domains in train, seed 44
puts 8. That is the bug found on Seed 2. The v2.2 fix pins the split seed to 42
in script 24. **For seed 42 the fix is a no-op**: Meltra ran with seed 42 under
the pre-fix code, and the pre-fix code at seed 42 produces exactly the fold-novelty
split (verified above, set-for-set). So the frozen model's split is identical
under both versions, and it contains zero quarantined domains.

## val_history: aggregates only — but it pins the val size

`val_history.jsonl` has **no per-domain scores or IDs** (keys are epoch,
train_loss, train_logfrob, and per-temp {spearman, mae_A} aggregates). So the
val-set identity is **not** pinned by a run-contemporary artifact — the
limitation below stands. But the history does pin the val-set **size**:
`val.sigma.n_domains` = **533 in every row**, including the best row — exactly
the size of the recomputed clean val split. The chain is therefore: config
seed 42 + code reproduces the split exactly + the run's own history records
533 val domains.

## PDB-entry overlap: the superfamily split does not guarantee it

Domain id = PDB code (4 chars) + chain (1) + domain (2). The superfamily
split can put two domains of the same multi-domain protein in different
splits. Counted on the clean splits:

| | PDB codes shared | Domains sharing it with train |
|---|---|---|
| train ∩ test | 68 codes | **73/529 test domains (13.8%)** share the PDB code; **51/529 (9.6%)** share the same chain |
| train ∩ val | 65 codes | 72/533 val domains (13.5%) share the PDB code; 43/533 (8.1%) share the same chain |
| val ∩ test | 16 codes | — |

22 test domains share the PDB code with train but not the chain (different
chains of the same entry). This is **declared, not hidden**: the superfamily
split prevents evolutionary leakage, not same-entry leakage. **Sensitivity
measured (pdb_entry_sensitivity.json): the overlap does NOT inflate test
performance** — the 73 score *lower* than the other 456 (mean Spearman 0.6318
vs 0.6578, diff −0.026, Mann-Whitney p = 0.188, n.s.; median 0.6658 vs 0.6950),
and the 51 same-chain domains score 0.6457 vs 0.6551 (p = 0.604, n.s.).
The headline test-529 mean (0.6543) is not inflated by this channel.

## Sequence identity test/val vs train (Task 5, MMseqs2)

- **Run A (standard: --min-seq-id 0.3, e ≤ 0.001): 0/529 test and 0/533 val
  above 30%** — in fact **zero hits at all** (n_with_hit = 0 on both sets),
  and zero exact duplicate sequences vs train. The honest single number.
- **Run B (permissive: --min-seq-id 0.0, -e 10, true max per query):**
  88/529 test domains have a local hit > 30%, but **all e-values > 0.001**
  (the max hit: 2ruhA00 vs 3vsfC01, 11 aa, qcov 0.084, e = 0.38 — an
  11-residue T7 tag `MASMTGGQQMG`, not homology); 5/529 at coverage ≥ 50%,
  **0/529 at coverage ≥ 80%**. Never quote "max identity 100%" or
  "88/529 > 30%" without these qualifiers.

## Seeds protocol (reviewer's own correction, verified)

Meltra trained **30 epochs** and picked best_val at epoch 20. The reviewer's
earlier advice ("stop the seeds at epoch 20") is **withdrawn by the reviewer**:
stopping at 20 would put the band on a different protocol than the frozen
model and invalidate it. The seeds must run **30 epochs with the same best_val
rule**. The cells doc (`docs/colab_seeds2_3_cells.md`) already does this
(Cell 1 passes `--epochs 30`; the monitor stops at epoch 29, the 30th) — no
training change was needed, only the epoch wording was aligned to the
1-indexed convention.

## Honest limitation (updated)

The split is reconstructed from the run's recorded config (seed 42) + the split
function, verified by exact set equality on all 5,398 domains. The Meltra
training log itself is not on the VM (the run was on Colab), and the val
history carries no per-domain IDs — but it pins the val size at 533 in every
row. The PDB-entry overlap above is a separate, declared channel (not a
split failure): the superfamily split was never designed to prevent it.

## Files

- `frozen_model_leakage_check.json` — full machine-readable record (all
  intersections as name lists, all set-equality checks, PDB overlap lists,
  Task 5 numbers, val-history check, seeds-protocol check, all MD5s).
- `frozen_model_leakage_check.py` — the script that produced it (re-runnable).
