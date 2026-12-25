# Demo — run the Meltra model on example data

This is the demo for the manuscript: it runs the model itself on example data with a
declared typical runtime. (The verification CLI,
`eval/meltra_bench.py`, scores saved predictions and does not run the
model.)

## Run it

```bash
pip install -r demo/requirements.txt   # torch (CPU) + numpy
python demo/run_meltra_demo.py
```

CPU-only; no GPU, no training, no access to the project tree (all
inputs are under `demo/`).

## What it does

1. Verifies `weights/best_val.pt` by MD5
   (`6cb1ca062df86fc62a9314e5576486ad`) and loads it — epoch 20/30,
   **4,847,898 learnable parameters** (see the note below).
2. Runs the model on the 2 smallest test-529 domains
   (`1a92A00`, `1gaxA04`; n=50 residues each) from `demo/inputs/`
   and writes per-residue RMSF(T) at 320/348/379/413/450 K
   (Angstrom) to `demo/output/<domain>_rmsf.tsv`.
3. Verifies the output against the packaged test-529 predictions
   (`benchmark/predictions/meltra/test529_pred_dump/<domain>.npz`) and prints
   the max abs difference. Exit code 0 only when the verification
   passes.

## Measured runtime

**~5 s total** on this VM (CPU-only, 4 threads, torch 2.15.0+cpu):
five clean runs gave 5.17 s, 4.70 s, 4.60 s, 4.90 s, and 2.53 s
(the last with warm page cache; model load ~0.2 s, inference
~0.2–0.6 s per domain). A first run measured 121 s because
a full-tree `grep` was running concurrently on the same shared VM;
re-runs with no competing load gave the ~5 s numbers above.
Larger domains take longer (single-thread latency was measured at
~3.4 s/protein in the project, scripts/59); the 2 demo domains are
the smallest in the test split, so ~5 s is the fast end of the range.

Re-runs on 2026-12-11 on the same shared VM took 242 s and 367 s total
(1a92A00: 130–245 s, 1gaxA04: 113–115 s) with other work running
concurrently — the output was bit-exact (max abs diff 0.00e+00 A) in both
cases. Runtime on a shared VM is load-dependent; the ~5 s figure is the
unloaded-CPU end of the range.

## Expected output

```
== Meltra demo: run the frozen model on example data ==
checkpoint: .../meltra-bench/weights/best_val.pt
  checkpoint MD5: 6cb1ca062df86fc62a9314e5576486ad
  checkpoint MD5: OK
torch 2.15.0+cpu, device cpu, threads 4
model: Meltra(hidden=288, n_layers=8, separate_trunk=False), epoch 19,
  params 4,847,898, state-dict values 4,847,914
  (+ 16 fixed RBF-center buffer values)
  model load: 0.24 s
1a92A00: n=50, inference 0.42 s, max|diff| vs packaged = 0.00e+00 A (PASS),
  Spearman@320K = 0.7108
1gaxA04: n=50, inference 0.20 s, max|diff| vs packaged = 0.00e+00 A (PASS),
  Spearman@320K = 0.6126
total runtime: 5.17 s (model load 0.24 s + inference)
outputs: .../demo/output/1a92A00_rmsf.tsv, .../demo/output/1gaxA04_rmsf.tsv,
  .../demo/output/demo_summary.json
VERIFY PASS — demo reproduces the packaged test-529 predictions
```

`demo/output/demo_summary.json` records the run (checkpoint MD5,
parameter counts, torch version, per-domain inference time,
per-temperature Spearman vs the true replica-mean RMSF, and the
verification diffs). The per-domain Spearman values are single-domain
numbers (they vary widely domain to domain); the paper's headline is
the mean over all 529 test domains (0.6543).

Precision note: the demo's verification compares float32 arrays, and
the max abs diff is exactly 0.0 (bit-exact). The TSVs are written
with `%.9g`, which round-trips float32 exactly — reading a TSV back
as float32 also gives max diff 0.0. Read back as float64, the max
diff is ~5e-08 Å (a decimal-representation artifact, 20,000× below
the 1e-3 Å tolerance), because the decimal string is the closest
float64 to a rounded float32 value.

## Parameter-count note (read before citing a number)

- **Learnable parameters: 4,847,898** — what `model.parameters()`,
  the training script (scripts/24), and the prediction-dump manifest
  (scripts/71) report.
- **State-dict values: 4,847,914** — the checkpoint holds 16 more
  values than there are parameters: `rbf.centers`, a 16-element
  torch *buffer* of fixed RBF centers (0, 1.33, 2.67, 4.0, …),
  which is not learned. Counting it as parameters overstates the
  model by 16.
- The paper draft and the bench README's header currently say
  "4,847,914 parameters". That figure is the state-dict count, not
  the learnable-parameter count. Correct the paper to 4,847,898
  (or qualify the 4,847,914 figure) before submission.

## Layout and provenance

```
demo/
  run_meltra_demo.py   the demo (this file's script)
  requirements.txt     torch (CPU) + numpy — demo-only deps
  README.md            this file
  idea3/               vendored project code (exact copies; see below)
    model.py           byte-identical to src/idea3/model.py
    data.py            byte-identical to src/idea3/data.py EXCEPT the
                       path patch at the top (EXTRACTED -> demo/inputs/)
    cov_pack.py        byte-identical to src/idea3/cov_pack.py
    backflip_npz.py    src/idea3/backflip_npz.py + logged-warning patch
                     (2026-12-25; was byte-identical, MD5 below is current)
  inputs/              example inputs, verbatim copies from
                       data/mdcath/extracted/<domain>/
    1a92A00/           1a92A00.pdb (2,848,103 B) + 1a92A00_RMSF_allT.npz
    1gaxA04/           1gaxA04.pdb (775,042 B) + 1gaxA04_RMSF_allT.npz
  output/              written by the demo (TSVs + demo_summary.json)
```

MD5s (verified 2026-12-10):

| file | MD5 |
|---|---|
| idea3/model.py (== src/idea3/model.py) | cc2e05c82a42358d566f7b319eca1760 |
| idea3/cov_pack.py (== src/idea3/cov_pack.py) | 0f45f7f6eacae5d12e0e1cfbbf4455fc |
| idea3/backflip_npz.py (== src/idea3/backflip_npz.py) | 6290778c41f23cfde31a1faea7184777 |
| idea3/data.py (patched; source src/idea3/data.py) | 42e1017fcae303054c1ccb3368dce8bb (source: 2e3ce83ff43efecb577b3d25eebd9bc8) |
| inputs/1a92A00/1a92A00.pdb | d16ddc2515860441fa8ed31ba55cf698 |
| inputs/1gaxA04/1gaxA04.pdb | 230370149635f85c0dee42aaf419d595 |
| weights/best_val.pt (verified by the demo on every run) | 6cb1ca062df86fc62a9314e5576486ad |

The model is called exactly as scripts/48 and 71 call it:
`model(seq_idx, R, t)` with no `temp_norm`. RMSF is in Angstrom
natively (NO x10). The demo's `load_domain` also reads the RMSF
`.npz` (sequence + true replica-mean RMSF for the Spearman sanity
check); the optional BackFlip auxiliary targets and Sigma labels
are not needed for inference and are skipped when absent.
`_assemble.py` does not copy `demo/` (it is hand-built, not part of
the assembly list) and does not delete it on re-run.
