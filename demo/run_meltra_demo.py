#!/usr/bin/env python3
"""Meltra demo: run the FROZEN model on 2 example domains (CPU-only).

This is the demo for the manuscript: it runs the model itself on example data, not
the verification CLI (eval/meltra_bench.py scores saved predictions
and does not run the model).

What it does:
  1. Verifies the frozen checkpoint weights/best_val.pt by MD5, then
     loads it (epoch 20/30, 4,847,898 learnable parameters).
     NOTE on the count: the checkpoint state dict holds 4,847,914
     values = 4,847,898 parameters + the 16 fixed RBF-center values
     (rbf.centers, a torch buffer, not a learnable parameter). The
     paper's "4,847,914 parameters" counts those 16 fixed values;
     the learnable count asserted here is 4,847,898 (what
     model.parameters() and scripts/24 + 71 report).
  2. Runs the model on the 2 smallest test-529 domains (n=50 each)
     from demo/inputs/ and writes per-residue RMSF(T) at the 5
     training temperatures (320/348/379/413/450 K, Angstrom) to
     demo/output/<domain>_rmsf.tsv.
  3. Verifies the output against the packaged test-529 predictions
     (benchmark/predictions/meltra/test529_pred_dump/<domain>.npz) and prints
     the max abs difference. A mismatch means this demo does NOT
     reproduce the paper's predictions and must be investigated,
     not shipped.

Model + preprocessing are the EXACT project code, vendored under
demo/idea3/ (see demo/README.md for provenance and MD5s):
  - idea3/model.py: byte-identical to src/idea3/model.py.
  - idea3/data.py: byte-identical except the path patch at the top
    (EXTRACTED -> demo/inputs/); all parsing/frame/sequence code
    is unchanged.
The model is called exactly as scripts/48 and 71 call it:
model(seq_idx, R, t) with no temp_norm; RMSF is in Angstrom
natively (NO x10).

Usage (from meltra-bench/):
    pip install -r demo/requirements.txt   # torch (CPU) + numpy
    python demo/run_meltra_demo.py

Typical runtime (measured 2026-12-10, this VM, CPU-only, 4 threads,
torch 2.15.0+cpu): ~5 s total (2.5–5.2 s across 5 clean runs; model load
~0.2 s + ~0.2–0.6 s inference per domain). See demo/README.md.

Exit code 0 only when the checkpoint MD5 matches, the learnable
parameter count is 4,847,898 (state dict holds 4,847,914 values:
parameters + 16 fixed RBF-center buffer values), and the demo RMSF
matches the packaged predictions within 1e-3 A (max abs diff).
"""
import hashlib
import inspect
import json
import pathlib
import sys
import time

import numpy as np

DEMO = pathlib.Path(__file__).resolve().parent
BENCH = DEMO.parent
sys.path.insert(0, str(DEMO))

CHECKPOINT = BENCH / "weights" / "best_val.pt"
CHECKPOINT_MD5 = "6cb1ca062df86fc62a9314e5576486ad"
EXPECTED_PARAMS = 4_847_898  # learnable parameters (model.parameters())
EXPECTED_STATE_DICT_VALUES = 4_847_914  # + 16 fixed RBF-center buffer vals
PRED_DUMP = BENCH / "benchmark" / "predictions" / "meltra" / "test529_pred_dump"
OUT_DIR = DEMO / "output"
TEMPS = (320, 348, 379, 413, 450)
# The 2 smallest test-529 domains (n=50 each): fast on CPU, and both
# are in the packaged prediction dump for verification.
EXAMPLE_DOMAINS = ("1a92A00", "1gaxA04")
TORCH_THREADS = 4  # matches scripts/71 default (the packaged dump)
VERIFY_TOL_A = 1e-3  # max abs diff (A) vs packaged predictions


def _md5(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _rank_average(a):
    a = np.asarray(a, dtype=np.float64)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(a.shape[0], dtype=np.float64)
    ranks[order] = np.arange(1, a.shape[0] + 1)
    _, inv, counts = np.unique(a, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    return (sums / counts)[inv]


def _spearman(x, y):
    rx, ry = _rank_average(x), _rank_average(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    t_total0 = time.perf_counter()
    print("== Meltra demo: run the frozen model on example data ==",
          flush=True)
    print(f"checkpoint: {CHECKPOINT}", flush=True)

    # --- 1. checkpoint MD5 (before loading) ---
    assert CHECKPOINT.exists(), f"checkpoint not found: {CHECKPOINT}"
    got_md5 = _md5(CHECKPOINT)
    print(f"  checkpoint MD5: {got_md5}", flush=True)
    assert got_md5 == CHECKPOINT_MD5, (
        f"checkpoint MD5 mismatch: got {got_md5}, "
        f"expected {CHECKPOINT_MD5} — refusing to run")
    print("  checkpoint MD5: OK", flush=True)

    import torch
    from idea3.data import load_domain
    from idea3.model import Meltra

    torch.set_num_threads(TORCH_THREADS)
    torch.set_grad_enabled(False)
    print(f"torch {torch.__version__}, device cpu, "
          f"threads {TORCH_THREADS}", flush=True)

    # --- 2. load model (scripts/71 version-agnostic pattern) ---
    t_load0 = time.perf_counter()
    # weights_only=True only: never unpickle arbitrary checkpoint code.
    ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    cargs = ckpt.get("args", {}) or {}
    mk = {"hidden": int(cargs.get("hidden", 288)),
          "n_layers": int(cargs.get("layers", 8))}
    if "separate_trunk" in inspect.signature(Meltra).parameters:
        mk["separate_trunk"] = bool(cargs.get("separate_trunk", False))
    model = Meltra(**mk)
    model.load_state_dict(ckpt["state_dict"])  # strict: any mismatch raises
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    n_state = sum(t.numel() for t in ckpt["state_dict"].values())
    n_buffer = sum(b.numel() for b in model.buffers())
    print(f"model: Meltra(hidden={mk['hidden']}, n_layers={mk['n_layers']}, "
          f"separate_trunk={mk.get('separate_trunk', 'n/a')}), "
          f"epoch {ckpt.get('epoch')}, params {n_params:,}, "
          f"state-dict values {n_state:,} "
          f"(+ {n_buffer} fixed RBF-center buffer values)", flush=True)
    assert n_params == EXPECTED_PARAMS, (
        f"param count {n_params:,} != expected {EXPECTED_PARAMS:,}")
    assert n_state == EXPECTED_STATE_DICT_VALUES, (
        f"state-dict values {n_state:,} != expected "
        f"{EXPECTED_STATE_DICT_VALUES:,}")
    t_load = time.perf_counter() - t_load0
    print(f"  model load: {t_load:.2f} s", flush=True)

    # --- 3. inference on the example domains ---
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {"checkpoint_md5": got_md5,
               "checkpoint_epoch": ckpt.get("epoch"),
               "n_params": n_params,
               "n_state_dict_values": n_state,
               "n_buffer_values": n_buffer,
               "torch_version": torch.__version__,
               "torch_threads": TORCH_THREADS,
               "temps_K": list(TEMPS),
               "units": "Angstrom (model outputs A natively; NO x10)",
               "domains": {}, "max_abs_diff_A": None,
               "model_load_s": round(t_load, 2)}
    overall_max_diff = 0.0
    ok = True
    for d in EXAMPLE_DOMAINS:
        t0 = time.perf_counter()
        data = load_domain(d)
        assert data is not None, f"load_domain failed for {d}"
        n = int(data["n"])
        with torch.no_grad():
            out = model(data["seq_idx"], data["R"], data["t"])
        rmsf = out["rmsf_at_temps"].detach().cpu().numpy().astype(
            np.float32)  # (5, n) Angstrom
        assert rmsf.shape == (len(TEMPS), n), (
            f"{d}: rmsf shape {rmsf.shape} != {(len(TEMPS), n)}")
        assert np.isfinite(rmsf).all(), f"{d}: non-finite RMSF"
        t_inf = time.perf_counter() - t0

        # Per-temp Spearman vs the true replica-mean RMSF (sanity:
        # these are the same numbers the paper reports per domain).
        true = np.asarray(data["rmsf_mean"], dtype=np.float64)
        rhos = {str(t): round(_spearman(rmsf[ti], true[ti]), 4)
                for ti, t in enumerate(TEMPS)}

        # --- 4. verify vs the packaged test-529 predictions ---
        ref = np.load(PRED_DUMP / f"{d}.npz")
        ref_rmsf = np.asarray(ref["rmsf_at_temps"], dtype=np.float64)
        assert ref_rmsf.shape == rmsf.shape, (
            f"{d}: packaged prediction shape {ref_rmsf.shape} != "
            f"{rmsf.shape}")
        max_diff = float(
            np.max(np.abs(rmsf.astype(np.float64) - ref_rmsf)))
        mean_diff = float(
            np.mean(np.abs(rmsf.astype(np.float64) - ref_rmsf)))
        overall_max_diff = max(overall_max_diff, max_diff)
        passed = max_diff <= VERIFY_TOL_A
        ok = ok and passed

        # --- 5. write output TSV (wide: one row per residue) ---
        # %.9g round-trips float32 exactly, so the TSV values match
        # the packaged predictions bit-for-bit (verified: max|diff|
        # 0.0 when the TSV is read back). %.4f would round to 5e-05.
        out_path = OUT_DIR / f"{d}_rmsf.tsv"
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write("residue\trmsf_320K_A\trmsf_348K_A\trmsf_379K_A\t"
                     "rmsf_413K_A\trmsf_450K_A\n")
            for ri in range(n):
                fh.write(f"{ri + 1}\t" + "\t".join(
                    f"{rmsf[ti, ri]:.9g}" for ti in range(len(TEMPS)))
                    + "\n")

        summary["domains"][d] = {
            "n_residues": n,
            "inference_s": round(t_inf, 2),
            "spearman_vs_true_replica_mean": rhos,
            "max_abs_diff_vs_packaged_A": max_diff,
            "mean_abs_diff_vs_packaged_A": mean_diff,
            "verify_pass": passed,
            "output": f"output/{d}_rmsf.tsv",
        }
        print(f"{d}: n={n}, inference {t_inf:.2f} s, "
              f"max|diff| vs packaged = {max_diff:.2e} A "
              f"({'PASS' if passed else 'FAIL'}), "
              f"Spearman@320K = {rhos['320']}", flush=True)

    t_total = time.perf_counter() - t_total0
    summary["max_abs_diff_A"] = overall_max_diff
    summary["verify_pass"] = ok
    summary["total_s"] = round(t_total, 2)
    (OUT_DIR / "demo_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(f"total runtime: {t_total:.2f} s "
          f"(model load {t_load:.2f} s + inference)", flush=True)
    print(f"outputs: {OUT_DIR}/1a92A00_rmsf.tsv, "
          f"{OUT_DIR}/1gaxA04_rmsf.tsv, {OUT_DIR}/demo_summary.json",
          flush=True)
    if not ok:
        print("VERIFY FAILED — demo RMSF does not match the packaged "
              "predictions; do not ship this demo", flush=True)
        return 1
    print("VERIFY PASS — demo reproduces the packaged test-529 "
          "predictions", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
