#!/usr/bin/env python3
"""Combined inference dump for test-529 (script 71).

Runs the FROZEN model (best_val.pt) ONCE over all 529 test domains and
dumps everything the Nature Methods follow-up analyses need, so the
separate checks never each pay for their own inference pass:

  (1) curve params (b, A, Tm50, w) per residue — unblocks the curve
      extrapolation check (250-500 K) and the LOTO-450 Tm50 test;
  (2) Sigma(T) packed as cov_pooled_ut + triu_order
      ["xx","xy","xz","yy","yz","zz"] — unblocks the predicted
      core-vs-loops anisotropy split and the predicted-SPD check;
  (3) spread per temp — unblocks the spread calibration curve
      (coverage / error-uncertainty / OOD uncertainty);
  (4) RMSF(T) at the 5 training temps AND at 250/275/475/500 K.

Output: one .npz per domain under
    results/full/model/test529_pred_dump/<domain>.npz
plus MANIFEST.json in the same directory.

Units (pinned in every file, do NOT guess):
  - RMSF: Angstrom (the model outputs A natively; NO x10).
  - Sigma: nm^2, GLOBAL (PDB) frame — out["sigma"], the same frame
    and units as the sigma_core_pdb labels, so predicted vs true
    Sigma compare directly with no conversion.

Exactness: the dump reproduces script 48's predictions. It reuses
idea3.data.load_domain (same PDB parsing, same frames via
compute_frames, same sequence mapping) and calls the model exactly
as scripts/48 and 58 do: model(seq_idx, R, t) with no temp_norm.
The --verify pass at the end recomputes per-temp mean Spearman/MAE
against the true replica-mean RMSF and checks them against
test_eval.json (script 48's numbers); a mismatch means the dump did
NOT reproduce script 48 and must be investigated, not shipped.

Version-agnostic model loading: the Colab/Kaggle tars (Dec-1) carry
an old model.py WITHOUT the separate_trunk parameter. Construction
inspects Meltra.__init__'s signature (the scripts/24 + 58 pattern)
and only passes separate_trunk when the loaded code accepts it;
the checkpoint's own args (hidden/layers/separate_trunk) are read
when present, with Run-1d defaults otherwise.

CPU-first: designed for a Kaggle CPU notebook (30 GB RAM, 4 cores,
no GPU quota spent). torch is imported LAZILY -- --dry-run never
imports torch (or any idea3 module) and only asserts that the 529
input files exist, so it runs anywhere, including a RAM-starved VM.
Inference is per-domain (never holds all domains in RAM) and
resumable (valid existing dumps are skipped; writes are atomic via
tmp + os.replace, so a killed run never leaves a partial file that
looks done).

Usage (Kaggle CPU notebook, tree extracted, best_val.pt in place):
  cd /kaggle/working/meltra
  python3 scripts/71_dump_test529_predictions.py \
      --checkpoint results/full/model/best_val.pt \
      --out-dir results/full/model/test529_pred_dump \
      --threads 4
  # smoke: first 2 domains only
  python3 scripts/71_dump_test529_predictions.py \
      --checkpoint results/full/model/best_val.pt --limit-domains 2
  # dry run (no model, no torch): asserts all 529 inputs exist
  python3 scripts/71_dump_test529_predictions.py --dry-run

Expected cost: single-thread latency was measured at ~3.4 s/protein
(script 59, CPU 1 thread), so 529 domains is ~30 min single-thread
and order ~10-15 min on 4 threads. Total dump is ~15 MB.
"""
import argparse
import inspect
import json
import os
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

TEMPS = (320, 348, 379, 413, 450)          # mdCATH training temps (K)
EXTRA_TEMPS = (250, 275, 475, 500)          # curve extrapolation temps (K)
TRIU_ORDER = ["xx", "xy", "xz", "yy", "yz", "zz"]
DEFAULT_CHECKPOINT = ROOT / "results" / "full" / "model" / "best_val.pt"
DEFAULT_SPLITS = ROOT / "results" / "full" / "gate3_full" / "splits_clean.json"
DEFAULT_TEST_EVAL = ROOT / "results" / "full" / "model" / "test_eval.json"
EXTRACTED = ROOT / "data" / "mdcath" / "extracted"

# Verification tolerances vs test_eval.json (script 48's numbers).
# Same model + same inputs should reproduce them up to CPU thread
# nondeterminism (tiny fp reordering); these tolerances are generous
# and a breach means the dump is NOT script-48-equivalent.
VERIFY_TOL_SPEARMAN = 2e-3
VERIFY_TOL_MAE = 1e-2


def _rank_average(a):
    """Average ranks (1-based) with ties averaged. numpy-only."""
    a = np.asarray(a, dtype=np.float64)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(a.shape[0], dtype=np.float64)
    ranks[order] = np.arange(1, a.shape[0] + 1)
    _, inv, counts = np.unique(a, return_inverse=True,
                               return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    return (sums / counts)[inv]


def _spearman(x, y):
    """Spearman rho via rank Pearson. NaN when either side is flat."""
    rx, ry = _rank_average(x), _rank_average(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def _validate_dump(path):
    """Check an existing dump file is complete and self-consistent.

    Returns (ok, n_residues or None). A file that fails any check is
    treated as absent (re-run), never trusted.
    """
    try:
        z = np.load(path)
    except Exception:  # noqa: BLE001 - corrupt / truncated file
        return False, None
    need = {"b", "A", "tm50", "w", "spread", "rmsf_at_temps",
            "rmsf_extra", "cov_pooled_ut", "triu_order", "temps",
            "extra_temps", "n", "domain"}
    if not need.issubset(set(z.files)):
        return False, None
    try:
        n = int(z["n"])
        if list(z["triu_order"].astype(str)) != TRIU_ORDER:
            return False, None
        if z["b"].shape != (n,) or z["A"].shape != (n,):
            return False, None
        if z["tm50"].shape != (n,) or z["w"].shape != (n,):
            return False, None
        if z["spread"].shape != (len(TEMPS), n):
            return False, None
        if z["rmsf_at_temps"].shape != (len(TEMPS), n):
            return False, None
        if z["rmsf_extra"].shape != (len(EXTRA_TEMPS), n):
            return False, None
        if z["cov_pooled_ut"].shape != (len(TEMPS), n, 6):
            return False, None
        if list(z["temps"]) != list(TEMPS):
            return False, None
        if list(z["extra_temps"]) != list(EXTRA_TEMPS):
            return False, None
        if str(z["domain"]) != path.stem:
            return False, None
    except Exception:  # noqa: BLE001 - any shape/dtype surprise
        return False, None
    return True, n


def _dry_run(test, checkpoint):
    """Assert all 529 inputs exist WITHOUT loading the model or torch.

    Checks per domain: <domain>.pdb and <domain>_RMSF_allT.npz under
    data/mdcath/extracted/<domain>/, plus the checkpoint file itself.
    Exit code 0 only when every check passes.
    """
    missing_pdb, missing_npz = [], []
    for d in test:
        ddir = EXTRACTED / d
        if not (ddir / f"{d}.pdb").exists():
            missing_pdb.append(d)
        if not (ddir / f"{d}_RMSF_allT.npz").exists():
            missing_npz.append(d)
    print(f"dry run: {len(test)} test domains", flush=True)
    print(f"  PDB present: {len(test) - len(missing_pdb)}/{len(test)}",
          flush=True)
    print(f"  RMSF npz present: {len(test) - len(missing_npz)}/{len(test)}",
          flush=True)
    print(f"  checkpoint exists: {pathlib.Path(checkpoint).exists()} "
          f"({checkpoint})", flush=True)
    if missing_pdb:
        print(f"  MISSING PDB ({len(missing_pdb)}): "
              f"{missing_pdb[:10]}", flush=True)
    if missing_npz:
        print(f"  MISSING NPZ ({len(missing_npz)}): "
              f"{missing_npz[:10]}", flush=True)
    ok = not missing_pdb and not missing_npz \
        and pathlib.Path(checkpoint).exists()
    print("dry run: " + ("PASS — all 529 inputs exist" if ok
                          else "FAIL — missing inputs (see above)"),
          flush=True)
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(
        description="Dump test-529 predictions (curve + Sigma + spread + "
                    "RMSF incl. 250/275/475/500 K) from the frozen model.")
    ap.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    ap.add_argument("--splits", default=str(DEFAULT_SPLITS))
    ap.add_argument("--test-eval", default=str(DEFAULT_TEST_EVAL),
                    help="script-48 reference numbers for --verify")
    ap.add_argument("--out-dir", default=None,
                    help="default: results/full/model/test529_pred_dump")
    ap.add_argument("--threads", type=int, default=4,
                    help="torch CPU threads (default 4)")
    ap.add_argument("--device", default="cpu",
                    choices=["cpu", "cuda", "auto"],
                    help="cpu (default) — this script is built for a "
                         "Kaggle CPU notebook; cuda only if explicitly asked")
    ap.add_argument("--limit-domains", type=int, default=0,
                    help="0 = all 529; >0 = first N sorted test domains "
                         "(smoke test)")
    ap.add_argument("--domains", default="",
                    help="comma-separated domain subset (overrides "
                         "--limit-domains; each must be in the test split)")
    ap.add_argument("--force", action="store_true",
                    help="re-dump even domains with a valid existing dump")
    ap.add_argument("--no-verify", action="store_true",
                    help="skip the post-dump check against test_eval.json")
    ap.add_argument("--dry-run", action="store_true",
                    help="assert all 529 inputs exist; load NO model, "
                         "import NO torch")
    args = ap.parse_args()

    out_dir = (pathlib.Path(args.out_dir) if args.out_dir else
               ROOT / "results" / "full" / "model" / "test529_pred_dump")
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- test split (exact fold-novelty counts; same file script 48 uses) ---
    splits = json.load(open(args.splits))
    test = sorted(splits["test"])
    if args.domains:
        want = [d.strip() for d in args.domains.split(",") if d.strip()]
        bad = [d for d in want if d not in set(test)]
        assert not bad, f"domains not in test split: {bad}"
        test = want
    elif args.limit_domains > 0:
        test = test[:args.limit_domains]
    else:
        assert len(test) == 529, \
            f"test split is {len(test)}, expected 529"
    print(f"test domains: {len(test)}", flush=True)

    # --- dry run: file-existence only, BEFORE any torch import ---
    if args.dry_run:
        return _dry_run(test, args.checkpoint)

    # --- lazy imports: torch + idea3 only past this point ---
    import torch

    from idea3.cov_pack import TRIU_ORDER as PACK_TRIU_ORDER
    from idea3.cov_pack import pack_upper_tri
    from idea3.data import load_domain
    from idea3.model import Meltra

    assert list(PACK_TRIU_ORDER) == TRIU_ORDER, \
        "cov_pack TRIU_ORDER drifted from this script's pinned order"
    from idea3.model import TEMPS as MODEL_TEMPS
    assert tuple(MODEL_TEMPS) == TEMPS, \
        f"model TEMPS {MODEL_TEMPS} != {TEMPS}"

    torch.set_num_threads(args.threads)
    torch.set_grad_enabled(False)
    if args.device == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"device: {device}, torch threads: {args.threads}", flush=True)
    t_start = time.time()

    # --- version-agnostic checkpoint load (scripts/24 + 58 pattern) ---
    ckpt_path = pathlib.Path(args.checkpoint)
    assert ckpt_path.exists(), f"checkpoint not found: {ckpt_path}"
    try:
        ckpt = torch.load(ckpt_path, map_location=device,
                          weights_only=True)
    except Exception as exc:  # noqa: BLE001 - old checkpoints may need it
        print(f"weights_only load failed ({exc}); retrying with "
              f"weights_only=True", flush=True)
        ckpt = torch.load(ckpt_path, map_location=device,
                          weights_only=True)
    cargs = ckpt.get("args", {}) or {}
    _mk = {"hidden": int(cargs.get("hidden", 288)),
           "n_layers": int(cargs.get("layers", 8))}
    if "separate_trunk" in inspect.signature(Meltra).parameters:
        _mk["separate_trunk"] = bool(cargs.get("separate_trunk", False))
    model = Meltra(**_mk).to(device)
    try:
        model.load_state_dict(ckpt["state_dict"])
    except RuntimeError as exc:
        # Old/new code mismatch (e.g. checkpoint with separate-trunk
        # keys on a model.py without them): load non-strictly and
        # report exactly what did not match, never silently.
        print(f"strict load failed ({exc}); retrying strict=False",
              flush=True)
        missing, unexpected = model.load_state_dict(
            ckpt["state_dict"], strict=False)
        print(f"  missing keys: {missing}", flush=True)
        print(f"  unexpected keys: {unexpected}", flush=True)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"checkpoint: {ckpt_path} (epoch {ckpt.get('epoch')}, "
          f"params {n_params:,}, separate_trunk="
          f"{getattr(model, 'separate_trunk', 'n/a')})", flush=True)
    if not 4_000_000 <= n_params <= 6_000_000:
        print(f"WARNING: param count {n_params:,} outside the expected "
              f"4-6M for the frozen model — check the checkpoint",
              flush=True)

    # --- resume: which dumps already exist and validate ---
    n_skip = 0
    todo = []
    for d in test:
        p = out_dir / f"{d}.npz"
        if not args.force and p.exists():
            ok, _n = _validate_dump(p)
            if ok:
                n_skip += 1
                continue
            print(f"  {d}: existing dump invalid — re-dumping",
                  flush=True)
        todo.append(d)
    print(f"resume: {n_skip} valid dumps skipped, {len(todo)} to run",
          flush=True)

    # --- inference loop: one domain at a time, nothing held in RAM ---
    n_done, n_failed, failed = 0, 0, []
    for i, d in enumerate(todo):
        try:
            data = load_domain(d)
            assert data is not None, f"load_domain failed for {d}"
            with torch.no_grad():
                out = model(data["seq_idx"].to(device),
                            data["R"].to(device),
                            data["t"].to(device))
            curve = {k: v.detach().cpu().numpy().astype(np.float32)
                     for k, v in out["curve"].items()}
            spread = out["spread"].detach().cpu().numpy().astype(
                np.float32)                                   # (5, n) A
            rmsf = out["rmsf_at_temps"].detach().cpu().numpy().astype(
                np.float32)                                   # (5, n) A
            sigma = out["sigma"].detach().cpu().numpy().astype(
                np.float32)                                   # (5,n,3,3) nm^2
            with torch.no_grad():
                rmsf_extra = Meltra.curve_rmsf(
                    {k: v.detach() for k, v in out["curve"].items()},
                    list(EXTRA_TEMPS)).detach().cpu().numpy().astype(
                        np.float32)                           # (4, n) A
            n = int(data["n"])
            # Sanity gates: a non-finite dump is a failed domain, never
            # a written file. Ranges are enforced by construction in
            # model.py (softplus / scaled sigmoids); warn, don't fail,
            # if they ever surprise us.
            for name, arr in (("b", curve["b"]), ("A", curve["A"]),
                              ("tm50", curve["tm50"]), ("w", curve["w"]),
                              ("spread", spread), ("rmsf", rmsf),
                              ("rmsf_extra", rmsf_extra),
                              ("sigma", sigma)):
                assert np.isfinite(arr).all(), \
                    f"{d}: non-finite values in {name}"
            if not (np.all(curve["w"] >= 5.0 - 1e-6)
                    and np.all(curve["w"] <= 100.0 + 1e-6)
                    and np.all(curve["tm50"] >= 300.0 - 1e-6)
                    and np.all(curve["tm50"] <= 470.0 + 1e-6)):
                print(f"WARNING {d}: curve params outside [5,100]K w / "
                      f"[300,470]K Tm50 (should be impossible)",
                      flush=True)
            cov_ut = pack_upper_tri(sigma, TRIU_ORDER)  # (5, n, 6) nm^2
            assert cov_ut.shape == (len(TEMPS), n, 6)
            # Atomic write: tmp file + os.replace, so a killed run
            # never leaves a partial .npz that looks like a done one.
            tmp_path = out_dir / f"{d}.npz.tmp"
            with open(tmp_path, "wb") as fh:
                np.savez_compressed(
                    fh,
                    domain=np.array(d),
                    n=np.array(n),
                    temps=np.array(TEMPS),
                    extra_temps=np.array(EXTRA_TEMPS),
                    b=curve["b"], A=curve["A"],
                    tm50=curve["tm50"], w=curve["w"],
                    spread=spread,
                    rmsf_at_temps=rmsf,
                    rmsf_extra=rmsf_extra,
                    cov_pooled_ut=cov_ut.astype(np.float32),
                    triu_order=np.array(TRIU_ORDER),
                    units_sigma=np.array("nm^2"),
                    units_rmsf=np.array("A"),
                    frame=np.array("PDB/global"),
                    checkpoint=np.array(str(ckpt_path)),
                    epoch=np.array(int(ckpt["epoch"]) if ckpt.get(
                        "epoch") is not None else -1),
                )
            os.replace(tmp_path, out_dir / f"{d}.npz")
            n_done += 1
            del data, out, curve, spread, rmsf, sigma, rmsf_extra, cov_ut
        except Exception as exc:  # noqa: BLE001 - per-domain failure
            n_failed += 1
            failed.append({"domain": d, "error": str(exc)})
            print(f"FAILED {d}: {exc}", flush=True)
        if (i + 1) % 25 == 0 or i + 1 == len(todo):
            print(f"  {i + 1}/{len(todo)} domains "
                  f"({time.time() - t_start:.0f}s elapsed)", flush=True)

    manifest = {
        "script": "71_dump_test529_predictions.py",
        "checkpoint": str(ckpt_path),
        "epoch": ckpt.get("epoch"),
        "n_params": n_params,
        "separate_trunk": bool(getattr(model, "separate_trunk", False)),
        "device": str(device),
        "threads": args.threads,
        "temps": list(TEMPS),
        "extra_temps": list(EXTRA_TEMPS),
        "triu_order": TRIU_ORDER,
        "units": {"sigma": "nm^2 (global/PDB frame)",
                  "rmsf": "A", "spread": "A", "curve": "A, A, K, K"},
        "n_test": len(test),
        "n_dumped_this_run": n_done,
        "n_skipped_valid": n_skip,
        "n_failed": n_failed,
        "failed": failed,
        "elapsed_s": round(time.time() - t_start, 1),
    }
    (out_dir / "MANIFEST.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"dump: {n_done} dumped, {n_skip} skipped, "
          f"{n_failed} failed ({time.time() - t_start:.0f}s)", flush=True)

    # --- verify: does the dump reproduce script 48? ---
    verify = None
    if not args.no_verify:
        verify = _verify_dump(out_dir, test, args.test_eval)
        print(f"verify vs test_eval.json: {json.dumps(verify)}",
              flush=True)
        manifest["verify"] = verify
        (out_dir / "MANIFEST.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"wrote {out_dir} ({time.time() - t_start:.0f}s total)",
          flush=True)
    print("Unblocks (from the dumps, no more inference needed): "
          "predicted core-vs-loops anisotropy; predicted-SPD check + "
          "eigenvalue spectrum; spread calibration curve "
          "(coverage/error-uncertainty/OOD); curve extrapolation "
          "250-500 K; LOTO-450 Tm50 tracking.", flush=True)
    if n_failed:
        print(f"WARNING: {n_failed} domains failed — see MANIFEST.json",
              flush=True)
        return 1
    if verify is not None and not verify.get("pass", False):
        print("WARNING: verify FAILED — the dump does NOT reproduce "
              "script 48; investigate before using it", flush=True)
        return 1
    return 0


def _verify_dump(out_dir, test, test_eval_path):
    """Recompute per-temp mean Spearman/MAE from the dumps vs the true
    replica-mean RMSF and compare with test_eval.json (script 48).

    Needs load_domain again (one domain at a time). numpy-only
    Spearman; no scipy dependency.
    """
    # Lazy import here too: this function only runs post-inference,
    # when torch is already imported by main().
    from idea3.data import load_domain

    ref = None
    if pathlib.Path(test_eval_path).exists():
        ref = json.load(open(test_eval_path))["test"]["model"]
    rhos = {t: [] for t in TEMPS}
    maes = {t: [] for t in TEMPS}
    n_used = 0
    n_missing = 0
    for d in test:
        # A domain that failed to dump has no .npz — skip it (counted
        # below) instead of crashing the whole verification pass.
        if not (out_dir / f"{d}.npz").exists():
            n_missing += 1
            continue
        z = np.load(out_dir / f"{d}.npz")
        data = load_domain(d)
        if data is None:
            continue
        pred = np.asarray(z["rmsf_at_temps"], dtype=np.float64)
        true = np.asarray(data["rmsf_mean"], dtype=np.float64)
        for ti, t in enumerate(TEMPS):
            r = _spearman(pred[ti], true[ti])
            if np.isfinite(r):
                rhos[t].append(r)
                maes[t].append(float(np.mean(np.abs(pred[ti] - true[ti]))))
        n_used += 1
        del data
    out = {"n_domains": n_used, "n_missing_npz": n_missing,
           "per_temp": {}, "pass": True}
    for t in TEMPS:
        m_rho = float(np.mean(rhos[t])) if rhos[t] else None
        m_mae = float(np.mean(maes[t])) if maes[t] else None
        entry = {"spearman_mean": round(m_rho, 4) if m_rho is not None
                 else None,
                 "mae_A_mean": round(m_mae, 4) if m_mae is not None
                 else None}
        if ref is not None:
            rs, rm = ref[str(t)]["spearman"], ref[str(t)]["mae_A"]
            entry["ref_spearman"] = rs
            entry["ref_mae_A"] = rm
            entry["diff_spearman"] = (round(m_rho - rs, 4)
                                      if m_rho is not None else None)
            entry["diff_mae_A"] = (round(m_mae - rm, 4)
                                   if m_mae is not None else None)
            if (m_rho is None or abs(m_rho - rs) > VERIFY_TOL_SPEARMAN
                    or m_mae is None or abs(m_mae - rm) > VERIFY_TOL_MAE):
                out["pass"] = False
        out["per_temp"][str(t)] = entry
    return out


if __name__ == "__main__":
    raise SystemExit(main())
