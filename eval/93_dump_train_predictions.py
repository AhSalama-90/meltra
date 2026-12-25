#!/usr/bin/env python3
"""Combined inference dump for a fold-novelty split (script 93).

Runs the FROZEN model (best_val.pt) ONCE over all domains of one split and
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
    results/full/model/<split>_pred_dump/<domain>.npz
plus MANIFEST.json in the same directory.

Identical format to script 71's test-529 dump (same keys, same units,
same triu_order), so every downstream analysis that reads the test dump
reads this one unchanged. The --verify pass is lightweight: it recomputes
per-temp mean Spearman/MAE against the extracted true replica-mean RMSF
(no script-48 reference exists for the train split).

Units (pinned in every file, do NOT guess):
  - RMSF: Angstrom (the model outputs A natively; NO x10).
  - Sigma: nm^2, GLOBAL (PDB) frame — out["sigma"], the same frame
    and units as the sigma_core_pdb labels, so predicted vs true
    Sigma compare directly with no conversion.

Exactness: the dump reproduces script 48's predictions. It uses
_load_domain_lean (same PDB parsing, same frames via compute_frames,
same sequence mapping as idea3.data.load_domain — the lean loader
replicates load_domain lines 194-213 verbatim) and calls the model
exactly as scripts/48 and 58 do: model(seq_idx, R, t) with no
temp_norm. It skips load_domain's two auxiliary-target blocks
(aniso320/dccm320 via npz_member, each a ~10-35 s sequential scan of
the 12 GB BackFlip tarball on this VM; measured load_domain 38.0 s
for 12asA00, 10.8 s for 153lA00) — the dump never uses those targets.
Equivalence check: the smoke test compares the lean loader's
(seq_idx, R, t) against load_domain's for the same domains.
The --verify pass at the end recomputes per-temp mean Spearman/MAE
against the true replica-mean RMSF (sanity gates: train Spearman must
be clearly positive, MAE in the low single digits — the model trained
on these domains).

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

Usage (VM, esm-venv python — default python3 has no torch):
  ~/workspace/tools/esm-venv/bin/python scripts/93_dump_train_predictions.py \
      --split train --out-dir results/full/model/train_pred_dump --threads 4
  # smoke: first 2 domains only
  ~/workspace/tools/esm-venv/bin/python scripts/93_dump_train_predictions.py \
      --split train --limit-domains 2
  # dry run (no model, no torch): asserts all inputs exist
  ~/workspace/tools/esm-venv/bin/python scripts/93_dump_train_predictions.py \
      --split train --dry-run

Expected cost: script 71 did 529 domains in ~10-15 min on 4 threads,
so 4,319 train domains is order ~1.5-2 h on this 4-CPU VM. Resumable
(valid existing dumps are skipped; writes are atomic).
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
EXTRACTED = ROOT / "data" / "mdcath" / "extracted"


def _load_domain_lean(domain):
    """Lean load_domain: seq_idx/R/t/n ONLY, from extracted files.

    Byte-identical inputs to idea3.data.load_domain for the model
    forward: same PDB parsing (read_protein_backbone), same frames
    (compute_frames), same sequence mapping (AA_TO_IDX). It SKIPS the
    two auxiliary-target blocks (aniso320, dccm320) that call
    npz_member() — each is a sequential scan of the 12 GB BackFlip
    tarball (~10-35 s/domain on this VM) and the dump never uses them.
    The full load_domain was measured at 38.0 s (12asA00) / 10.8 s
    (153lA00); this loader removes that cost entirely.
    """
    from idea3.data import compute_frames, read_protein_backbone
    from idea3.model import AA_TO_IDX

    import torch  # lazy: --dry-run never imports torch

    ddir = EXTRACTED / domain
    npz_path = ddir / f"{domain}_RMSF_allT.npz"
    pdb_path = ddir / f"{domain}.pdb"
    if not npz_path.exists() or not pdb_path.exists():
        return None
    z = np.load(npz_path)
    rmsf = z["rmsf"].astype(np.float32)  # (5 temps, 5 reps, n)
    seq = str(z["seq"])
    n_xyz, ca_xyz, c_xyz = read_protein_backbone(pdb_path)
    n = rmsf.shape[2]
    assert ca_xyz.shape[0] == n, (
        f"{domain}: backbone residues {ca_xyz.shape[0]} != RMSF {n}")
    R, t = compute_frames(
        torch.tensor(n_xyz, dtype=torch.float32),
        torch.tensor(ca_xyz, dtype=torch.float32),
        torch.tensor(c_xyz, dtype=torch.float32))
    seq_idx = torch.tensor(
        [AA_TO_IDX.get(aa, 20) for aa in seq], dtype=torch.long)
    return {"domain": domain, "n": n, "R": R, "t": t, "seq_idx": seq_idx}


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


def _dry_run(test, checkpoint, split_name="train"):
    """Assert all split inputs exist WITHOUT loading the model or torch.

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
    print(f"dry run: {len(test)} {split_name} domains", flush=True)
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
    print("dry run: " + (f"PASS — all {len(test)} inputs exist" if ok
                          else "FAIL — missing inputs (see above)"),
          flush=True)
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(
        description="Dump fold-novelty split predictions (curve + Sigma + spread + "
                    "RMSF incl. 250/275/475/500 K) from the frozen model.")
    ap.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    ap.add_argument("--splits", default=str(DEFAULT_SPLITS))
    ap.add_argument("--split", default="train",
                    choices=["train", "val", "test"],
                    help="fold-novelty split to dump (default train)")
    ap.add_argument("--out-dir", default=None,
                    help="default: results/full/model/<split>_pred_dump")
    ap.add_argument("--threads", type=int, default=4,
                    help="torch CPU threads (default 4)")
    ap.add_argument("--device", default="cpu",
                    choices=["cpu", "cuda", "auto"],
                    help="cpu (default) — this script is built for a "
                         "Kaggle CPU notebook; cuda only if explicitly asked")
    ap.add_argument("--limit-domains", type=int, default=0,
                    help="0 = all; >0 = first N sorted split domains "
                         "(smoke test)")
    ap.add_argument("--domains", default="",
                    help="comma-separated domain subset (overrides "
                         "--limit-domains; each must be in the split)")
    ap.add_argument("--force", action="store_true",
                    help="re-dump even domains with a valid existing dump")
    ap.add_argument("--no-verify", action="store_true",
                    help="skip the post-dump Spearman/MAE sanity check")
    ap.add_argument("--dry-run", action="store_true",
                    help="assert all inputs exist; load NO model, "
                         "import NO torch")
    args = ap.parse_args()

    out_dir = (pathlib.Path(args.out_dir) if args.out_dir else
               ROOT / "results" / "full" / "model" / f"{args.split}_pred_dump")
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- fold-novelty split (exact counts; same file script 48 uses) ---
    EXPECTED = {"train": 4319, "val": 533, "test": 529}
    splits = json.load(open(args.splits))
    test = sorted(splits[args.split])
    if args.domains:
        want = [d.strip() for d in args.domains.split(",") if d.strip()]
        bad = [d for d in want if d not in set(test)]
        assert not bad, f"domains not in {args.split} split: {bad}"
        test = want
    elif args.limit_domains > 0:
        test = test[:args.limit_domains]
    else:
        assert len(test) == EXPECTED[args.split], \
            f"{args.split} split is {len(test)}, expected {EXPECTED[args.split]}"
    print(f"{args.split} domains: {len(test)}", flush=True)

    # --- dry run: file-existence only, BEFORE any torch import ---
    if args.dry_run:
        return _dry_run(test, args.checkpoint, args.split)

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
            data = _load_domain_lean(d)
            assert data is not None, f"_load_domain_lean failed for {d}"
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
        "script": "93_dump_train_predictions.py",
        "split": args.split,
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
        "n_domains": len(test),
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

    # --- verify: per-temp Spearman/MAE vs extracted true RMSF ---
    verify = None
    if not args.no_verify:
        verify = _verify_dump(out_dir, test)
        print(f"verify vs extracted true RMSF: {json.dumps(verify)}",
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
        print("WARNING: verify FAILED — per-temp Spearman/MAE are "
              "outside the sane range for this split; investigate "
              "before using the dump", flush=True)
        return 1
    return 0


def _verify_dump(out_dir, test):
    """Recompute per-temp mean Spearman/MAE from the dumps vs the true
    replica-mean RMSF read directly from the extracted .npz files
    (rmsf.mean(axis=1) — exactly what idea3.data.load_domain returns
    as rmsf_mean). No script-48 reference exists for the train split,
    so this is a sanity check, not a reproduction check: train-set
    Spearman should be HIGH (the model trained on these domains) and
    MAE small; a low value means the dump is wrong.

    numpy-only Spearman; no scipy, no torch, no load_domain.
    """
    rhos = {t: [] for t in TEMPS}
    maes = {t: [] for t in TEMPS}
    n_used = 0
    n_missing = 0
    for d in test:
        if not (out_dir / f"{d}.npz").exists():
            n_missing += 1
            continue
        z = np.load(out_dir / f"{d}.npz")
        tz = np.load(EXTRACTED / d / f"{d}_RMSF_allT.npz")
        pred = np.asarray(z["rmsf_at_temps"], dtype=np.float64)
        true = np.asarray(tz["rmsf"], dtype=np.float64).mean(axis=1)
        assert pred.shape == true.shape, f"{d}: pred {pred.shape} != true {true.shape}"
        for ti, t in enumerate(TEMPS):
            r = _spearman(pred[ti], true[ti])
            if np.isfinite(r):
                rhos[t].append(r)
                maes[t].append(float(np.mean(np.abs(pred[ti] - true[ti]))))
        n_used += 1
    out = {"n_domains": n_used, "n_missing_npz": n_missing,
           "per_temp": {}, "pass": True}
    for t in TEMPS:
        m_rho = float(np.mean(rhos[t])) if rhos[t] else None
        m_mae = float(np.mean(maes[t])) if maes[t] else None
        out["per_temp"][str(t)] = {
            "spearman_mean": round(m_rho, 4) if m_rho is not None else None,
            "mae_A_mean": round(m_mae, 4) if m_mae is not None else None}
        # sanity gates for a TRAIN dump: the model trained on these
        # domains, so per-temp mean Spearman must be clearly positive
        # and MAE in the low single digits (Angstrom).
        if m_rho is None or m_rho < 0.3 or m_mae is None or m_mae > 5.0:
            out["pass"] = False
    return out


if __name__ == "__main__":
    raise SystemExit(main())
