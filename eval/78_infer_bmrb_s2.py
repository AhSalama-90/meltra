#!/usr/bin/env python3
"""BMRB S^2 benchmark: frozen-Meltra inference + WCN/ANM baselines (script 78).

Runs the FROZEN model (results/full/model/best_val.pt, best epoch 20)
in inference-only mode on the BMRB benchmark set (benchmark_set.json
+ pdb_map.json), one protein at a time, CPU only. No training, no
model modification, no torch.load except the frozen checkpoint.

Per protein:
  - stripped single-chain PDB (work/strip_pdb/) -> ordered residues
    with complete N/CA/C backbone -> sequence + frames (idea3
    compute_frames, same as script 71's load_domain path);
  - model(seq_idx, R, t) exactly as scripts/48 and 71 do;
  - RMSF(300K) via Meltra.curve_rmsf (parametric curve, same as
    script 71's EXTRA_TEMPS path) and RMSF(320K) = rmsf_at_temps[0];
  - WCN via scripts/72 compute_wcn (CA-based, sum 1/r^2, no cutoff);
  - ANM RMSF via scripts/33 anm_covariance (cutoff 15 A, gamma=1),
    sqrt(trace) -- scale-free, Spearman needs no scale;
  - S^2 values aligned onto model residues via pdb_map residue_map
    (BMRB position -> PDB resSeq/icode); unmapped S^2 counted, never
    silently dropped.

Output: one .npz per protein under --out-dir + MANIFEST.json.
Units: RMSF in Angstrom (model outputs A natively); WCN in A^-2;
ANM RMSF in arbitrary units (scale-free).
"""
import argparse
import importlib.util
import inspect
import json
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]  # meltra root (scripts/)
sys.path.insert(0, str(ROOT / "src"))

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def parse_backbone(pdb_path):
    """Ordered complete-backbone residues from a single-chain PDB.

    Returns (resids, seq, n_xyz, ca_xyz, c_xyz, n_skipped) where resids
    are (resSeq, icode) keys in file order and n_skipped counts residues
    lacking N, CA or C (they cannot be model inputs).
    """
    atoms = {}
    order = []
    for ln in pathlib.Path(pdb_path).read_text().splitlines():
        if not ln.startswith("ATOM"):
            continue
        name = ln[12:16].strip()
        if name not in ("N", "CA", "C"):
            continue
        resid = ln[22:26].strip()
        icode = ln[26] if len(ln) > 26 else " "
        key = (resid, icode)
        if key not in atoms:
            atoms[key] = {"aa3": ln[17:20].strip()}
            order.append(key)
        atoms[key][name] = np.array(
            [float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
    resids, seq, n_xyz, ca_xyz, c_xyz, n_skip = [], "", [], [], [], 0
    for key in order:
        d = atoms[key]
        if "N" not in d or "CA" not in d or "C" not in d:
            n_skip += 1
            continue
        resids.append(key)
        seq += AA3_TO_1.get(d["aa3"], "X")
        n_xyz.append(d["N"])
        ca_xyz.append(d["CA"])
        c_xyz.append(d["C"])
    return (resids, seq, np.stack(n_xyz), np.stack(ca_xyz),
            np.stack(c_xyz), n_skip)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--pdb-map", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    bench = json.load(open(args.bench))
    pmap = json.load(open(args.pdb_map))
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sel = {s["bmrb_id"]: s for s in bench["selected"]}
    mapped = {m["bmrb_id"]: m for m in pmap["mapped"]}
    todo = [b for b in sorted(mapped) if b in sel]
    if args.limit > 0:
        todo = todo[:args.limit]

    import torch
    from idea3.model import AA_TO_IDX, Meltra, compute_frames

    r33 = _load_module("r33", ROOT / "scripts" / "33_anm_baseline.py")
    r72 = _load_module("r72", ROOT / "scripts" / "72_prep_plddt_wcn_rsa.py")

    torch.set_num_threads(args.threads)
    torch.set_grad_enabled(False)
    device = torch.device("cpu")
    t_start = time.time()

    ckpt_path = pathlib.Path(args.checkpoint)
    assert ckpt_path.exists(), f"checkpoint not found: {ckpt_path}"
    try:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    except Exception as exc:  # noqa: BLE001
        print(f"weights_only load failed ({exc}); retrying weights_only=True", flush=True)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    cargs = ckpt.get("args", {}) or {}
    _mk = {"hidden": int(cargs.get("hidden", 288)),
           "n_layers": int(cargs.get("layers", 8))}
    if "separate_trunk" in inspect.signature(Meltra).parameters:
        _mk["separate_trunk"] = bool(cargs.get("separate_trunk", False))
    model = Meltra(**_mk).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"checkpoint: {ckpt_path} (epoch {ckpt.get('epoch')}, params {n_params:,})",
          flush=True)
    assert 4_000_000 <= n_params <= 6_000_000, \
        f"param count {n_params:,} outside the expected 4-6M for the frozen model"

    manifest = []
    n_done, n_failed, failed = 0, 0, []
    for i, bid in enumerate(todo):
        s = sel[bid]
        m = mapped[bid]
        out_p = out_dir / f"{bid}.npz"
        if out_p.exists() and not args.force:
            manifest.append(json.loads((out_dir / f"{bid}.manifest.json").read_text())
                            if (out_dir / f"{bid}.manifest.json").exists() else None)
            n_done += 1
            continue
        try:
            resids, seq, n_xyz, ca_xyz, c_xyz, n_skip = parse_backbone(m["strip_pdb"])
            n = len(resids)
            assert n >= 10, f"only {n} complete residues"
            R, t = compute_frames(
                torch.tensor(n_xyz, dtype=torch.float32),
                torch.tensor(ca_xyz, dtype=torch.float32),
                torch.tensor(c_xyz, dtype=torch.float32))
            seq_idx = torch.tensor(
                [AA_TO_IDX.get(aa, 20) for aa in seq], dtype=torch.long)
            with torch.no_grad():
                out = model(seq_idx.to(device), R.to(device), t.to(device))
                curve = {k: v.detach().cpu().numpy().astype(np.float32)
                         for k, v in out["curve"].items()}
                rmsf320 = out["rmsf_at_temps"].detach().cpu().numpy().astype(np.float32)[0]
                rmsf300 = Meltra.curve_rmsf(
                    {k: v.detach() for k, v in out["curve"].items()},
                    [300]).detach().cpu().numpy().astype(np.float32)[0]
            wcn = r72.compute_wcn(ca_xyz.astype(np.float64))
            anm_cov = r33.anm_covariance(ca_xyz.astype(np.float64))
            anm_rmsf = np.sqrt(np.maximum(
                np.einsum("ijj->i", anm_cov), 0.0)).astype(np.float32)
            for nm, arr in (("rmsf300", rmsf300), ("rmsf320", rmsf320),
                            ("wcn", wcn), ("anm_rmsf", anm_rmsf)):
                assert np.isfinite(arr).all(), f"{bid}: non-finite {nm}"
                assert arr.shape == (n,), f"{bid}: {nm} shape {arr.shape} != ({n},)"
            # align S^2 onto model residues via residue_map. Duplicate
            # S^2 rows for one residue (two fits in one saveframe --
            # seen once: BlaC 27929, Seq_ID 96: 0.996 / 0.991) are
            # AVERAGED, never silently overwritten.
            idx_of = {k: j for j, k in enumerate(resids)}
            s2_sum = np.zeros(n, dtype=np.float64)
            s2_cnt = np.zeros(n, dtype=np.int64)
            n_s2_total = len(s["rows"])
            n_s2_mapped = 0
            for r in s["rows"]:
                tgt = m["residue_map"].get(str(r["seq_id"]))
                if tgt is None:
                    continue
                key = (tgt["resSeq"], tgt["icode"] if tgt["icode"] else " ")
                j = idx_of.get(key)
                if j is None:
                    continue
                s2_sum[j] += r["s2"]
                s2_cnt[j] += 1
                n_s2_mapped += 1
            s2_aligned = np.full(n, np.nan, dtype=np.float64)
            hit = s2_cnt > 0
            s2_aligned[hit] = s2_sum[hit] / s2_cnt[hit]
            n_dup_rows = int(n_s2_mapped - int(hit.sum()))
            entry = {
                "bmrb_id": bid, "entity_name": s["entity_name"],
                "pdb_id": m["pdb_id"], "chain": m["chain"],
                "method": m["method"], "resolution": m["resolution"],
                "temperature_K": s["temperature_K"],
                "n_model_residues": n,
                "n_residues_skipped_no_backbone": n_skip,
                "n_s2_total": n_s2_total, "n_s2_shared": int(hit.sum()),
                "n_s2_unmapped": n_s2_total - n_s2_mapped,
                "n_s2_duplicate_rows_averaged": n_dup_rows,
                "alignment_identity": m["alignment_identity"],
                "alignment_coverage": m["alignment_coverage"],
            }
            tmp_p = out_dir / f"{bid}.npz.tmp"
            with open(tmp_p, "wb") as fh:
                np.savez_compressed(
                    fh, bmrb_id=np.array(bid), pdb_id=np.array(m["pdb_id"]),
                    chain=np.array(m["chain"]), n=np.array(n),
                    resids=np.array([f"{a}{b}".strip() for a, b in resids]),
                    seq=np.array(seq), rmsf300=rmsf300, rmsf320=rmsf320,
                    wcn=wcn, anm_rmsf=anm_rmsf, s2=s2_aligned,
                    b=curve["b"], A=curve["A"], tm50=curve["tm50"],
                    w=curve["w"], temperature_K=np.array(s["temperature_K"] or -1.0))
            import os
            os.replace(tmp_p, out_p)
            (out_dir / f"{bid}.manifest.json").write_text(json.dumps(entry, indent=1))
            manifest.append(entry)
            n_done += 1
        except Exception as exc:  # noqa: BLE001
            n_failed += 1
            failed.append({"bmrb_id": bid, "error": str(exc)})
            print(f"FAILED {bid}: {exc}", flush=True)
        if (i + 1) % 10 == 0 or i + 1 == len(todo):
            print(f"  {i + 1}/{len(todo)} ({time.time() - t_start:.0f}s elapsed)",
                  flush=True)
    manifest = [e for e in manifest if e is not None]
    (out_dir / "MANIFEST.json").write_text(json.dumps({
        "script": "78_infer_bmrb_s2.py", "checkpoint": str(ckpt_path),
        "epoch": ckpt.get("epoch"), "n_params": n_params,
        "n_done": n_done, "n_failed": n_failed, "failed": failed,
        "total_s2_shared": sum(e["n_s2_shared"] for e in manifest),
        "entries": manifest}, indent=1))
    print(f"done: {n_done} ok, {n_failed} failed "
          f"({time.time() - t_start:.0f}s); "
          f"total shared S^2 values: {sum(e['n_s2_shared'] for e in manifest)}")


if __name__ == "__main__":
    main()
