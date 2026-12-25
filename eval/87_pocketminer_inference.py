#!/usr/bin/env python3
"""PocketMiner cryptic-pocket set: frozen-Meltra inference dump (script 83).

Runs the FROZEN model (results/full/model/best_val.pt, MD5
6cb1ca062df86fc62a9314e5576486ad) in inference-only mode on the 61
PocketMiner apo structures in data/pm-dataset/apo-structures/
(test 35 + val 26 label dicts), one protein at a time, CPU only.

Input parsing follows scripts/78 parse_backbone (our own code):
single-chain cleaned PDB -> ordered residues with complete N/CA/C
backbone -> sequence + frames (idea3 compute_frames, same as
scripts/71 + 78) -> model(seq_idx, R, t) exactly as scripts/48 + 71.

Output: one .npz per protein under
  results/full/pocketminer/pred/<label_key>.npz
plus MANIFEST.json in the same directory (written only when every
expected protein is dumped with zero failures).

Per file:
  rmsf_at_temps (5, n) Angstrom (model outputs A natively; NO x10),
  rmsf_extra (4, n) at 250/275/475/500 K via Meltra.curve_rmsf,
  cov_pooled_ut (5, n, 6) nm^2 global/PDB frame, triu_order
  ["xx","xy","xz","yy","yz","zz"], curve params (b, A, tm50, w),
  spread (5, n), resids_model (n, 2) [resSeq, icode] of the modelled
  residues, resids_all (m, 2) of ALL ATOM residues in file order
  (the label arrays index these positionally; m should equal the
  label length), chain, pdb_id, pdb_file, n_skipped (ATOM residues
  lacking complete N/CA/C backbone).

Resumable: valid existing dumps are skipped; writes are atomic via
tmp + os.replace. No PocketMiner-repo code is executed: only data
files (.pdb text, .npy labels via the restricted unpickler in
inspect_labels.py) are read.

Usage:
  OMP_NUM_THREADS=2 ~/.venv-cypa/bin/python scripts/87_pocketminer_inference.py [--limit N] [--force]
"""
import argparse
import hashlib
import inspect
import json
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

PM = ROOT / "results" / "full" / "pocketminer"
REPO = PM / "pocketminer_repo" / "data" / "pm-dataset"
APO = REPO / "apo-structures"
sys.path.insert(0, str(PM))
from inspect_labels import restricted_load_npy  # noqa: E402  (our own restricted loader)

TEMPS = (320, 348, 379, 413, 450)
EXTRA_TEMPS = (250, 275, 475, 500)
TRIU_ORDER = ["xx", "xy", "xz", "yy", "yz", "zz"]
DEFAULT_CHECKPOINT = ROOT / "results" / "full" / "model" / "best_val.pt"
EXPECTED_MD5 = "6cb1ca062df86fc62a9314e5576486ad"

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def _md5(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_backbone(pdb_path):
    """Ordered residues from a single-chain cleaned PDB (script 78 style).

    Returns (chain, resids_all, resids_model, seq, n_xyz, ca_xyz, c_xyz,
    n_skipped). resids_all = every ATOM residue key (resSeq, icode) in
    file order; resids_model = the subset with complete N/CA/C backbone
    (the model inputs); n_skipped = residues dropped for incompleteness.
    The chain used is the one carrying CA atoms (asserted single).
    """
    atoms = {}
    order = []
    for ln in pathlib.Path(pdb_path).read_text().splitlines():
        if not ln.startswith("ATOM"):
            continue
        name = ln[12:16].strip()
        if name not in ("N", "CA", "C"):
            continue
        chain = ln[21]
        resid = ln[22:26].strip()
        icode = ln[26] if len(ln) > 26 else " "
        key = (chain, resid, icode)
        if key not in atoms:
            atoms[key] = {"aa3": ln[17:20].strip()}
            order.append(key)
        atoms[key][name] = np.array(
            [float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
    chains = {}
    for (chain, _, _), d in atoms.items():
        if "CA" in d:
            chains[chain] = chains.get(chain, 0) + 1
    assert len(chains) == 1, f"{pdb_path}: CA chains {chains}"
    chain = next(iter(chains))
    resids_all, resids_model, seq = [], [], ""
    n_xyz, ca_xyz, c_xyz, n_skip = [], [], [], 0
    for key in order:
        if key[0] != chain:
            continue
        resids_all.append((key[1], key[2]))
        d = atoms[key]
        if "N" not in d or "CA" not in d or "C" not in d:
            n_skip += 1
            continue
        resids_model.append((key[1], key[2]))
        seq += AA3_TO_1.get(d["aa3"], "X")
        n_xyz.append(d["N"])
        ca_xyz.append(d["CA"])
        c_xyz.append(d["C"])
    return (chain, resids_all, resids_model, seq,
            np.stack(n_xyz), np.stack(ca_xyz), np.stack(c_xyz), n_skip)


def _validate_dump(path):
    try:
        z = np.load(path)
    except Exception:
        return False, None
    need = {"b", "A", "tm50", "w", "spread", "rmsf_at_temps",
            "rmsf_extra", "cov_pooled_ut", "triu_order", "temps",
            "extra_temps", "n", "label_key", "resids_model",
            "resids_all", "chain", "pdb_id"}
    if not need.issubset(set(z.files)):
        return False, None
    try:
        n = int(z["n"])
        if list(z["triu_order"].astype(str)) != TRIU_ORDER:
            return False, None
        if z["rmsf_at_temps"].shape != (len(TEMPS), n):
            return False, None
        if z["cov_pooled_ut"].shape != (len(TEMPS), n, 6):
            return False, None
        if z["resids_model"].shape[0] != n:
            return False, None
    except Exception:
        return False, None
    return True, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    ap.add_argument("--out-dir", default=str(PM / "pred"))
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- protein list from the label dicts (test 35 + val 26 = 61) ---
    labels = {}
    split_of = {}
    for split in ("test", "val"):
        d = restricted_load_npy(REPO / f"{split}_label_dictionary.npy").item()
        assert isinstance(d, dict)
        for k, v in d.items():
            assert k not in labels, f"duplicate label key {k}"
            labels[k] = np.asarray(v)
            split_of[k] = split
    ids = {}
    for split in ("test", "val"):
        for s in restricted_load_npy(
                REPO / f"{split}_apo_ids_with_chainids.npy"):
            s = str(s)
            ids[s[:4].lower()] = s
    # map label key -> apo PDB file: filename stem is PDB+chain (upper)
    units = []
    for key in sorted(labels):
        pdb = key[:4]
        cands = [f for f in sorted(APO.glob("*_clean_h.pdb"))
                 if f.name.split("_clean_h")[0][:4].lower() == pdb]
        assert len(cands) == 1, f"{key}: apo candidates {cands}"
        units.append({"key": key, "pdb": pdb, "file": cands[0],
                      "split": split_of[key],
                      "id_with_chain": ids.get(pdb),
                      "label": labels[key]})
    print(f"proteins: {len(units)} "
          f"(test {sum(1 for u in units if u['split']=='test')}, "
          f"val {sum(1 for u in units if u['split']=='val')})", flush=True)
    if args.limit > 0:
        units = units[:args.limit]
        print(f"limit: first {len(units)}", flush=True)

    # --- checkpoint MD5 gate ---
    ckpt_path = pathlib.Path(args.checkpoint)
    md5 = _md5(ckpt_path)
    print(f"checkpoint MD5: {md5} "
          f"({'MATCH' if md5 == EXPECTED_MD5 else 'MISMATCH — STOP'})",
          flush=True)
    assert md5 == EXPECTED_MD5, "checkpoint MD5 mismatch"

    import torch
    from idea3.cov_pack import TRIU_ORDER as PACK_TRIU_ORDER
    from idea3.cov_pack import pack_upper_tri
    from idea3.model import AA_TO_IDX, Meltra, compute_frames

    assert list(PACK_TRIU_ORDER) == TRIU_ORDER
    from idea3.model import TEMPS as MODEL_TEMPS
    assert tuple(MODEL_TEMPS) == TEMPS

    torch.set_num_threads(args.threads)
    torch.set_grad_enabled(False)
    device = torch.device("cpu")
    t_start = time.time()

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
    print(f"model: params {n_params:,}, epoch {ckpt.get('epoch')}",
          flush=True)

    # --- resume ---
    todo, n_skip = [], 0
    for u in units:
        p = out_dir / f"{u['key']}.npz"
        if not args.force and p.exists():
            ok, _n = _validate_dump(p)
            if ok:
                n_skip += 1
                continue
            print(f"  {u['key']}: existing dump invalid — re-dumping",
                  flush=True)
        todo.append(u)
    print(f"resume: {n_skip} valid dumps skipped, {len(todo)} to run",
          flush=True)

    n_done, n_failed, failed = 0, 0, []
    results = []
    for i, u in enumerate(todo):
        t0 = time.time()
        try:
            chain, res_all, res_mod, seq, n_xyz, ca_xyz, c_xyz, n_sk = \
                parse_backbone(u["file"])
            n = len(res_mod)
            assert n > 0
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
            spread = out["spread"].detach().cpu().numpy().astype(np.float32)
            rmsf = out["rmsf_at_temps"].detach().cpu().numpy().astype(
                np.float32)
            sigma = out["sigma"].detach().cpu().numpy().astype(np.float32)
            with torch.no_grad():
                rmsf_extra = Meltra.curve_rmsf(
                    {k: v.detach() for k, v in out["curve"].items()},
                    list(EXTRA_TEMPS)).detach().cpu().numpy().astype(
                        np.float32)
            for name, arr in (("b", curve["b"]), ("A", curve["A"]),
                              ("tm50", curve["tm50"]), ("w", curve["w"]),
                              ("spread", spread), ("rmsf", rmsf),
                              ("rmsf_extra", rmsf_extra), ("sigma", sigma)):
                assert np.isfinite(arr).all(), f"{u['key']}: non-finite {name}"
            cov_ut = pack_upper_tri(sigma, TRIU_ORDER)
            assert cov_ut.shape == (len(TEMPS), n, 6)
            label_aligned = (len(res_all) == len(u["label"]))
            tmp_path = out_dir / f"{u['key']}.npz.tmp"
            with open(tmp_path, "wb") as fh:
                np.savez_compressed(
                    fh,
                    label_key=np.array(u["key"]),
                    pdb_id=np.array(u["pdb"]),
                    chain=np.array(chain),
                    pdb_file=np.array(u["file"].name),
                    split=np.array(u["split"]),
                    id_with_chain=np.array(str(u["id_with_chain"])),
                    n=np.array(n),
                    n_res_all=np.array(len(res_all)),
                    n_label=np.array(len(u["label"])),
                    n_skipped=np.array(n_sk),
                    label_aligned=np.array(label_aligned),
                    resids_model=np.array(
                        [[r, i] for r, i in res_mod]),
                    resids_all=np.array(
                        [[r, i] for r, i in res_all]),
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
                    checkpoint_md5=np.array(md5),
                    epoch=np.array(int(ckpt["epoch"]) if ckpt.get(
                        "epoch") is not None else -1),
                )
            import os
            os.replace(tmp_path, out_dir / f"{u['key']}.npz")
            n_done += 1
            rec = {"key": u["key"], "split": u["split"], "n": n,
                   "n_res_all": len(res_all), "n_label": len(u["label"]),
                   "label_aligned": bool(label_aligned),
                   "n_skipped": int(n_sk), "chain": chain,
                   "sec": round(time.time() - t0, 1)}
            results.append(rec)
            print(f"  [{i+1}/{len(todo)}] {u['key']} n={n} "
                  f"aligned={label_aligned} skipped={n_sk} "
                  f"{rec['sec']}s", flush=True)
        except Exception as exc:  # noqa: BLE001 - per-protein failure
            n_failed += 1
            failed.append({"key": u["key"], "error": str(exc)})
            print(f"FAILED {u['key']}: {exc}", flush=True)
        if (i + 1) % 10 == 0 or i + 1 == len(todo):
            el = time.time() - t_start
            rate = (i + 1) / max(el, 1e-9)
            print(f"  progress {i+1}/{len(todo)} ({el:.0f}s, "
                  f"{rate:.2f} prot/s)", flush=True)

    manifest = {
        "script": "87_pocketminer_inference.py",
        "checkpoint": str(ckpt_path),
        "checkpoint_md5": md5,
        "epoch": ckpt.get("epoch"),
        "n_params": n_params,
        "temps": list(TEMPS),
        "extra_temps": list(EXTRA_TEMPS),
        "triu_order": TRIU_ORDER,
        "units": {"sigma": "nm^2 (global/PDB frame)", "rmsf": "A"},
        "n_units": len(units),
        "n_dumped_this_run": n_done,
        "n_skipped_resume": n_skip,
        "n_failed": n_failed,
        "failed": failed,
        "results": results,
        "complete": (n_failed == 0 and n_done + n_skip == len(units)),
        "elapsed_s": round(time.time() - t_start, 1),
    }
    with open(out_dir / "MANIFEST.json", "w") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"done: {n_done} dumped, {n_skip} skipped, {n_failed} failed; "
          f"complete={manifest['complete']}", flush=True)
    return 0 if n_failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
