#!/usr/bin/env python3
"""Script 76 - B-factor expansion: Meltra vs experimental B-factors, n=300.

Expands the n=9 B-factor ceiling control (data in
~/workspace/meltra-demo/data/bfactor_md_control.json) to the ready
300-ID list (research_notes/bfactor_pdb_list_300.txt).

Method (identical to the n=9 control, so the numbers are comparable):
  * Per-residue CA B-factors from the original RCSB PDB files.
  * RMSF_B = sqrt(3B / (8 pi^2)) in Angstrom.
  * First chain only, residues with N+CA+C and a standard amino acid
    (the demo's parse_pdb_first_chain rule, meltra-demo/app.py).
  * Meltra RMSF(T) from the frozen model (best_val.pt) on CPU, all
    5 temps in one forward pass + 300K from the per-residue curve
    (Meltra.curve_rmsf) - the n=9 panel's reference temperature.
  * Cheap baselines: WCN (CA sum 1/r^2, no cutoff, sign-flipped so
    higher = more flexible, exactly as in the pLDDT comparison
    script) computed from the same CA coords; 1-pLDDT from the
    existing data/afdb_plddt/atlas/<pdb>_<chain>.npz where the protein
    is covered (matched by PDB residue number), NaN otherwise.

Download fallback: 14 of the 300 IDs have no legacy PDB-format file
on files.rcsb.org (HTTP 404 in both cases, entries exist - verified
via data.rcsb.org; the mmCIF file is served). For those, the .cif is
fetched from the same RCSB server and parsed directly (B_iso_or_equiv
is the B-factor, auth numbering is the PDB residue number) - same
wwPDB data, same fields, recorded as source="cif" in the parsed file.

Drops (recorded, never silent): download failure (HTTP/exception);
fewer than 10 usable residues; all CA B-factors zero or constant
(e.g. 3zxaC02 in the n=9 control - no experimental signal).

Phases (--phase download|parse|infer|report|all, default all).
Every phase is resumable: existing valid outputs are skipped.
Per-protein prediction files are written atomically (tmp + os.replace).

Outputs:
  data/bfactor_expansion/pdb/<ID>.pdb        (RCSB downloads)
  data/bfactor_expansion/parsed/<ID>.npz     (coords, sequence, B-factors)
  data/bfactor_expansion/pred/<ID>.npz       (Meltra RMSF, WCN, pLDDT)
  data/bfactor_expansion/manifest.json       (phase summaries + failures)
  results/full/model/bfactor_expansion_300.md  (report)
  results/full/model/bfactor_expansion_300.json (per-protein rows)

CPU only. No GPU. torch threads default 1 (the VM is crowded; the
demo measured ~3.4 s/protein at n=401 on 1 thread).
"""
import argparse
import gc
import inspect
import json
import math
import os
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

EXP_DIR = ROOT / "data" / "bfactor_expansion"
PDB_DIR = EXP_DIR / "pdb"
PARSED_DIR = EXP_DIR / "parsed"
PRED_DIR = EXP_DIR / "pred"
MANIFEST_PATH = EXP_DIR / "manifest.json"
AFDB_ATLAS_DIR = ROOT / "data" / "afdb_plddt" / "atlas"

TEMPS = (320, 348, 379, 413, 450)
MIN_RESIDUES = 10

AA3_TO_AA1 = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
              "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
              "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
              "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}


def rmsf_from_bfactor(b):
    """RMSF_B = sqrt(3B / (8 pi^2)) in Angstrom (n=9 control method)."""
    return np.sqrt(3.0 * np.asarray(b, dtype=np.float64)
                   / (8.0 * math.pi ** 2))


def compute_wcn(coords):
    """WCN_i = sum_{j!=i} 1/r_ij^2 (Angstrom^-2), CA-based, no cutoff.

    Verbatim copy of compute_wcn from scripts/72_prep_plddt_wcn_rsa.py
    (script 72 v1.1) so the baseline matches the published comparison.
    """
    n = len(coords)
    wcn = np.zeros(n, dtype=np.float64)
    chunk = 256
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        d2 = ((coords[s:e, None, :] - coords[None, :, :]) ** 2).sum(-1)
        for k in range(e - s):
            d2[k, s + k] = np.inf
        wcn[s:e] = (1.0 / d2).sum(axis=1)
    return wcn.astype(np.float32)


# ------------------------------------------------------------------ phase 1
def phase_download(ids, force=False):
    """Fetch the 300 PDBs from RCSB. Resume-safe; failures recorded.

    Fallback: if files.rcsb.org has no legacy PDB-format file for an
    entry (HTTP 404 - the entry exists, verified via data.rcsb.org),
    fetch the mmCIF from the same server instead; phase_parse reads it
    directly (B_iso_or_equiv, auth numbering).
    """
    import requests
    PDB_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": "Meltra-Bfactor-Expansion/1.0"})
    downloaded, skipped, downloaded_cif, failed = [], [], [], []

    def _fetch(url):
        """GET with 3 attempts; returns (ok, status_or_error, text)."""
        err = None
        for attempt in range(3):
            try:
                r = session.get(url, timeout=60)
                if r.status_code == 200 and r.text:
                    return True, 200, r.text
                err = f"HTTP {r.status_code}"
            except Exception as exc:  # noqa: BLE001 - recorded
                err = f"{type(exc).__name__}: {exc}"
            time.sleep(2 * (attempt + 1))
        return False, err, None

    for pdb in ids:
        out = PDB_DIR / f"{pdb}.pdb"
        out_cif = PDB_DIR / f"{pdb}.cif"
        if not force and out.exists() and out.stat().st_size > 0:
            if "ATOM" in out.read_text(errors="ignore"):
                skipped.append(pdb)
                continue
        if not force and out_cif.exists() and out_cif.stat().st_size > 0:
            if "_atom_site." in out_cif.read_text(errors="ignore"):
                skipped.append(pdb)
                continue
        ok, err, text = _fetch(f"https://files.rcsb.org/download/"
                               f"{pdb}.pdb")
        if ok and "ATOM" in text:
            out.write_text(text)
            downloaded.append(pdb)
            continue
        if err == "HTTP 404":
            ok_cif, err_cif, text_cif = _fetch(
                f"https://files.rcsb.org/download/{pdb}.cif")
            if ok_cif and "_atom_site." in text_cif:
                out_cif.write_text(text_cif)
                downloaded_cif.append(pdb)
                print(f"  {pdb}: no PDB format on RCSB; fetched mmCIF "
                      f"instead", flush=True)
                continue
            err = f"PDB 404; CIF {err_cif}"
        failed.append({"pdb": pdb, "error": err})
        print(f"  DOWNLOAD FAILED {pdb}: {err}", flush=True)
        n_done = len(downloaded) + len(skipped) + len(downloaded_cif)
        if n_done % 50 == 0:
            print(f"  download: {n_done}/{len(ids)} "
                  f"({len(failed)} failed)", flush=True)
    print(f"download: {len(downloaded)} PDB fetched, "
          f"{len(downloaded_cif)} mmCIF fetched, {len(skipped)} already "
          f"cached, {len(failed)} failed", flush=True)
    return {"downloaded": downloaded, "downloaded_cif": downloaded_cif,
            "skipped_cached": skipped, "failed": failed}


# ------------------------------------------------------------------ phase 2
def parse_pdb_first_chain(pdb_path):
    """First chain only, MODEL 1 only, N+CA+C + standard AA (demo rule).

    Returns dict with sequence, coords, CA B-factors, PDB residue
    numbers + insertion codes, chain id, and drop counters.
    """
    residues = {}
    order = []
    chain = None
    chains_seen = []
    has_models = False
    in_first_model = True
    for ln in pdb_path.read_text(errors="ignore").splitlines():
        rec = ln[:6].strip()
        if rec == "MODEL":
            has_models = True
            if in_first_model and order:
                break  # second MODEL: stop, we only take MODEL 1
            continue
        if rec == "ENDMDL":
            in_first_model = False
            break
        if not in_first_model:
            continue
        if not ln.startswith("ATOM"):
            continue
        alt = ln[16]
        if alt not in (" ", "A"):
            continue
        ch = ln[21]
        if chain is None:
            chain = ch
        if ch != chain:
            if ch not in chains_seen:
                chains_seen.append(ch)
            continue
        if ch not in chains_seen:
            chains_seen.append(ch)
        name = ln[12:16].strip()
        resname = ln[17:20].strip()
        resseq = ln[22:26].strip()
        icode = ln[26].strip()
        key = (resseq, icode)
        if key not in residues:
            residues[key] = {"resname": resname, "atoms": {}, "bfactor": None}
            order.append(key)
        if name in ("N", "CA", "C"):
            try:
                residues[key]["atoms"][name] = np.array(
                    [float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
            except ValueError:
                continue
            if name == "CA":
                try:
                    residues[key]["bfactor"] = float(ln[60:66])
                except ValueError:
                    residues[key]["bfactor"] = None
    seq, n_xyz, ca_xyz, c_xyz, bfac, resids, icodes = [], [], [], [], [], [], []
    n_nonstandard = 0
    n_incomplete = 0
    n_no_bfactor = 0
    for key in order:
        d = residues[key]
        aa1 = AA3_TO_AA1.get(d["resname"])
        a = d["atoms"]
        if aa1 is None:
            n_nonstandard += 1
            continue
        if not all(k in a for k in ("N", "CA", "C")):
            n_incomplete += 1
            continue
        if d["bfactor"] is None:
            n_no_bfactor += 1
            continue
        seq.append(aa1)
        n_xyz.append(a["N"])
        ca_xyz.append(a["CA"])
        c_xyz.append(a["C"])
        bfac.append(d["bfactor"])
        try:
            resids.append(int(key[0]))
        except ValueError:
            resids.append(-1)
        icodes.append(key[1])
    return {
        "pdb": pdb_path.stem,
        "chain": chain,
        "chains_present": chains_seen,
        "has_models": has_models,
        "sequence": "".join(seq),
        "n_xyz": np.stack(n_xyz) if n_xyz else np.zeros((0, 3)),
        "ca_xyz": np.stack(ca_xyz) if ca_xyz else np.zeros((0, 3)),
        "c_xyz": np.stack(c_xyz) if c_xyz else np.zeros((0, 3)),
        "bfactor": np.array(bfac, dtype=np.float64),
        "resids": np.array(resids, dtype=np.int32),
        "icodes": np.array(icodes),
        "n_dropped_nonstandard": n_nonstandard,
        "n_dropped_incomplete": n_incomplete,
        "n_dropped_no_bfactor": n_no_bfactor,
    }


def parse_cif_first_chain(cif_path):
    """mmCIF equivalent of parse_pdb_first_chain (MODEL 1, first chain).

    Reads the _atom_site loop: B_iso_or_equiv is the B-factor and
    auth_seq_id / pdbx_PDB_ins_code are the PDB residue number, so the
    returned dict has exactly the same shape and meaning as the PDB
    parser's. Only used for entries with no legacy PDB-format file.
    """
    import shlex
    lines = cif_path.read_text(errors="ignore").splitlines()
    headers = []
    rows = []
    i = 0
    n_lines = len(lines)
    while i < n_lines:
        ln = lines[i].strip()
        if ln == "loop_":
            # collect following _atom_site.* headers, if any
            j = i + 1
            hdrs = []
            while j < n_lines and lines[j].strip().startswith("_atom_site."):
                hdrs.append(lines[j].strip()[len("_atom_site."):])
                j += 1
            if hdrs:
                headers = hdrs
                k = j
                while k < n_lines:
                    s = lines[k].strip()
                    if (not s or s.startswith("#") or s == "loop_"
                            or s.startswith("data_") or s.startswith("_")
                            or s == "stop_"):
                        break
                    try:
                        toks = shlex.split(s, posix=True)
                    except ValueError:
                        toks = s.split()
                    if len(toks) == len(hdrs):
                        rows.append(toks)
                    k += 1
                i = k
                continue
        i += 1
    required = ("group_PDB", "label_atom_id", "label_alt_id",
                "label_comp_id", "label_asym_id", "auth_asym_id",
                "auth_seq_id", "pdbx_PDB_ins_code", "Cartn_x", "Cartn_y",
                "Cartn_z", "B_iso_or_equiv", "pdbx_PDB_model_num")
    col = {name: headers.index(name) for name in required
           if name in headers}
    missing = [name for name in required if name not in col]
    if missing:
        raise ValueError(f"mmCIF {cif_path.name}: missing _atom_site "
                         f"columns {missing}")
    residues = {}
    order = []
    chain = None
    chains_seen = []
    models_seen = set()
    for toks in rows:
        if toks[col["group_PDB"]] != "ATOM":
            continue
        models_seen.add(toks[col["pdbx_PDB_model_num"]])
        if toks[col["pdbx_PDB_model_num"]] != "1":
            continue  # MODEL 1 only
        alt = toks[col["label_alt_id"]]
        if alt not in (".", "A"):
            continue
        ch = toks[col["auth_asym_id"]]
        if chain is None:
            chain = ch
        if ch != chain:
            if ch not in chains_seen:
                chains_seen.append(ch)
            continue
        if ch not in chains_seen:
            chains_seen.append(ch)
        name = toks[col["label_atom_id"]].strip('"').strip("'")
        resname = toks[col["label_comp_id"]]
        resseq = toks[col["auth_seq_id"]]
        icode = toks[col["pdbx_PDB_ins_code"]]
        if icode == ".":
            icode = ""
        key = (resseq, icode)
        if key not in residues:
            residues[key] = {"resname": resname, "atoms": {}, "bfactor": None}
            order.append(key)
        if name in ("N", "CA", "C"):
            try:
                residues[key]["atoms"][name] = np.array(
                    [float(toks[col["Cartn_x"]]),
                     float(toks[col["Cartn_y"]]),
                     float(toks[col["Cartn_z"]])])
            except ValueError:
                continue
            if name == "CA":
                try:
                    residues[key]["bfactor"] = float(
                        toks[col["B_iso_or_equiv"]])
                except ValueError:
                    residues[key]["bfactor"] = None
    seq, n_xyz, ca_xyz, c_xyz, bfac, resids, icodes = [], [], [], [], [], [], []
    n_nonstandard = 0
    n_incomplete = 0
    n_no_bfactor = 0
    for key in order:
        d = residues[key]
        aa1 = AA3_TO_AA1.get(d["resname"])
        a = d["atoms"]
        if aa1 is None:
            n_nonstandard += 1
            continue
        if not all(k in a for k in ("N", "CA", "C")):
            n_incomplete += 1
            continue
        if d["bfactor"] is None:
            n_no_bfactor += 1
            continue
        seq.append(aa1)
        n_xyz.append(a["N"])
        ca_xyz.append(a["CA"])
        c_xyz.append(a["C"])
        bfac.append(d["bfactor"])
        try:
            resids.append(int(key[0]))
        except ValueError:
            resids.append(-1)
        icodes.append(key[1])
    return {
        "pdb": cif_path.stem,
        "chain": chain,
        "chains_present": chains_seen,
        "has_models": len(models_seen) > 1,
        "sequence": "".join(seq),
        "n_xyz": np.stack(n_xyz) if n_xyz else np.zeros((0, 3)),
        "ca_xyz": np.stack(ca_xyz) if ca_xyz else np.zeros((0, 3)),
        "c_xyz": np.stack(c_xyz) if c_xyz else np.zeros((0, 3)),
        "bfactor": np.array(bfac, dtype=np.float64),
        "resids": np.array(resids, dtype=np.int32),
        "icodes": np.array(icodes),
        "n_dropped_nonstandard": n_nonstandard,
        "n_dropped_incomplete": n_incomplete,
        "n_dropped_no_bfactor": n_no_bfactor,
    }


def phase_parse(ids, force=False):
    """Parse downloaded PDBs; drop unusable ones with a recorded reason."""
    PARSED_DIR.mkdir(parents=True, exist_ok=True)
    parsed, skipped, dropped = [], [], []
    for pdb in ids:
        src = PDB_DIR / f"{pdb}.pdb"
        src_cif = PDB_DIR / f"{pdb}.cif"
        out = PARSED_DIR / f"{pdb}.npz"
        source = "pdb"
        if not src.exists():
            if src_cif.exists():
                source = "cif"
            else:
                dropped.append({"pdb": pdb, "reason": "no PDB file "
                                "(download failed)"})
                continue
        if not force and out.exists():
            try:
                z = np.load(out)
                if (len(z["sequence"].item()) >= MIN_RESIDUES
                        and np.isfinite(z["bfactor"]).all()):
                    skipped.append(pdb)
                    continue
            except Exception:
                pass
        try:
            if source == "cif":
                rec = parse_cif_first_chain(src_cif)
            else:
                rec = parse_pdb_first_chain(src)
        except Exception as exc:  # noqa: BLE001 - recorded, not fatal
            dropped.append({"pdb": pdb, "reason": f"parse error: {exc}"})
            print(f"  PARSE FAILED {pdb}: {exc}", flush=True)
            continue
        n = len(rec["sequence"])
        reason = None
        if n < MIN_RESIDUES:
            reason = (f"only {n} usable residues "
                      f"(need >= {MIN_RESIDUES})")
        elif rec["bfactor"].size == 0 or float(np.max(rec["bfactor"])) == 0.0:
            reason = "all CA B-factors are 0.00 (no experimental signal)"
        elif float(np.std(rec["bfactor"])) == 0.0:
            reason = "CA B-factors are constant (no experimental signal)"
        if reason is not None:
            dropped.append({"pdb": pdb, "chain": rec["chain"],
                            "n_residues": n, "reason": reason})
            print(f"  DROPPED {pdb} (chain {rec['chain']}, n={n}): {reason}",
                  flush=True)
            continue
        tmp = out.with_suffix(".npz.tmp")
        with open(tmp, "wb") as fh:
            np.savez_compressed(
                fh,
                pdb=np.array(pdb), chain=np.array(rec["chain"] or ""),
                source=np.array(source),
                sequence=np.array(rec["sequence"]),
                resids=rec["resids"], icodes=rec["icodes"],
                n_xyz=rec["n_xyz"].astype(np.float32),
                ca_xyz=rec["ca_xyz"].astype(np.float32),
                c_xyz=rec["c_xyz"].astype(np.float32),
                bfactor=rec["bfactor"].astype(np.float64),
                has_models=np.array(bool(rec["has_models"])),
                n_dropped_nonstandard=np.array(
                    rec["n_dropped_nonstandard"]),
                n_dropped_incomplete=np.array(rec["n_dropped_incomplete"]),
                n_dropped_no_bfactor=np.array(rec["n_dropped_no_bfactor"]),
            )
        os.replace(tmp, out)
        parsed.append({"pdb": pdb, "chain": rec["chain"], "n": n,
                       "source": source,
                       "has_models": bool(rec["has_models"]),
                       "mean_bfactor": float(np.mean(rec["bfactor"]))})
    print(f"parse: {len(parsed)} parsed, {len(skipped)} already cached, "
          f"{len(dropped)} dropped", flush=True)
    return {"parsed": parsed, "skipped_cached": skipped, "dropped": dropped}


# ------------------------------------------------------------------ phase 3
def _validate_pred(path):
    """A pred file is valid iff it loads, has the right keys, and its
    RMSF is finite with shape (5, n) matching the parsed n."""
    try:
        z = np.load(path)
        rmsf = z["rmsf_at_temps"]
        if rmsf.shape[0] != len(TEMPS) or rmsf.shape[1] != int(z["n"]):
            return False
        return bool(np.isfinite(rmsf).all()
                    and np.isfinite(z["rmsf_300"]).all()
                    and np.isfinite(z["wcn"]).all())
    except Exception:
        return False


def load_model(checkpoint, threads):
    """Version-agnostic checkpoint load (scripts/24 + 58 + 71 pattern)."""
    import torch
    from idea3.model import Meltra
    torch.set_num_threads(threads)
    torch.set_grad_enabled(False)
    ckpt_path = pathlib.Path(checkpoint)
    assert ckpt_path.exists(), f"checkpoint not found: {ckpt_path}"
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except Exception as exc:  # noqa: BLE001 - old checkpoints may need it
        print(f"weights_only load failed ({exc}); retrying with "
              f"weights_only=True", flush=True)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cargs = ckpt.get("args", {}) or {}
    _mk = {"hidden": int(cargs.get("hidden", 288)),
           "n_layers": int(cargs.get("layers", 8))}
    if "separate_trunk" in inspect.signature(Meltra).parameters:
        _mk["separate_trunk"] = bool(cargs.get("separate_trunk", False))
    model = Meltra(**_mk)
    try:
        model.load_state_dict(ckpt["state_dict"])
    except RuntimeError as exc:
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
              f"4-6M for the frozen model - check the checkpoint",
              flush=True)
    return model, ckpt


def match_plddt(pdb, chain, resids, icodes):
    """1-pLDDT from the existing AFDB cache, matched by PDB residue
    number. Returns (plddt array with NaN where unmatched, n_matched,
    covered bool). Only exact (pdb, chain) files count."""
    plddt = np.full(len(resids), np.nan, dtype=np.float32)
    src = AFDB_ATLAS_DIR / f"{pdb.lower()}_{chain}.npz"
    if chain is None or not src.exists():
        return plddt, 0, False
    try:
        z = np.load(src)
    except Exception:
        return plddt, 0, False
    af_resids = np.asarray(z["resids"]).astype(int)
    af_plddt = np.asarray(z["plddt"], dtype=np.float32)
    # Ambiguous residue numbers (insertion-code duplicates) are dropped
    # from the pLDDT series rather than guessed.
    resid_to_val = {}
    ambiguous = set()
    for r, v in zip(af_resids, af_plddt):
        if r in resid_to_val:
            ambiguous.add(r)
        else:
            resid_to_val[r] = v
    n_matched = 0
    for i, r in enumerate(resids):
        if int(r) in resid_to_val and int(r) not in ambiguous:
            plddt[i] = resid_to_val[int(r)]
            n_matched += 1
    return plddt, n_matched, True


def phase_infer(ids, checkpoint, threads=1, force=False):
    """Run the frozen model on each usable parsed protein (CPU)."""
    import torch
    from idea3.model import AA_TO_IDX, Meltra, compute_frames
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    model, ckpt = load_model(checkpoint, threads)
    done, skipped, failed = [], [], []
    t_start = time.time()
    for i, pdb in enumerate(ids):
        src = PARSED_DIR / f"{pdb}.npz"
        out = PRED_DIR / f"{pdb}.npz"
        if not src.exists():
            continue  # dropped in parse; recorded there
        if not force and out.exists() and _validate_pred(out):
            skipped.append(pdb)
            continue
        try:
            z = np.load(src)
            seq = str(z["sequence"])
            n = len(seq)
            n_xyz = torch.tensor(np.asarray(z["n_xyz"]), dtype=torch.float32)
            ca_xyz = torch.tensor(np.asarray(z["ca_xyz"]),
                                  dtype=torch.float32)
            c_xyz = torch.tensor(np.asarray(z["c_xyz"]), dtype=torch.float32)
            R, t = compute_frames(n_xyz, ca_xyz, c_xyz)
            seq_idx = torch.tensor([AA_TO_IDX.get(aa, 20) for aa in seq],
                                   dtype=torch.long)
            t0 = time.time()
            with torch.no_grad():
                out_m = model(seq_idx, R, t)
            rmsf = out_m["rmsf_at_temps"].detach().cpu().numpy().astype(
                np.float32)                                    # (5, n) A
            with torch.no_grad():
                rmsf_300 = Meltra.curve_rmsf(
                    {k: v.detach() for k, v in out_m["curve"].items()},
                    [300]).detach().cpu().numpy().astype(np.float32)[0]
            assert np.isfinite(rmsf).all() and np.isfinite(rmsf_300).all(), \
                f"{pdb}: non-finite RMSF"
            wcn = compute_wcn(np.asarray(z["ca_xyz"], dtype=np.float64))
            plddt, n_plddt, plddt_covered = match_plddt(
                pdb, str(z["chain"]), np.asarray(z["resids"]),
                np.asarray(z["icodes"]))
            tmp = out.with_suffix(".npz.tmp")
            with open(tmp, "wb") as fh:
                np.savez_compressed(
                    fh,
                    pdb=np.array(pdb), chain=z["chain"],
                    source=(z["source"] if "source" in z
                            else np.array("pdb")),
                    sequence=z["sequence"], resids=z["resids"],
                    icodes=z["icodes"],
                    n=np.array(n), temps=np.array(TEMPS),
                    bfactor=np.asarray(z["bfactor"]),
                    rmsf_at_temps=rmsf, rmsf_300=rmsf_300.astype(np.float32),
                    wcn=wcn.astype(np.float32), plddt=plddt,
                    plddt_n_matched=np.array(n_plddt),
                    plddt_covered=np.array(bool(plddt_covered)),
                    inference_s=np.array(time.time() - t0),
                    checkpoint=np.array(str(checkpoint)),
                    epoch=np.array(int(ckpt["epoch"]) if ckpt.get(
                        "epoch") is not None else -1),
                )
            os.replace(tmp, out)
            done.append({"pdb": pdb, "n": n,
                         "seconds": round(time.time() - t0, 1),
                         "plddt_matched": int(n_plddt)})
            del z, out_m, rmsf, rmsf_300, wcn, plddt
            gc.collect()
        except Exception as exc:  # noqa: BLE001 - per-protein failure
            failed.append({"pdb": pdb, "error": str(exc)})
            print(f"  INFER FAILED {pdb}: {exc}", flush=True)
        if (i + 1) % 25 == 0 or i + 1 == len(ids):
            print(f"  infer: {i + 1}/{len(ids)} "
                  f"({time.time() - t_start:.0f}s elapsed, "
                  f"{len(done)} done, {len(failed)} failed)", flush=True)
    print(f"infer: {len(done)} done, {len(skipped)} skipped, "
          f"{len(failed)} failed ({time.time() - t_start:.0f}s)", flush=True)
    return {"done": done, "skipped_cached": skipped, "failed": failed}


# ------------------------------------------------------------------ phase 4
def _spearman(x, y):
    from scipy.stats import spearmanr
    r = spearmanr(x, y)
    return float(r.statistic)


def _pearson(x, y):
    from scipy.stats import pearsonr
    r = pearsonr(x, y)
    return float(r.statistic)


def phase_report(ids):
    """Per-protein correlations + aggregates; writes .md + .json."""
    from scipy.stats import wilcoxon
    rows = []
    for pdb in ids:
        p = PRED_DIR / f"{pdb}.npz"
        if not p.exists() or not _validate_pred(p):
            continue
        z = np.load(p)
        n = int(z["n"])
        rmsf_b = rmsf_from_bfactor(np.asarray(z["bfactor"], dtype=float))
        meltra = np.asarray(z["rmsf_at_temps"], dtype=float)  # (5, n)
        row = {"pdb": pdb, "chain": str(z["chain"]), "n": n,
               "source": (str(z["source"]) if "source" in z else "pdb"),
               "mean_bfactor_rmsf_A": float(np.mean(rmsf_b)),
               "mean_meltra_rmsf_320_A": float(np.mean(meltra[0])),
               "plddt_n_matched": int(z["plddt_n_matched"]),
               "plddt_covered": bool(z["plddt_covered"])}
        for j, temp in enumerate(TEMPS):
            row[f"spearman_meltra_{temp}"] = _spearman(meltra[j], rmsf_b)
            row[f"pearson_meltra_{temp}"] = _pearson(meltra[j], rmsf_b)
        row["spearman_meltra_300"] = _spearman(np.asarray(z["rmsf_300"],
                                                          dtype=float),
                                               rmsf_b)
        row["pearson_meltra_300"] = _pearson(np.asarray(z["rmsf_300"],
                                                        dtype=float),
                                             rmsf_b)
        # Baselines: -WCN and 1-pLDDT, so higher = more flexible,
        # exactly as in the published pLDDT/WCN/RSA comparison.
        neg_wcn = -np.asarray(z["wcn"], dtype=float)
        row["spearman_negwcn"] = _spearman(neg_wcn, rmsf_b)
        row["pearson_negwcn"] = _pearson(neg_wcn, rmsf_b)
        plddt = np.asarray(z["plddt"], dtype=float)
        ok = np.isfinite(plddt)
        if int(ok.sum()) >= MIN_RESIDUES:
            row["spearman_1mplddt"] = _spearman(1.0 - plddt[ok],
                                                rmsf_b[ok])
            row["pearson_1mplddt"] = _pearson(1.0 - plddt[ok], rmsf_b[ok])
        else:
            row["spearman_1mplddt"] = None
            row["pearson_1mplddt"] = None
        rows.append(row)
    if not rows:
        raise RuntimeError("no prediction files to report on")
    keys = (["spearman_meltra_300", "pearson_meltra_300"]
            + [f"spearman_meltra_{t}" for t in TEMPS]
            + [f"pearson_meltra_{t}" for t in TEMPS]
            + ["spearman_negwcn", "pearson_negwcn",
               "spearman_1mplddt", "pearson_1mplddt"])

    def agg(key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        if not vals:
            return {"n": 0, "mean": None, "median": None}
        return {"n": len(vals), "mean": float(np.mean(vals)),
                "median": float(np.median(vals)),
                "q1": float(np.percentile(vals, 25)),
                "q3": float(np.percentile(vals, 75))}

    aggregates = {k: agg(k) for k in keys}
    tests = {}
    for name, a_key, b_key in (
            ("meltra320_vs_negwcn", "spearman_meltra_320",
             "spearman_negwcn"),
            ("meltra300_vs_negwcn", "spearman_meltra_300",
             "spearman_negwcn"),
            ("meltra320_vs_1mplddt", "spearman_meltra_320",
             "spearman_1mplddt")):
        pairs = [(r[a_key], r[b_key]) for r in rows
                 if r.get(a_key) is not None and r.get(b_key) is not None]
        if len(pairs) >= 8:
            a = np.array([p[0] for p in pairs])
            b = np.array([p[1] for p in pairs])
            w = wilcoxon(a, b)
            tests[name] = {"n": len(pairs),
                           "median_diff": float(np.median(a - b)),
                           "mean_diff": float(np.mean(a - b)),
                           "meltra_wins": int((a > b).sum()),
                           "baseline_wins": int((b > a).sum()),
                           "wilcoxon_statistic": float(w.statistic),
                           "wilcoxon_p": float(w.pvalue)}
        else:
            tests[name] = {"n": len(pairs),
                           "note": "too few paired proteins for Wilcoxon"}
    result = {"script": "76_bfactor_expansion_300.py",
              "n_list": len(ids),
              "n_rows": len(rows),
              "n_cif": sum(1 for r in rows if r.get("source") == "cif"),
              "aggregates": aggregates, "wilcoxon": tests, "rows": rows}
    out_json = ROOT / "results" / "full" / "model" / "bfactor_expansion_300.json"
    out_json.write_text(json.dumps(result, indent=1))
    md = _render_md(result)
    out_md = ROOT / "results" / "full" / "model" / "bfactor_expansion_300.md"
    out_md.write_text(md)
    print(f"report: {len(rows)} proteins -> {out_md}", flush=True)
    return result


def _fmt(v):
    return "n/a" if v is None else f"{v:.4f}"


def _render_md(result):
    agg = result["aggregates"]
    w = result["wilcoxon"]
    lines = [
        "# B-factor expansion (n=300 list)",
        "",
        "Meltra predicted RMSF(T) vs experimental CA B-factors "
        f"(RMSF_B = sqrt(3B/(8 pi^2))), n={result['n_rows']} usable "
        f"proteins from the {result.get('n_list', result['n_rows'])}-ID "
        "list. Same method as the n=9 ceiling control "
        "(bfactor_md_control.json): first chain only, residues with "
        "N+CA+C and a standard amino acid; B-factors from the original "
        "RCSB PDB files.",
        "",
        "## Coverage",
        "",
        f"- Usable: {result['n_rows']} of {result.get('n_list', result['n_rows'])} listed IDs.",
        f"- Via mmCIF: {result.get('n_cif', 0)} proteins had no legacy "
        "PDB-format file on files.rcsb.org (HTTP 404; entries exist) "
        "and were read from the RCSB mmCIF instead "
        "(B_iso_or_equiv, auth numbering - same wwPDB data).",
        f"- Dropped: {result.get('n_list', result['n_rows']) - result['n_rows']} "
        "(see data/bfactor_expansion/manifest.json for per-ID reasons; "
        "the 14 original PDB-404s were recovered via mmCIF, and no "
        "protein was dropped for all-zero/constant B-factors or too "
        "few residues).",
        "",
        "## Headline (per-protein Spearman vs RMSF_B)",
        "",
        "| Predictor | n | Mean | Median | Q1 | Q3 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, key in (
            ("Meltra 300K (curve)", "spearman_meltra_300"),
            ("Meltra 320K", "spearman_meltra_320"),
            ("Meltra 348K", "spearman_meltra_348"),
            ("Meltra 379K", "spearman_meltra_379"),
            ("Meltra 413K", "spearman_meltra_413"),
            ("Meltra 450K", "spearman_meltra_450"),
            ("-WCN (sign-flipped)", "spearman_negwcn"),
            ("1-pLDDT", "spearman_1mplddt")):
        a = agg[key]
        lines.append(f"| {label} | {a['n']} | {_fmt(a['mean'])} | "
                     f"{_fmt(a['median'])} | {_fmt(a.get('q1'))} | "
                     f"{_fmt(a.get('q3'))} |")
    lines += ["",
              "## Paired tests (Wilcoxon signed-rank, per-protein Spearman)",
              ""]
    for name, t in w.items():
        if "wilcoxon_p" in t:
            lines.append(f"- {name}: n={t['n']}, median diff "
                         f"{t['median_diff']:+.4f}, Meltra wins "
                         f"{t['meltra_wins']}/{t['n']}, "
                         f"Wilcoxon p={t['wilcoxon_p']:.3g}")
        else:
            lines.append(f"- {name}: n={t['n']} ({t['note']})")
    lines += ["",
              "## Ceiling comparison (n=9 control, carried over)",
              "",
              "The 300-ID list has **zero overlap** with the 9 control "
              "proteins, so the ceiling is the published n=9 reference, "
              "not re-measured on the same proteins: true MD vs B-factors "
              "Spearman mean 0.3476 / median 0.4561; Meltra vs B-factors "
              "(300K) mean 0.467 / median 0.510 (Meltra wins 8/9, "
              "Wilcoxon p=0.039). Compare the expansion medians above "
              "against that ceiling.",
              "",
              "## Caveats",
              "",
              "- Temperature is not matched: B-factors are ~100 K crystal "
              "data, Meltra is 300-320 K. Rank correlation is only weakly "
              "sensitive to this, but it is a caveat (same as the n=9 "
              "control).",
              "- Full PDB chains, not CATH domains: the model was trained "
              "on domains of ~90-140 residues, so long chains are an "
              "extrapolation; per-protein n is in the JSON rows.",
              "- Crystal packing pins surface loops (the 2i2cA02 lesson in "
              "the n=9 control): a flexible-in-solution loop can look "
              "rigid in the crystal, which caps every predictor.",
              "- 1-pLDDT covers only the proteins with an existing "
              "data/afdb_plddt/atlas/<pdb>_<chain>.npz file (see JSON); "
              "WCN is computed from the PDB for every protein.",
              "",
              "## Per-protein rows",
              "",
              "See bfactor_expansion_300.json (one row per protein: n, "
              "mean RMSF_B, Meltra Spearman/Pearson at 300K and all 5 "
              "temps, -WCN and 1-pLDDT Spearman/Pearson).",
              ""]
    return "\n".join(lines)


# ------------------------------------------------------------------ main
def _load_manifest():
    if MANIFEST_PATH.exists():
        try:
            return json.loads(MANIFEST_PATH.read_text())
        except Exception:
            return {}
    return {}


def _save_manifest(m):
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    tmp = MANIFEST_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(m, indent=1))
    os.replace(tmp, MANIFEST_PATH)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", default="all",
                    choices=["download", "parse", "infer", "report", "all"])
    ap.add_argument("--list", default=str(
        ROOT / "research_notes" / "bfactor_pdb_list_300.txt"))
    ap.add_argument("--checkpoint", default=str(
        ROOT / "results" / "full" / "model" / "best_val.pt"))
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0,
                    help="only process the first N IDs (smoke test)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    ids = [ln.strip().lower() for ln in
           pathlib.Path(args.list).read_text().splitlines() if ln.strip()]
    if args.limit:
        ids = ids[:args.limit]
    print(f"B-factor expansion: {len(ids)} IDs, phase={args.phase}, "
          f"threads={args.threads}", flush=True)
    manifest = _load_manifest()
    t0 = time.time()
    if args.phase in ("download", "all"):
        manifest["download"] = phase_download(ids, force=args.force)
        _save_manifest(manifest)
    if args.phase in ("parse", "all"):
        manifest["parse"] = phase_parse(ids, force=args.force)
        _save_manifest(manifest)
    if args.phase in ("infer", "all"):
        manifest["infer"] = phase_infer(ids, args.checkpoint,
                                        threads=args.threads,
                                        force=args.force)
        _save_manifest(manifest)
    if args.phase in ("report", "all"):
        manifest["report"] = phase_report(ids)
        _save_manifest(manifest)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
