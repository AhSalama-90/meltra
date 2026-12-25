#!/usr/bin/env python3
"""ATLAS evaluation of a frozen Meltra checkpoint (Meltra, best_val.pt).

ATLAS = 1,938 domains, MD RMSF at 300 K (room temperature), in Angstrom.
Meltra predicts RMSF(T) from the curve (b, A, Tm50, w); we evaluate the
curve at T=300 K (and at 320 K for reference, the lowest training temp).
The model outputs RMSF in ANGSTROM natively (it is trained against
mdCATH RMSF in Angstrom) -- NO x10 conversion. Verified by smoke test:
pred300 median 1.24 A vs true 1.13 A on 1a62_A.

Reports, per domain and aggregated:
  - per-residue Spearman / Pearson / MAE (pred vs ATLAS replica-mean RMSF)
  - full set (1,938) AND Strict OOD (866: seq<30% to train AND TM<0.5,
    from Meltra fold-novelty atlas_masks.json) separately.

Resumable: per-domain rows are appended to a .jsonl as they finish;
re-running skips domains already present. Run on CPU (VM).

Usage:
  python3 eval/57_atlas_eval.py --ckpt results/full/meltra/best_val.pt \
      --out results/full/meltra/atlas_eval.json
"""
import argparse
import json
import os
import pathlib
import sys
import time

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "src"))
from idea3.data import read_protein_backbone  # noqa: E402
from idea3.model import AA_TO_IDX, Meltra, compute_frames  # noqa: E402

ATLAS_ROOT = pathlib.Path(os.environ.get(
    "ATLAS_FULL_DIR",
    str(pathlib.Path(__file__).resolve().parents[1] / "data/atlas_full/full")))
ATLAS_LIST = ATLAS_ROOT.parent / "atlas_full_1938.txt"
ROOT = pathlib.Path(__file__).resolve().parent.parent

# 3-letter -> 1-letter (for the sequence, read from the PDB -- the
# RMSF.tsv first column is NOT reliable: ~15% of files carry residue
# NUMBERS there instead of amino-acid letters).
AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def pdb_sequence(pdb_path):
    """1-letter sequence in CA order (first MODEL), from residue names."""
    seq = []
    seen = set()
    in_model = False
    seen_model = False
    for ln in pathlib.Path(pdb_path).read_text().splitlines():
        if ln.startswith("MODEL"):
            if seen_model:
                break
            seen_model = True
            in_model = True
            continue
        if ln.startswith("ENDMDL"):
            break
        if not ln.startswith("ATOM"):
            continue
        if ln[12:16].strip() != "CA":
            continue
        key = (ln[21], ln[22:26].strip(), ln[26] if len(ln) > 26 else " ")
        if key in seen:
            continue
        seen.add(key)
        seq.append(AA3_TO_1.get(ln[17:20].strip(), "X"))
    return "".join(seq)


def load_atlas_rmsf(atlas_root, domain):
    """Replica-mean RMSF in Angstrom (ignores col 1: letters or numbers)."""
    p = pathlib.Path(atlas_root) / domain / f"{domain}_RMSF.tsv"
    if not p.exists():
        return None
    vals = np.loadtxt(p, skiprows=1, usecols=(1, 2, 3))
    if vals.ndim == 1:
        vals = vals.reshape(1, -1)
    return vals.mean(axis=1).astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="results/full/meltra/atlas_eval.json")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--atlas-root", default=str(ATLAS_ROOT),
                    help="folder with <domain>/<domain>.pdb + _RMSF.tsv")
    ap.add_argument("--atlas-list", default=str(ATLAS_LIST),
                    help="text file with one ATLAS id per line")
    ap.add_argument("--masks", default=str(
        ROOT / "results/full/gate3_full/atlas_masks.json"),
        help="fold-novelty atlas_masks.json (Strict OOD definition)")
    args = ap.parse_args()

    atlas_root = pathlib.Path(args.atlas_root)
    atlas_list = pathlib.Path(args.atlas_list)

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    cargs = ckpt.get("args", {}) or {}
    model = Meltra(hidden=int(cargs.get("hidden", 288)),
                   n_layers=int(cargs.get("layers", 8)))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    print(f"checkpoint: {args.ckpt} (epoch {ckpt.get('epoch')})", flush=True)

    domains = atlas_list.read_text().split()
    if args.limit:
        domains = domains[: args.limit]
    print(f"ATLAS domains: {len(domains)}", flush=True)

    # Strict OOD (866): seq<30% to train AND TM<0.5 (fold-novelty masks).
    masks = json.load(open(args.masks))
    strict_ood = {d for d, v in masks.items()
                  if v.get("stratum_seq") == "strict_ood"
                  and v.get("stratum_tm") == "tm_lt05"}
    print(f"Strict OOD (seq<30% & TM<0.5): {len(strict_ood)}", flush=True)

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_path.with_suffix(".jsonl")
    done = set()
    if jsonl_path.exists():
        with open(jsonl_path) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["domain"])
                except Exception:
                    pass
    print(f"resuming: {len(done)} domains already done", flush=True)

    t0 = time.time()
    n_new = 0
    with open(jsonl_path, "a") as fh:
        for di, domain in enumerate(domains):
            if domain in done:
                continue
            if di and (di % 100 == 0):
                print(f"  {di}/{len(domains)} domains, "
                      f"{time.time()-t0:.0f}s elapsed", flush=True)
            pdb = atlas_root / domain / f"{domain}.pdb"
            true_rmsf = load_atlas_rmsf(atlas_root, domain)
            if not pdb.exists() or true_rmsf is None:
                print(f"  {domain}: missing files, skipped", flush=True)
                continue
            seq = pdb_sequence(pdb)
            if len(seq) != len(true_rmsf):
                print(f"  {domain}: pdb seq {len(seq)} != "
                      f"RMSF rows {len(true_rmsf)}, skipped", flush=True)
                continue
            try:
                n_xyz, ca_xyz, c_xyz = read_protein_backbone(pdb)
            except Exception as e:  # noqa: BLE001
                print(f"  {domain}: backbone read failed ({e}), skipped",
                      flush=True)
                continue
            if ca_xyz.shape[0] != len(seq):
                print(f"  {domain}: backbone {ca_xyz.shape[0]} != "
                      f"seq {len(seq)}, skipped", flush=True)
                continue
            R, t = compute_frames(
                torch.tensor(n_xyz, dtype=torch.float32),
                torch.tensor(ca_xyz, dtype=torch.float32),
                torch.tensor(c_xyz, dtype=torch.float32))
            seq_idx = torch.tensor(
                [AA_TO_IDX.get(a, 20) for a in seq], dtype=torch.long)
            with torch.no_grad():
                out = model(seq_idx, R, t)
            curve = out["curve"]
            # RMSF at 300 K and 320 K, Angstrom (model native units).
            pred300 = (curve["b"] + curve["A"] * torch.sigmoid(
                (300.0 - curve["tm50"]) / curve["w"])).numpy().astype(np.float64)
            pred320 = (curve["b"] + curve["A"] * torch.sigmoid(
                (320.0 - curve["tm50"]) / curve["w"])).numpy().astype(np.float64)
            row = {
                "domain": domain,
                "n": len(seq),
                "strict_ood": domain in strict_ood,
                "spearman300": float(spearmanr(pred300, true_rmsf).statistic)
                if np.std(pred300) > 0 and np.std(true_rmsf) > 0 else None,
                "pearson300": float(pearsonr(pred300, true_rmsf).statistic)
                if np.std(pred300) > 0 and np.std(true_rmsf) > 0 else None,
                "mae300_A": float(np.mean(np.abs(pred300 - true_rmsf))),
                "spearman320": float(spearmanr(pred320, true_rmsf).statistic)
                if np.std(pred320) > 0 and np.std(true_rmsf) > 0 else None,
                "pearson320": float(pearsonr(pred320, true_rmsf).statistic)
                if np.std(pred320) > 0 and np.std(true_rmsf) > 0 else None,
                "mae320_A": float(np.mean(np.abs(pred320 - true_rmsf))),
                "pred300_median_A": float(np.median(pred300)),
                "true_median_A": float(np.median(true_rmsf)),
            }
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            n_new += 1
    print(f"done {n_new} new domains in {time.time()-t0:.0f}s", flush=True)

    # ---- aggregate ----
    rows = [json.loads(l) for l in open(jsonl_path)]

    def agg(subset, label):
        # Review F21 fix (2026-12-07): report n_spearman / n_pearson /
        # n_mae separately. The old code filtered None from the correlation
        # lists but not from MAE, and n_domains (the subset size) matched
        # neither — one header with up to three different n. The mean/median
        # values are unchanged; only the n labels are now per-metric.
        if not subset:
            return {label: None}
        sp = [r["spearman300"] for r in subset if r["spearman300"] is not None]
        pe = [r["pearson300"] for r in subset if r["pearson300"] is not None]
        mae = [r["mae300_A"] for r in subset if r["mae300_A"] is not None]
        sp320 = [r["spearman320"] for r in subset if r["spearman320"] is not None]
        return {
            "n_domains": len(subset),
            "n_spearman": len(sp),
            "n_pearson": len(pe),
            "n_mae": len(mae),
            "n_spearman320": len(sp320),
            "spearman300_mean": round(float(np.mean(sp)), 4),
            "spearman300_median": round(float(np.median(sp)), 4),
            "pearson300_mean": round(float(np.mean(pe)), 4),
            "pearson300_median": round(float(np.median(pe)), 4),
            "mae300_A_mean": round(float(np.mean(mae)), 4),
            "mae300_A_median": round(float(np.median(mae)), 4),
            "spearman320_median": round(float(np.median(sp320)), 4),
        }

    result = {
        "checkpoint": str(args.ckpt),
        "checkpoint_epoch": ckpt.get("epoch"),
        "temperature_K": 300,
        "units": "Angstrom (model native; ATLAS RMSF in Angstrom; NO conversion)",
        "full": agg(rows, "full"),
        "strict_ood_866": agg([r for r in rows if r["strict_ood"]],
                              "strict_ood_866"),
        "n_rows": len(rows),
    }
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2), flush=True)
    print(f"wrote {out_path} + {jsonl_path}", flush=True)


if __name__ == "__main__":
    main()
