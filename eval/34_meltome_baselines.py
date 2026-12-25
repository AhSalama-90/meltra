#!/usr/bin/env python3
"""Meltome stratification + trivial baselines (review point R3).

(a) Stratifies the 1,287 Meltome-mapped mdCATH domains into
    train-superfamily (seen) vs val/test-superfamily (unseen) using the
    superfamily-grouped split imported from
    src/idea3/data.py build_splits (greedy fill, seed 42, 0.8/0.1/0.1).
    The domain list is data/mdcath/tarball_npz_domains.txt (all 5,398
    domains, sorted; verified to match the superfamily-map keys exactly).
    Stratification uses each domain's actual split assignment, which is
    exact because splits are superfamily-grouped (no superfamily spans
    splits -- verified here).
(b) Trivial baselines vs experimental Tm on the same 1,287 domains:
    Spearman of Tm vs domain length, vs fraction charged residues
    (D,E,K,R,H), vs fraction hydrophobic (A,V,I,L,M,F,W,Y), vs WCN
    (weighted contact number from CA coords of the extracted PDB,
    cutoff 12 A, 1/r^2 weights, mean over residues).
    Sequences come from the BackFlip-processed mdCATH tarball (same mdCATH
    sequences; verified exact against the extracted RMSF npz `seq` field
    on every extracted mapped domain). WCN needs a PDB, so it is computed
    only on the extracted subset of the mapped domains (alphabetical-prefix
    subset -- NOT a random sample; reported with its n and caveat).

CPU-only. Usage:
    python3 scripts/34_meltome_baselines.py [--out results/full/meltome_baselines.json]
"""

import argparse
import io
import json
import pathlib
import random
import sys
import tarfile

import numpy as np
from scipy.stats import spearmanr

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from idea3.data import build_splits  # noqa: E402
SF_MAP = ROOT / "data" / "mdcath" / "cath_superfamily_map.json"
DOMAIN_LIST = ROOT / "data" / "mdcath" / "tarball_npz_domains.txt"
MELTOME_MAP = ROOT / "data" / "meltome" / "mdcath_meltome_map.json"
EXTRACTED = ROOT / "data" / "mdcath" / "extracted"
TARBALL = pathlib.Path.home() / "workspace" / "downloads" / "backflip_mdcath_dataset.tar"

CHARGED = set("DEKRH")
HYDROPHOBIC = set("AVILMFWY")
WCN_CUTOFF_A = 12.0


# ---------------------------------------------------------------- split
# build_splits is imported from src/idea3/data.py (same import as
# scripts/27_peer_review_checks.py) so the Meltome stratification can
# never silently drift from the training split. Do NOT re-add a local copy.


# ---------------------------------------------------------------- CA parsing (== script 33)
def read_ca_pdb(pdb_path):
    """CA coords (n,3) + residue labels, protein chain only (see script 33)."""
    atoms = {}
    order = []
    for ln in pathlib.Path(pdb_path).read_text().splitlines():
        if not ln.startswith("ATOM"):
            continue
        name = ln[12:16].strip()
        if name not in ("CA", "CAY"):
            continue
        chain = ln[21]
        resseq = ln[22:26].strip()
        icode = ln[26].strip()
        key = (chain, resseq, icode)
        if key not in atoms:
            atoms[key] = {}
            order.append(key)
        atoms[key][name] = np.array(
            [float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
    chains = {}
    for (chain, _, _), d in atoms.items():
        if "CA" in d or "CAY" in d:
            chains[chain] = chains.get(chain, 0) + 1
    if len(chains) != 1:
        raise ValueError(f"{pdb_path}: CA chains {chains}")
    prot = next(iter(chains))
    coords, labels = [], []
    for (chain, resseq, icode) in order:
        if chain != prot:
            continue
        d = atoms[(chain, resseq, icode)]
        ca = d.get("CA", d.get("CAY"))
        if ca is None:
            continue
        coords.append(ca)
        labels.append(resseq + icode)
    return np.stack(coords), labels


def wcn_mean(ca, cutoff=WCN_CUTOFF_A):
    """Mean per-residue WCN: sum_j 1/r_ij^2 for r_ij < cutoff, j != i."""
    diff = ca[:, None, :] - ca[None, :, :]
    dist2 = np.einsum("ijk,ijk->ij", diff, diff)
    mask = (dist2 < cutoff * cutoff) & (dist2 > 0.0)
    w = np.where(mask, 1.0 / np.where(mask, dist2, 1.0), 0.0)
    return float(np.mean(w.sum(axis=1)))


# ---------------------------------------------------------------- helpers
def _tm_stats(tms):
    tms = np.asarray(tms, dtype=float)
    return {
        "n": int(len(tms)),
        "median_C": float(np.median(tms)),
        "mean_C": float(np.mean(tms)),
        "q25_C": float(np.percentile(tms, 25)),
        "q75_C": float(np.percentile(tms, 75)),
        "min_C": float(np.min(tms)),
        "max_C": float(np.max(tms)),
    }


def _spearman(x, y):
    r = spearmanr(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    return {"rho": float(r.statistic), "p_value": float(r.pvalue),
            "n": int(len(x))}


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/full/meltome_baselines.json")
    args = ap.parse_args()

    # ---- inputs
    melt = json.loads(MELTOME_MAP.read_text())
    matched = melt["matched"]  # list of {domain, pdb, chain, uniprot, tm_exp, n_acc}
    domains_all = [ln.strip() for ln in DOMAIN_LIST.read_text().splitlines()
                   if ln.strip()]
    sf_map = json.loads(SF_MAP.read_text())
    assert set(domains_all) == set(sf_map), "domain list != superfamily-map keys"
    assert len(domains_all) == 5398, f"domain list has {len(domains_all)}"
    print(f"domains: {len(domains_all)}; Meltome-mapped: {len(matched)}")

    # ---- (a) superfamily-grouped split (imported from src/idea3/data.py)
    splits = build_splits(domains_all, SF_MAP, seed=42)
    split_of = {}
    for name, ds in splits.items():
        for d in ds:
            split_of[d] = name
    # Verify: no superfamily spans splits.
    sf_to_splits = {}
    for d, v in sf_map.items():
        fam = v.get("superfamily") if isinstance(v, dict) else None
        if fam:
            sf_to_splits.setdefault(fam, set()).add(split_of[d])
    spanning = {f: sorted(s) for f, s in sf_to_splits.items() if len(s) > 1}
    n_unresolved = sum(1 for v in sf_map.values()
                       if not (isinstance(v, dict) and v.get("superfamily")))
    print(f"splits: { {k: len(v) for k, v in splits.items()} }; "
          f"superfamilies spanning splits: {len(spanning)}; "
          f"unresolved domains: {n_unresolved}")

    strata = {"seen_train": [], "unseen_val_test": []}
    per_split = {"train": 0, "val": 0, "test": 0}
    for e in matched:
        d = e["domain"]
        per_split[split_of[d]] += 1
        strata["seen_train" if split_of[d] == "train"
               else "unseen_val_test"].append(e)
    strat_stats = {}
    for name, entries in strata.items():
        strat_stats[name] = _tm_stats([e["tm_exp"] for e in entries])
    strat_stats["all"] = _tm_stats([e["tm_exp"] for e in matched])
    print(f"mapped per split: {per_split}")
    print(f"seen (train SF): {strat_stats['seen_train']['n']} "
          f"median Tm {strat_stats['seen_train']['median_C']:.1f} C; "
          f"unseen (val/test SF): {strat_stats['unseen_val_test']['n']} "
          f"median Tm {strat_stats['unseen_val_test']['median_C']:.1f} C")

    # ---- (b) sequences from the BackFlip tarball (random access)
    tar = tarfile.open(TARBALL)
    seqs = {}
    seq_failures = []
    for i, e in enumerate(matched):
        d = e["domain"]
        try:
            f = tar.extractfile(f"backflip_mdcath_dataset/{d}.npz")
            if f is None:
                raise FileNotFoundError(f"{d}.npz not in tarball")
            z = np.load(io.BytesIO(f.read()))
            seqs[d] = str(z["sequence"])
        except Exception as exc:  # noqa: BLE001
            seq_failures.append({"domain": d, "reason": str(exc)})
        if (i + 1) % 200 == 0:
            print(f"  sequences: {i+1}/{len(matched)}", flush=True)
    print(f"sequences read: {len(seqs)}; failures: {len(seq_failures)}")

    # Verify tarball sequences against the extracted RMSF npz `seq` field.
    verified, mismatched = 0, []
    for e in matched:
        d = e["domain"]
        npz_path = EXTRACTED / d / f"{d}_RMSF_allT.npz"
        if d in seqs and npz_path.exists():
            z = np.load(npz_path)
            if str(z["seq"]) == seqs[d]:
                verified += 1
            else:
                mismatched.append(d)
    print(f"sequence verification vs extracted RMSF npz: "
          f"{verified} exact, {len(mismatched)} mismatched")

    # ---- sequence features
    feats = {}
    for d, s in seqs.items():
        resolved = [c for c in s if c != "X"]
        n_res = len(resolved)
        feats[d] = {
            "length": len(s),
            "n_resolved": n_res,
            "frac_charged": (sum(c in CHARGED for c in resolved) / n_res
                             if n_res else float("nan")),
            "frac_hydrophobic": (sum(c in HYDROPHOBIC for c in resolved) / n_res
                                 if n_res else float("nan")),
        }
    tm = {e["domain"]: e["tm_exp"] for e in matched}
    baselines = {}
    for feat in ("length", "frac_charged", "frac_hydrophobic"):
        doms = [d for d in seqs if d in tm]
        baselines[feat] = _spearman([feats[d][feat] for d in doms],
                                    [tm[d] for d in doms])
        # Per stratum.
        for sname, entries in strata.items():
            sdom = [e["domain"] for e in entries if e["domain"] in seqs]
            baselines[f"{feat}__{sname}"] = _spearman(
                [feats[d][feat] for d in sdom], [tm[d] for d in sdom])
    for feat, b in baselines.items():
        print(f"{feat}: n={b['n']} rho={b['rho']:.3f} p={b['p_value']:.2e}")

    # ---- WCN on the extracted subset
    wcn_vals, wcn_doms, wcn_failures = {}, [], []
    for e in matched:
        d = e["domain"]
        pdb_path = EXTRACTED / d / f"{d}.pdb"
        if not pdb_path.exists():
            continue
        try:
            ca, labels = read_ca_pdb(pdb_path)
            if d in seqs and len(ca) != len(seqs[d]):
                raise ValueError(
                    f"CA count {len(ca)} != sequence length {len(seqs[d])}")
            wcn_vals[d] = wcn_mean(ca)
            wcn_doms.append(d)
        except Exception as exc:  # noqa: BLE001
            wcn_failures.append({"domain": d, "reason": str(exc)})
    # -WCN: high WCN = rigid (matches script 85 line 453 and other scripts).
    wcn_base = _spearman([-wcn_vals[d] for d in wcn_doms],
                         [tm[d] for d in wcn_doms]) if wcn_doms else None
    # Same-subset sequence baselines, for comparability.
    subset_seq = {}
    for feat in ("length", "frac_charged", "frac_hydrophobic"):
        subset_seq[feat] = _spearman([feats[d][feat] for d in wcn_doms],
                                     [tm[d] for d in wcn_doms])
    print(f"WCN: n={len(wcn_doms)} "
          f"rho={wcn_base['rho']:.3f} p={wcn_base['p_value']:.2e} "
          f"(failures: {len(wcn_failures)})")

    out = {
        "method": {
            "split": "build_splits imported from src/idea3/data.py "
                     "(superfamily-grouped greedy fill, seed 42, "
                     "0.8/0.1/0.1) over all 5,398 domains from "
                     "data/mdcath/tarball_npz_domains.txt",
            "stratification": "seen = domain assigned to train split; "
                              "unseen = assigned to val or test split "
                              "(exact, since splits are superfamily-grouped)",
            "sequences": "BackFlip-processed mdCATH tarball `sequence` "
                         "field (same mdCATH sequences); verified exact "
                         "against extracted RMSF npz `seq` where available",
            "charged": "D,E,K,R,H / resolved residues (X excluded)",
            "hydrophobic": "A,V,I,L,M,F,W,Y / resolved residues (X excluded)",
            "wcn": "mean per-residue sum of 1/r^2 over CA neighbours with "
                   "r < 12 A, from the extracted PDB (protein chain only, "
                   "CA preferred over CAY); Spearman uses -WCN "
                   "(high WCN = rigid), matching other scripts",
            "spearman": "scipy.stats.spearmanr, two-sided p",
            "wcn_caveat": "WCN only on the extracted subset of mapped "
                          "domains (alphabetical prefix of the extraction "
                          "order, NOT a random sample); sequence-feature "
                          "Spearman on the same subset is reported alongside "
                          "for comparability",
        },
        "split": {
            "counts": {k: len(v) for k, v in splits.items()},
            "superfamilies_spanning_splits": len(spanning),
            "unresolved_domains_singletons": n_unresolved,
            "mapped_per_split": per_split,
        },
        "strata_tm_C": strat_stats,
        "baselines_all_1287": {k: v for k, v in baselines.items()
                               if "__" not in k},
        "baselines_per_stratum": {k: v for k, v in baselines.items()
                                  if "__" in k},
        "wcn_subset": {
            "n": len(wcn_doms),
            "n_mapped_total": len(matched),
            "spearman": wcn_base,
            "sequence_features_same_subset": subset_seq,
            "failures": wcn_failures,
        },
        "sequence_verification": {
            "n_exact_match_vs_extracted_npz": verified,
            "mismatched": mismatched,
        },
        "sequence_failures": seq_failures,
    }
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
