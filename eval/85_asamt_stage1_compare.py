#!/usr/bin/env python3
"""Stage-1 comparison: Meltra vs aSAMt on the 50 clean ATLAS Strict OOD domains.

Inputs:
  --meltra-jsonl : script 57 output (.jsonl, one row per domain, 300 K)
  --asamt-dir    : script 84 output dir (per-domain <domain>_asamt_rmsf.npz)
  --atlas-root   : ATLAS ground truth (<domain>/<domain>_RMSF.tsv)
  --list         : the 50-domain list
Ground truth is the ATLAS replica-mean RMSF at 300 K in Angstrom
(script 57's definition: mean of RMSF_R1/R2/R3). Both models are
compared on the SAME metric set, per domain and aggregated:
Spearman / Pearson / MAE (all in Angstrom, no conversion), plus
paired Wilcoxon signed-rank tests (Meltra vs aSAMt) and win fractions.

Exit code 2 (and a printed missing list) if any domain lacks an
aSAMt .npz -- a partial comparison must never be reported as complete.
Usage:
  python3 scripts/85_asamt_stage1_compare.py \\
      --meltra-jsonl results/full/asamt_stage1/meltra50.jsonl \\
      --asamt-dir results/full/asamt_stage1/asamt \\
      --atlas-root /kaggle/working/meltra/atlas50 \\
      --list asamt50.txt --out results/full/asamt_stage1/compare.json
"""
import argparse
import json
import pathlib

import numpy as np
from scipy.stats import pearsonr, spearmanr, wilcoxon


def load_atlas_rmsf(atlas_root, domain):
    """Replica-mean RMSF in Angstrom, exactly as script 57 does it."""
    p = pathlib.Path(atlas_root) / domain / f"{domain}_RMSF.tsv"
    vals = np.loadtxt(p, skiprows=1, usecols=(1, 2, 3))
    if vals.ndim == 1:
        vals = vals.reshape(1, -1)
    return vals.mean(axis=1).astype(np.float64)


def metrics(pred, true):
    # Review F22 fix (2026-12-07): check the variance of BOTH the
    # prediction and the truth (same convention as scripts/57). The old
    # code checked np.std(pred) only — a zero-variance truth would have
    # produced a NaN Spearman/Pearson instead of None.
    ok = np.std(pred) > 0 and np.std(true) > 0
    sp = float(spearmanr(pred, true).statistic) if ok else None
    pe = float(pearsonr(pred, true).statistic) if ok else None
    return {"spearman": sp, "pearson": pe,
            "mae_A": float(np.mean(np.abs(pred - true))),
            "pred_median_A": float(np.median(pred)),
            "true_median_A": float(np.median(true))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meltra-jsonl", required=True)
    ap.add_argument("--asamt-dir", required=True)
    ap.add_argument("--atlas-root", required=True)
    ap.add_argument("--list", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    domains = pathlib.Path(args.list).read_text().split()
    meltra = {}
    for line in open(args.meltra_jsonl):
        r = json.loads(line)
        meltra[r["domain"]] = r
    asamt_dir = pathlib.Path(args.asamt_dir)
    rows = []
    missing = []
    for domain in domains:
        npz_path = asamt_dir / f"{domain}_asamt_rmsf.npz"
        if domain not in meltra or not npz_path.exists():
            missing.append(domain)
            continue
        true = load_atlas_rmsf(args.atlas_root, domain)
        with np.load(npz_path) as z:
            a_rmsf = np.asarray(z["rmsf_A"], dtype=np.float64)
        assert len(a_rmsf) == len(true), f"{domain}: aSAMt len != ATLAS rows"
        m = meltra[domain]
        # The script-57 jsonl already carries Meltra's per-domain
        # Spearman/Pearson/MAE at 300 K; no recomputation is needed.
        a = metrics(a_rmsf, true)
        rows.append({
            "domain": domain, "n": int(len(true)),
            "meltra_spearman300": m["spearman300"],
            "meltra_pearson300": m["pearson300"],
            "meltra_mae300_A": m["mae300_A"],
            "meltra_pred_median_A": m["pred300_median_A"],
            "asamt_spearman300": a["spearman"],
            "asamt_pearson300": a["pearson"],
            "asamt_mae300_A": a["mae_A"],
            "asamt_pred_median_A": a["pred_median_A"],
            "true_median_A": a["true_median_A"],
        })
    if missing:
        print(f"MISSING ({len(missing)}/{len(domains)}): {missing}")
        print("Refusing to report a partial comparison as complete.")
        raise SystemExit(2)

    def agg(key):
        v = [r[key] for r in rows if r[key] is not None]
        return {"mean": round(float(np.mean(v)), 4),
                "median": round(float(np.median(v)), 4), "n": len(v)}

    def paired(m_key, a_key, higher_better=True):
        d = np.array([r[m_key] - r[a_key] for r in rows
                      if r[m_key] is not None and r[a_key] is not None])
        w = wilcoxon(d)
        wins = int(np.sum(d > 0)) if higher_better else int(np.sum(d < 0))
        return {"n": int(len(d)), "mean_diff_meltra_minus_asamt": round(float(np.mean(d)), 4),
                "wilcoxon_p": float(w.pvalue),
                "meltra_wins": wins, "win_fraction": round(wins / len(d), 4)}

    result = {
        "n_domains": len(rows),
        # Review F21 fix (2026-12-07): n_spearman / n_pearson / n_mae
        # separately, per model. The per-metric agg() already carries its
        # own "n", but the top-level n_domains (the row count) does not
        # match them when a value is None — so the three n are stated
        # explicitly here too. Values are unchanged; only the n labels.
        "n_by_metric": {
            "meltra": {
                "n_spearman": sum(1 for r in rows if r["meltra_spearman300"] is not None),
                "n_pearson": sum(1 for r in rows if r["meltra_pearson300"] is not None),
                "n_mae": sum(1 for r in rows if r["meltra_mae300_A"] is not None)},
            "asamt": {
                "n_spearman": sum(1 for r in rows if r["asamt_spearman300"] is not None),
                "n_pearson": sum(1 for r in rows if r["asamt_pearson300"] is not None),
                "n_mae": sum(1 for r in rows if r["asamt_mae300_A"] is not None)}},
        "temperature_K": 300,
        "units": "Angstrom (ATLAS RMSF, Meltra native, aSAMt CA RMSF from trajectory; NO conversion)",
        "meltra": {"spearman300": agg("meltra_spearman300"),
                   "pearson300": agg("meltra_pearson300"),
                   "mae300_A": agg("meltra_mae300_A")},
        "asamt": {"spearman300": agg("asamt_spearman300"),
                  "pearson300": agg("asamt_pearson300"),
                  "mae300_A": agg("asamt_mae300_A")},
        "paired_meltra_vs_asamt": {
            "spearman300": paired("meltra_spearman300", "asamt_spearman300", True),
            "pearson300": paired("meltra_pearson300", "asamt_pearson300", True),
            "mae300_A": paired("meltra_mae300_A", "asamt_mae300_A", False)},
        "calibration_median_pred_A": {
            "meltra": round(float(np.median([r["meltra_pred_median_A"] for r in rows])), 4),
            "asamt": round(float(np.median([r["asamt_pred_median_A"] for r in rows])), 4),
            "true": round(float(np.median([r["true_median_A"] for r in rows])), 4)},
    }
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    rows_path = out_path.with_name(out_path.stem + "_rows.jsonl")
    with open(rows_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(json.dumps(result, indent=2))
    print(f"wrote {out_path} + {rows_path} ({len(rows)} domains)")


if __name__ == "__main__":
    main()
