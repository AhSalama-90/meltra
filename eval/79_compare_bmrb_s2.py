#!/usr/bin/env python3
"""BMRB S^2 benchmark: Meltra vs WCN vs ANM comparison (script 79).

Reads the per-protein .npz files written by script 78 and computes
per-protein Spearman correlations against experimental backbone S^2.

SIGN CONVENTION (pinned -- S^2 is an order parameter, high S^2 =
rigid = LOW flexibility):
  - headline per method: Spearman(flexibility_proxy, 1 - S^2),
    positive = good. flexibility_proxy = RMSF for Meltra/ANM,
    -WCN for WCN (WCN itself is a rigidity proxy).
  - raw per method: Spearman(raw_proxy, S^2) as actually computed
    (Meltra/ANM raw RMSF: negative = good; WCN: positive = good).
    Reported alongside the headline so the sign is never ambiguous.

Aggregates (same per-domain methodology as the ATLAS / test-529
comparisons, so the numbers are directly comparable):
  - mean + median per-protein Spearman per method, with n proteins
    and total shared residues;
  - Wilcoxon signed-rank on the paired per-protein differences
    (Meltra - WCN, Meltra - ANM) + bootstrap 95% CI of the mean
    difference (10,000 resamples, seed 42);
  - win rate: fraction of proteins where Meltra beats WCN / ANM.
Sensitivity: headline on all proteins AND on the 293-310 K subset
(the S^2 temperatures span 289-323 K; the model predicts RMSF at
300 K).

Inclusion: a protein enters the aggregates only if >= 15 S^2 values
share a model residue; proteins below that are counted and listed.
"""
import argparse
import json
import pathlib

import numpy as np
from scipy import stats

MIN_SHARED = 15
BOOT_N = 10_000
BOOT_SEED = 42


def _spearman(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(stats.spearmanr(x, y).statistic)


def _wilcoxon(diff):
    diff = np.asarray(diff, dtype=np.float64)
    diff = diff[np.isfinite(diff)]
    if len(diff) < 3 or np.all(diff == 0):
        return float("nan"), float("nan")
    r = stats.wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
    return float(r.statistic), float(r.pvalue)


def _boot_ci(diff, n_boot=BOOT_N, seed=BOOT_SEED):
    diff = np.asarray(diff, dtype=np.float64)
    diff = diff[np.isfinite(diff)]
    rng = np.random.default_rng(seed)
    means = np.array([rng.choice(diff, size=len(diff), replace=True).mean()
                      for _ in range(n_boot)])
    return float(np.mean(diff)), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--infer-dir", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()
    infer = pathlib.Path(args.infer_dir)
    manifest = json.loads((infer / "MANIFEST.json").read_text())

    rows = []
    for e in manifest["entries"]:
        z = np.load(infer / f"{e['bmrb_id']}.npz")
        s2 = np.asarray(z["s2"], dtype=np.float64)
        mask = np.isfinite(s2)
        n_shared = int(mask.sum())
        row = {"bmrb_id": e["bmrb_id"], "entity_name": e["entity_name"],
               "pdb_id": e["pdb_id"], "chain": e["chain"],
               "method": e["method"], "temperature_K": e["temperature_K"],
               "n_model_residues": e["n_model_residues"],
               "n_s2_total": e["n_s2_total"], "n_s2_shared": n_shared,
               "n_s2_unmapped": e["n_s2_unmapped"]}
        if n_shared >= 3:
            flex = 1.0 - s2[mask]
            r300 = np.asarray(z["rmsf300"], dtype=np.float64)[mask]
            r320 = np.asarray(z["rmsf320"], dtype=np.float64)[mask]
            wcn = np.asarray(z["wcn"], dtype=np.float64)[mask]
            anm = np.asarray(z["anm_rmsf"], dtype=np.float64)[mask]
            s2v = s2[mask]
            row.update({
                "meltra300_headline": _spearman(r300, flex),
                "meltra300_raw": _spearman(r300, s2v),
                "meltra320_headline": _spearman(r320, flex),
                "meltra320_raw": _spearman(r320, s2v),
                "wcn_headline": _spearman(-wcn, flex),
                "wcn_raw": _spearman(wcn, s2v),
                "anm_headline": _spearman(anm, flex),
                "anm_raw": _spearman(anm, s2v),
            })
        rows.append(row)

    included = [r for r in rows if r["n_s2_shared"] >= MIN_SHARED]
    excluded = [r for r in rows if r["n_s2_shared"] < MIN_SHARED]
    near_room = [r for r in included
                 if r["temperature_K"] is not None and 293.0 <= r["temperature_K"] <= 310.0]

    def aggregate(sub, label):
        def agg(key):
            v = np.array([r[key] for r in sub if np.isfinite(r.get(key, np.nan))])
            return {"n": int(len(v)), "mean": float(np.mean(v)) if len(v) else None,
                    "median": float(np.median(v)) if len(v) else None,
                    "q1": float(np.percentile(v, 25)) if len(v) else None,
                    "q3": float(np.percentile(v, 75)) if len(v) else None}
        d_mw = np.array([r["meltra300_headline"] - r["wcn_headline"] for r in sub])
        d_ma = np.array([r["meltra300_headline"] - r["anm_headline"] for r in sub])
        w_mw, p_mw = _wilcoxon(d_mw)
        w_ma, p_ma = _wilcoxon(d_ma)
        mean_mw, lo_mw, hi_mw = _boot_ci(d_mw)
        mean_ma, lo_ma, hi_ma = _boot_ci(d_ma)
        return {
            "label": label, "n_proteins": len(sub),
            "n_residues": int(sum(r["n_s2_shared"] for r in sub)),
            "meltra300": agg("meltra300_headline"),
            "meltra300_raw": agg("meltra300_raw"),
            "meltra320": agg("meltra320_headline"),
            "meltra320_raw": agg("meltra320_raw"),
            "wcn": agg("wcn_headline"),
            "wcn_raw": agg("wcn_raw"),
            "anm": agg("anm_headline"),
            "anm_raw": agg("anm_raw"),
            "meltra_vs_wcn": {
                "mean_diff": mean_mw, "ci95": [lo_mw, hi_mw],
                "wilcoxon_stat": w_mw, "wilcoxon_p": p_mw,
                "win_rate": float(np.mean(d_mw > 0)),
                "n_wins": int(np.sum(d_mw > 0)), "n_ties": int(np.sum(d_mw == 0)),
                "n_losses": int(np.sum(d_mw < 0))},
            "meltra_vs_anm": {
                "mean_diff": mean_ma, "ci95": [lo_ma, hi_ma],
                "wilcoxon_stat": w_ma, "wilcoxon_p": p_ma,
                "win_rate": float(np.mean(d_ma > 0)),
                "n_wins": int(np.sum(d_ma > 0)), "n_ties": int(np.sum(d_ma == 0)),
                "n_losses": int(np.sum(d_ma < 0))},
        }

    out = {
        "script": "79_compare_bmrb_s2.py",
        "min_shared_values": MIN_SHARED,
        "n_proteins_inferred": len(rows),
        "n_proteins_included": len(included),
        "n_proteins_excluded_lt15_shared": len(excluded),
        "excluded": [{"bmrb_id": r["bmrb_id"], "entity_name": r["entity_name"],
                      "n_s2_shared": r["n_s2_shared"]} for r in excluded],
        "all": aggregate(included, "all proteins (>=15 shared S^2)"),
        "near_room_temp_293_310K": aggregate(near_room, "293-310 K subset"),
        "per_protein": rows,
    }
    pathlib.Path(args.out_json).write_text(json.dumps(out, indent=1))
    for key in ("all", "near_room_temp_293_310K"):
        a = out[key]
        print(f"[{a['label']}] n={a['n_proteins']} proteins, "
              f"{a['n_residues']} residues")
        for m in ("meltra300", "wcn", "anm"):
            v = a[m]
            print(f"  {m}: mean {v['mean']:.4f} median {v['median']:.4f} "
                  f"IQR [{v['q1']:.4f}, {v['q3']:.4f}]")
        for c in ("meltra_vs_wcn", "meltra_vs_anm"):
            v = a[c]
            print(f"  {c}: mean diff {v['mean_diff']:+.4f} "
                  f"CI95 [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] "
                  f"Wilcoxon p={v['wilcoxon_p']:.3g} "
                  f"win rate {v['win_rate']:.3f} "
                  f"({v['n_wins']}W/{v['n_ties']}T/{v['n_losses']}L)")


if __name__ == "__main__":
    main()
