#!/usr/bin/env python3
"""Independent verification of the production Δrank head results.

Re-derives the test-529 downstream numbers from the SAVED test
predictions (deltarank_head_{T}_test_pred.npz) + test pred dump + true
RMSF, using a different code path from deltarank_head_train.py's
downstream_eval (own rank/Spearman helpers, own per-domain loop).
Compares against deltarank_head_20261207.json and reports match/mismatch
per number. Read-only; writes nothing except stdout.
"""
import json
import pathlib

import numpy as np
from scipy.stats import rankdata, spearmanr, wilcoxon

ROOT = pathlib.Path(__file__).resolve().parents[2]
TEMPS = [320, 348, 379, 413, 450]
T_IDX = {450: 4, 413: 3, 379: 2}


def rank_frac(x):
    return rankdata(x) / len(x)


def rho(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = ~(np.isnan(x) | np.isnan(y))
    if ok.sum() < 3 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
        return float("nan")
    return float(spearmanr(x[ok], y[ok]).statistic)


def main():
    rep = json.loads((ROOT / "results" / "full" / "deltarank_head_20261207.json").read_text())
    splits = json.loads((ROOT / "results" / "full" / "gate3_full" / "splits_clean.json").read_text())
    test = sorted(splits["test"])
    assert len(test) == 529
    all_ok = True
    for T in (450, 413, 379):
        ti = T_IDX[T]
        saved = np.load(ROOT / "results" / "full" / f"deltarank_head_{T}_test_pred.npz")
        domains = [str(d) for d in saved["domains"]]
        assert domains == test, f"{T}K: domain order mismatch"
        pr = np.asarray(saved["pred_signed_drank"], dtype=float)
        didx = np.asarray(saved["dom_idx"], dtype=int)
        assert len(pr) == len(didx) == 62149, f"{T}K: residue count {len(pr)}"
        rows = {"base320": [], "baseT": [], "oracle": [], "corrected": []}
        off = 0
        for di, d in enumerate(test):
            n = int((didx == di).sum())
            drank = pr[off:off + n]
            off += n
            z = np.load(ROOT / "data" / "mdcath" / "extracted" / d / f"{d}_RMSF_allT.npz")
            true = z["rmsf"].astype(float).mean(axis=1)
            p = np.load(ROOT / "results" / "full" / "model" / "test529_pred_dump" / f"{d}.npz")
            pred = np.asarray(p["rmsf_at_temps"], dtype=float)
            assert len(true[0]) == len(pred[0]) == n
            score = rank_frac(pred[0]) + drank
            rows["base320"].append(rho(pred[0], true[ti]))
            rows["baseT"].append(rho(pred[ti], true[ti]))
            rows["oracle"].append(rho(true[0], true[ti]))
            rows["corrected"].append(rho(score, true[ti]))
        assert off == len(pr)
        got = {}
        for k, v in rows.items():
            v = np.array(v)
            got[k] = {"median": round(float(np.median(v)), 4),
                      "mean": round(float(np.mean(v)), 4), "n": int(len(v))}
        base = np.array(rows["base320"])
        for k in ("corrected", "baseT"):
            diff = np.array(rows[k]) - base
            w = wilcoxon(diff)
            got[f"gain_{k}_vs_base320"] = {
                "median": round(float(np.median(diff)), 4),
                "mean": round(float(np.mean(diff)), 4),
                "frac_pos": round(float(np.mean(diff > 0)), 4),
                "p": f"{w.pvalue:.3g}"}
        diff = np.array(rows["corrected"]) - np.array(rows["baseT"])
        w = wilcoxon(diff)
        got["gain_corrected_vs_baseT"] = {
            "median": round(float(np.median(diff)), 4),
            "mean": round(float(np.mean(diff)), 4),
            "frac_pos": round(float(np.mean(diff > 0)), 4),
            "p": f"{w.pvalue:.3g}"}
        exp = rep[f"T{T}"]["downstream_test529"]
        checks = [
            ("corrected median", got["corrected"]["median"], exp["corrected_probe"]["median"]),
            ("corrected mean", got["corrected"]["mean"], exp["corrected_probe"]["mean"]),
            ("base320 median", got["base320"]["median"], exp["base_pred320_vs_trueT"]["median"]),
            ("baseT median", got["baseT"]["median"], exp["base_predT_vs_trueT"]["median"]),
            ("oracle median", got["oracle"]["median"], exp["oracle_true320_vs_trueT"]["median"]),
            ("gain vs base320 median", got["gain_corrected_vs_base320"]["median"],
             exp["paired_gain_corrected_probe_minus_pred320"]["median"]),
            ("gain vs baseT median", got["gain_corrected_vs_baseT"]["median"],
             exp["paired_gain_corrected_minus_predT"]["median"]),
        ]
        print(f"--- {T}K independent re-derivation (n=529) ---")
        for name, g, e in checks:
            ok = abs(g - e) <= 0.0001
            all_ok &= ok
            print(f"  {name}: got {g} vs reported {e} -> {'MATCH' if ok else 'MISMATCH'}")
        print(f"  gain vs base320: frac_pos {got['gain_corrected_vs_base320']['frac_pos']} "
              f"(reported {exp['paired_gain_corrected_probe_minus_pred320']['frac_positive']}), "
              f"p {got['gain_corrected_vs_base320']['p']} "
              f"(reported {exp['paired_gain_corrected_probe_minus_pred320']['wilcoxon_p']})")
    print("ALL CHECKS PASSED" if all_ok else "MISMATCH FOUND — investigate")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
