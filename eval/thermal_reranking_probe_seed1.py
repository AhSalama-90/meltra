#!/usr/bin/env python3
"""Seed-1 robustness check for the downstream corrected-rank test.
Same construction as thermal_reranking_probe_followup.py but on the
seed-1 80/20 domain split (106 held-out domains). CPU-only.
"""
import json
import pathlib

import numpy as np
from scipy.stats import rankdata, spearmanr, wilcoxon

import thermal_reranking_probe as P

ROOT = pathlib.Path(__file__).resolve().parents[2]
TEMPS = [320, 348, 379, 413, 450]
OUT_JSON = ROOT / "results" / "full" / "thermal_reranking_probe_seed1_downstream.json"


def _rank_frac(x):
    return rankdata(x) / len(x)


def _spearman(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = ~(np.isnan(x) | np.isnan(y))
    if ok.sum() < 3 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
        return float("nan")
    return float(spearmanr(x[ok], y[ok]).statistic)


def main():
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.model_selection import train_test_split

    splits = json.loads((ROOT / "results" / "full" / "gate3_full" / "splits_clean.json").read_text())
    test = splits["test"]
    cath = {json.loads(l)["domain"]: json.loads(l)["cath_class"]
            for l in open(ROOT / "results" / "full" / "model" / "cath_class_rows_test529.jsonl")}
    Xs, y_signed, dom_idx, feat_names = [], [], [], None
    true320_list, true450_list, pred320_list, pred450_list = [], [], [], []
    for di, d in enumerate(test):
        z = np.load(ROOT / "data" / "mdcath" / "extracted" / d / f"{d}_RMSF_allT.npz")
        true = z["rmsf"].astype(np.float64).mean(axis=1)
        seq = str(z["seq"])
        p = np.load(ROOT / "results" / "full" / "model" / "test529_pred_dump" / f"{d}.npz")
        pred = np.asarray(p["rmsf_at_temps"], dtype=np.float64)
        X, names, a_dt, d_dt, ok = P.build_domain_features(d, true, pred, seq, cath.get(d))
        if feat_names is None:
            feat_names = names
        Xs.append(X)
        y_signed.append(d_dt)
        dom_idx.append(np.full(len(d_dt), di, dtype=int))
        true320_list.append(true[0])
        true450_list.append(true[4])
        pred320_list.append(pred[0])
        pred450_list.append(pred[4])
    X = np.vstack(Xs)
    y_signed = np.concatenate(y_signed)
    dom_idx = np.concatenate(dom_idx)
    domains = np.array(test)
    TRUE320_FEATS = {"true320", "win_true320", "dom_mean_true320", "dom_median_true320"}
    keep = [i for i, f in enumerate(feat_names) if f not in TRUE320_FEATS]

    tr_dom, te_dom = train_test_split(domains, test_size=0.2, random_state=1)
    tr_idx = np.where(np.isin(domains, tr_dom))[0]
    te_idx = np.where(np.isin(domains, te_dom))[0]
    tr_mask = np.isin(dom_idx, tr_idx)
    te_mask = np.isin(dom_idx, te_idx)

    def fit_predict(Xtr, ytr, Xte):
        m = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.1,
                                          max_leaf_nodes=31, min_samples_leaf=20,
                                          random_state=0)
        m.fit(Xtr, ytr)
        return m.predict(Xte)

    pred_full_te = fit_predict(X[tr_mask], y_signed[tr_mask], X[te_mask])
    pred_real_te = fit_predict(X[tr_mask][:, keep], y_signed[tr_mask], X[te_mask][:, keep])

    te_domains = domains[te_idx]
    series = {k: [] for k in ("base_pred320", "base_pred450", "oracle_true320",
                              "corrected_full", "corrected_realistic", "oracle_correction")}
    for d_pos, d in enumerate(te_domains):
        di = te_idx[d_pos]
        t320, t450 = true320_list[di], true450_list[di]
        p320, p450 = pred320_list[di], pred450_list[di]
        m = dom_idx == di
        sub = np.where(m[te_mask])[0]
        true_drank = _rank_frac(t450) - _rank_frac(t320)
        series["base_pred320"].append(_spearman(p320, t450))
        series["base_pred450"].append(_spearman(p450, t450))
        series["oracle_true320"].append(_spearman(t320, t450))
        series["corrected_full"].append(_spearman(_rank_frac(p320) + pred_full_te[sub], t450))
        series["corrected_realistic"].append(_spearman(_rank_frac(p320) + pred_real_te[sub], t450))
        series["oracle_correction"].append(_spearman(_rank_frac(p320) + true_drank, t450))

    res = {"seed": 1, "n_test_domains": int(len(te_domains))}
    for k, v in series.items():
        v = np.array(v, dtype=float)
        ok = ~np.isnan(v)
        res[k] = {"median": round(float(np.median(v[ok])), 4),
                  "mean": round(float(np.mean(v[ok])), 4), "n": int(ok.sum())}
    base = np.array(series["base_pred320"])
    for k in ("corrected_full", "corrected_realistic"):
        diff = np.array(series[k]) - base
        ok = ~np.isnan(diff)
        w = wilcoxon(diff[ok])
        res[f"paired_gain_{k}_minus_pred320"] = {
            "median": round(float(np.median(diff[ok])), 4),
            "mean": round(float(np.mean(diff[ok])), 4),
            "frac_positive": round(float(np.mean(diff[ok] > 0)), 4),
            "wilcoxon_p": f"{float(w.pvalue):.3g}",
            "n": int(ok.sum()),
        }
    print(json.dumps(res, indent=2))
    OUT_JSON.write_text(json.dumps(res, indent=2))
    print("wrote", OUT_JSON)


if __name__ == "__main__":
    main()
