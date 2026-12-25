#!/usr/bin/env python3
"""Independent verification of the probe follow-up downstream result.

Re-fits the realistic + full signed-Drank probes on the seed-0 split and
recomputes the corrected-rank test, plus two controls that test the
construction itself:
  (a) ORACLE correction: rank_frac(pred320) + TRUE drank (uses true450,
      so it is a ceiling, not a model) — if the construction is sound this
      must be high but < 1 (limited by pred320 error vs true320).
  (b) SIMPLE FLATTENING: score = rank_frac(pred320) + alpha*(0.5 -
      rank_frac(pred320)), alpha tuned on TRAIN domains only — the
      no-ML flattening baseline. If the probe only learns flattening,
      it should not beat this by much.
CPU-only, analysis-only.
"""
import json
import math
import pathlib

import numpy as np
from scipy.stats import rankdata, spearmanr

import thermal_reranking_probe as P

ROOT = pathlib.Path(__file__).resolve().parents[2]
TEMPS = [320, 348, 379, 413, 450]
OUT_JSON = ROOT / "results" / "full" / "thermal_reranking_probe_verify_20261207.json"


def _rank_frac(x):
    return rankdata(x) / len(x)


def _spearman(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = ~(np.isnan(x) | np.isnan(y))
    if ok.sum() < 3 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
        return float("nan")
    return float(spearmanr(x[ok], y[ok]).statistic)


def _med(a):
    a = np.asarray(a, dtype=float)
    ok = ~np.isnan(a)
    return round(float(np.median(a[ok])), 4), round(float(np.mean(a[ok])), 4)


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

    tr_dom, te_dom = train_test_split(domains, test_size=0.2, random_state=0)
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
    print("refit done")

    # per-domain downstream on test domains
    te_domains = domains[te_idx]
    res = {"n_test_domains": int(len(te_domains))}
    series = {k: [] for k in ("base_pred320", "base_pred450", "oracle_true320",
                              "corrected_full", "corrected_realistic",
                              "oracle_correction", "flattening")}
    # tune flattening alpha on TRAIN domains
    best_alpha, best_med = 0.0, -1.0
    for alpha in np.arange(0.0, 1.01, 0.1):
        vals = []
        for d_pos in tr_idx:
            p320 = pred320_list[d_pos]
            t450 = true450_list[d_pos]
            score = _rank_frac(p320) + alpha * (0.5 - _rank_frac(p320))
            vals.append(_spearman(score, t450))
        med = float(np.nanmedian(vals))
        if med > best_med:
            best_med, best_alpha = med, float(alpha)
    print(f"flattening alpha tuned on train: {best_alpha} (median {best_med:.4f})")
    res["flattening_alpha_tuned_on_train"] = best_alpha
    res["flattening_train_median"] = round(best_med, 4)

    for d_pos, d in enumerate(te_domains):
        di = te_idx[d_pos]
        t320, t450 = true320_list[di], true450_list[di]
        p320, p450 = pred320_list[di], pred450_list[di]
        m = dom_idx == di
        sub = np.where(m[te_mask])[0]
        drank_full = pred_full_te[sub]
        drank_real = pred_real_te[sub]
        true_drank = _rank_frac(t450) - _rank_frac(t320)
        series["base_pred320"].append(_spearman(p320, t450))
        series["base_pred450"].append(_spearman(p450, t450))
        series["oracle_true320"].append(_spearman(t320, t450))
        series["corrected_full"].append(_spearman(_rank_frac(p320) + drank_full, t450))
        series["corrected_realistic"].append(_spearman(_rank_frac(p320) + drank_real, t450))
        series["oracle_correction"].append(_spearman(_rank_frac(p320) + true_drank, t450))
        score_flat = _rank_frac(p320) + best_alpha * (0.5 - _rank_frac(p320))
        series["flattening"].append(_spearman(score_flat, t450))

    for k, v in series.items():
        med, mean = _med(v)
        res[k] = {"median": med, "mean": mean, "n": len(v)}
        print(f"  {k:22s} median={med:.4f} mean={mean:.4f}")
    OUT_JSON.write_text(json.dumps(res, indent=2))
    print("wrote", OUT_JSON)


if __name__ == "__main__":
    main()
