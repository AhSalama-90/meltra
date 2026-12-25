#!/usr/bin/env python3
"""Probe follow-up: (1) realistic probe WITHOUT true-320K features
(a v2 model only sees its own predictions, not true 320K); (2) downstream
test — does the probe's predicted signed rank change actually improve
the 450K ranking (headroom capture) on held-out domains?

Reuses thermal_reranking_probe.build_domain_features. Same seed-0
80/20 domain split as the main probe. CPU-only, analysis-only.
"""
import json
import math
import pathlib

import numpy as np
from scipy.stats import rankdata, spearmanr, wilcoxon

import thermal_reranking_probe as P

ROOT = pathlib.Path(__file__).resolve().parents[2]
TEMPS = [320, 348, 379, 413, 450]
OUT_JSON = ROOT / "results" / "full" / "thermal_reranking_probe_followup_20261207.json"


def _rank_frac(x):
    return rankdata(x) / len(x)


def _spearman(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = ~(np.isnan(x) | np.isnan(y))
    if ok.sum() < 3 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
        return float("nan")
    return float(spearmanr(x[ok], y[ok]).statistic)


def _p_str(p):
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return None
    if p <= 0:
        return "<1e-300"
    return f"{p:.3g}"


def summ(a):
    a = np.asarray(a, dtype=float)
    ok = ~np.isnan(a)
    return {"n": int(ok.sum()), "median": round(float(np.median(a[ok])), 4),
            "mean": round(float(np.mean(a[ok])), 4)}


def main():
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.metrics import r2_score
    from sklearn.model_selection import train_test_split

    splits = json.loads((ROOT / "results" / "full" / "gate3_full" / "splits_clean.json").read_text())
    test = splits["test"]
    assert len(test) == 529
    cath = {json.loads(l)["domain"]: json.loads(l)["cath_class"]
            for l in open(ROOT / "results" / "full" / "model" / "cath_class_rows_test529.jsonl")}

    Xs, y_abs, y_signed, dom_idx, feat_names = [], [], [], [], None
    true320_list, true450_list, pred320_list, pred450_list = [], [], [], []
    for di, d in enumerate(test):
        z = np.load(ROOT / "data" / "mdcath" / "extracted" / d / f"{d}_RMSF_allT.npz")
        assert list(z["temps"]) == TEMPS
        true = z["rmsf"].astype(np.float64).mean(axis=1)
        seq = str(z["seq"])
        p = np.load(ROOT / "results" / "full" / "model" / "test529_pred_dump" / f"{d}.npz")
        assert list(p["temps"]) == TEMPS
        pred = np.asarray(p["rmsf_at_temps"], dtype=np.float64)
        assert pred.shape == true.shape
        X, names, a_dt, d_dt, ok = P.build_domain_features(d, true, pred, seq, cath.get(d))
        if feat_names is None:
            feat_names = names
        assert names == feat_names
        Xs.append(X)
        y_abs.append(a_dt)
        y_signed.append(d_dt)
        dom_idx.append(np.full(len(a_dt), di, dtype=int))
        true320_list.append(true[0])
        true450_list.append(true[4])
        pred320_list.append(pred[0])
        pred450_list.append(pred[4])

    X = np.vstack(Xs)
    y_abs = np.concatenate(y_abs)
    y_signed = np.concatenate(y_signed)
    dom_idx = np.concatenate(dom_idx)
    domains = np.array(test)

    # features that use TRUE 320K (a v2 model would not have these)
    TRUE320_FEATS = {"true320", "win_true320", "dom_mean_true320", "dom_median_true320"}
    keep = [i for i, f in enumerate(feat_names) if f not in TRUE320_FEATS]
    dropped = sorted(TRUE320_FEATS)
    print(f"dropped true320 features: {dropped} ({len(keep)}/{len(feat_names)} kept)")

    tr_dom, te_dom = train_test_split(domains, test_size=0.2, random_state=0)
    tr_idx = np.where(np.isin(domains, tr_dom))[0]
    te_idx = np.where(np.isin(domains, te_dom))[0]
    tr_mask = np.isin(dom_idx, tr_idx)
    te_mask = np.isin(dom_idx, te_idx)
    print(f"split seed 0: train {len(tr_dom)} domains / {int(tr_mask.sum())} residues; "
          f"test {len(te_dom)} domains / {int(te_mask.sum())} residues")

    res = {"n_test_domains": int(len(te_dom)), "n_test_residues": int(te_mask.sum()),
           "test_domains": sorted(te_dom.tolist()),
           "dropped_true320_features": dropped}

    # ---- realistic probe: signed + abs drank, no true320 features ----
    for target_name, y in (("signed_drank", y_signed), ("abs_drank", y_abs)):
        m = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.1,
                                          max_leaf_nodes=31, min_samples_leaf=20,
                                          random_state=0)
        m.fit(X[tr_mask][:, keep], y[tr_mask])
        pr_te = m.predict(X[te_mask][:, keep])
        pr_tr = m.predict(X[tr_mask][:, keep])
        res[f"realistic_no_true320_{target_name}"] = {
            "r2_train": round(float(r2_score(y[tr_mask], pr_tr)), 4),
            "r2_test": round(float(r2_score(y[te_mask], pr_te)), 4),
            "spearman_train": round(_spearman(pr_tr, y[tr_mask]), 4),
            "spearman_test": round(_spearman(pr_te, y[te_mask]), 4),
            "n_iter": int(m.n_iter_),
        }
        print(f"realistic {target_name}: R2 tr={res[f'realistic_no_true320_{target_name}']['r2_train']:.4f} "
              f"te={res[f'realistic_no_true320_{target_name}']['r2_test']:.4f} | "
              f"Spearman te={res[f'realistic_no_true320_{target_name}']['spearman_test']:.4f}")
        if target_name == "signed_drank":
            pred_drank_realistic_te = pr_te

    # ---- full probe (with true320) signed drank, for the upper-bound comparison ----
    m_full = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.1,
                                           max_leaf_nodes=31, min_samples_leaf=20,
                                           random_state=0)
    m_full.fit(X[tr_mask], y_signed[tr_mask])
    pred_drank_full_te = m_full.predict(X[te_mask])
    res["full_with_true320_signed_drank"] = {
        "r2_test": round(float(r2_score(y_signed[te_mask], pred_drank_full_te)), 4),
        "spearman_test": round(_spearman(pred_drank_full_te, y_signed[te_mask]), 4),
    }

    # ---- downstream corrected-rank test on held-out domains ----
    # per test domain: score = rank_frac(pred320) + predicted drank;
    # Spearman(score, true450) vs baselines.
    te_domains = domains[te_idx]
    rows = {"base_pred320_vs_true450": [], "base_pred450_vs_true450": [],
            "oracle_true320_vs_true450": [],
            "corrected_full_probe": [], "corrected_realistic_probe": []}
    # map test residue positions back to domains
    te_positions = np.where(te_mask)[0]
    # build per-domain slices from dom_idx
    for d_pos, d in enumerate(te_domains):
        m = dom_idx == te_idx[d_pos]
        t320, t450 = true320_list[te_idx[d_pos]], true450_list[te_idx[d_pos]]
        p320, p450 = pred320_list[te_idx[d_pos]], pred450_list[te_idx[d_pos]]
        # predicted drank for this domain's residues (in te_mask order)
        sub = np.where(m[te_mask])[0]  # indices within the test-residue array
        drank_full = pred_drank_full_te[sub]
        drank_real = pred_drank_realistic_te[sub]
        score_full = _rank_frac(p320) + drank_full
        score_real = _rank_frac(p320) + drank_real
        rows["base_pred320_vs_true450"].append(_spearman(p320, t450))
        rows["base_pred450_vs_true450"].append(_spearman(p450, t450))
        rows["oracle_true320_vs_true450"].append(_spearman(t320, t450))
        rows["corrected_full_probe"].append(_spearman(score_full, t450))
        rows["corrected_realistic_probe"].append(_spearman(score_real, t450))

    down = {}
    for k, v in rows.items():
        down[k] = summ(v)
    # paired gains vs the pred320 baseline
    base = np.array(rows["base_pred320_vs_true450"])
    for k in ("corrected_full_probe", "corrected_realistic_probe", "base_pred450_vs_true450"):
        diff = np.array(rows[k]) - base
        ok = ~np.isnan(diff)
        w = wilcoxon(diff[ok]) if ok.sum() > 10 else None
        down[f"paired_gain_{k}_minus_pred320"] = {
            "median": round(float(np.median(diff[ok])), 4),
            "mean": round(float(np.mean(diff[ok])), 4),
            "frac_positive": round(float(np.mean(diff[ok] > 0)), 4),
            "wilcoxon_p": _p_str(float(w.pvalue)) if w is not None else None,
            "n": int(ok.sum()),
        }
    # headroom capture of the corrected ranking: (corr - base320) / (oracle - base320)
    oracle = np.array(rows["oracle_true320_vs_true450"])
    for k in ("corrected_full_probe", "corrected_realistic_probe"):
        den = oracle - base
        ok = (~np.isnan(den)) & (den > 0.02)
        cap = (np.array(rows[k])[ok] - base[ok]) / den[ok]
        down[f"headroom_capture_{k}"] = {
            "median": round(float(np.median(cap)), 4),
            "mean": round(float(np.mean(cap)), 4),
            "n_denom_gt_0.02": int(ok.sum()),
            "frac_positive": round(float(np.mean(cap > 0)), 4),
        }
    res["downstream_corrected_rank_test_seed0"] = down
    print(json.dumps(down, indent=2))
    OUT_JSON.write_text(json.dumps(res, indent=2))
    print("wrote", OUT_JSON)


if __name__ == "__main__":
    main()
