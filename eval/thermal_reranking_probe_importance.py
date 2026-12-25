#!/usr/bin/env python3
"""Permutation importance for the REALISTIC probe (no true320 features),
signed + abs drank, seed-0 held-out set. Appends to the follow-up JSON.
CPU-only, analysis-only.
"""
import json
import pathlib

import numpy as np

import thermal_reranking_probe as P

ROOT = pathlib.Path(__file__).resolve().parents[2]
TEMPS = [320, 348, 379, 413, 450]
FOLLOWUP_JSON = ROOT / "results" / "full" / "thermal_reranking_probe_followup_20261207.json"


def main():
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.inspection import permutation_importance
    from sklearn.model_selection import train_test_split

    splits = json.loads((ROOT / "results" / "full" / "gate3_full" / "splits_clean.json").read_text())
    test = splits["test"]
    cath = {json.loads(l)["domain"]: json.loads(l)["cath_class"]
            for l in open(ROOT / "results" / "full" / "model" / "cath_class_rows_test529.jsonl")}
    Xs, y_abs, y_signed, dom_idx, feat_names = [], [], [], [], None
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
        y_abs.append(a_dt)
        y_signed.append(d_dt)
        dom_idx.append(np.full(len(d_dt), di, dtype=int))
    X = np.vstack(Xs)
    y_abs = np.concatenate(y_abs)
    y_signed = np.concatenate(y_signed)
    dom_idx = np.concatenate(dom_idx)
    domains = np.array(test)
    TRUE320_FEATS = {"true320", "win_true320", "dom_mean_true320", "dom_median_true320"}
    keep = [i for i, f in enumerate(feat_names) if f not in TRUE320_FEATS]
    kept_names = [feat_names[i] for i in keep]

    tr_dom, te_dom = train_test_split(domains, test_size=0.2, random_state=0)
    tr_mask = np.isin(dom_idx, np.where(np.isin(domains, tr_dom))[0])
    te_mask = np.isin(dom_idx, np.where(np.isin(domains, te_dom))[0])

    res = json.loads(FOLLOWUP_JSON.read_text())
    for target_name, y in (("signed_drank", y_signed), ("abs_drank", y_abs)):
        m = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.1,
                                          max_leaf_nodes=31, min_samples_leaf=20,
                                          random_state=0)
        m.fit(X[tr_mask][:, keep], y[tr_mask])
        pi = permutation_importance(m, X[te_mask][:, keep], y[te_mask],
                                    n_repeats=5, random_state=0, scoring="r2")
        imp = sorted(zip(kept_names, pi.importances_mean, pi.importances_std),
                     key=lambda t: -t[1])
        res[f"realistic_no_true320_{target_name}"]["perm_importance_top10"] = [
            {"feature": f, "mean_drop_r2": round(float(v), 4),
             "std": round(float(s), 4)} for f, v, s in imp[:10]]
        res[f"realistic_no_true320_{target_name}"]["perm_importance_all"] = [
            {"feature": f, "mean_drop_r2": round(float(v), 4)} for f, v, s in imp]
        print(f"realistic {target_name} top-10:")
        for f, v, s in imp[:10]:
            print(f"  {f:22s} {v:+.4f} +- {s:.4f}")
    FOLLOWUP_JSON.write_text(json.dumps(res, indent=2))
    print("updated", FOLLOWUP_JSON)


if __name__ == "__main__":
    main()
