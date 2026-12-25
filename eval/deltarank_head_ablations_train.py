#!/usr/bin/env python3
"""Delta-rank head ablations (2026-12-09) — prior vs network signal.

Question: Meltra is near-separable, so a head on its outputs may only
learn a POPULATION PRIOR ("residues with baseline flexibility/rank x
rise in rank by y at T"), not domain-specific re-ranking. Two
ablations, same train/test split (4,319 train / test-529), same
HistGradientBoosting hyperparams as the production head
(max_iter=500, lr=0.1, 31 leaves, min_samples_leaf=20, seed 0),
identical downstream code path (deltarank_head_train.downstream_eval).

  A — rank-only prior: ONLY inputs are the per-residue rank fraction
      of Meltra pred-320K plus temperature (constant per head).
      No other Meltra outputs, no CATH, no domain features.
  B — truth-320K head: FULL 71-feature set, i.e. WITH the four
      true-320K features the realistic set drops (true320,
      win_true320, dom_mean_true320, dom_median_true320).

Production reference (450K, test-529): corrected median 0.6747,
mean 0.6408; paired gain vs pred320 +0.1362, p=1.95e-55;
oracle true320 median 0.5603; capture (0.6747-0.5603)/0.3901 = 29.3%.
Sanity: the saved 450K .pkl reproduces 0.6747 exactly (see
deltarank_head_ablations_sanity.py, PASS).

Writes (new files only, nothing existing modified):
  results/full/deltarank_head_ablations_20261209.json  (incremental, per temp)
  results/full/deltarank_head_ablation{A,B}_{450,413,379}.pkl
  results/full/deltarank_head_ablation{A,B}_{450,413,379}_test_pred.npz
CPU-only. Frozen best_val.pt untouched.
"""
import json
import pathlib
import pickle
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "results" / "full"))
import deltarank_head_train as dh  # noqa: E402

OUT = ROOT / "results" / "full"
# True headroom medians (established headroom analysis, same definition
# as the 0.3901 denominator at 450K): 379K 0.0779, 413K 0.1619, 450K 0.3901.
HEADROOM = {450: 0.3901, 413: 0.1619, 379: 0.0779}
TEMPS = (450, 413, 379)


def rank_frac_features(feat, T):
    """Ablation A design matrix: [rank_frac(pred320) per residue, T]."""
    rf = np.concatenate([dh._rank_frac(p) for p in feat["pred320_list"]])
    assert len(rf) == len(feat["y_signed"])
    return np.column_stack([rf, np.full(len(rf), float(T))])


def inner_val_report(X, y, dom_idx, domains, keep_cols, label):
    """Same 500-domain holdout (seed 0) as production. Returns dict."""
    from sklearn.metrics import r2_score
    from sklearn.model_selection import train_test_split
    dom = np.array(domains)
    itr_dom, iva_dom = train_test_split(dom, test_size=500, random_state=0)
    itr = np.where(np.isin(dom, itr_dom))[0]
    iva = np.where(np.isin(dom, iva_dom))[0]
    mtr = np.isin(dom_idx, itr)
    mva = np.isin(dom_idx, iva)
    m = dh.make_head()
    m.fit(X[mtr][:, keep_cols], y[mtr])
    pr_va = m.predict(X[mva][:, keep_cols])
    pr_tr = m.predict(X[mtr][:, keep_cols])
    return {
        "n_inner_train_domains": int(len(itr_dom)),
        "n_inner_val_domains": int(len(iva_dom)),
        "n_inner_val_residues": int(mva.sum()),
        "signed_drank": {
            "r2_train": round(float(r2_score(y[mtr], pr_tr)), 4),
            "r2_val": round(float(r2_score(y[mva], pr_va)), 4),
            "spearman_train": round(dh._spearman(pr_tr, y[mtr]), 4),
            "spearman_val": round(dh._spearman(pr_va, y[mva]), 4),
        },
    }


def run_ablation(tag, feat_tr, feat_te, Xtr_cols, Xte_cols, col_names, T):
    """Train one ablation head (inner-val + full fit) and evaluate."""
    ytr = feat_tr["y_signed"]
    m_inner = inner_val_report(Xtr_cols, ytr, feat_tr["dom_idx"],
                               feat_tr["domains"], slice(None), tag)
    m_full = dh.make_head()
    m_full.fit(Xtr_cols, ytr)
    with open(OUT / f"deltarank_head_ablation{tag}_{T}.pkl", "wb") as fh:
        pickle.dump({"model": m_full, "features": col_names,
                     "target_temp": T, "base_temp": 320,
                     "ablation": tag, "n_train_domains": 4319,
                     "train_domains": feat_tr["domains"]}, fh)
    pr_te = m_full.predict(Xte_cols)
    down = dh.downstream_eval(feat_te, pr_te, None, f"ablation{tag}-{T}K")
    np.savez_compressed(
        OUT / f"deltarank_head_ablation{tag}_{T}_test_pred.npz",
        domains=np.array(feat_te["domains"]),
        pred_signed_drank=pr_te, dom_idx=feat_te["dom_idx"])
    corr = down["corrected_probe"]["median"]
    oracle = down["oracle_true320_vs_trueT"]["median"]
    capture = round((corr - oracle) / HEADROOM[T], 4)
    print(f"[ablation {tag} {T}K] corrected median {corr} "
          f"oracle {oracle} capture ({corr}-{oracle})/{HEADROOM[T]} = {capture}",
          flush=True)
    return {"inner_val": m_inner, "downstream_test529": down,
            "features": col_names, "n_features": len(col_names),
            "capture_vs_oracle": capture,
            "capture_numerator_corrected_minus_oracle": round(corr - oracle, 4),
            "capture_denominator_headroom": HEADROOM[T],
            "n_iter": int(m_full.n_iter_)}


def main():
    t_start = time.time()
    cath_map = json.loads((ROOT / "data" / "mdcath" / "cath_superfamily_map.json").read_text())
    splits = json.loads((ROOT / "results" / "full" / "gate3_full" / "splits_clean.json").read_text())
    train_domains = sorted(splits["train"])
    test_domains = sorted(splits["test"])
    assert len(train_domains) == 4319 and len(test_domains) == 529

    results = {
        "mode": "ablations",
        "temps": list(TEMPS),
        "n_train_domains": 4319,
        "n_test_domains": 529,
        "method": "HistGradientBoostingRegressor(max_iter=500, lr=0.1, "
                  "max_leaf_nodes=31, min_samples_leaf=20, random_state=0) — "
                  "identical to production head",
        "headroom_denominators": HEADROOM,
        "production_reference_450K": {
            "corrected_median": 0.6747, "corrected_mean": 0.6408,
            "paired_gain_vs_pred320_median": 0.1362,
            "paired_gain_vs_pred320_p": "1.95e-55",
            "oracle_median": 0.5603, "capture": 0.293,
        },
    }
    out_json = OUT / "deltarank_head_ablations_20261209.json"

    for T in TEMPS:
        t_idx = dh.T_IDX[T]
        print(f"\n===== ablation target {T}K (t_idx={t_idx}) =====", flush=True)
        print("loading TRAIN features ...", flush=True)
        tr = dh.load_split_features(train_domains,
                                    str(ROOT / "results" / "full" / "model" / "train_pred_dump"),
                                    t_idx, cath_map)
        print("loading TEST features ...", flush=True)
        te = dh.load_split_features(test_domains,
                                    str(ROOT / "results" / "full" / "model" / "test529_pred_dump"),
                                    t_idx, cath_map)
        assert tr["feat_names"] == te["feat_names"]
        assert len(tr["feat_names"]) == 71

        # --- Ablation A: rank fraction of pred320 + temperature only ---
        Xtr_A = rank_frac_features(tr, T)
        Xte_A = rank_frac_features(te, T)
        print(f"[A {T}K] features: {['rank_frac_pred320', 'temperature']}", flush=True)
        res_A = run_ablation("A", tr, te, Xtr_A, Xte_A,
                             ["rank_frac_pred320", "temperature"], T)

        # --- Ablation B: full 71-feature set (with true-320K features) ---
        keep_all = list(range(71))
        res_B = run_ablation("B", tr, te, tr["X"], te["X"],
                             list(tr["feat_names"]), T)
        print(f"[B {T}K] features: all 71 (incl. true320, win_true320, "
              f"dom_mean_true320, dom_median_true320)", flush=True)

        results[f"T{T}"] = {
            "ablation_A_rank_only_prior": res_A,
            "ablation_B_truth320_full71": res_B,
            "median_per_domain_mean_abs_drank_train":
                round(tr["median_per_domain_mean_abs_drank"], 4),
            "median_per_domain_mean_abs_drank_test":
                round(te["median_per_domain_mean_abs_drank"], 4),
        }
        results["elapsed_s"] = round(time.time() - t_start, 1)
        out_json.write_text(json.dumps(results, indent=2))
        print(f"[{T}K] saved incremental results ({results['elapsed_s']}s)", flush=True)
        del tr, te, Xtr_A, Xte_A

    results["elapsed_s"] = round(time.time() - t_start, 1)
    out_json.write_text(json.dumps(results, indent=2))
    print(f"\nablations done ({results['elapsed_s']}s); "
          "wrote deltarank_head_ablations_20261209.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
