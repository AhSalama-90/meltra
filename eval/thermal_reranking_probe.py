#!/usr/bin/env python3
"""Gradient-boosting probe: is per-residue thermal re-ranking predictable
from rich model-visible features? (test-529, CPU-only, analysis-only).

Targets (recomputed from RAW files, not from diagnostic caches):
  |dRank| = |rank_frac(TRUE450) - rank_frac(TRUE320)| per residue
  dRank   = signed rank change (same ranks)
Features: NO true-450K info anywhere. Baseline true320, Meltra
  pred320/pred450 + Meltra's own predicted drank, residue type, position,
  domain length, CATH class, SS (phi/psi), CA contacts at 8/10/12 A
  (local vs long-range), backbone H-bond proxy (O-N < 3.5 A),
  CA-CA distances to i+1/2/3, sequence window +/-5 composition,
  domain-level 320K summaries.
Split: BY DOMAIN, 80/20 (seed 0 main; seed 1 stability check).
Model: sklearn HistGradientBoostingRegressor (already installed in
  ~/workspace/tools/esm-venv). No installs, no GPU, no Meltra retraining.
"""
import json
import math
import pathlib

import numpy as np
from scipy.stats import rankdata, spearmanr

ROOT = pathlib.Path(__file__).resolve().parents[2]
TEMPS = [320, 348, 379, 413, 450]
OUT_JSON = ROOT / "results" / "full" / "thermal_reranking_probe_20261207.json"
OUT_MD = ROOT / "results" / "full" / "thermal_reranking_probe_20261207.md"

AA20 = "ACDEFGHIKLMNPQRSTVWY"
KD = {  # Kyte-Doolittle hydrophobicity
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5,
    "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9,
    "M": 1.9, "F": 2.8, "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9,
    "Y": -1.3, "V": 4.2, "X": 0.0,
}
CHARGE = {"K": 1.0, "R": 1.0, "D": -1.0, "E": -1.0}
HYDROPHOBIC = set("AVILMFWY")
CHARGED = set("KRDE")
AROMATIC = set("FWY")
GLYPRO = set("GP")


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


def parse_backbone(pdb_path):
    """Return (ca, N, C, O, phi, psi) arrays or (None,)*6."""
    coords = {}
    res_order = []
    try:
        with open(pdb_path) as fh:
            for line in fh:
                if not line.startswith("ATOM"):
                    continue
                aname = line[12:16].strip()
                if aname not in ("N", "CA", "C", "O"):
                    continue
                key = (line[22:26].strip(), line[26].strip())
                if key not in coords:
                    coords[key] = {}
                    res_order.append(key)
                if aname not in coords[key]:
                    try:
                        coords[key][aname] = (float(line[30:38]),
                                              float(line[38:46]),
                                              float(line[46:54]))
                    except ValueError:
                        pass
    except OSError:
        return (None,) * 6
    n = len(res_order)
    if n == 0:
        return (None,) * 6
    arr = {}
    for atom in ("N", "CA", "C", "O"):
        a = np.full((n, 3), np.nan)
        for i, key in enumerate(res_order):
            if atom in coords[key]:
                a[i] = coords[key][atom]
        arr[atom] = a
    ca, N, C, O = arr["CA"], arr["N"], arr["C"], arr["O"]

    def _dihedral(a, b, c, d):
        b0 = -1.0 * (b - a)
        b1 = c - b
        b2 = d - c
        b1 = b1 / np.linalg.norm(b1, axis=-1, keepdims=True)
        v = b0 - np.sum(b0 * b1, axis=-1, keepdims=True) * b1
        w = b2 - np.sum(b2 * b1, axis=-1, keepdims=True) * b1
        x = np.sum(v * w, axis=-1)
        y = np.sum(np.cross(b1, v) * w, axis=-1)
        return np.degrees(np.arctan2(y, x))

    phi = np.full(n, np.nan)
    psi = np.full(n, np.nan)
    if n >= 2:
        ok = ~(np.isnan(C[:-1]).any(axis=1) | np.isnan(N[1:]).any(axis=1)
               | np.isnan(ca[1:]).any(axis=1) | np.isnan(C[1:]).any(axis=1))
        idx = np.where(ok)[0]
        if len(idx):
            phi[idx + 1] = _dihedral(C[idx], N[idx + 1], ca[idx + 1], C[idx + 1])
        ok2 = ~(np.isnan(N[:-1]).any(axis=1) | np.isnan(ca[:-1]).any(axis=1)
                | np.isnan(C[:-1]).any(axis=1) | np.isnan(N[1:]).any(axis=1))
        idx2 = np.where(ok2)[0]
        if len(idx2):
            psi[idx2] = _dihedral(N[idx2], ca[idx2], C[idx2], N[idx2 + 1])
    return ca, N, C, O, phi, psi


def ss_class(phi, psi):
    out = np.full(len(phi), "L", dtype=object)
    h = (phi > -100) & (phi < -30) & (psi > -70) & (psi < -10)
    e = (phi > -180) & (phi < -80) & ((psi > 80) | (psi < -120))
    out[h] = "H"
    out[e] = "E"
    return out


def window_mean(x, w=5):
    """Mean of x over [i-w, i+w] clipped; NaN-aware."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    vals = np.where(np.isnan(x), 0.0, x)
    cnt = (~np.isnan(x)).astype(float)
    cs = np.concatenate([[0.0], np.cumsum(vals)])
    cc = np.concatenate([[0.0], np.cumsum(cnt)])
    idx = np.arange(n)
    lo = np.maximum(idx - w, 0)
    hi = np.minimum(idx + w, n - 1)
    s = cs[hi + 1] - cs[lo]
    c = cc[hi + 1] - cc[lo]
    return np.where(c > 0, s / np.maximum(c, 1.0), np.nan)


def build_domain_features(d, true, pred, seq, cath):
    """Return (X (n, n_feat), feat_names, per-residue dict).

    true/pred: (5, n) replica-mean true / Meltra pred RMSF (Angstrom).
    No true-450K info is used in any feature.
    """
    n = true.shape[1]
    ca, N, C, O, phi, psi = parse_backbone(
        ROOT / "data" / "mdcath" / "extracted" / d / f"{d}.pdb")
    pdb_ok = ca is not None and len(ca) == n
    if not pdb_ok:
        ca = np.full((n, 3), np.nan)
        N = np.full((n, 3), np.nan)
        O = np.full((n, 3), np.nan)
        phi = np.full(n, np.nan)
        psi = np.full(n, np.nan)
    ss = ss_class(phi, psi)

    # --- CA distance matrix / contacts ---
    if np.isnan(ca).any():
        dmat = np.full((n, n), np.nan)
    else:
        dmat = np.sqrt(((ca[:, None, :] - ca[None, :, :]) ** 2).sum(axis=-1))
    sep = np.abs(np.arange(n)[:, None] - np.arange(n)[None, :])
    far = sep > 2
    with np.errstate(invalid="ignore"):
        c8 = ((dmat < 8.0) & far).sum(axis=1).astype(float)
        c10 = ((dmat < 10.0) & far).sum(axis=1).astype(float)
        c12 = ((dmat < 12.0) & far).sum(axis=1).astype(float)
        c_local10 = ((dmat < 10.0) & (sep >= 3) & (sep <= 12)).sum(axis=1).astype(float)
        c_long10 = ((dmat < 10.0) & (sep > 12)).sum(axis=1).astype(float)
    if np.isnan(ca).any():
        c8[:] = np.nan; c10[:] = np.nan; c12[:] = np.nan
        c_local10[:] = np.nan; c_long10[:] = np.nan
    # CA-CA distances to i+1/2/3
    ca_d = {}
    for k in (1, 2, 3):
        v = np.full(n, np.nan)
        if not np.isnan(ca).any() and n > k:
            v[:n - k] = np.diagonal(dmat, offset=k)
        ca_d[k] = v
    # backbone H-bond proxy: O(i)-N(j) and N(i)-O(j) < 3.5 A, |i-j| >= 3
    hb = np.full(n, np.nan)
    if not (np.isnan(O).any() or np.isnan(N).any()):
        d_on = np.sqrt(((O[:, None, :] - N[None, :, :]) ** 2).sum(axis=-1))
        d_no = np.sqrt(((N[:, None, :] - O[None, :, :]) ** 2).sum(axis=-1))
        far3 = sep >= 3
        hb = (((d_on < 3.5) & far3).sum(axis=1)
              + ((d_no < 3.5) & far3).sum(axis=1)).astype(float)

    # --- sequence features ---
    aa_arr = np.array(list(seq), dtype=object)
    kd = np.array([KD.get(a, 0.0) for a in aa_arr], dtype=float)
    chg = np.array([CHARGE.get(a, 0.0) for a in aa_arr], dtype=float)
    is_hyd = np.array([1.0 if a in HYDROPHOBIC else 0.0 for a in aa_arr])
    is_chg = np.array([1.0 if a in CHARGED else 0.0 for a in aa_arr])
    is_arom = np.array([1.0 if a in AROMATIC else 0.0 for a in aa_arr])
    is_gp = np.array([1.0 if a in GLYPRO else 0.0 for a in aa_arr])
    is_gly = (aa_arr == "G").astype(float)
    is_pro = (aa_arr == "P").astype(float)

    # --- Meltra's own predicted rank change (model-visible) ---
    rp0, rp4 = _rank_frac(pred[0]), _rank_frac(pred[4])
    drank_pred = rp4 - rp0
    abs_drank_pred = np.abs(drank_pred)

    # --- targets (recomputed from raw) ---
    rt0, rt4 = _rank_frac(true[0]), _rank_frac(true[4])
    drank_true = rt4 - rt0
    abs_drank_true = np.abs(drank_true)

    # --- assemble ---
    pos = np.arange(n) / max(n - 1, 1)
    dterm = np.minimum(np.arange(n), np.arange(n)[::-1]).astype(float)
    feats = {}
    feats["true320"] = true[0]
    feats["pred320"] = pred[0]
    feats["pred450"] = pred[4]
    feats["pred_delta"] = pred[4] - pred[0]
    feats["pred_ratio"] = pred[4] / np.maximum(pred[0], 1e-6)
    feats["pred_abs_drank"] = abs_drank_pred
    feats["pred_drank"] = drank_pred
    feats["rel_pos"] = pos
    feats["dist_term"] = dterm
    feats["dist_term_norm"] = dterm / max(n, 1)
    feats["length"] = np.full(n, float(n))
    feats["log_length"] = np.full(n, math.log(n))
    feats["phi_sin"] = np.sin(np.radians(phi))
    feats["phi_cos"] = np.cos(np.radians(phi))
    feats["psi_sin"] = np.sin(np.radians(psi))
    feats["psi_cos"] = np.cos(np.radians(psi))
    feats["ss_H"] = (ss == "H").astype(float)
    feats["ss_E"] = (ss == "E").astype(float)
    feats["contacts_8"] = c8
    feats["contacts_10"] = c10
    feats["contacts_12"] = c12
    feats["contacts_local10"] = c_local10
    feats["contacts_long10"] = c_long10
    feats["hbond_proxy"] = hb
    feats["ca_d1"] = ca_d[1]
    feats["ca_d2"] = ca_d[2]
    feats["ca_d3"] = ca_d[3]
    feats["win_true320"] = window_mean(true[0], 5)
    feats["win_pred320"] = window_mean(pred[0], 5)
    feats["win_kd"] = window_mean(kd, 5)
    feats["win_charge"] = window_mean(chg, 5)
    feats["win_frac_hyd"] = window_mean(is_hyd, 5)
    feats["win_frac_chg"] = window_mean(is_chg, 5)
    feats["win_frac_arom"] = window_mean(is_arom, 5)
    feats["win_frac_gp"] = window_mean(is_gp, 5)
    feats["is_gly"] = is_gly
    feats["is_pro"] = is_pro
    feats["kd"] = kd
    feats["charge"] = chg
    feats["dom_mean_true320"] = np.full(n, float(np.mean(true[0])))
    feats["dom_median_true320"] = np.full(n, float(np.median(true[0])))
    feats["dom_mean_pred320"] = np.full(n, float(np.mean(pred[0])))
    feats["dom_mean_pred450"] = np.full(n, float(np.mean(pred[4])))
    feats["dom_mean_pred_delta"] = np.full(n, float(np.mean(pred[4] - pred[0])))
    for c in ("1", "2", "3", "4", "6"):
        feats[f"cath_{c}"] = np.full(n, 1.0 if cath == c else 0.0)
    feats["cath_unknown"] = np.full(n, 1.0 if cath not in ("1", "2", "3", "4", "6") else 0.0)
    for a in AA20:
        feats[f"aa_{a}"] = (aa_arr == a).astype(float)
    feats["aa_X"] = (aa_arr == "X").astype(float)

    names = sorted(feats.keys())
    X = np.column_stack([feats[k] for k in names])
    return X, names, abs_drank_true, drank_true, pdb_ok


def main():
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.inspection import permutation_importance
    from sklearn.metrics import r2_score
    from sklearn.model_selection import train_test_split

    splits = json.loads((ROOT / "results" / "full" / "gate3_full" / "splits_clean.json").read_text())
    test = splits["test"]
    assert len(test) == 529
    cath = {json.loads(l)["domain"]: json.loads(l)["cath_class"]
            for l in open(ROOT / "results" / "full" / "model" / "cath_class_rows_test529.jsonl")}

    Xs, y_abs, y_signed, dom_idx, feat_names = [], [], [], [], None
    pdb_ok_count = 0
    per_dom_mean_abs = []
    for di, d in enumerate(test):
        z = np.load(ROOT / "data" / "mdcath" / "extracted" / d / f"{d}_RMSF_allT.npz")
        assert list(z["temps"]) == TEMPS
        true = z["rmsf"].astype(np.float64).mean(axis=1)
        seq = str(z["seq"])
        p = np.load(ROOT / "results" / "full" / "model" / "test529_pred_dump" / f"{d}.npz")
        assert list(p["temps"]) == TEMPS
        pred = np.asarray(p["rmsf_at_temps"], dtype=np.float64)
        assert pred.shape == true.shape
        assert len(seq) == true.shape[1]
        X, names, a_dt, d_dt, ok = build_domain_features(d, true, pred, seq, cath.get(d))
        if feat_names is None:
            feat_names = names
        assert names == feat_names
        Xs.append(X)
        y_abs.append(a_dt)
        y_signed.append(d_dt)
        dom_idx.append(np.full(len(a_dt), di, dtype=int))
        pdb_ok_count += int(ok)
        per_dom_mean_abs.append(float(np.mean(a_dt)))

    X = np.vstack(Xs)
    y_abs = np.concatenate(y_abs)
    y_signed = np.concatenate(y_signed)
    dom_idx = np.concatenate(dom_idx)
    n_res = len(y_abs)
    n_feat = X.shape[1]
    print(f"loaded: {len(test)} domains, {n_res} residues, {n_feat} features, pdb_ok={pdb_ok_count}")

    # ---- verify target recomputation against diagnostic ----
    verif = {}
    verif["median_of_per_domain_mean_abs_drank"] = round(float(np.median(per_dom_mean_abs)), 4)
    verif["diagnostic_reference"] = 0.2131
    verif["match_within_0.001"] = abs(verif["median_of_per_domain_mean_abs_drank"] - 0.2131) <= 0.001
    verif["pooled_spearman_abs_drank_vs_true320"] = round(_spearman(y_abs, X[:, feat_names.index("true320")]), 4)
    verif["diagnostic_reference_rho"] = 0.0012
    verif["pooled_spearman_signed_drank_vs_true320"] = round(_spearman(y_signed, X[:, feat_names.index("true320")]), 4)
    verif["diagnostic_reference_signed_rho"] = -0.2379
    # Meltra's own pooled alignment (reference for the probe to beat)
    verif["pooled_spearman_pred_abs_drank_vs_true_abs_drank"] = round(
        _spearman(y_abs, X[:, feat_names.index("pred_abs_drank")]), 4)
    verif["pooled_spearman_pred_drank_vs_true_drank"] = round(
        _spearman(y_signed, X[:, feat_names.index("pred_drank")]), 4)
    print("target verification:", json.dumps(verif, indent=2))
    assert verif["match_within_0.001"], "target recomputation disagrees with diagnostic!"

    domains = np.array(test)
    results = {"n_domains": 529, "n_residues": int(n_res), "n_features": int(n_feat),
               "feature_names": feat_names, "target_verification": verif}

    def run_split(seed, label):
        tr_dom, te_dom = train_test_split(domains, test_size=0.2, random_state=seed)
        tr_idx = np.where(np.isin(domains, tr_dom))[0]
        te_idx = np.where(np.isin(domains, te_dom))[0]
        tr_mask = np.isin(dom_idx, tr_idx)
        te_mask = np.isin(dom_idx, te_idx)
        dom_lengths = np.bincount(dom_idx, minlength=len(domains)).astype(float)
        out = {"seed": seed, "n_train_domains": int(len(tr_dom)), "n_test_domains": int(len(te_dom)),
               "n_train_residues": int(tr_mask.sum()), "n_test_residues": int(te_mask.sum()),
               "train_domains": sorted(tr_dom.tolist()), "test_domains": sorted(te_dom.tolist()),
               "median_length_train": float(np.median(dom_lengths[tr_idx])),
               "median_length_test": float(np.median(dom_lengths[te_idx]))}
        res = {}
        for target_name, y in (("abs_drank", y_abs), ("signed_drank", y_signed)):
            m = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.1,
                                              max_leaf_nodes=31, min_samples_leaf=20,
                                              random_state=0)
            m.fit(X[tr_mask], y[tr_mask])
            pr_tr = m.predict(X[tr_mask])
            pr_te = m.predict(X[te_mask])
            r2_tr = float(r2_score(y[tr_mask], pr_tr))
            r2_te = float(r2_score(y[te_mask], pr_te))
            sp_tr = _spearman(pr_tr, y[tr_mask])
            sp_te = _spearman(pr_te, y[te_mask])
            res[target_name] = {
                "r2_train": round(r2_tr, 4), "r2_test": round(r2_te, 4),
                "spearman_train": round(sp_tr, 4) if not math.isnan(sp_tr) else None,
                "spearman_test": round(sp_te, 4) if not math.isnan(sp_te) else None,
                "n_iter": int(m.n_iter_),
            }
            if label == "main":
                # permutation importance on held-out set (test R^2)
                pi = permutation_importance(m, X[te_mask], y[te_mask],
                                            n_repeats=5, random_state=0, scoring="r2")
                imp = sorted(zip(feat_names, pi.importances_mean, pi.importances_std),
                             key=lambda t: -t[1])
                res[target_name]["perm_importance_top10"] = [
                    {"feature": f, "mean_drop_r2": round(float(v), 4),
                     "std": round(float(s), 4)} for f, v, s in imp[:10]]
                res[target_name]["perm_importance_all"] = [
                    {"feature": f, "mean_drop_r2": round(float(v), 4)}
                    for f, v, s in imp]
            print(f"[{label} seed={seed}] {target_name}: "
                  f"R2 train={r2_tr:.4f} test={r2_te:.4f} | "
                  f"Spearman train={sp_tr:.4f} test={sp_te:.4f} | iters={m.n_iter_}")
        out["targets"] = res
        return out

    results["split_main_seed0"] = run_split(0, "main")
    results["split_stability_seed1"] = run_split(1, "stability")

    # ---- verdict ----
    r2_abs = results["split_main_seed0"]["targets"]["abs_drank"]["r2_test"]
    r2_sgn = results["split_main_seed0"]["targets"]["signed_drank"]["r2_test"]
    if r2_abs < 0.05 and r2_sgn < 0.05:
        verdict = ("H2 CONFIRMED: held-out R2 ~ 0 for both targets — the per-residue "
                   "re-ranking signal is NOT in the visible features. Do not fund a "
                   "loss-only retrain; new inputs are needed (side-chain rotamer "
                   "ensembles, H-bond networks, multi-conformer).")
    elif r2_abs >= 0.10 or r2_sgn >= 0.10:
        verdict = ("H1 ALIVE: held-out R2 is meaningful for at least one target — "
                   "the signal IS partly visible; see feature importances for what "
                   "drives it and what that implies for a v2 loss/architecture fix.")
    else:
        verdict = ("BORDERLINE: held-out R2 is small but non-zero (0.05-0.10) — "
                   "weak visible signal only; a loss-only retrain is unlikely to "
                   "capture the headroom, new inputs remain the main path.")
    results["verdict"] = verdict
    print("VERDICT:", verdict)

    OUT_JSON.write_text(json.dumps(results, indent=2))
    print("wrote", OUT_JSON)
    return results


if __name__ == "__main__":
    main()
