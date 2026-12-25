#!/usr/bin/env python3
"""Production Δrank correction head (v2 fix) — train on the 4,319 TRAIN
domains, evaluate on test-529. CPU-only, no GPU, no Meltra retraining.

Design rule (from the probe, thermal_reranking_probe_20261207.md):
the correction head is trained on MELTRA'S OWN PREDICTIONS, not on
truth. No true-320K RMSF in any feature. Features = the probe's
realistic (no-true320) set; target = TRUE signed Δrank (320K -> T)
per residue, recomputed from mdCATH true RMSF. The head corrects the
ranking: score = rank_frac(Meltra pred320) + predicted signed Δrank.

Generalisation of the probe's build_domain_features: the probe
hardcoded the target temp as 450K (index 4). This script takes t_idx
(0=320K base; 2=379K, 3=413K, 4=450K) so one head is trained per
target temp. Feature names follow the probe, except the two
target-temp features are renamed pred450 -> predT and
dom_mean_pred450 -> dom_mean_predT (same values at t_idx=4).

Modes:
  --mode validate   reproduce the probe's realistic downstream test on
                    test-529 (80/20 domain split, seed 0): expect
                    median Spearman vs true 450K ~0.6679 on the 106
                    held-out domains. Validates this pipeline before
                    the production run. No new files written except
                    the validate JSON.
  --mode production train signed-Δrank heads for T = 450/413/379K on
                    all 4,319 train domains (with an inner 500-domain
                    holdout for the overfitting check), save the heads,
                    and evaluate on test-529 (never trained on).

Inputs: train pred dump (scripts/93_dump_train_predictions.py),
test pred dump (script 71), extracted true RMSF, CATH map
(data/mdcath/cath_superfamily_map.json).
Outputs: results/full/deltarank_head_{450,413,379}.pkl (joblib),
results/full/deltarank_head_features.json,
results/full/deltaranking_head_20261207.json/.md (this report).
"""
import json
import math
import pathlib
import pickle
import sys
import time

import numpy as np
from scipy.stats import rankdata, spearmanr, wilcoxon

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "results" / "full"))
TEMPS = [320, 348, 379, 413, 450]
T_IDX = {450: 4, 413: 3, 379: 2}
TRUE320_FEATS = {"true320", "win_true320", "dom_mean_true320",
                 "dom_median_true320"}
OUT_DIR = ROOT / "results" / "full"

AA20 = "ACDEFGHIKLMNPQRSTVWY"
KD = {"A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5,
      "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9,
      "M": 1.9, "F": 2.8, "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9,
      "Y": -1.3, "V": 4.2, "X": 0.0}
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


def summ(a):
    a = np.asarray(a, dtype=float)
    ok = ~np.isnan(a)
    return {"n": int(ok.sum()), "median": round(float(np.median(a[ok])), 4),
            "mean": round(float(np.mean(a[ok])), 4)}


# ----------------------------------------------------------------------
# Feature builder: probe's build_domain_features, generalised to t_idx.
# Everything except the target-temp index is copied verbatim from
# thermal_reranking_probe.py (same PDB parsing, contacts, SS, windows).
# ----------------------------------------------------------------------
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


def build_domain_features_T(d, true, pred, seq, cath, t_idx):
    """Probe features generalised to target temp index t_idx.

    true/pred: (5, n) replica-mean true / Meltra pred RMSF (Angstrom).
    Base temp is always 320K (index 0); target is TEMPS[t_idx].
    Returns (X, feat_names, abs_drank_true, drank_true, pdb_ok).
    No true-target-temp info is used in any feature.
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
    ca_d = {}
    for k in (1, 2, 3):
        v = np.full(n, np.nan)
        if not np.isnan(ca).any() and n > k:
            v[:n - k] = np.diagonal(dmat, offset=k)
        ca_d[k] = v
    hb = np.full(n, np.nan)
    if not (np.isnan(O).any() or np.isnan(N).any()):
        d_on = np.sqrt(((O[:, None, :] - N[None, :, :]) ** 2).sum(axis=-1))
        d_no = np.sqrt(((N[:, None, :] - O[None, :, :]) ** 2).sum(axis=-1))
        far3 = sep >= 3
        hb = (((d_on < 3.5) & far3).sum(axis=1)
              + ((d_no < 3.5) & far3).sum(axis=1)).astype(float)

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
    rp0, rpT = _rank_frac(pred[0]), _rank_frac(pred[t_idx])
    drank_pred = rpT - rp0
    abs_drank_pred = np.abs(drank_pred)

    # --- targets (recomputed from raw) ---
    rt0, rtT = _rank_frac(true[0]), _rank_frac(true[t_idx])
    drank_true = rtT - rt0
    abs_drank_true = np.abs(drank_true)

    pos = np.arange(n) / max(n - 1, 1)
    dterm = np.minimum(np.arange(n), np.arange(n)[::-1]).astype(float)
    feats = {}
    feats["true320"] = true[0]
    feats["pred320"] = pred[0]
    feats["predT"] = pred[t_idx]
    feats["pred_delta"] = pred[t_idx] - pred[0]
    feats["pred_ratio"] = pred[t_idx] / np.maximum(pred[0], 1e-6)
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
    feats["dom_mean_predT"] = np.full(n, float(np.mean(pred[t_idx])))
    feats["dom_mean_pred_delta"] = np.full(n, float(np.mean(pred[t_idx] - pred[0])))
    for c in ("1", "2", "3", "4", "6"):
        feats[f"cath_{c}"] = np.full(n, 1.0 if cath == c else 0.0)
    feats["cath_unknown"] = np.full(n, 1.0 if cath not in ("1", "2", "3", "4", "6") else 0.0)
    for a in AA20:
        feats[f"aa_{a}"] = (aa_arr == a).astype(float)
    feats["aa_X"] = (aa_arr == "X").astype(float)

    names = sorted(feats.keys())
    X = np.column_stack([feats[k] for k in names])
    return X, names, abs_drank_true, drank_true, pdb_ok


def cath_class(domain, cath_map):
    """CATH class = first digit of superfamily; 'unknown' unless ok."""
    e = cath_map.get(domain) or {}
    if e.get("status") == "ok" and e.get("superfamily"):
        return str(e["superfamily"]).split(".")[0]
    return "unknown"


def load_split_features(domains, pred_dump_dir, t_idx, cath_map):
    """Build features + targets for a domain list at target temp t_idx.

    Returns dict with X, feat_names, y_abs, y_signed, dom_idx,
    true320/pred320/trueT/predT per-domain lists, pdb_ok count.
    """
    Xs, y_abs, y_signed, dom_idx = [], [], [], []
    true320_list, trueT_list, pred320_list, predT_list = [], [], [], []
    feat_names = None
    pdb_ok_count = 0
    per_dom_mean_abs = []
    t0 = time.time()
    for di, d in enumerate(domains):
        z = np.load(ROOT / "data" / "mdcath" / "extracted" / d / f"{d}_RMSF_allT.npz")
        assert list(z["temps"]) == TEMPS
        true = z["rmsf"].astype(np.float64).mean(axis=1)
        seq = str(z["seq"])
        p = np.load(pathlib.Path(pred_dump_dir) / f"{d}.npz")
        assert list(p["temps"]) == TEMPS
        pred = np.asarray(p["rmsf_at_temps"], dtype=np.float64)
        assert pred.shape == true.shape
        assert len(seq) == true.shape[1]
        X, names, a_dt, d_dt, ok = build_domain_features_T(
            d, true, pred, seq, cath_class(d, cath_map), t_idx)
        if feat_names is None:
            feat_names = names
        assert names == feat_names, f"feature mismatch at {d}"
        Xs.append(X)
        y_abs.append(a_dt)
        y_signed.append(d_dt)
        dom_idx.append(np.full(len(a_dt), di, dtype=int))
        pdb_ok_count += int(ok)
        per_dom_mean_abs.append(float(np.mean(a_dt)))
        true320_list.append(true[0])
        trueT_list.append(true[t_idx])
        pred320_list.append(pred[0])
        predT_list.append(pred[t_idx])
        if (di + 1) % 500 == 0:
            print(f"  features {di + 1}/{len(domains)} domains "
                  f"({time.time() - t0:.0f}s)", flush=True)
    out = {
        "X": np.vstack(Xs),
        "feat_names": feat_names,
        "y_abs": np.concatenate(y_abs),
        "y_signed": np.concatenate(y_signed),
        "dom_idx": np.concatenate(dom_idx),
        "domains": list(domains),
        "true320_list": true320_list,
        "trueT_list": trueT_list,
        "pred320_list": pred320_list,
        "predT_list": predT_list,
        "pdb_ok": pdb_ok_count,
        "median_per_domain_mean_abs_drank": float(np.median(per_dom_mean_abs)),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"  loaded {len(domains)} domains, {len(out['y_signed'])} residues, "
          f"{out['X'].shape[1]} features, pdb_ok={pdb_ok_count} "
          f"({out['elapsed_s']}s)", flush=True)
    return out


def downstream_eval(feat, pred_drank_per_residue, dom_idx_test, label):
    """Corrected-rank test on a domain set.

    score = rank_frac(pred320) + predicted signed Δrank, per domain;
    Spearman(score, trueT) vs baselines. pred_drank_per_residue is
    aligned with feat's residue order (same domains, same order).
    """
    domains = feat["domains"]
    rows = {"base_pred320_vs_trueT": [], "base_predT_vs_trueT": [],
            "oracle_true320_vs_trueT": [], "corrected_probe": []}
    offset = 0
    for di, d in enumerate(domains):
        n = len(feat["true320_list"][di])
        t320 = feat["true320_list"][di]
        tT = feat["trueT_list"][di]
        p320 = feat["pred320_list"][di]
        pT = feat["predT_list"][di]
        drank = pred_drank_per_residue[offset:offset + n]
        offset += n
        score = _rank_frac(p320) + drank
        rows["base_pred320_vs_trueT"].append(_spearman(p320, tT))
        rows["base_predT_vs_trueT"].append(_spearman(pT, tT))
        rows["oracle_true320_vs_trueT"].append(_spearman(t320, tT))
        rows["corrected_probe"].append(_spearman(score, tT))
    down = {k: summ(v) for k, v in rows.items()}
    base = np.array(rows["base_pred320_vs_trueT"])
    for k in ("corrected_probe", "base_predT_vs_trueT"):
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
    # paired gain of the correction vs Meltra's own predT
    diff = np.array(rows["corrected_probe"]) - np.array(rows["base_predT_vs_trueT"])
    ok = ~np.isnan(diff)
    w = wilcoxon(diff[ok]) if ok.sum() > 10 else None
    down["paired_gain_corrected_minus_predT"] = {
        "median": round(float(np.median(diff[ok])), 4),
        "mean": round(float(np.mean(diff[ok])), 4),
        "frac_positive": round(float(np.mean(diff[ok] > 0)), 4),
        "wilcoxon_p": _p_str(float(w.pvalue)) if w is not None else None,
        "n": int(ok.sum()),
    }
    print(f"[{label}] downstream: {json.dumps(down, indent=2)}", flush=True)
    return down


def make_head():
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(
        max_iter=500, learning_rate=0.1, max_leaf_nodes=31,
        min_samples_leaf=20, random_state=0)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="production",
                    choices=["validate", "production"])
    ap.add_argument("--train-dump",
                    default=str(ROOT / "results" / "full" / "model" / "train_pred_dump"))
    ap.add_argument("--test-dump",
                    default=str(ROOT / "results" / "full" / "model" / "test529_pred_dump"))
    args = ap.parse_args()

    from sklearn.metrics import r2_score
    from sklearn.model_selection import train_test_split

    cath_map = json.loads((ROOT / "data" / "mdcath" / "cath_superfamily_map.json").read_text())
    splits = json.loads((ROOT / "results" / "full" / "gate3_full" / "splits_clean.json").read_text())
    train_domains = sorted(splits["train"])
    test_domains = sorted(splits["test"])
    assert len(train_domains) == 4319 and len(test_domains) == 529

    # --- CATH sanity: map vs the probe's test-529 rows file ---
    rows_cath = {json.loads(l)["domain"]: json.loads(l)["cath_class"]
                 for l in open(ROOT / "results" / "full" / "model" / "cath_class_rows_test529.jsonl")}
    agree = sum(1 for d in test_domains
                if cath_class(d, cath_map) == str(rows_cath.get(d)))
    print(f"CATH map vs probe test529 rows: agree {agree}/{len(test_domains)}", flush=True)

    if args.mode == "validate":
        # Reproduce the probe's realistic downstream test on test-529:
        # 80/20 domain split seed 0, signed head, no true320 features.
        t_idx = T_IDX[450]
        feat = load_split_features(test_domains, args.test_dump, t_idx, cath_map)
        print("target check: median per-domain mean |Δrank| = "
              f"{feat['median_per_domain_mean_abs_drank']:.4f} (probe 0.2131)", flush=True)
        assert abs(feat["median_per_domain_mean_abs_drank"] - 0.2131) <= 0.001
        keep = [i for i, f in enumerate(feat["feat_names"]) if f not in TRUE320_FEATS]
        print(f"realistic features: {len(keep)}/{len(feat['feat_names'])} kept", flush=True)
        X, y = feat["X"], feat["y_signed"]
        dom_idx = feat["dom_idx"]
        domains = np.array(feat["domains"])
        tr_dom, te_dom = train_test_split(domains, test_size=0.2, random_state=0)
        tr_mask = np.isin(dom_idx, np.where(np.isin(domains, tr_dom))[0])
        te_mask = np.isin(dom_idx, np.where(np.isin(domains, te_dom))[0])
        m = make_head()
        m.fit(X[tr_mask][:, keep], y[tr_mask])
        pr_te = m.predict(X[te_mask][:, keep])
        pr_tr = m.predict(X[tr_mask][:, keep])
        res = {
            "mode": "validate",
            "target_temp": 450,
            "n_train_domains": int(len(tr_dom)), "n_test_domains": int(len(te_dom)),
            "signed_drank": {
                "r2_train": round(float(r2_score(y[tr_mask], pr_tr)), 4),
                "r2_test": round(float(r2_score(y[te_mask], pr_te)), 4),
                "spearman_train": round(_spearman(pr_tr, y[tr_mask]), 4),
                "spearman_test": round(_spearman(pr_te, y[te_mask]), 4),
            },
        }
        print("validate signed head:", json.dumps(res["signed_drank"], indent=2), flush=True)
        # downstream on the 106 held-out domains (probe: median 0.6679)
        te_feat = {k: feat[k] for k in
                   ("domains", "true320_list", "trueT_list", "pred320_list", "predT_list")}
        # restrict to held-out domains, preserving order
        te_idx = np.where(np.isin(domains, te_dom))[0]
        te_feat = {
            "domains": [domains[i] for i in te_idx],
            "true320_list": [feat["true320_list"][i] for i in te_idx],
            "trueT_list": [feat["trueT_list"][i] for i in te_idx],
            "pred320_list": [feat["pred320_list"][i] for i in te_idx],
            "predT_list": [feat["predT_list"][i] for i in te_idx],
        }
        res["downstream_heldout106"] = downstream_eval(te_feat, pr_te, None, "validate-450K")
        (OUT_DIR / "deltarank_head_validate_20261207.json").write_text(
            json.dumps(res, indent=2))
        print("wrote deltarank_head_validate_20261207.json", flush=True)
        print("VALIDATE EXPECTATION: downstream corrected median ~0.6679 "
              "(probe seed 0); signed R2 test ~0.2437, Spearman ~0.4591", flush=True)
        return 0

    # ---------------- production ----------------
    t_start = time.time()
    results = {"mode": "production", "temps": [450, 413, 379],
               "n_train_domains": 4319, "n_test_domains": 529}
    heads = {}
    for T in (450, 413, 379):
        t_idx = T_IDX[T]
        print(f"\n===== target {T}K (t_idx={t_idx}) =====", flush=True)
        print("loading TRAIN features ...", flush=True)
        tr = load_split_features(train_domains, args.train_dump, t_idx, cath_map)
        print("loading TEST features ...", flush=True)
        te = load_split_features(test_domains, args.test_dump, t_idx, cath_map)
        assert tr["feat_names"] == te["feat_names"]
        keep = [i for i, f in enumerate(tr["feat_names"]) if f not in TRUE320_FEATS]
        feat_names_kept = [tr["feat_names"][i] for i in keep]
        print(f"realistic features: {len(keep)}/{len(tr['feat_names'])} kept", flush=True)
        Xtr, ytr = tr["X"], tr["y_signed"]
        dom_tr = np.array(tr["domains"])
        dom_idx_tr = tr["dom_idx"]

        # --- inner validation: hold out 500 train domains (seed 0) ---
        inner_tr_dom, inner_va_dom = train_test_split(
            dom_tr, test_size=500, random_state=0)
        itr = np.where(np.isin(dom_tr, inner_tr_dom))[0]
        iva = np.where(np.isin(dom_tr, inner_va_dom))[0]
        mtr_mask = np.isin(dom_idx_tr, itr)
        mva_mask = np.isin(dom_idx_tr, iva)
        m_inner = make_head()
        m_inner.fit(Xtr[mtr_mask][:, keep], ytr[mtr_mask])
        pr_va = m_inner.predict(Xtr[mva_mask][:, keep])
        pr_tr = m_inner.predict(Xtr[mtr_mask][:, keep])
        inner = {
            "n_inner_train_domains": int(len(inner_tr_dom)),
            "n_inner_val_domains": int(len(inner_va_dom)),
            "n_inner_val_residues": int(mva_mask.sum()),
            "signed_drank": {
                "r2_train": round(float(r2_score(ytr[mtr_mask], pr_tr)), 4),
                "r2_val": round(float(r2_score(ytr[mva_mask], pr_va)), 4),
                "spearman_train": round(_spearman(pr_tr, ytr[mtr_mask]), 4),
                "spearman_val": round(_spearman(pr_va, ytr[mva_mask]), 4),
            },
        }
        print(f"[{T}K] inner-val signed head: {json.dumps(inner['signed_drank'])}", flush=True)

        # --- final head on ALL 4,319 train domains ---
        m_full = make_head()
        m_full.fit(Xtr[:, keep], ytr)
        heads[T] = (m_full, feat_names_kept)
        with open(OUT_DIR / f"deltarank_head_{T}.pkl", "wb") as fh:
            pickle.dump({"model": m_full, "features": feat_names_kept,
                         "target_temp": T, "base_temp": 320,
                         "n_train_domains": 4319,
                         "train_domains": train_domains}, fh)
        print(f"[{T}K] saved deltarank_head_{T}.pkl "
              f"(n_iter={m_full.n_iter_})", flush=True)

        # --- evaluate on test-529 (never trained on) ---
        Xte = te["X"]
        pr_te = m_full.predict(Xte[:, keep])
        down = downstream_eval(te, pr_te, None, f"production-{T}K")
        results[f"T{T}"] = {"inner_val": inner, "downstream_test529": down,
                            "median_per_domain_mean_abs_drank_train":
                                round(tr["median_per_domain_mean_abs_drank"], 4),
                            "median_per_domain_mean_abs_drank_test":
                                round(te["median_per_domain_mean_abs_drank"], 4)}
        # save per-temp test predictions for reuse
        np.savez_compressed(
            OUT_DIR / f"deltarank_head_{T}_test_pred.npz",
            domains=np.array(te["domains"]),
            pred_signed_drank=pr_te, dom_idx=te["dom_idx"])
        # free memory before the next temp
        del tr, te, Xtr, ytr, Xte, pr_te, m_inner, m_full

    # --- transfer test: 450K head correcting 379K/413K rankings ---
    print("\n===== transfer test: 450K head -> 379K/413K =====", flush=True)
    m450, feats450 = heads[450]
    transfer = {}
    for T in (413, 379):
        t_idx = T_IDX[T]
        te = load_split_features(test_domains, args.test_dump, t_idx, cath_map)
        keep450 = [te["feat_names"].index(f) for f in feats450]
        pr = m450.predict(te["X"][:, keep450])
        transfer[f"T{T}"] = downstream_eval(te, pr, None, f"transfer-450head-to-{T}K")
        del te, pr
    results["transfer_450head"] = transfer

    results["elapsed_s"] = round(time.time() - t_start, 1)
    (OUT_DIR / "deltarank_head_20261207.json").write_text(
        json.dumps(results, indent=2))
    (OUT_DIR / "deltarank_head_features.json").write_text(json.dumps(
        {"features_realistic": heads[450][1],
         "dropped_true320": sorted(TRUE320_FEATS),
         "n_features_total": 71, "n_features_realistic": len(heads[450][1]),
         "feature_name_map": {"predT": "pred450 in the probe (t_idx=4)",
                              "dom_mean_predT": "dom_mean_pred450 in the probe"}},
        indent=2))
    print(f"\nproduction done ({results['elapsed_s']}s); "
          "wrote deltarank_head_20261207.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
