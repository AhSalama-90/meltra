#!/usr/bin/env python3
"""Thermal re-ranking diagnostic for Meltra (test-529, CPU-only, analysis-only).

Question: WHY does frozen Meltra capture only 0-7% of the true temperature
headroom? Is the re-ranking signal learnable from what the model sees?

Sources (read-only, no files modified):
  - TRUE MD RMSF: data/mdcath/extracted/<d>/<d>_RMSF_allT.npz
    rmsf (5 temps, 5 replicas, n); true RMSF(T) = replica-mean over axis 1.
  - MELTRA pred: results/full/model/test529_pred_dump/<d>.npz,
    rmsf_at_temps (5, n), Angstrom.
  - SEQ: same true npz, 'seq' string (X = unknown).
  - CATH class: results/full/model/cath_class_rows_test529.jsonl.
  - STRUCTURE (SS/burial proxies): data/mdcath/extracted/<d>/<d>.pdb,
    N/CA/C/O parsed with numpy; phi/psi classification + CA-contact burial.
    (mkdssp takes ~10 s/file -> 529 files too slow; backbone-derived
    phi/psi + burial are the model-visible proxies.)
  - SPLIT: results/full/gate3_full/splits_clean.json, test n=529.

Part 1: per-domain Spearman meltra320-vs-meltra450 (is T ignored for
  ranking?), true320-vs-true450 (oracle headroom), meltra450-vs-true450
  (TEST B re-check), meltra320-vs-true320 (reference). Headroom capture
  per domain at 379/413/450K: (rho_mT_tT - rho_m320_tT)/(rho_t320_tT -
  rho_m320_tT) where denominator > 0. Split-half noise floor for the true
  rank change (replica halves at the SAME T).
Part 2: per-residue |rank change| true 320->450 (fraction of n), pooled
  over all test residues. Correlate with baseline RMSF (true + pred),
  residue type, normalized position, termini distance, phi/psi SS class,
  CA-contact burial. Per-domain: re-ranking magnitude vs length, CATH
  class, Meltra's own re-ranking magnitude; does Meltra re-rank the RIGHT
  residues (Spearman of |drank| vectors, signed drank vectors)?
Part 3: H1 (loss problem: signal visible) vs H2 (input problem: signal
  invisible) verdict.

Aggregation: median (primary) AND mean, both labelled. n stated for every
number. p-values floored (never printed as 0.0).
"""
import json
import math
import pathlib

import numpy as np
from scipy.stats import rankdata, spearmanr

ROOT = pathlib.Path(__file__).resolve().parents[2]
TEMPS = [320, 348, 379, 413, 450]
OUT_JSON = ROOT / "results" / "full" / "thermal_reranking_diagnostic_20261207.json"


def _spearman(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(spearmanr(x, y).statistic)


def _p_str(p):
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return None
    if p <= 0:
        return "<1e-300"
    return f"{p:.3g}"


def _spearman_p(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if np.std(x) == 0 or np.std(y) == 0 or len(x) < 3:
        return float("nan"), None
    r = spearmanr(x, y)
    return float(r.statistic), _p_str(float(r.pvalue))


def _rank_frac(x):
    """Rank as fraction of n (0..1), average ties."""
    return rankdata(x) / len(x)


def summ(a):
    a = np.asarray(a, dtype=float)
    ok = ~np.isnan(a)
    return {
        "n": int(ok.sum()),
        "n_nan": int((~ok).sum()),
        "median": round(float(np.median(a[ok])), 4) if ok.any() else None,
        "mean": round(float(np.mean(a[ok])), 4) if ok.any() else None,
        "q25": round(float(np.percentile(a[ok], 25)), 4) if ok.any() else None,
        "q75": round(float(np.percentile(a[ok], 75)), 4) if ok.any() else None,
    }


def parse_backbone(pdb_path):
    """Return (ca_xyz (n,3), phi (n,), psi (n,)) or (None, None, None).

    Parses N/CA/C in file order; assumes file order == sequence order.
    phi/psi in degrees; NaN at termini / missing atoms.
    """
    coords = {}  # (res_idx, atom) -> xyz
    res_order = []
    try:
        with open(pdb_path) as fh:
            for line in fh:
                if not line.startswith("ATOM"):
                    continue
                aname = line[12:16].strip()
                if aname not in ("N", "CA", "C", "O"):
                    continue
                resseq = line[22:26].strip()
                key = (resseq, line[26].strip())
                if key not in coords:
                    coords[key] = {}
                    res_order.append(key)
                if aname not in coords[key]:
                    try:
                        coords[key][aname] = (
                            float(line[30:38]), float(line[38:46]), float(line[46:54]))
                    except ValueError:
                        pass
    except OSError:
        return None, None, None
    n = len(res_order)
    if n == 0:
        return None, None, None
    ca = np.full((n, 3), np.nan)
    N = np.full((n, 3), np.nan)
    C = np.full((n, 3), np.nan)
    for i, key in enumerate(res_order):
        d = coords[key]
        if "CA" in d:
            ca[i] = d["CA"]
        if "N" in d:
            N[i] = d["N"]
        if "C" in d:
            C[i] = d["C"]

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
    return ca, phi, psi


def ss_class(phi, psi):
    """Crude backbone SS: H = helix-like, E = sheet-like, L = loop/other."""
    out = np.full(len(phi), "L", dtype=object)
    h = (phi > -100) & (phi < -30) & (psi > -70) & (psi < -10)
    e = (phi > -180) & (phi < -80) & ((psi > 80) | (psi < -120))
    out[h] = "H"
    out[e] = "E"
    return out


def burial(ca):
    """CA neighbours within 10 A, excluding |i-j|<=2 (packing proxy)."""
    n = len(ca)
    if n == 0 or np.isnan(ca).any():
        return np.full(n, np.nan)
    d = np.sqrt(((ca[:, None, :] - ca[None, :, :]) ** 2).sum(axis=-1))
    mask = np.abs(np.arange(n)[:, None] - np.arange(n)[None, :]) > 2
    return ((d < 10.0) & mask).sum(axis=1).astype(float)


def main():
    splits = json.loads((ROOT / "results" / "full" / "gate3_full" / "splits_clean.json").read_text())
    test = splits["test"]
    assert len(test) == 529
    cath = {json.loads(l)["domain"]: json.loads(l)["cath_class"]
            for l in open(ROOT / "results" / "full" / "model" / "cath_class_rows_test529.jsonl")}

    n_dom = len(test)
    # per-domain arrays
    rho_m_self = np.full(n_dom, np.nan)      # pred320 vs pred450
    rho_t_self = np.full(n_dom, np.nan)      # true320 vs true450 (oracle)
    rho_m450_t450 = np.full(n_dom, np.nan)   # TEST B
    rho_m320_t450 = np.full(n_dom, np.nan)
    rho_m320_t320 = np.full(n_dom, np.nan)
    rho_m379_t379 = np.full(n_dom, np.nan)
    rho_m320_t379 = np.full(n_dom, np.nan)
    rho_t320_t379 = np.full(n_dom, np.nan)
    rho_m413_t413 = np.full(n_dom, np.nan)
    rho_m320_t413 = np.full(n_dom, np.nan)
    rho_t320_t413 = np.full(n_dom, np.nan)
    # split-half noise floor (same-T rank stability of replica halves)
    sh_450 = np.full(n_dom, np.nan)
    sh_320 = np.full(n_dom, np.nan)
    sh_drank_450 = np.full(n_dom, np.nan)   # median |drank| between halves at 450K
    sh_drank_320 = np.full(n_dom, np.nan)
    # per-domain rank-change alignment
    align_abs = np.full(n_dom, np.nan)      # Spearman(|drank_pred|, |drank_true|)
    align_signed = np.full(n_dom, np.nan)   # Spearman(drank_pred, drank_true)
    mean_abs_drank_true = np.full(n_dom, np.nan)
    mean_abs_drank_pred = np.full(n_dom, np.nan)
    lengths = np.zeros(n_dom, dtype=int)
    mean_true320 = np.full(n_dom, np.nan)
    cath_list = []
    pdb_ok = np.zeros(n_dom, dtype=bool)

    # pooled per-residue collectors
    pool = {k: [] for k in (
        "abs_drank_true", "drank_true", "abs_drank_pred", "drank_pred",
        "true320", "pred320", "aa", "norm_pos", "dist_term", "ss", "burial",
        "length", "domain_idx")}

    for di, d in enumerate(test):
        tp = ROOT / "data" / "mdcath" / "extracted" / d / f"{d}_RMSF_allT.npz"
        pp = ROOT / "results" / "full" / "model" / "test529_pred_dump" / f"{d}.npz"
        z = np.load(tp)
        assert list(z["temps"]) == TEMPS
        raw = z["rmsf"].astype(np.float64)          # (5 temps, 5 reps, n)
        true = raw.mean(axis=1)                     # (5, n) replica-mean
        seq = str(z["seq"])
        p = np.load(pp)
        assert list(p["temps"]) == TEMPS
        pred = np.asarray(p["rmsf_at_temps"], dtype=np.float64)
        assert pred.shape == true.shape
        n = true.shape[1]
        lengths[di] = n
        cath_list.append(cath.get(d))
        mean_true320[di] = float(np.mean(true[0]))

        rho_m_self[di] = _spearman(pred[0], pred[4])
        rho_t_self[di] = _spearman(true[0], true[4])
        rho_m450_t450[di] = _spearman(pred[4], true[4])
        rho_m320_t450[di] = _spearman(pred[0], true[4])
        rho_m320_t320[di] = _spearman(pred[0], true[0])
        rho_m379_t379[di] = _spearman(pred[2], true[2])
        rho_m320_t379[di] = _spearman(pred[0], true[2])
        rho_t320_t379[di] = _spearman(true[0], true[2])
        rho_m413_t413[di] = _spearman(pred[3], true[3])
        rho_m320_t413[di] = _spearman(pred[0], true[3])
        rho_t320_t413[di] = _spearman(true[0], true[3])

        # split-half noise: replica halves at same T
        hA450 = raw[4, 0:2].mean(axis=0)
        hB450 = raw[4, 2:5].mean(axis=0)
        hA320 = raw[0, 0:2].mean(axis=0)
        hB320 = raw[0, 2:5].mean(axis=0)
        sh_450[di] = _spearman(hA450, hB450)
        sh_320[di] = _spearman(hA320, hB320)
        sh_drank_450[di] = float(np.median(np.abs(_rank_frac(hB450) - _rank_frac(hA450))))
        sh_drank_320[di] = float(np.median(np.abs(_rank_frac(hB320) - _rank_frac(hA320))))

        # rank changes 320 -> 450 (fraction of n)
        rt0, rt4 = _rank_frac(true[0]), _rank_frac(true[4])
        rp0, rp4 = _rank_frac(pred[0]), _rank_frac(pred[4])
        drank_true = rt4 - rt0
        drank_pred = rp4 - rp0
        abs_dt = np.abs(drank_true)
        abs_dp = np.abs(drank_pred)
        align_abs[di] = _spearman(abs_dp, abs_dt)
        align_signed[di] = _spearman(drank_pred, drank_true)
        mean_abs_drank_true[di] = float(np.mean(abs_dt))
        mean_abs_drank_pred[di] = float(np.mean(abs_dp))

        # backbone features from PDB
        ca, phi, psi = parse_backbone(ROOT / "data" / "mdcath" / "extracted" / d / f"{d}.pdb")
        if ca is not None and len(ca) == n and not np.isnan(ca).all():
            pdb_ok[di] = True
            ss = ss_class(phi, psi)
            bur = burial(ca)
        else:
            ss = np.full(n, "?", dtype=object)
            bur = np.full(n, np.nan)

        assert len(seq) == n, f"{d}: seq len {len(seq)} != n {n}"
        pos = np.arange(n) / max(n - 1, 1)
        dterm = np.minimum(np.arange(n), np.arange(n)[::-1]).astype(float)
        pool["abs_drank_true"].append(abs_dt)
        pool["drank_true"].append(drank_true)
        pool["abs_drank_pred"].append(abs_dp)
        pool["drank_pred"].append(drank_pred)
        pool["true320"].append(true[0])
        pool["pred320"].append(pred[0])
        pool["aa"].append(np.array(list(seq), dtype=object))
        pool["norm_pos"].append(pos)
        pool["dist_term"].append(dterm)
        pool["ss"].append(ss)
        pool["burial"].append(bur)
        pool["length"].append(np.full(n, n, dtype=float))
        pool["domain_idx"].append(np.full(n, di, dtype=int))

    for k in pool:
        pool[k] = np.concatenate(pool[k])
    n_res = len(pool["abs_drank_true"])

    # ---- headroom capture ----
    def capture(rho_mT, rho_m320, rho_t320):
        den = rho_t320 - rho_m320
        ok = den > 0.02  # require real headroom to divide by
        cap = np.full(n_dom, np.nan)
        cap[ok] = (rho_mT[ok] - rho_m320[ok]) / den[ok]
        return cap, int(ok.sum())

    cap379, n379 = capture(rho_m379_t379, rho_m320_t379, rho_t320_t379)
    cap413, n413 = capture(rho_m413_t413, rho_m320_t413, rho_t320_t413)
    cap450, n450 = capture(rho_m450_t450, rho_m320_t450, rho_t_self)

    # ---- pooled correlations ----
    def pooled_spearman(x, y, mask=None):
        if mask is not None:
            x, y = x[mask], y[mask]
        ok = ~(np.isnan(x) | np.isnan(y))
        r, p = _spearman_p(x[ok], y[ok])
        return {"rho": round(r, 4) if not math.isnan(r) else None,
                "p": p, "n": int(ok.sum())}

    abs_dt = pool["abs_drank_true"]
    res = {
        "n_domains": n_dom,
        "n_residues_total": int(n_res),
        "n_residues_median_per_domain": int(np.median(lengths)),
        "pdb_backbone_ok": int(pdb_ok.sum()),
        "part1_per_domain": {
            "meltra_self_spearman_320_vs_450": summ(rho_m_self),
            "true_self_spearman_320_vs_450_oracle": summ(rho_t_self),
            "meltra450_vs_true450_TESTB": summ(rho_m450_t450),
            "meltra320_vs_true450": summ(rho_m320_t450),
            "meltra320_vs_true320_reference": summ(rho_m320_t320),
            "meltra_self_379": None,
            "true_self_379": None,
        },
        "headroom_capture": {
            "379K": {**summ(cap379), "n_denom_gt_0.02": n379,
                     "frac_positive": round(float(np.mean(cap379[~np.isnan(cap379)] > 0)), 4)},
            "413K": {**summ(cap413), "n_denom_gt_0.02": n413,
                     "frac_positive": round(float(np.mean(cap413[~np.isnan(cap413)] > 0)), 4)},
            "450K": {**summ(cap450), "n_denom_gt_0.02": n450,
                     "frac_positive": round(float(np.mean(cap450[~np.isnan(cap450)] > 0)), 4)},
        },
        "split_half_noise_floor": {
            "spearman_halves_450K": summ(sh_450),
            "spearman_halves_320K": summ(sh_320),
            "median_abs_drank_between_halves_450K": summ(sh_drank_450),
            "median_abs_drank_between_halves_320K": summ(sh_drank_320),
            "median_abs_drank_true_320_to_450": summ(mean_abs_drank_true),
            "median_abs_drank_pred_320_to_450": summ(mean_abs_drank_pred),
        },
        "rank_change_alignment": {
            "spearman_abs_drank_pred_vs_true_per_domain": summ(align_abs),
            "spearman_signed_drank_pred_vs_true_per_domain": summ(align_signed),
            "frac_domains_align_signed_positive": round(float(np.mean(align_signed[~np.isnan(align_signed)] > 0)), 4),
        },
        "part2_pooled_per_residue": {
            "abs_drank_true_vs_true320_baseline": pooled_spearman(abs_dt, pool["true320"]),
            "abs_drank_true_vs_pred320_baseline": pooled_spearman(abs_dt, pool["pred320"]),
            "signed_drank_true_vs_true320_baseline": pooled_spearman(pool["drank_true"], pool["true320"]),
            "abs_drank_true_vs_burial_CA10": pooled_spearman(abs_dt, pool["burial"]),
            "abs_drank_true_vs_norm_position": pooled_spearman(abs_dt, pool["norm_pos"]),
            "abs_drank_true_vs_dist_to_terminus": pooled_spearman(abs_dt, pool["dist_term"]),
            "abs_drank_true_vs_domain_length": pooled_spearman(abs_dt, pool["length"]),
        },
        "part2_per_domain": {
            "rerank_magnitude_true_vs_pred": _spearman_p(1 - rho_t_self, 1 - rho_m_self),
            "rerank_magnitude_true_vs_length": _spearman_p(1 - rho_t_self, lengths.astype(float)),
            "rerank_magnitude_true_vs_mean_baseline": _spearman_p(1 - rho_t_self, mean_true320),
            "rerank_magnitude_pred_vs_length": _spearman_p(1 - rho_m_self, lengths.astype(float)),
        },
    }
    # unpack per-domain spearman tuples into dicts
    for k, (r, p) in list(res["part2_per_domain"].items()):
        res["part2_per_domain"][k] = {"rho": round(r, 4) if not math.isnan(r) else None,
                                      "p": p, "n": n_dom}

    # per-AA mean |drank|
    aa_rows = []
    for aa in sorted(set(pool["aa"].tolist())):
        m = pool["aa"] == aa
        aa_rows.append({"aa": aa, "n": int(m.sum()),
                        "mean_abs_drank_true": round(float(np.mean(abs_dt[m])), 4),
                        "median_abs_drank_true": round(float(np.median(abs_dt[m])), 4),
                        "mean_true320_A": round(float(np.mean(pool["true320"][m])), 4)})
    res["per_residue_type"] = aa_rows
    # top-decile enrichment
    thr = np.percentile(abs_dt, 90)
    top = abs_dt >= thr
    res["top_decile_abs_drank"] = {
        "threshold_frac_of_n": round(float(thr), 4),
        "n_top": int(top.sum()),
        "frac_Gly_Pro_in_top": round(float(np.mean(np.isin(pool["aa"][top], ["G", "P"]))), 4),
        "frac_Gly_Pro_background": round(float(np.mean(np.isin(pool["aa"], ["G", "P"]))), 4),
        "frac_Gly_in_top": round(float(np.mean(pool["aa"][top] == "G")), 4),
        "frac_Gly_background": round(float(np.mean(pool["aa"] == "G")), 4),
        "frac_Pro_in_top": round(float(np.mean(pool["aa"][top] == "P")), 4),
        "frac_Pro_background": round(float(np.mean(pool["aa"] == "P")), 4),
        "mean_true320_in_top_A": round(float(np.mean(pool["true320"][top])), 4),
        "mean_true320_background_A": round(float(np.mean(pool["true320"])), 4),
    }
    # position bins
    pos_rows = []
    for lo, hi, label in [(0.0, 0.1, "N-term 0-0.1"), (0.1, 0.5, "0.1-0.5"),
                          (0.5, 0.9, "0.5-0.9"), (0.9, 1.01, "C-term 0.9-1.0")]:
        m = (pool["norm_pos"] >= lo) & (pool["norm_pos"] < hi)
        pos_rows.append({"bin": label, "n": int(m.sum()),
                         "mean_abs_drank_true": round(float(np.mean(abs_dt[m])), 4)})
    res["per_position_bin"] = pos_rows
    # SS classes
    ss_rows = []
    for s in ["H", "E", "L", "?"]:
        m = pool["ss"] == s
        if m.sum() == 0:
            continue
        ss_rows.append({"ss": s, "n": int(m.sum()),
                        "mean_abs_drank_true": round(float(np.mean(abs_dt[m])), 4),
                        "median_abs_drank_true": round(float(np.median(abs_dt[m])), 4),
                        "mean_true320_A": round(float(np.mean(pool["true320"][m])), 4)})
    res["per_ss_class"] = ss_rows
    # CATH class per-domain re-ranking magnitude
    cath_rows = []
    for c in sorted(set(cath_list)):
        idx = np.array([i for i, cc in enumerate(cath_list) if cc == c])
        cath_rows.append({"cath_class": c, "n_domains": int(len(idx)),
                          "median_true_rerank_1_minus_rho": round(float(np.median(1 - rho_t_self[idx])), 4),
                          "median_pred_rerank_1_minus_rho": round(float(np.median(1 - rho_m_self[idx])), 4),
                          "median_oracle_rho": round(float(np.median(rho_t_self[idx])), 4)})
    res["per_cath_class"] = cath_rows
    # residual after baseline: bin true320 into deciles, subtract bin median of abs_drank, then AA/SS means of residual
    base = pool["true320"]
    dec = np.clip((rankdata(base) / len(base) * 10).astype(int), 0, 9)
    resid = abs_dt.copy()
    for b in range(10):
        m = dec == b
        resid[m] = abs_dt[m] - np.median(abs_dt[m])
    res["residual_after_baseline_decile"] = {
        "method": "per-residue abs_drank minus median abs_drank of its true320 decile (pooled)",
        "per_aa_mean_residual": [
            {"aa": aa, "n": int((pool["aa"] == aa).sum()),
             "mean_residual": round(float(np.mean(resid[pool["aa"] == aa])), 4)}
            for aa in sorted(set(pool["aa"].tolist()))],
        "per_ss_mean_residual": [
            {"ss": s, "n": int((pool["ss"] == s).sum()),
             "mean_residual": round(float(np.mean(resid[pool["ss"] == s])), 4)}
            for s in ["H", "E", "L"] if (pool["ss"] == s).sum() > 0],
        "residual_sd": round(float(np.std(resid)), 4),
        "abs_drank_sd": round(float(np.std(abs_dt)), 4),
    }
    # second pass: manual ranks for the three headline medians at 450K
    def _rankdata_manual(x):
        order = np.argsort(x, kind="mergesort")
        ranks = np.empty(len(x), dtype=float)
        ranks[order] = np.arange(len(x), dtype=float)
        sx = np.asarray(x)[order]
        i = 0
        while i < len(x):
            j = i
            while j + 1 < len(x) and sx[j + 1] == sx[i]:
                j += 1
            if j > i:
                ranks[order[i:j + 1]] = (i + j) / 2.0
            i = j + 1
        return ranks

    def _spearman_manual(x, y):
        rx, ry = _rankdata_manual(x), _rankdata_manual(y)
        if np.std(rx) == 0 or np.std(ry) == 0:
            return float("nan")
        return float(np.corrcoef(rx, ry)[0, 1])

    sp2 = {"meltra_self_450": [], "true_self_450": [], "meltra450_true450": []}
    for d in test:
        z = np.load(ROOT / "data" / "mdcath" / "extracted" / d / f"{d}_RMSF_allT.npz")
        true = z["rmsf"].astype(np.float64).mean(axis=1)
        pred = np.asarray(np.load(ROOT / "results" / "full" / "model" / "test529_pred_dump" / f"{d}.npz")["rmsf_at_temps"], dtype=np.float64)
        sp2["meltra_self_450"].append(_spearman_manual(pred[0], pred[4]))
        sp2["true_self_450"].append(_spearman_manual(true[0], true[4]))
        sp2["meltra450_true450"].append(_spearman_manual(pred[4], true[4]))
    res["second_pass_manual_ranks"] = {
        k: {"median": round(float(np.nanmedian(v)), 4), "mean": round(float(np.nanmean(v)), 4)}
        for k, v in sp2.items()}
    res["second_pass_agreement"] = {
        "meltra_self_450": abs(res["second_pass_manual_ranks"]["meltra_self_450"]["median"]
                               - res["part1_per_domain"]["meltra_self_spearman_320_vs_450"]["median"]) <= 0.001,
        "true_self_450": abs(res["second_pass_manual_ranks"]["true_self_450"]["median"]
                             - res["part1_per_domain"]["true_self_spearman_320_vs_450_oracle"]["median"]) <= 0.001,
        "meltra450_true450": abs(res["second_pass_manual_ranks"]["meltra450_true450"]["median"]
                                 - res["part1_per_domain"]["meltra450_vs_true450_TESTB"]["median"]) <= 0.001,
    }
    assert all(res["second_pass_agreement"].values()), res["second_pass_agreement"]

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
