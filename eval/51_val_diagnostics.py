#!/usr/bin/env python3
"""Val diagnostics on a trained checkpoint (best_val.pt) -- VAL ONLY.

Five diagnostics on the val split (533 domains, from
results/full/gate3_full/splits_clean.json). NEVER touches test or
Meltome. CPU-only. The forward pass and data loading are copied
verbatim from scripts/24's evaluate() and src/idea3/data.py -- the
model runs ONCE per domain and the curve gives RMSF at all 5 temps.

  1. Global Pearson r and per-protein Pearson r of predicted vs true
     RMSF, per temperature. True RMSF = replica-mean (the evaluation
     basis, same as evaluate()). The DynaMode 0.844 bar is printed
     as a REFERENCE ONLY (their split, Pearson) -- this is NOT a
     same-split comparison and no claim is made from it.
  2. Delta-RMSF(T) Spearman: per domain, Spearman between predicted
     and true RMSF(T)-RMSF(320K), per temp (median over domains);
     persistence is 0 there by construction. Within-protein
     Tm50-order Spearman: predicted per-residue Tm50 (curve head)
     vs the empirical per-residue Tm50 -- the 50%-rise temperature
     of the replica-mean RMSF(T) curve, linearly interpolated
     between the 5 measured temps (the pre-registered Meltome
     aggregation definition); median over domains with a real
     transition (domain-mean RMSF rise 320K->450K >= 1.0 A and
     >= 20 residues with a defined empirical Tm50).
  3. Tm50 and w quantiles (p5/p25/p50/p75/p95) over all val
     residues, plus fractions with Tm50 < 305 K and > 465 K
     (checks whether tm50_saturation = 0.0 hides shrinkage to the
     middle of the [300,470] K range).
  4. Replica-spread calibration: pooled Pearson + Spearman, per
     temp, of the model's predicted per-replica spread against (a)
     the true replica std (rmsf_std) and (b) |predicted - true|
     RMSF (does the spread predict the error magnitude?).
  5. Predicted sigma anisotropy (lambda1/lambda3, median per temp)
     vs label anisotropy from sigma_core cov_pooled. Under the
     frame bug the model was forced toward near-isotropic
     predictions (rotation-average of the log-Frobenius loss), so
     the predicted anisotropy is expected to collapse near 1.0
     while the labels stay ~2-3.4 -- this diagnostic measures that
     collapse directly (Trap 1 check, 2026-12-01).

Usage (from the meltra root, after downloading best_val.pt):
    ~/workspace/tools/esm-venv/bin/python scripts/51_val_diagnostics.py \
        --ckpt /path/to/best_val.pt
    # subset (smoke): --n-domains 20
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from idea3.data import load_domain  # noqa: E402
from idea3.model import TEMPS, Meltra  # noqa: E402

SPLITS = ROOT / "results" / "full" / "gate3_full" / "splits_clean.json"
# DynaMode RMSF(T) Pearson r = 0.844 (mdCATH, THEIR split). Reference
# only -- never a same-split claim.
DYNAMODE_R = 0.844
TEMPS_ARR = np.array(TEMPS, dtype=float)


def _pearson(x, y):
    """Pearson r or nan when undefined (constant input / too few)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 3 or np.std(x) == 0.0 or np.std(y) == 0.0:
        return float("nan")
    try:
        return float(pearsonr(x, y).statistic)
    except Exception:  # noqa: BLE001 - constant input etc.
        return float("nan")


def _spearman(x, y):
    """Spearman rho or nan when undefined."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 3 or np.std(x) == 0.0 or np.std(y) == 0.0:
        return float("nan")
    try:
        return float(spearmanr(x, y).statistic)
    except Exception:  # noqa: BLE001 - constant input etc.
        return float("nan")


def empirical_tm50(rmsf_mean):
    """Per-residue empirical Tm50: 50%-rise temperature of the
    replica-mean RMSF(T) curve, linearly interpolated between the 5
    measured temps. rmsf_mean: (5, n) Angstrom. Returns (n,) with
    nan where undefined (rise < 0.5 A, or the curve never reaches
    its midpoint). This is the empirical analogue of the curve
    head's Tm50 (the sigmoid midpoint)."""
    rise = rmsf_mean[-1] - rmsf_mean[0]
    mid = 0.5 * (rmsf_mean[0] + rmsf_mean[-1])
    out = np.full(rmsf_mean.shape[1], np.nan)
    for i in range(rmsf_mean.shape[1]):
        if rise[i] < 0.5:
            continue
        y = rmsf_mean[:, i]
        k = int(np.argmax(y >= mid[i]))
        if y[k] < mid[i] or k == 0:
            continue
        if y[k] == y[k - 1]:
            out[i] = TEMPS_ARR[k]
        else:
            out[i] = TEMPS_ARR[k - 1] + (mid[i] - y[k - 1]) / (
                y[k] - y[k - 1]) * (TEMPS_ARR[k] - TEMPS_ARR[k - 1])
    return out


def anisotropy(cov):
    """lambda_max / lambda_min per residue. cov: (..., 3, 3) nm^2.
    Eigenvalues ascending from eigh; floor the denominator."""
    w = np.linalg.eigvalsh(0.5 * (cov + np.swapaxes(cov, -1, -2)))
    return w[..., 2] / np.maximum(w[..., 0], 1e-9)


@torch.no_grad()
def collect(model, domains):
    """One forward pass per domain (exactly as scripts/24 evaluate()).
    Returns a list of per-domain dicts of numpy arrays."""
    rows = []
    for di, domain in enumerate(domains):
        if di and di % 50 == 0:
            print(f"  {di}/{len(domains)} domains", flush=True)
        data = load_domain(domain)
        if data is None:
            print(f"  {domain}: no data, skipped", flush=True)
            continue
        out = model(data["seq_idx"], data["R"], data["t"])
        rows.append({
            "domain": domain,
            "n": int(data["n"]),
            "pred": out["rmsf_at_temps"].cpu().numpy().astype(np.float64),
            "true": data["rmsf_mean"].cpu().numpy().astype(np.float64),
            "true_std": data["rmsf_std"].cpu().numpy().astype(np.float64),
            "spread": out["spread"].cpu().numpy().astype(np.float64),
            "tm50": out["curve"]["tm50"].cpu().numpy().astype(np.float64),
            "w": out["curve"]["w"].cpu().numpy().astype(np.float64),
            "aniso_pred": anisotropy(
                out["sigma"].cpu().numpy().astype(np.float64)),
            "aniso_label": (anisotropy(
                data["cov_pooled"].cpu().numpy().astype(np.float64))
                if "cov_pooled" in data else None),
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True,
                    help="path to best_val.pt "
                    "({state_dict, epoch, val_metrics})")
    ap.add_argument("--n-domains", type=int, default=533,
                    help="val domains to use, first N of the clean "
                    "val list (default: all 533)")
    ap.add_argument("--min-domain-rise", type=float, default=1.0,
                    help="domain-mean RMSF rise 320K->450K (A) for a "
                    "domain to count as a real transition in the "
                    "Tm50-order diagnostic (default 1.0)")
    ap.add_argument("--out", default="",
                    help="output JSON (default "
                    "results/full/val_diagnostics.json)")
    args = ap.parse_args()

    splits = json.loads(pathlib.Path(SPLITS).read_text())
    val = splits["val"]
    assert len(val) == 533, f"clean val list is {len(val)}, not 533"
    domains = val[:args.n_domains]
    print(f"val domains: {len(domains)} (of clean 533)", flush=True)

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    cargs = ckpt.get("args", {}) or {}
    model = Meltra(hidden=int(cargs.get("hidden", 288)),
                   n_layers=int(cargs.get("layers", 8)))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    print(f"checkpoint: {args.ckpt} (epoch {ckpt.get('epoch')}, "
          f"stored val_metrics {ckpt.get('val_metrics')})", flush=True)

    t0 = time.time()
    rows = collect(model, domains)
    print(f"collected {len(rows)} domains in {time.time() - t0:.0f}s",
          flush=True)
    if not rows:
        raise SystemExit("no domains collected")

    n_res = int(sum(r["n"] for r in rows))

    # ---- 1. Pearson r, global (pooled) and per-protein ----
    pearson_global, pearson_protein = {}, {}
    for ti, temp in enumerate(TEMPS):
        pred_all = np.concatenate([r["pred"][ti] for r in rows])
        true_all = np.concatenate([r["true"][ti] for r in rows])
        pearson_global[temp] = {
            "r": round(_pearson(pred_all, true_all), 4),
            "n_pairs": int(pred_all.size)}
        per_prot = [_pearson(r["pred"][ti], r["true"][ti]) for r in rows]
        per_prot = [v for v in per_prot if np.isfinite(v)]
        pearson_protein[temp] = {
            "mean": round(float(np.mean(per_prot)), 4),
            "median": round(float(np.median(per_prot)), 4),
            "n_domains": len(per_prot)}

    # ---- 2. Delta-RMSF(T) Spearman + Tm50-order Spearman ----
    drmsf, tm50_order = {}, {}
    n_tm50_domains = 0
    for ti, temp in enumerate(TEMPS):
        if ti == 0:
            continue
        per_dom = []
        for r in rows:
            per_dom.append(_spearman(r["pred"][ti] - r["pred"][0],
                                     r["true"][ti] - r["true"][0]))
        per_dom = [v for v in per_dom if np.isfinite(v)]
        drmsf[temp] = {
            "median": round(float(np.median(per_dom)), 4),
            "mean": round(float(np.mean(per_dom)), 4),
            "n_domains": len(per_dom)}
    order_rhos = []
    for r in rows:
        rise_dom = float(np.mean(r["true"][-1] - r["true"][0]))
        if rise_dom < args.min_domain_rise:
            continue
        t_true = empirical_tm50(r["true"])
        ok = np.isfinite(t_true)
        if int(ok.sum()) < 20:
            continue
        rho = _spearman(r["tm50"][ok], t_true[ok])
        if np.isfinite(rho):
            order_rhos.append(rho)
            n_tm50_domains += 1
    tm50_order = {
        "median": (round(float(np.median(order_rhos)), 4)
                   if order_rhos else None),
        "mean": (round(float(np.mean(order_rhos)), 4)
                 if order_rhos else None),
        "n_domains": n_tm50_domains,
        "min_domain_rise_A": args.min_domain_rise,
        "min_residues_per_domain": 20,
        "rule": "median over domains with domain-mean RMSF rise "
                ">= min_domain_rise and >= 20 residues with a defined "
                "empirical Tm50 (rise >= 0.5 A per residue)"}

    # ---- 3. Tm50 / w quantiles ----
    tm50_all = np.concatenate([r["tm50"] for r in rows])
    w_all = np.concatenate([r["w"] for r in rows])

    def _quantiles(x):
        return {f"p{p}": round(float(np.percentile(x, p)), 2)
                for p in (5, 25, 50, 75, 95)}

    quantiles = {
        "tm50_K": _quantiles(tm50_all),
        "w_K": _quantiles(w_all),
        "frac_tm50_lt_305K": round(float((tm50_all < 305.0).mean()), 4),
        "frac_tm50_gt_465K": round(float((tm50_all > 465.0).mean()), 4),
        "n_residues": n_res}

    # ---- 4. Replica-spread calibration ----
    spread_cal = {}
    for ti, temp in enumerate(TEMPS):
        sp = np.concatenate([r["spread"][ti] for r in rows])
        sd = np.concatenate([r["true_std"][ti] for r in rows])
        ae = np.concatenate([np.abs(r["pred"][ti] - r["true"][ti])
                             for r in rows])
        spread_cal[temp] = {
            "pearson_vs_true_std": round(_pearson(sp, sd), 4),
            "spearman_vs_true_std": round(_spearman(sp, sd), 4),
            "pearson_vs_abs_error": round(_pearson(sp, ae), 4),
            "spearman_vs_abs_error": round(_spearman(sp, ae), 4),
            "n_pairs": int(sp.size)}

    # ---- 5. Sigma anisotropy: predicted vs label ----
    aniso = {}
    for ti, temp in enumerate(TEMPS):
        ap = np.concatenate([r["aniso_pred"][ti] for r in rows])
        lab_rows = [r for r in rows if r["aniso_label"] is not None]
        al = (np.concatenate([r["aniso_label"][ti] for r in lab_rows])
              if lab_rows else np.array([]))

        def _summ(x):
            return {"median": round(float(np.median(x)), 3),
                    "p25": round(float(np.percentile(x, 25)), 3),
                    "p75": round(float(np.percentile(x, 75)), 3)} \
                if x.size else None

        aniso[temp] = {"predicted": _summ(ap),
                       "label": _summ(al),
                       "n_domains_label": len(lab_rows)}

    out = {
        "method": {
            "checkpoint": str(args.ckpt),
            "epoch": ckpt.get("epoch"),
            "split": "val only (533 clean domains; test and Meltome "
                     "never touched)",
            "n_domains": len(rows),
            "n_residues": n_res,
            "true_rmsf": "replica-mean RMSF (evaluation basis, same "
                         "as scripts/24 evaluate())",
            "empirical_tm50": "50%-rise temperature of the "
                              "replica-mean RMSF(T) curve, linearly "
                              "interpolated between the 5 measured "
                              "temps; defined only where the residue "
                              "rises >= 0.5 A",
            "dynamode_reference": DYNAMODE_R,
            "dynamode_caveat": "DynaMode 0.844 is a Pearson r on "
                               "THEIR split, printed as a reference "
                               "only -- NOT a same-split comparison "
                               "and no claim is made from it",
            "delta_rmsf_note": "persistence Delta-RMSF(T) is 0 by "
                               "construction (320K used as the "
                               "prediction for all T)",
        },
        "checkpoint_val_metrics": ckpt.get("val_metrics"),
        "pearson_global": pearson_global,
        "pearson_per_protein": pearson_protein,
        "delta_rmsf_spearman": drmsf,
        "tm50_order_spearman": tm50_order,
        "tm50_w_quantiles": quantiles,
        "spread_calibration": spread_cal,
        "sigma_anisotropy": aniso,
    }

    print("\nSUMMARY (val, n_domains=%d, n_residues=%d)"
          % (len(rows), n_res), flush=True)
    print(" 1. Pearson r (global / per-protein median):", flush=True)
    for temp in TEMPS:
        print(f"    {temp}K: global {pearson_global[temp]['r']}  "
              f"per-protein median "
              f"{pearson_protein[temp]['median']} "
              f"(mean {pearson_protein[temp]['mean']})", flush=True)
    print(f"    reference: DynaMode RMSF(T) Pearson r = {DYNAMODE_R} "
          "(their split -- reference only, NOT same-split)", flush=True)
    print(" 2. Delta-RMSF(T) Spearman (median over domains):", flush=True)
    for temp in TEMPS[1:]:
        print(f"    {temp}K: {drmsf[temp]['median']} "
              f"(mean {drmsf[temp]['mean']}, "
              f"n={drmsf[temp]['n_domains']})", flush=True)
    print(f"    Tm50-order Spearman: median {tm50_order['median']} "
          f"(mean {tm50_order['mean']}, "
          f"n_domains={tm50_order['n_domains']})", flush=True)
    print(" 3. Tm50 quantiles (K):", quantiles["tm50_K"], flush=True)
    print("    w quantiles (K):", quantiles["w_K"], flush=True)
    print(f"    frac Tm50<305K: {quantiles['frac_tm50_lt_305K']}, "
          f"frac Tm50>465K: {quantiles['frac_tm50_gt_465K']}",
          flush=True)
    print(" 4. Spread calibration (Pearson / Spearman):", flush=True)
    for temp in TEMPS:
        c = spread_cal[temp]
        print(f"    {temp}K: vs true std "
              f"{c['pearson_vs_true_std']}/{c['spearman_vs_true_std']}, "
              f"vs |pred-true| "
              f"{c['pearson_vs_abs_error']}/{c['spearman_vs_abs_error']}",
              flush=True)
    print(" 5. Sigma anisotropy lambda1/lambda3 (median, "
          "pred vs label):", flush=True)
    for temp in TEMPS:
        a = aniso[temp]
        lab = a['label']
        lab_s = (f"{lab['median']} (p25 {lab['p25']}, "
                 f"p75 {lab['p75']})") if lab is not None else "none"
        print(f"    {temp}K: pred {a['predicted']['median']} "
              f"(p25 {a['predicted']['p25']}, "
              f"p75 {a['predicted']['p75']}) vs label {lab_s}",
              flush=True)

    out_path = (pathlib.Path(args.out) if args.out else
                ROOT / "results" / "full" / "val_diagnostics.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
