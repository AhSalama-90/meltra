#!/usr/bin/env python3
"""GAP 1 — 450K replica noise ceiling + True Headroom (test-529).

Question: the published headroom (0.4397 median / 0.5021 mean) is 1 - oracle,
where oracle = Spearman(MD replica-mean @320K, MD replica-mean @450K) = 0.5603.
A reviewer will attack the 1.0: a perfect predictor cannot reach 1.0 against
the 450K replica-mean because the 450K MD itself is noisy across replicas.
This script computes the 450K REPLICA NOISE CEILING on test-529 (n=529) and
recomputes the True Headroom against it.

Method (stated explicitly):
  For each domain and each temperature, the 5 replicas give 5 independent
  per-residue RMSF vectors. The single-replica reliability r1 is the mean
  pairwise Spearman between single replicas (10 pairs, Fisher-z averaged).
  The reliability of the 5-replica mean follows Spearman-Brown:
      r5 = 5*r1 / (1 + 4*r1).
  r5 is the correlation between two INDEPENDENT 5-replica means (the
  "replica noise ceiling" in the split-half sense).
  A perfect predictor predicts the TRUE (noise-free) signal T; its
  correlation with the 5-replica mean is sqrt(r5), because
  corr(T, M5) = sigma_T / sqrt(sigma_T^2 + sigma_e^2/5) = sqrt(r5).
  So the ceiling for a PREDICTOR is ceiling_pred = sqrt(r5).
  True Headroom (primary) = ceiling_pred - oracle.
  Conservative variant (ceiling = r5 itself) is also reported.
  Cross-check: empirical split-half — Spearman between a 2-replica mean and
  the complementary 3-replica mean, averaged over all 10 splits; the
  Spearman-Brown model predicts this from r1, so agreement validates the
  extrapolation. Also computed: the same ceiling at 320K (reference) and at
  all 5 temperatures.

Spearman-Brown is derived for Pearson; applying it to Spearman (a Pearson
on ranks) is an approximation, stated here. All Spearman values are
per-domain (one value per domain), aggregated as median AND mean across the
529 test domains, with a bootstrap CI over domains (2000 resamples).

CPU only. No training. Re-derives every number from the raw RMSF files.
"""
import json
import os
from itertools import combinations

import numpy as np
from scipy.stats import spearmanr

ROOT = os.environ.get("MELTRA_BENCH_ROOT", str(pathlib.Path(__file__).resolve().parents[1]))
EXTRACTED = os.path.join(ROOT, "data/mdcath/extracted")
SEED = 20261206
rng = np.random.default_rng(SEED)
N_BOOT = 2000

with open(os.path.join(ROOT, "results/full/gate3_full/splits_clean.json")) as f:
    TEST = json.load(f)["test"]
assert len(TEST) == 529, len(TEST)

TEMPS = [320, 348, 379, 413, 450]


def fisher_z_mean(rs):
    """Mean of correlations via Fisher z (clip to avoid atanh(+-1))."""
    rs = np.asarray(rs, dtype=float)
    rs = np.clip(rs, -0.9999, 0.9999)
    return float(np.tanh(np.mean(np.arctanh(rs))))


def spearman(a, b):
    r = spearmanr(a, b).statistic
    return float(r)


def boot_ci(values, stat_fn, n_boot=N_BOOT, seed=SEED):
    vals = np.asarray(values, dtype=float)
    rng_b = np.random.default_rng(seed)
    boots = []
    n = len(vals)
    for _ in range(n_boot):
        idx = rng_b.integers(0, n, n)
        boots.append(stat_fn(vals[idx]))
    boots = np.array(boots)
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


# ---------------------------------------------------------------- per-domain
per_domain = []  # one dict per domain
missing = []
for dom in TEST:
    p = os.path.join(EXTRACTED, dom, f"{dom}_RMSF_allT.npz")
    if not os.path.exists(p):
        missing.append(dom)
        continue
    d = np.load(p)
    rmsf = d["rmsf"]  # (5 temps, 5 replicas, n)
    assert rmsf.shape[0] == 5 and rmsf.shape[1] == 5, (dom, rmsf.shape)
    assert list(d["temps"]) == TEMPS, (dom, list(d["temps"]))
    assert not np.isnan(rmsf).any(), dom
    rec = {"domain": dom, "n_res": int(rmsf.shape[2])}
    # oracle: 320K replica-mean vs 450K replica-mean
    m320 = rmsf[0].mean(axis=0)
    m450 = rmsf[4].mean(axis=0)
    rec["oracle_320_vs_450"] = spearman(m320, m450)
    for ti, T in enumerate(TEMPS):
        reps = rmsf[ti]  # (5, n)
        # pairwise single-replica Spearman (10 pairs)
        pair_rs = []
        for i, j in combinations(range(5), 2):
            pair_rs.append(spearman(reps[i], reps[j]))
        r1 = fisher_z_mean(pair_rs)
        r1_raw = float(np.mean(pair_rs))
        r5 = 5 * r1 / (1 + 4 * r1) if r1 > 0 else 0.0
        ceil_pred = float(np.sqrt(max(r5, 0.0)))
        # empirical split-half: 2-replica mean vs complementary 3-replica mean
        sh_rs = []
        for two in combinations(range(5), 2):
            three = [k for k in range(5) if k not in two]
            m2 = reps[list(two)].mean(axis=0)
            m3 = reps[three].mean(axis=0)
            sh_rs.append(spearman(m2, m3))
        sh = fisher_z_mean(sh_rs)
        # predicted split-half from r1 (reliability theory):
        # corr(M2,M3) = 1/sqrt((1+(1-r1)/(2 r1)) (1+(1-r1)/(3 r1)))
        if r1 > 0:
            e = (1 - r1) / r1
            sh_pred = 1.0 / np.sqrt((1 + e / 2) * (1 + e / 3))
        else:
            sh_pred = 0.0
        rec[f"r1_{T}"] = r1
        rec[f"r1_raw_{T}"] = r1_raw
        rec[f"r5_{T}"] = float(r5)
        rec[f"ceil_pred_{T}"] = ceil_pred
        rec[f"splithalf_{T}"] = sh
        rec[f"splithalf_pred_{T}"] = float(sh_pred)
    per_domain.append(rec)

print(f"domains loaded: {len(per_domain)}/529, missing: {missing}")

# ---------------------------------------------------------------- aggregate
def agg(vals):
    v = np.asarray(vals, dtype=float)
    return {
        "median": float(np.median(v)),
        "mean": float(np.mean(v)),
        "q25": float(np.percentile(v, 25)),
        "q75": float(np.percentile(v, 75)),
        "median_ci95": list(boot_ci(v, np.median)),
        "mean_ci95": list(boot_ci(v, np.mean)),
    }


out = {"task": "GAP 1 — 450K replica noise ceiling + True Headroom (test-529)",
       "n_domains": len(per_domain),
       "n_missing": len(missing), "missing": missing,
       "temps_K": TEMPS, "seed": SEED,
       "method": {
           "r1": "mean pairwise Spearman between single replicas (10 pairs), Fisher-z averaged",
           "r5": "Spearman-Brown: r5 = 5*r1/(1+4*r1); correlation between two independent 5-replica means",
           "ceiling_pred": "sqrt(r5): max correlation a perfect predictor (predicting the true signal) can achieve vs the 5-replica mean",
           "splithalf": "empirical: Spearman(2-replica mean, complementary 3-replica mean), mean over 10 splits, Fisher-z",
           "splithalf_pred": "predicted from r1 by reliability theory; agreement validates the Spearman-Brown extrapolation",
           "oracle": "Spearman(320K replica-mean, 450K replica-mean), per domain",
           "true_headroom_primary": "ceiling_pred - oracle (per domain, then median/mean)",
           "true_headroom_conservative": "r5 - oracle (per domain, then median/mean)",
           "ci": "bootstrap over the 529 domains, 2000 resamples",
           "note": "Spearman-Brown is derived for Pearson; applied to Spearman (Pearson on ranks) as an approximation",
       }}

# oracle (confirm the published numbers)
oracle = [r["oracle_320_vs_450"] for r in per_domain]
out["oracle_320_vs_450"] = agg(oracle)

# per-temperature ceilings
out["per_temperature"] = {}
for T in TEMPS:
    out["per_temperature"][str(T)] = {
        "r1_single_replica": agg([r[f"r1_{T}"] for r in per_domain]),
        "r1_raw_mean_check": float(np.mean([r[f"r1_raw_{T}"] for r in per_domain])),
        "r5_replica_mean_reliability": agg([r[f"r5_{T}"] for r in per_domain]),
        "ceiling_pred_sqrt_r5": agg([r[f"ceil_pred_{T}"] for r in per_domain]),
        "splithalf_2v3_empirical": agg([r[f"splithalf_{T}"] for r in per_domain]),
        "splithalf_pred_from_r1": agg([r[f"splithalf_pred_{T}"] for r in per_domain]),
    }

# True Headroom at 450K (primary: ceiling_pred - oracle; conservative: r5 - oracle)
th_pred = [r["ceil_pred_450"] - r["oracle_320_vs_450"] for r in per_domain]
th_cons = [r["r5_450"] - r["oracle_320_vs_450"] for r in per_domain]
out["true_headroom_450K_primary_sqrt_r5_minus_oracle"] = agg(th_pred)
out["true_headroom_450K_conservative_r5_minus_oracle"] = agg(th_cons)
# old headroom (1 - oracle) for comparison
old_med = 1.0 - float(np.median(oracle))
old_mean = 1.0 - float(np.mean(oracle))
out["old_headroom_1_minus_oracle"] = {"median": old_med, "mean": old_mean}
out["headroom_shrinkage_primary"] = {
    "median": old_med - float(np.median(th_pred)),
    "mean": old_mean - float(np.mean(th_pred)),
}
out["headroom_shrinkage_conservative"] = {
    "median": old_med - float(np.median(th_cons)),
    "mean": old_mean - float(np.mean(th_cons)),
}
# 320K ceiling for reference
out["ceiling_320K_reference"] = out["per_temperature"]["320"]["ceiling_pred_sqrt_r5"]
# fraction of domains where ceiling_pred < oracle (no headroom at all)
out["frac_domains_ceiling_pred_below_oracle_450K"] = float(
    np.mean([r["ceil_pred_450"] < r["oracle_320_vs_450"] for r in per_domain]))
out["frac_domains_r5_below_oracle_450K"] = float(
    np.mean([r["r5_450"] < r["oracle_320_vs_450"] for r in per_domain]))

# per-domain table (for the JSON; keep it compact)
out["per_domain"] = [
    {k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()}
    for r in per_domain
]

with open(os.path.join(ROOT, "results/full/headroom_noise_ceiling_20261206.json"), "w") as f:
    json.dump(out, f, indent=1)

# ---------------------------------------------------------------- print summary
print("ORACLE 320 vs 450 (test-529): median %.4f mean %.4f" % (
    out["oracle_320_vs_450"]["median"], out["oracle_320_vs_450"]["mean"]))
for T in TEMPS:
    pt = out["per_temperature"][str(T)]
    print(f"T={T}K: r1 median %.4f mean %.4f | r5 median %.4f mean %.4f | "
          f"ceil_pred median %.4f mean %.4f | splithalf emp %.4f pred %.4f" % (
        pt["r1_single_replica"]["median"], pt["r1_single_replica"]["mean"],
        pt["r5_replica_mean_reliability"]["median"], pt["r5_replica_mean_reliability"]["mean"],
        pt["ceiling_pred_sqrt_r5"]["median"], pt["ceiling_pred_sqrt_r5"]["mean"],
        pt["splithalf_2v3_empirical"]["median"], pt["splithalf_pred_from_r1"]["median"]))
print("TRUE HEADROOM 450K primary (sqrt r5 - oracle): median %.4f %s mean %.4f %s" % (
    out["true_headroom_450K_primary_sqrt_r5_minus_oracle"]["median"],
    out["true_headroom_450K_primary_sqrt_r5_minus_oracle"]["median_ci95"],
    out["true_headroom_450K_primary_sqrt_r5_minus_oracle"]["mean"],
    out["true_headroom_450K_primary_sqrt_r5_minus_oracle"]["mean_ci95"]))
print("TRUE HEADROOM 450K conservative (r5 - oracle): median %.4f mean %.4f" % (
    out["true_headroom_450K_conservative_r5_minus_oracle"]["median"],
    out["true_headroom_450K_conservative_r5_minus_oracle"]["mean"]))
print("OLD headroom (1-oracle): median %.4f mean %.4f" % (old_med, old_mean))
print("SHRINKAGE primary: median %.4f mean %.4f" % (
    out["headroom_shrinkage_primary"]["median"], out["headroom_shrinkage_primary"]["mean"]))
print("frac domains ceiling_pred < oracle: %.4f ; r5 < oracle: %.4f" % (
    out["frac_domains_ceiling_pred_below_oracle_450K"],
    out["frac_domains_r5_below_oracle_450K"]))
