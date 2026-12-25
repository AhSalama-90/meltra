#!/usr/bin/env python3
"""True Headroom (noise-ceiling corrected) at 379K and 413K alongside 450K.

Question (reviewer objection): is the 450K thermal re-ranking gap real, or
just unfolding noise at a violent denaturing temperature? If the gap is
already present at 379K and 413K — milder temperatures — the "just 450K
unfolding noise" objection is closed.

Method: identical to Gap 1 (results/full/headroom_noise_ceiling.py), applied
at 379K and 413K as well as 450K, on test-529 (n=529), from the raw
per-replica RMSF files. Per domain and temperature T:
  oracle_T = Spearman(320K replica-mean RMSF, T replica-mean RMSF)
  r1_T     = mean pairwise Spearman between single replicas at T
             (10 pairs, Fisher-z averaged)
  r5_T     = 5*r1_T/(1+4*r1_T)  (Spearman-Brown)
  ceil_T   = sqrt(r5_T)         (predictor ceiling vs the 5-replica mean)
  True Headroom_T (primary)     = ceil_T - oracle_T   (per domain)
  True Headroom_T (conservative)= r5_T - oracle_T     (per domain)
  Naive headroom_T              = 1 - oracle_T        (per domain)
Aggregates are the MEDIAN and MEAN of the per-domain differences, with
bootstrap CIs over the 529 domains (2000 resamples). The difference of the
medians (median ceiling - median oracle) is ALSO reported, explicitly, so
the distinction from the median of the per-domain differences is visible.

Code path: scipy.stats.spearmanr (as in Gap 1); the audit script used manual
rank-Spearman and reproduced Gap 1 to 2.2e-16, so the two paths agree.
Bootstrap seed 20261207 (audit) / this script uses 20261207 too for the
main numbers; the verify script uses a different seed.
"""
import json
import os
from itertools import combinations

import numpy as np
from scipy.stats import spearmanr

ROOT = os.environ.get("MELTRA_BENCH_ROOT", str(pathlib.Path(__file__).resolve().parents[1]))
EXTRACTED = os.path.join(ROOT, "data/mdcath/extracted")
SEED = 20261207
TEMPS = [320, 348, 379, 413, 450]
TARGETS = [379, 413, 450]


def fisher_z_mean(rs):
    rs = np.asarray(rs, dtype=float)
    rs = np.clip(rs, -0.9999, 0.9999)
    return float(np.tanh(np.mean(np.arctanh(rs))))


def spearman(a, b):
    return float(spearmanr(a, b).statistic)


def boot_ci(values, stat_fn, n_boot=2000, seed=SEED):
    vals = np.asarray(values, dtype=float)
    rng_b = np.random.default_rng(seed)
    boots = []
    n = len(vals)
    for _ in range(n_boot):
        idx = rng_b.integers(0, n, n)
        boots.append(stat_fn(vals[idx]))
    boots = np.array(boots)
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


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


with open(os.path.join(ROOT, "results/full/gate3_full/splits_clean.json")) as f:
    TEST = json.load(f)["test"]
assert len(TEST) == 529, len(TEST)

per_domain = []
missing = []
for dom in TEST:
    p = os.path.join(EXTRACTED, dom, f"{dom}_RMSF_allT.npz")
    if not os.path.exists(p):
        missing.append(dom)
        continue
    d = np.load(p)
    rmsf = d["rmsf"]
    assert rmsf.shape[0] == 5 and rmsf.shape[1] == 5, (dom, rmsf.shape)
    assert list(d["temps"]) == TEMPS, (dom, list(d["temps"]))
    assert not np.isnan(rmsf).any(), dom
    rec = {"domain": dom, "n_res": int(rmsf.shape[2])}
    m320 = rmsf[0].mean(axis=0)
    for T, ti in ((379, 2), (413, 3), (450, 4)):
        rec[f"oracle_320_vs_{T}"] = spearman(m320, rmsf[ti].mean(axis=0))
    for ti, T in enumerate(TEMPS):
        reps = rmsf[ti]
        pair_rs = [spearman(reps[i], reps[j]) for i, j in combinations(range(5), 2)]
        r1 = fisher_z_mean(pair_rs)
        r5 = 5 * r1 / (1 + 4 * r1) if r1 > 0 else 0.0
        rec[f"r1_{T}"] = r1
        rec[f"r5_{T}"] = float(r5)
        rec[f"ceil_pred_{T}"] = float(np.sqrt(max(r5, 0.0)))
    per_domain.append(rec)

print(f"domains loaded: {len(per_domain)}/529, missing: {missing}")

out = {
    "task": "True Headroom (noise-ceiling corrected) at 379K and 413K alongside 450K (test-529)",
    "n_domains": len(per_domain), "n_missing": len(missing), "missing": missing,
    "temps_K": TEMPS, "seed": SEED,
    "method": {
        "oracle_T": "Spearman(320K replica-mean RMSF, T replica-mean RMSF), per domain",
        "r1_T": "mean pairwise Spearman between single replicas at T (10 pairs), Fisher-z averaged",
        "r5_T": "Spearman-Brown: r5 = 5*r1/(1+4*r1); reliability of the 5-replica mean",
        "ceiling_T": "sqrt(r5): max correlation a perfect predictor can achieve vs the 5-replica mean",
        "true_headroom_primary": "ceiling_T - oracle_T, per domain, then median/mean across the 529 domains",
        "true_headroom_conservative": "r5_T - oracle_T, per domain, then median/mean",
        "naive_headroom": "1 - oracle_T, per domain, then median/mean",
        "difference_of_medians": "median(ceiling_T) - median(oracle_T); reported separately from the median of the per-domain differences",
        "ci": "bootstrap over the 529 domains, 2000 resamples",
        "note": "Spearman-Brown is derived for Pearson; applied to Spearman (Pearson on ranks) as an approximation (as in Gap 1)",
    },
    "per_temperature": {},
}

for T in TARGETS:
    oracle = [r[f"oracle_320_vs_{T}"] for r in per_domain]
    ceil = [r[f"ceil_pred_{T}"] for r in per_domain]
    r5v = [r[f"r5_{T}"] for r in per_domain]
    th = [c - o for c, o in zip(ceil, oracle)]
    thc = [v - o for v, o in zip(r5v, oracle)]
    naive = [1.0 - o for o in oracle]
    out["per_temperature"][str(T)] = {
        "oracle_320_vs_T": agg(oracle),
        "ceiling_pred_sqrt_r5": agg(ceil),
        "r5_replica_mean_reliability": agg(r5v),
        "r1_single_replica": agg([r[f"r1_{T}"] for r in per_domain]),
        "true_headroom_primary_ceil_minus_oracle": agg(th),
        "true_headroom_conservative_r5_minus_oracle": agg(thc),
        "naive_headroom_1_minus_oracle": agg(naive),
        "difference_of_medians_ceil_minus_oracle": float(np.median(ceil) - np.median(oracle)),
        "difference_of_means_ceil_minus_oracle": float(np.mean(ceil) - np.mean(oracle)),
        "frac_domains_ceiling_below_oracle": float(np.mean([c < o for c, o in zip(ceil, oracle)])),
        "frac_domains_headroom_le_0": float(np.mean([v <= 0 for v in th])),
        "shrinkage_primary_naive_minus_true_median": float(np.median(naive) - np.median(th)),
        "shrinkage_primary_naive_minus_true_mean": float(np.mean(naive) - np.mean(th)),
    }

# growth of the True Headroom with temperature (per-domain paired differences)
th379 = [r["ceil_pred_379"] - r["oracle_320_vs_379"] for r in per_domain]
th413 = [r["ceil_pred_413"] - r["oracle_320_vs_413"] for r in per_domain]
th450 = [r["ceil_pred_450"] - r["oracle_320_vs_450"] for r in per_domain]
growth_379_to_413 = [b - a for a, b in zip(th379, th413)]
growth_413_to_450 = [b - a for a, b in zip(th413, th450)]
growth_379_to_450 = [b - a for a, b in zip(th379, th450)]
out["growth_of_true_headroom"] = {
    "headroom_379_to_413_paired_diff": agg(growth_379_to_413),
    "headroom_413_to_450_paired_diff": agg(growth_413_to_450),
    "headroom_379_to_450_paired_diff": agg(growth_379_to_450),
    "ratio_headroom_413_over_379_median": float(np.median(th413) / np.median(th379)) if np.median(th379) != 0 else None,
    "ratio_headroom_450_over_379_median": float(np.median(th450) / np.median(th379)) if np.median(th379) != 0 else None,
    "ratio_headroom_450_over_413_median": float(np.median(th450) / np.median(th413)) if np.median(th413) != 0 else None,
}

out["per_domain"] = [
    {k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()}
    for r in per_domain
]

with open(os.path.join(ROOT, "results/full/headroom_379_413_450/headroom_379_413_450.json"), "w") as f:
    json.dump(out, f, indent=1)

for T in TARGETS:
    pt = out["per_temperature"][str(T)]
    print(f"T={T}K: oracle med %.4f mean %.4f | ceil med %.4f mean %.4f | "
          f"TRUE HEADROOM med %.4f %s mean %.4f %s | naive med %.4f mean %.4f | "
          f"diff-of-medians %.4f | frac ceil<oracle %.4f" % (
        pt["oracle_320_vs_T"]["median"], pt["oracle_320_vs_T"]["mean"],
        pt["ceiling_pred_sqrt_r5"]["median"], pt["ceiling_pred_sqrt_r5"]["mean"],
        pt["true_headroom_primary_ceil_minus_oracle"]["median"],
        pt["true_headroom_primary_ceil_minus_oracle"]["median_ci95"],
        pt["true_headroom_primary_ceil_minus_oracle"]["mean"],
        pt["true_headroom_primary_ceil_minus_oracle"]["mean_ci95"],
        pt["naive_headroom_1_minus_oracle"]["median"],
        pt["naive_headroom_1_minus_oracle"]["mean"],
        pt["difference_of_medians_ceil_minus_oracle"],
        pt["frac_domains_ceiling_below_oracle"]))
print("GROWTH (paired per-domain diffs): 379->413 med %.4f mean %.4f ; 413->450 med %.4f mean %.4f ; 379->450 med %.4f mean %.4f" % (
    out["growth_of_true_headroom"]["headroom_379_to_413_paired_diff"]["median"],
    out["growth_of_true_headroom"]["headroom_379_to_413_paired_diff"]["mean"],
    out["growth_of_true_headroom"]["headroom_413_to_450_paired_diff"]["median"],
    out["growth_of_true_headroom"]["headroom_413_to_450_paired_diff"]["mean"],
    out["growth_of_true_headroom"]["headroom_379_to_450_paired_diff"]["median"],
    out["growth_of_true_headroom"]["headroom_379_to_450_paired_diff"]["mean"]))
print("RATIOS (median headroom): 413/379 = %.2f ; 450/379 = %.2f ; 450/413 = %.2f" % (
    out["growth_of_true_headroom"]["ratio_headroom_413_over_379_median"],
    out["growth_of_true_headroom"]["ratio_headroom_450_over_379_median"],
    out["growth_of_true_headroom"]["ratio_headroom_450_over_413_median"]))
