"""Door 1 — BackFlip-2 (ATLAS checkpoint 'backflip-2.1') Q1 analysis: unified split
(139 + 82) vs Meltra, same proteins.

Reads results/full/door1/backflip/backflip_rows_union197.csv (BackFlip-2, ATLAS
checkpoint) and the Meltra rows from results/full/unified_split/. Reports
mean/median Pearson, Spearman, MAE per set with bootstrap 95% CIs (10,000
resamples, seed 20261206) + paired Wilcoxon vs Meltra on the same proteins.
"""
import os
import json
import pathlib

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = pathlib.Path(os.environ.get("MELTRA_BENCH_ROOT", pathlib.Path(__file__).resolve().parents[1]))
DOOR1 = ROOT / "results/full/door1"

bf = pd.read_csv(DOOR1 / "backflip/backflip_rows_union197.csv").set_index("domain")
sets = {
    "flexpert139": (ROOT / "results/full/unified_split/meltra_rows_flexpert139_backflip2_table1.csv",
                    ROOT / "results/full/unified_split/ids_flexpert139_backflip2_table1.txt"),
    "dynamode82": (ROOT / "results/full/unified_split/meltra_rows_dynamode82.csv",
                   ROOT / "results/full/unified_split/ids_dynamode82.txt"),
}
rng = np.random.default_rng(20261206)

def boot_ci(x, n_boot=10000):
    x = np.asarray(x, dtype=float)
    means = np.array([np.mean(rng.choice(x, size=len(x), replace=True)) for _ in range(n_boot)])
    meds = np.array([np.median(rng.choice(x, size=len(x), replace=True)) for _ in range(n_boot)])
    return (np.percentile(means, [2.5, 97.5]), np.percentile(meds, [2.5, 97.5]))

out = {}
for name, (meltra_csv, ids_txt) in sets.items():
    ids = [l.strip() for l in open(ids_txt) if l.strip()]
    mel = pd.read_csv(meltra_csv).set_index("domain")
    assert set(ids) <= set(bf.index) and set(ids) <= set(mel.index), f"{name}: id mismatch"
    d = bf.loc[ids]
    m = mel.loc[ids]
    res = {"n": len(ids)}
    for metric in ["pearson300", "spearman300", "mae300_A"]:
        dv, mv = d[metric].to_numpy(), m[metric].to_numpy()
        ci_mean, ci_med = boot_ci(dv)
        diff = dv - mv
        w = wilcoxon(diff) if np.any(diff != 0) else None
        res[metric] = {
            "backflip_mean": float(np.mean(dv)), "backflip_mean_ci95": [float(x) for x in ci_mean],
            "backflip_median": float(np.median(dv)), "backflip_median_ci95": [float(x) for x in ci_med],
            "meltra_mean": float(np.mean(mv)), "meltra_median": float(np.median(mv)),
            "paired_median_diff": float(np.median(diff)), "paired_mean_diff": float(np.mean(diff)),
            "backflip_wins": int(np.sum(diff > 0)) if metric != "mae300_A" else int(np.sum(diff < 0)),
            "wilcoxon_p": float(w.pvalue) if w is not None else None,
        }
    out[name] = res
    print(f"== {name} n={len(ids)} ==")
    for metric in ["pearson300", "spearman300", "mae300_A"]:
        r = res[metric]
        print(f"  {metric}: BackFlip mean {r['backflip_mean']:.4f} {r['backflip_mean_ci95']} "
              f"median {r['backflip_median']:.4f} {r['backflip_median_ci95']} | "
              f"Meltra mean {r['meltra_mean']:.4f} median {r['meltra_median']:.4f} | "
              f"paired median diff {r['paired_median_diff']:+.4f} wins {r['backflip_wins']}/{len(ids)} "
              f"wilcoxon p={r['wilcoxon_p']:.3g}")

json.dump(out, open(DOOR1 / "backflip/backflip_q1_results.json", "w"), indent=1)
print("wrote backflip_q1_results.json")
