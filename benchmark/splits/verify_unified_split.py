#!/usr/bin/env python3
"""Independent re-derivation (peer-review pass 2, different code path: pandas).

Reads the per-set CSVs written by unified_split_analysis.py and recomputes every
headline number from scratch; cross-checks against unified_split_results.json.
Also runs the mdCATH-overlap sensitivity analysis for the 139-set.
Exits non-zero on any mismatch > 1e-9.
"""
import json, hashlib, os, sys
from pathlib import Path
import pandas as pd
import numpy as np

MELTRA = Path(os.environ.get("MELTRA_BENCH_ROOT", Path(__file__).resolve().parents[2]))
OUT = MELTRA / "results" / "full" / "unified_split"
REPOS = Path("/tmp/unified_split_repos")
TOL = 1e-9
fails = []

def check(name, a, b, tol=TOL):
    ok = abs(a - b) <= tol
    print(("PASS " if ok else "FAIL ") + f"{name}: recomputed={a:.6f} reported={b:.6f}")
    if not ok:
        fails.append(name)

res = json.load(open(OUT / "unified_split_results.json"))

for label in ["flexpert139_backflip2_table1", "dynamode82"]:
    df = pd.read_csv(OUT / f"meltra_rows_{label}.csv")
    s = res["sets"][label]
    check(f"{label} n_rows", len(df), s["n_matched"])
    check(f"{label} n_strict_ood", int(df["strict_ood"].sum()), s["n_strict_ood"])
    for k in ["pearson300", "spearman300", "mae300_A"]:
        check(f"{label} {k} mean", df[k].mean(), s[k]["mean"])
        check(f"{label} {k} median", df[k].median(), s[k]["median"])
        check(f"{label} {k} sd", df[k].std(ddof=1), s[k]["sd"])
        check(f"{label} {k} q25", df[k].quantile(0.25), s[k]["q25"])
        check(f"{label} {k} q75", df[k].quantile(0.75), s[k]["q75"])
        check(f"{label} {k} min", df[k].min(), s[k]["min"])
        check(f"{label} {k} max", df[k].max(), s[k]["max"])
    # bootstrap CIs must contain the point estimate and be sane (width check only)
    for k in ["pearson300", "spearman300", "mae300_A"]:
        lo, hi = s[k]["mean_ci95"]
        assert lo <= s[k]["mean"] <= hi, f"{label} {k} mean outside its CI"
        lo, hi = s[k]["median_ci95"]
        assert lo <= s[k]["median"] <= hi, f"{label} {k} median outside its CI"
    print(f"PASS {label} bootstrap CIs bracket point estimates")

# ID-list provenance: saved lists must be byte-identical (as sets) to repo sources
fx = json.load(open(REPOS / "flexpert" / "data" / "atlas_splits.json"))
fx_ids = sorted("%s_%s" % (p.split(".")[0], p.split(".")[1]) for p in fx["test"])
saved_fx = sorted(l.strip() for l in open(OUT / "ids_flexpert139_backflip2_table1.txt") if l.strip())
print(("PASS " if saved_fx == fx_ids else "FAIL ") + "flexpert139 ids == FlexPert repo atlas_splits.json test")
if saved_fx != fx_ids:
    fails.append("flexpert ids")
dyn_ids = sorted(l.strip() for l in open(REPOS / "dynamode" / "splits" / "ATLAS" / "test_ids.txt") if l.strip())
saved_dyn = sorted(l.strip() for l in open(OUT / "ids_dynamode82.txt") if l.strip())
print(("PASS " if saved_dyn == dyn_ids else "FAIL ") + "dynamode82 ids == DynaMode repo test_ids.txt")
if saved_dyn != dyn_ids:
    fails.append("dynamode ids")
# MDGen cross-check
mdgen = set()
import csv as _csv
with open(REPOS / "mdgen" / "splits" / "atlas_test.csv") as f:
    for row in _csv.DictReader(f):
        mdgen.add(row["name"])
print(("PASS " if set(dyn_ids) == mdgen else "FAIL ") + "dynamode82 == MDGen atlas_test.csv (82/82)")
if set(dyn_ids) != mdgen:
    fails.append("mdgen cross-check")

# overlap
inter = len(set(fx_ids) & set(dyn_ids))
print(("PASS " if inter == res["overlap_139_and_82"]["n_common"] == 24 else "FAIL ") + f"overlap 139&82 = {inter}")
if inter != 24:
    fails.append("overlap")

# --- sensitivity: 139-set excluding all chains with any mdCATH domain ---------------
splits = json.load(open(MELTRA / "results" / "full" / "gate3_full" / "splits_clean.json"))
md_chains = {d[:5] for k in ("train", "val", "test", "quarantined") for d in splits[k]}
df = pd.read_csv(OUT / "meltra_rows_flexpert139_backflip2_table1.csv")
df["chainkey"] = df["domain"].str[:4] + df["domain"].str[5]
overlap_rows = df[df["chainkey"].isin(md_chains)]
print(f"139-set mdCATH-overlapping rows: {len(overlap_rows)} -> {sorted(overlap_rows['domain'])}")
clean = df[~df["chainkey"].isin(md_chains)]
print(f"decontaminated 139-set n={len(clean)}")
sens = {}
for k in ["pearson300", "spearman300", "mae300_A"]:
    sens[k] = {"mean": float(clean[k].mean()), "median": float(clean[k].median())}
    print(f"  decontaminated {k}: mean={sens[k]['mean']:.4f} median={sens[k]['median']:.4f} "
          f"(full-139 mean={res['sets']['flexpert139_backflip2_table1'][k]['mean']:.4f} "
          f"median={res['sets']['flexpert139_backflip2_table1'][k]['median']:.4f})")
res["sets"]["flexpert139_backflip2_table1"]["sensitivity_no_mdcath_overlap"] = {
    "n_excluded": int(len(overlap_rows)), "excluded_domains": sorted(overlap_rows["domain"]),
    "n_clean": int(len(clean)), "stats": sens,
}
# 82-set: zero overlap already established; record it
df82 = pd.read_csv(OUT / "meltra_rows_dynamode82.csv")
df82["chainkey"] = df82["domain"].str[:4] + df82["domain"].str[5]
n82_overlap = int(df82["chainkey"].isin(md_chains).sum())
print(f"82-set mdCATH-overlapping rows: {n82_overlap} (expect 0)")
res["sets"]["dynamode82"]["sensitivity_no_mdcath_overlap"] = {
    "n_excluded": n82_overlap, "excluded_domains": [], "n_clean": int(len(df82)),
}
json.dump(res, open(OUT / "unified_split_results.json", "w"), indent=2)

print("\n%d FAILURES" % len(fails) if fails else "\nALL CHECKS PASSED")
sys.exit(1 if fails else 0)
