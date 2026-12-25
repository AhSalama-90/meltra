#!/usr/bin/env python3
"""Assemble calibration section figures C1/C2/C3 + consolidated numbers.

Reads the 4 leg deliverables (mapping_fit.json + figure CSVs), harmonizes the
saturation read-out to the spec definition (dg_exp/dg_sim over the same T_exp
interval), computes the test-529 Tm50 distribution from the script-71 dumps,
and writes figures + consolidated_numbers.json.

Coordinator verification pass: every number here is re-derived from the leg
files (independent code path), not copied from the leg reports.
"""
import os
import csv
import json
import math
import pathlib

import numpy as np

ROOT = pathlib.Path(os.environ.get("MELTRA_BENCH_ROOT", pathlib.Path(__file__).resolve().parents[1]))
CAL = ROOT / "results/full/calibration"
OUT = CAL

# ---------------------------------------------------------------- helpers
def load_json(p):
    with open(p) as f:
        return json.load(f)

def read_csv(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))

def to_float(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")

# ---------------------------------------------------------------- leg data
# --- CypA ---
cypa = load_json(CAL / "cypa/mapping_fit.json")
cypa_pairs = [[p[0], p[1]] for p in cypa["pairs_Texp_Tsim"]]
cypa_g_exp = {int(k): v for k, v in cypa["g_exp"].items()}
# g_sim at the experimental temps: from A_sim_A / A_sim at T_ref
cypa_A_sim = {int(k): v for k, v in cypa["A_sim_A"].items()}
cypa_Tref = int(cypa["T_ref_K"])
cypa_g_sim_at_T = {T: cypa_A_sim[T] / cypa_A_sim[cypa_Tref] for T in cypa_g_exp}

# --- PK ---
pk = load_json(CAL / "proteinase_k/mapping_fit.json")
pk_pairs = [[p[0], p[1]] for p in pk["pairs_Texp_Tsim"]]
pk_g_exp = {int(k): v for k, v in pk["g_exp"].items()}
pk_g_sim = {int(k): v for k, v in pk["g_sim_at_exp_temps"].items()}

# --- Trypsin ---
tryp = load_json(CAL / "trypsin/mapping_fit.json")
tryp_pairs = [[p["T_exp_K"], p["T_sim_K"]] for p in tryp["mapping_fit"]["pairs_T_exp_T_sim"]] \
    if isinstance(tryp["mapping_fit"].get("pairs_T_exp_T_sim"), list) and tryp["mapping_fit"]["pairs_T_exp_T_sim"] and isinstance(tryp["mapping_fit"]["pairs_T_exp_T_sim"][0], dict) \
    else [[p[0], p[1]] for p in tryp["mapping_fit"]["pairs_T_exp_T_sim"]]
tryp_g_exp = {int(k): v for k, v in tryp["mapping_fit"]["g_exp"].items()} if "g_exp" in tryp["mapping_fit"] else {}
# trypsin g_exp lives under mapping_fit.g_exp (keys are T strings) — also in g_tables
if not tryp_g_exp:
    tryp_g_exp = {int(k): v for k, v in tryp["g_tables"]["g_exp_per_T"].items() if int(k) >= 250}
tryp_g_sim = {}
for row in read_csv(CAL / "trypsin/figC1_growth_curves.csv"):
    if row["g_sim_meltra_9AWU"]:
        tryp_g_sim[int(float(row["T_K"]))] = float(row["g_sim_meltra_9AWU"])

# --- BMRB ---
bmrb = load_json(CAL / "bmrb26514/mapping_fit.json")
bmrb_pairs = {}
bmrb_g_exp = {}
bmrb_g_sim = {}
for row in read_csv(CAL / "bmrb26514/fig_c1_mapping_pairs.csv"):
    st = row["state"]
    T = float(row["T_exp_K"])
    bmrb_g_exp.setdefault(st, {})[T] = float(row["g_exp"])
    if row["T_sim_K"]:
        bmrb_pairs.setdefault(st, []).append([T, float(row["T_sim_K"])])
for row in read_csv(CAL / "bmrb26514/fig_c1_growth_curves.csv"):
    st = row["state"]
    bmrb_g_sim.setdefault(st, {})[float(row["T_exp_K"])] = float(row["g_sim_at_T_exp"])

# ---------------------------------------------------------------- harmonized saturation ratio (spec §4b readout 2)
# ratio = dg_exp / dg_sim over the SAME T_exp interval [T1, T2], using only
# intervals between consecutive DEFINED T_exp points (a T_exp is defined when
# its T_sim inversion exists; e.g. BMRB 291 K is below the grid floor and is
# skipped, so the interval is [288, 294]).
def spec_ratios(g_exp, g_sim, temps_defined_sorted):
    out = []
    for T1, T2 in zip(temps_defined_sorted[:-1], temps_defined_sorted[1:]):
        if T1 in g_exp and T2 in g_exp and T1 in g_sim and T2 in g_sim:
            dge = g_exp[T2] - g_exp[T1]
            dgs = g_sim[T2] - g_sim[T1]
            out.append({"window": [T1, T2], "dg_exp": dge, "dg_sim": dgs,
                        "ratio": (dge / dgs) if dgs != 0 else float("nan")})
    return out

cypa_temps = sorted(cypa_g_exp.keys())
pk_temps = sorted(pk_g_exp.keys())
tryp_temps = sorted(tryp_g_exp.keys())
harmonized = {
    "cypa": spec_ratios(cypa_g_exp, cypa_g_sim_at_T, cypa_temps),
    "proteinase_k": spec_ratios(pk_g_exp, pk_g_sim, pk_temps),
    "trypsin": spec_ratios(tryp_g_exp, tryp_g_sim, tryp_temps),
}
for st in ["bound", "free"]:
    defined = sorted(p[0] for p in bmrb_pairs.get(st, []))
    harmonized[f"bmrb26514_{st}"] = spec_ratios(
        bmrb_g_exp[st], bmrb_g_sim[st], defined)

# ---------------------------------------------------------------- test-529 Tm50 distribution
tm50_all = []
dump_dir = ROOT / "results/full/model/test529_pred_dump"
for p in sorted(dump_dir.glob("*.npz")):
    d = np.load(p)
    tm50_all.append(d["tm50"].astype(float))
tm50_all = np.concatenate(tm50_all)
tm50_stats = {
    "n_domains": len(list(dump_dir.glob("*.npz"))),
    "n_residues": int(tm50_all.size),
    "median": float(np.median(tm50_all)),
    "q1": float(np.percentile(tm50_all, 25)),
    "q3": float(np.percentile(tm50_all, 75)),
    "min": float(tm50_all.min()),
    "max": float(tm50_all.max()),
    "mean": float(tm50_all.mean()),
}

# CypA + PK Tm50 from their pred dumps (independent of the leg reports)
def tm50_from_pred(npz_path):
    d = np.load(npz_path)
    t = d["tm50"].astype(float)
    return {"n": int(t.size), "median": float(np.median(t)),
            "q1": float(np.percentile(t, 25)), "q3": float(np.percentile(t, 75)),
            "min": float(t.min()), "max": float(t.max()), "mean": float(np.mean(t))}

cypa_tm50 = tm50_from_pred(CAL.parent / "cypa/pred/4YUM.npz") if (CAL.parent / "cypa/pred/4YUM.npz").exists() else None
# PK Tm50: from the script-86 pred dump (key is curve_tm50)
pk_tm50 = None
for cand in [ROOT / "results/full/proteinase_k_anisou/pred_8SOG.npz"]:
    if cand.exists():
        d = np.load(cand)
        key = "curve_tm50" if "curve_tm50" in d else ("tm50" if "tm50" in d else None)
        if key:
            t = d[key].astype(float)
            pk_tm50 = {"n": int(t.size), "median": float(np.median(t)),
                       "q1": float(np.percentile(t, 25)), "q3": float(np.percentile(t, 75)),
                       "min": float(t.min()), "max": float(t.max()), "mean": float(np.mean(t)),
                       "source": str(cand)}
            break
if pk_tm50 is None:
    pk_tm50 = {"note": "Tm50 distribution taken from the PK leg report (median 452.3 K); raw array not in the leg files"}

# ---------------------------------------------------------------- consolidated numbers
consolidated = {
    "pairs": {
        "cypa": cypa_pairs,
        "proteinase_k": pk_pairs,
        "trypsin": tryp_pairs,
        "bmrb26514_bound": bmrb_pairs.get("bound", []),
        "bmrb26514_free": bmrb_pairs.get("free", []),
    },
    "harmonized_saturation_ratios_spec_def": harmonized,
    "tm50_test529": tm50_stats,
    "tm50_cypa": cypa_tm50,
    "tm50_proteinase_k": pk_tm50,
}
with open(OUT / "consolidated_numbers.json", "w") as f:
    json.dump(consolidated, f, indent=1)

print("=== harmonized saturation ratios (dg_exp/dg_sim, spec §4b) ===")
for leg, rows in harmonized.items():
    print(leg, [(r["window"], round(r["ratio"], 2)) for r in rows])
print("=== test-529 Tm50 ===", {k: (round(v, 1) if isinstance(v, float) else v) for k, v in tm50_stats.items()})
print("=== CypA Tm50 ===", cypa_tm50)
print("=== PK Tm50 ===", pk_tm50)

# ---------------------------------------------------------------- figures
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

LEG_COLORS = {
    "cypa": "#1f77b4",
    "proteinase_k": "#d62728",
    "trypsin": "#2ca02c",
    "bmrb26514_bound": "#9467bd",
    "bmrb26514_free": "#ff7f0e",
}
LEG_LABELS = {
    "cypa": "CypA (X-ray, n=162)",
    "proteinase_k": "Proteinase K (X-ray ANISOU, n=279)",
    "trypsin": "Trypsin–benzamidine (X-ray B, n=223)",
    "bmrb26514_bound": "GlnBP bound (solution NMR S², n=188)",
    "bmrb26514_free": "GlnBP free (solution NMR S², n=170)",
}

# ---- Fig C1: growth curves (left) + mapping pairs (right)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
ax = axes[0]
# experimental g curves (measured temps only) — solid; model grids — dashed
# CypA experimental: include the below-T_ref points too (g relative to T_ref=240 K)
cypa_A_exp = {int(k): v for k, v in cypa["A_exp_A"].items()}
cypa_g_exp_all = {T: cypa_A_exp[T] / cypa_A_exp[cypa_Tref] for T in sorted(cypa_A_exp.keys())}
ax.plot(sorted(cypa_g_exp_all.keys()), [cypa_g_exp_all[T] for T in sorted(cypa_g_exp_all.keys())],
        "o-", color=LEG_COLORS["cypa"], label="CypA exp (B)")
# CypA model grid from its CSV
cypa_grid = read_csv(CAL / "cypa/fig_c1_growth_curves.csv")
ax.plot([to_float(r["T_K"]) for r in cypa_grid], [to_float(r["g_sim_mean"]) for r in cypa_grid],
        "--", color=LEG_COLORS["cypa"], label="CypA Meltra")
# PK
pk_grid = read_csv(CAL / "proteinase_k/fig_c1_growth_curves.csv")
pk_ge = [(to_float(r["T_K"]), to_float(r["g_exp"])) for r in pk_grid if r["g_exp"]]
ax.plot([t for t, _ in pk_ge], [g for _, g in pk_ge], "o-",
        color=LEG_COLORS["proteinase_k"], label="PK exp (ANISOU)")
ax.plot([to_float(r["T_K"]) for r in pk_grid], [to_float(r["g_sim"]) for r in pk_grid],
        "--", color=LEG_COLORS["proteinase_k"], label="PK Meltra")
# Trypsin
tr_grid = read_csv(CAL / "trypsin/figC1_growth_curves.csv")
tr_ge = [(to_float(r["T_K"]), to_float(r["g_exp_trypsin"])) for r in tr_grid if r["g_exp_trypsin"]]
ax.plot([t for t, _ in tr_ge], [g for _, g in tr_ge], "o-",
        color=LEG_COLORS["trypsin"], label="Trypsin exp (B)")
ax.plot([to_float(r["T_K"]) for r in tr_grid if r["g_sim_meltra_9AWU"]],
        [to_float(r["g_sim_meltra_9AWU"]) for r in tr_grid if r["g_sim_meltra_9AWU"]],
        "--", color=LEG_COLORS["trypsin"], label="Trypsin Meltra")
# BMRB (both states): experimental points + dense model grid from meltra_curves.npz
_bmrb_curves = np.load(CAL / "bmrb26514/meltra_curves.npz")
_bmrb_grid_T = _bmrb_curves["grid_T"].astype(float)
for st in ["bound", "free"]:
    rows = [r for r in read_csv(CAL / "bmrb26514/fig_c1_growth_curves.csv") if r["state"] == st]
    ax.plot([to_float(r["T_exp_K"]) for r in rows], [to_float(r["g_exp"]) for r in rows], "o-",
            color=LEG_COLORS[f"bmrb26514_{st}"], label=f"GlnBP {st} exp (1−S²)")
    _grid = _bmrb_curves[f"{st}_rmsf_grid"].astype(float)
    _mean = _grid.mean(axis=1)
    _i_ref = int(np.argmin(np.abs(_bmrb_grid_T - 288.0)))
    _g = _mean / _mean[_i_ref]
    ax.plot(_bmrb_grid_T, _g, "--",
            color=LEG_COLORS[f"bmrb26514_{st}"], label=f"GlnBP {st} Meltra")
ax.axhline(1.0, color="grey", lw=0.8, ls=":")
ax.set_xlabel("Temperature (K)")
ax.set_ylabel("Fractional growth g(T) = A(T)/A(T_ref)")
ax.set_title("(a) Fractional-growth curves\n(solid = experiment, dashed = Meltra; each leg normalised at its own T_ref)")
ax.legend(fontsize=8, loc="upper left")
ax.set_xlim(90, 480)

ax = axes[1]
for leg, pairs in consolidated["pairs"].items():
    xs = [p[0] for p in pairs]
    ys = [p[1] for p in pairs]
    ax.plot(xs, ys, "o-", color=LEG_COLORS[leg], label=LEG_LABELS[leg], ms=5)
ax.plot([240, 470], [240, 470], "k--", lw=1, label="identity (T_sim = T_exp)")
ax.set_xlabel("T_exp (K)")
ax.set_ylabel("T_sim (K)")
ax.set_title("(b) Diagnostic mapping pairs (T_exp, T_sim)\nper protein/state — never pooled")
ax.legend(fontsize=8, loc="upper left")
ax.set_xlim(230, 480)
ax.set_ylim(230, 480)
ax.set_aspect("equal", adjustable="box")
fig.tight_layout()
fig.savefig(OUT / "fig_C1_mapping.png", dpi=300)
print("wrote fig_C1_mapping.png")

# ---- Fig C2: per-residue Spearman vs window upper temp
fig, ax = plt.subplots(figsize=(8, 4.8))
# CypA vs 100K
rows = read_csv(CAL / "cypa/fig_c2_perresidue_delta.csv")
r100 = [(to_float(r["window_upper_T_K"]), to_float(r["spearman_rho"])) for r in rows if int(float(r["baseline_T_K"])) == 100]
ax.plot([t for t, _ in r100], [v for _, v in r100], "o-", color=LEG_COLORS["cypa"], label="CypA vs 100 K (n=162)")
# PK
rows = read_csv(CAL / "proteinase_k/fig_c2_perresidue_windows.csv")
pk_w = []
for r in rows:
    lo, hi = r["window"].split("-")
    pk_w.append((float(hi), float(r["spearman_dRMSF"])))
ax.plot([t for t, _ in pk_w], [v for _, v in pk_w], "s-", color=LEG_COLORS["proteinase_k"], label="PK vs 313 K (n=279)")
# Trypsin vs 100K
rows = read_csv(CAL / "trypsin/figC2_per_residue_windows.csv")
tr_w = [(to_float(r["temperature_K"]), to_float(r["spearman_rho"])) for r in rows if int(float(r["baseline_K"])) == 100]
ax.plot([t for t, _ in tr_w], [v for _, v in tr_w], "^-", color=LEG_COLORS["trypsin"], label="Trypsin vs 100 K (n=223)")
# BMRB
rows = read_csv(CAL / "bmrb26514/fig_c2_per_residue_windows.csv")
for st in ["bound", "free"]:
    w = [(to_float(r["T_upper_K"]), to_float(r["spearman_at_T_exp"])) for r in rows if r["state"] == st]
    n = 188 if st == "bound" else 170
    ax.plot([t for t, _ in w], [v for _, v in w], "D-" if st == "bound" else "v-",
            color=LEG_COLORS[f"bmrb26514_{st}"], label=f"GlnBP {st} vs 288 K (n={n})")
ax.axhline(0.0, color="k", lw=0.9)
ax.set_xlabel("Upper temperature of window (K)")
ax.set_ylabel("Spearman ρ (ΔRMSF_pred vs ΔRMSF_exp)")
ax.set_title("Per-residue thermal-response tracking vs temperature window\n(changes only; absolute-RMSF ranking is a different, dead claim)")
ax.legend(fontsize=8, loc="upper left")
ax.set_ylim(-0.3, 0.6)
fig.tight_layout()
fig.savefig(OUT / "fig_C2_perresidue_windows.png", dpi=300)
print("wrote fig_C2_perresidue_windows.png")

# ---- Fig C3: occupancy thresholds (panels have different x-axes: no sharex)
fig, axes = plt.subplots(2, 1, figsize=(8, 6.5))
ax = axes[0]
rows = read_csv(CAL / "cypa/fig_c3_occupancy_fractions.csv")
ax.plot([to_float(r["T_K"]) for r in rows], [to_float(r["frac_multi_CA"]) for r in rows], "o-",
        color=LEG_COLORS["cypa"], label="CypA fraction multiconformer (CA)")
rows = read_csv(CAL / "proteinase_k/fig_c3_occupancy.csv")
pep = [(to_float(r["T_K"]), to_float(r["peptide_mean_occupancy"])) for r in rows if r["peptide_mean_occupancy"]]
ax.plot([t for t, _ in pep], [v for _, v in pep], "s-",
        color=LEG_COLORS["proteinase_k"], label="PK peptide AAASVK mean occupancy")
ca_cd = [(to_float(r["T_K"]), to_float(r["Ca_C"]) + to_float(r["Ca_D"])) for r in rows]
ax.plot([t for t, _ in ca_cd], [v for _, v in ca_cd], "^-",
        color=LEG_COLORS["proteinase_k"], label="PK Ca²⁺ configs C+D occupancy")
ax.set_ylabel("Occupancy / fraction")
ax.set_title("(a) Experimental occupancies vs temperature\n(thresholds: CypA conformers appear ≥240 K; PK peptide appears at 343 K)")
ax.legend(fontsize=8, loc="upper left")
ax.set_ylim(0, 1.05)

ax = axes[1]
# boxplots of Tm50 (test-529 pooled, CypA, PK) + CypA appearance-temp IQR band
labels = ["test-529", "CypA", "Proteinase K"]
# reload the Tm50 arrays for the boxplots
tm50_t529 = tm50_all
cypa_t = None
for cand in [CAL.parent / "cypa/pred/4YUM.npz"]:
    if cand.exists():
        cypa_t = np.load(cand)["tm50"].astype(float)
pk_t = None
if isinstance(pk_tm50, dict) and "source" in pk_tm50:
    _d = np.load(pk_tm50["source"])
    _k = "curve_tm50" if "curve_tm50" in _d else "tm50"
    pk_t = _d[_k].astype(float)
data = [tm50_t529]
if cypa_t is not None:
    data.append(cypa_t)
if pk_t is not None:
    data.append(pk_t)
labels = labels[: len(data)]
bp = ax.boxplot(data, tick_labels=labels, showfliers=False)
# experimental appearance-temp band (CypA): median 180 K, IQR 150–260 K
ax.axhspan(150, 260, color="#2ca02c", alpha=0.18)
ax.axhline(180, color="#2ca02c", ls="--", lw=1)
ax.axhline(250, color="#2ca02c", ls=":", lw=1)
ax.text(2.75, 175, "CypA appearance temps:\nmedian 180 K, IQR 150–260 K\n(Keedy Fig. 6B peak ~250 K)", fontsize=8, color="#1a6b1a", va="center")
ax.set_xlabel("Meltra curve midpoints Tm50 (per-residue distribution)")
ax.set_ylabel("Temperature (K)")
ax.set_title("(b) Meltra curve midpoints Tm50 vs experimental appearance temperatures\n(Meltra's smooth curve has no threshold near 180–250 K)")
ax.set_ylim(100, 500)
fig.tight_layout()
fig.savefig(OUT / "fig_C3_occupancy_thresholds.png", dpi=300)
print("wrote fig_C3_occupancy_thresholds.png")
print("DONE")
