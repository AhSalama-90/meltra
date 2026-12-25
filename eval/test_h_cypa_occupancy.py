#!/usr/bin/env python3
"""
TEST H — CypA occupancy prediction test (Meltra calibration section).

Question: does the FLIPPED CypA signal (per-residue dRMSF correlation -0.32,
p=3.3e-05) PREDICT rotamer occupancy shifts on the Keedy multi-temperature
CypA data? Hypothesis: vibration amplitude and rotamer redistribution are
opposites — surface loops vibrate, buried pockets redistribute rotamers —
so SMALL |dRMSF| should predict gaining a CA rotamer.

Part of the "Diagnostic of the Simulation-to-Experiment Temperature Offset"
section — NEVER a general calibration function. This test is about dRMSF
ranking of CHANGES (the surviving claim), which is different from ranking
the absolute RMSF at T (dead — Task 7: internal thermal re-ranking is
essentially absent, two ways: vs the oracle AND within the model).

Inputs (all pre-existing, no new inference):
  - Occupancies: meltra/results/full/cypa/pdb_extract/{4YUG..4YUP}.json
    (Keedy et al. eLife 2015; 9 synchrotron temps 100-310 K + 4YUP XFEL
    control, EXCLUDED from all trends). Temps verified from each PDB's
    REMARK 200 and the JSON temperature_K field (see checks below).
  - Meltra predictions: meltra/results/full/cypa/pred/4YUM.npz
    (input structure 4YUM, 300 K synchrotron — same as the CypA leg;
    per-residue curve params b, A, tm50, w + stored rmsf_curve).
    RMSF in Angstrom, model native, never x10.
  - Shared residue set n=162 and input_structure from
    calibration/cypa/mapping_fit.json.

Outcomes — window 240 K -> 310 K (the >=240 K window where new conformers
appear; 240 K is the mapping T_ref, 310 K the highest synchrotron temp):
  - PRIMARY: gains a CA rotamer — CA-multiconformer at 310 K but
    single-conformer at 240 K. Analysis set = residues single-conformer
    (CA) at 240 K.
  - SECONDARY: CA minor occupancy rises by >=0.10 between 240 K and
    310 K, on the SAME analysis set (minor occ at 240 K is 0 by
    definition there, so the rise equals the 310 K minor occupancy).
    Sensitivity: threshold 0.05.

Predictors (per residue; dRMSF = Meltra RMSF(310 K) - RMSF(240 K)):
  - P1 (primary): -|dRMSF|
  - P2: -|dRMSF| on buried residues only (RSA below the median)
  - P3 (control): signed Meltra dRMSF
  - B1: -RSA ; B2: WCN (high WCN = buried)
  - C1 (optional combined): (-|dRMSF|_z + (-RSA)_z)

RSA: computed here with a documented Shrake-Rupley implementation
(FreeSASA and Biopython/mkdssp were NOT available in this environment),
on the 4YUM structure (same input structure as the CypA leg), probe
radius 1.4 A, Chothia van der Waals radii, 642-point Fibonacci sphere
per atom; RSA = SASA / max-SASA with Tien et al. (2013) reference values.
WCN_i = sum_j 1/r_ij^2 over CA atoms, j != i, from the 4YUM CA coords.

Statistics:
  - AUROC per predictor/baseline, primary + secondary outcomes.
  - Primary CI: BLOCK bootstrap over sequence-contiguous blocks of 10
    residues (analysis set in resSeq order), 2,000 resamples.
  - Naive per-residue bootstrap CI (2,000 resamples) for comparison.
  - Primary p-value: permutation test, 10,000 shuffles of outcome labels,
    two-sided vs AUROC 0.5. Never reported as p=0.0.

CPU only. Seed fixed (20261206) throughout.
"""
import json
import math
import os
import re
import sys

import numpy as np
from scipy.stats import rankdata

BASE = os.environ.get("MELTRA_RESULTS_DIR", str(pathlib.Path(__file__).resolve().parents[1] / "results" / "full"))
OUTDIR = os.path.join(BASE, "calibration")
SEED = 20261206
rng = np.random.default_rng(SEED)

# ----------------------------------------------------------------- load data
with open(os.path.join(BASE, "calibration/cypa/mapping_fit.json")) as f:
    mapping = json.load(f)
SHARED = mapping["shared_res_seqs"]          # n = 162
assert len(SHARED) == 162, len(SHARED)
assert mapping["input_structure"].startswith("4YUM")
assert mapping["T_ref_K"] == 240

# --- verify temps from REMARK 200 in the PDB files (do not assume) ---
def remark200_temp(pdb_path):
    with open(pdb_path) as f:
        for line in f:
            m = re.search(r"REMARK 200\s+TEMPERATURE\s+\(KELVIN\)\s*:\s*(\d+)",
                          line)
            if m:
                return int(m.group(1))
    return None

TEMP_BY_PDB = {}
for pdb_id in ["4YUG", "4YUH", "4YUI", "4YUJ", "4YUK", "4YUL", "4YUM",
               "4YUN", "4YUO", "4YUP"]:
    d = json.load(open(os.path.join(BASE, "cypa/pdb_extract",
                                    f"{pdb_id}.json")))
    t_json = int(d["temperature_K"])
    t_rem = remark200_temp(os.path.join(BASE, "cypa/pdb", f"{pdb_id}.pdb"))
    assert t_json == t_rem, (pdb_id, t_json, t_rem)
    assert d["source"] == ("XFEL" if pdb_id == "4YUP" else "synchrotron")
    TEMP_BY_PDB[pdb_id] = (t_json, d["source"])
# synchrotron series: 100,150,180,240,260,273,280,300,310 ; 4YUP XFEL excluded
SYNCH = {p: t for p, (t, s) in TEMP_BY_PDB.items() if s == "synchrotron"}
assert sorted(SYNCH.values()) == [100, 150, 180, 240, 260, 273, 280, 300, 310]
assert TEMP_BY_PDB["4YUP"] == (273, "XFEL")

# --- occupancy extracts at 240 K (4YUJ) and 310 K (4YUN) ---
occ240 = json.load(open(os.path.join(BASE, "cypa/pdb_extract/4YUJ.json")))
occ310 = json.load(open(os.path.join(BASE, "cypa/pdb_extract/4YUN.json")))
assert occ240["temperature_K"] == 240 and occ310["temperature_K"] == 310
assert occ240["n_residues"] == 163 and occ310["n_residues"] == 163


def _minor(d, r):
    i = d["res_seqs"].index(r)
    return (float(d["ca_minor_occ"][i]) if d["ca_multi"][i] else 0.0)


def _multi(d, r):
    return bool(d["ca_multi"][d["res_seqs"].index(r)])


# --- Meltra predictions from stored 4YUM.npz (no new inference) ---
z = np.load(os.path.join(BASE, "cypa/pred/4YUM.npz"))
assert str(z["pdb_id"]) == "4YUM"
assert int(z["temperature_K"]) == 300
curve_temps = list(map(int, z["curve_temps"]))
assert 240 in curve_temps and 310 in curve_temps
b, A, tm50, w = (np.asarray(z["b"], float), np.asarray(z["A"], float),
                 np.asarray(z["tm50"], float), np.asarray(z["w"], float))
res_npz = list(map(int, z["res_seqs"]))
assert res_npz == list(range(2, 165)), "4YUM npz res_seqs unexpected"
rmsf_curve = np.asarray(z["rmsf_curve"], float)  # (14 temps, 163 res)


def rmsf_from_curve(T):
    return b + A / (1.0 + np.exp(-(T - tm50) / w))


i240, i310 = curve_temps.index(240), curve_temps.index(310)
rmsf240_formula = rmsf_from_curve(240.0)
rmsf310_formula = rmsf_from_curve(310.0)
# stored curve must match the formula (units: Angstrom, no x10)
formula_check = max(
    float(np.max(np.abs(rmsf240_formula - rmsf_curve[i240]))),
    float(np.max(np.abs(rmsf310_formula - rmsf_curve[i310]))))
assert formula_check < 1e-5, formula_check
rmsf240 = rmsf_curve[i240]   # stored values used for the analysis
rmsf310 = rmsf_curve[i310]
d_rmsf = rmsf310 - rmsf240    # per residue, indexed by res_npz order

# ------------------------------------------------- 4YUM structure: CA + SASA
VDW = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "H": 1.09,
       "P": 1.80, "FE": 1.94, "ZN": 1.39}  # Chothia radii (Angstrom)
# Tien et al. 2013 theoretical max SASA (A^2), Gly-X-Gly tripeptide
MAX_SASA = {"ALA": 129, "ARG": 274, "ASN": 195, "ASP": 193, "CYS": 167,
            "GLN": 225, "GLU": 223, "GLY": 104, "HIS": 224, "ILE": 197,
            "LEU": 201, "LYS": 236, "MET": 224, "PHE": 240, "PRO": 159,
            "SER": 155, "THR": 172, "TRP": 285, "TYR": 263, "VAL": 174}
PROBE = 1.4
NPTS = 642  # Fibonacci sphere points per atom


def _fibonacci_sphere(n):
    pts = []
    ga = math.pi * (3.0 - math.sqrt(5.0))
    for k in range(n):
        y = 1.0 - (k / (n - 1.0)) * 2.0
        r = math.sqrt(max(0.0, 1.0 - y * y))
        th = ga * k
        pts.append((math.cos(th) * r, y, math.sin(th) * r))
    return np.array(pts)


SPHERE = _fibonacci_sphere(NPTS)


def shrake_rupley_sasa(atoms):
    """atoms: list of (xyz np.array(3), radius). Returns per-atom SASA (A^2).

    Standard Shrake-Rupley: a surface point of atom i is buried if it lies
    within (r_j + probe) of any neighbour atom j; SASA_i = exposed fraction
    x 4*pi*(r_i+probe)^2. Neighbours searched within r_i+r_j+2*probe.
    """
    coords = np.array([a[0] for a in atoms])
    radii = np.array([a[1] for a in atoms]) + PROBE
    sasa = np.zeros(len(atoms))
    for i in range(len(atoms)):
        d = coords - coords[i]
        dist = np.sqrt((d * d).sum(axis=1))
        nbrs = np.where((dist > 0) & (dist < radii[i] + radii))[0]
        pts = coords[i] + SPHERE * radii[i]
        exposed = np.ones(NPTS, dtype=bool)
        for j in nbrs:
            dd = pts - coords[j]
            exposed &= (dd * dd).sum(axis=1) >= radii[j] ** 2
        sasa[i] = exposed.mean() * 4.0 * math.pi * radii[i] ** 2
    return sasa


atoms, atom_res, atom_name = [], [], []
ca_coords, ca_resseq = {}, {}
resname_of = {}
with open(os.path.join(BASE, "cypa/pdb/4YUM.pdb")) as f:
    seen_ca = set()
    seen_atom = set()  # (resseq, atom name): first altloc in file order wins
    for line in f:
        if not line.startswith("ATOM"):
            continue
        altloc = line[16]
        # NOTE: do NOT filter to blank/'A' only — residue 67 (PHE) exists
        # only as altlocs B and C in 4YUM, and the model itself used 'B'
        # there (4YUM.npz altloc_choices: 'BBB' for res 67, 'AAA' for
        # res 66). First altloc in file order matches the model choice.
        name = line[12:16].strip()
        resname = line[17:20].strip()
        resseq = int(line[22:26])
        if resseq not in SHARED and resseq not in res_npz:
            continue
        if (resseq, name) in seen_atom:
            continue
        seen_atom.add((resseq, name))
        elem = line[76:78].strip() or name[0]
        if elem == "H":
            continue
        xyz = np.array([float(line[30:38]), float(line[38:46]),
                        float(line[46:54])])
        atoms.append((xyz, VDW.get(elem, 1.70)))
        atom_res.append(resseq)
        atom_name.append(name)
        resname_of[resseq] = resname
        if name == "CA" and resseq not in seen_ca:
            ca_coords[resseq] = xyz
            seen_ca.add(resseq)
assert len(ca_coords) == 163, len(ca_coords)  # all res 2..164 present in 4YUM; res 156 is absent only from the SHARED set (missing in another temp's extract), not from this structure
atom_sasa = shrake_rupley_sasa(atoms)
res_sasa = {}
for resseq, s in zip(atom_res, atom_sasa):
    res_sasa[resseq] = res_sasa.get(resseq, 0.0) + float(s)
rsa = {r: res_sasa[r] / MAX_SASA[resname_of[r]] for r in SHARED}
assert all(r in rsa for r in SHARED)

# WCN_i = sum_j 1/r_ij^2 over CA atoms, j != i (4YUM CA coords, Angstrom)
ca_order = sorted(ca_coords)
C = np.array([ca_coords[r] for r in ca_order])
D2 = ((C[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
np.fill_diagonal(D2, np.inf)
wcn = {r: float((1.0 / D2[i]).sum()) for i, r in enumerate(ca_order)}
# sanity: stored npz wcn (same definition, same structure) should agree
wcn_stored = {r: float(z["wcn"][res_npz.index(r)]) for r in SHARED}
wcn_corr = float(np.corrcoef([wcn[r] for r in SHARED],
                             [wcn_stored[r] for r in SHARED])[0, 1])
assert wcn_corr > 0.99, wcn_corr

# ------------------------------------------------------------- analysis table
# index helpers: Meltra arrays are indexed by res_npz order (2..164)
pos_of = {r: i for i, r in enumerate(res_npz)}
rows = []
for r in SHARED:
    i = pos_of[r]
    rows.append({
        "resSeq": r,
        "resname": resname_of[r],
        "rmsf240_A": float(rmsf240[i]),
        "rmsf310_A": float(rmsf310[i]),
        "dRMSF_A": float(d_rmsf[i]),
        "abs_dRMSF_A": float(abs(d_rmsf[i])),
        "rsa": float(rsa[r]),
        "sasa_A2": float(res_sasa[r]),
        "wcn": float(wcn[r]),
        "ca_multi_240": _multi(occ240, r),
        "ca_multi_310": _multi(occ310, r),
        "ca_minor_occ_240": _minor(occ240, r),
        "ca_minor_occ_310": _minor(occ310, r),
    })
# PRIMARY analysis set: single-conformer (CA) at 240 K
primary = [row for row in rows if not row["ca_multi_240"]]
N = len(primary)
y_primary = np.array([1 if row["ca_multi_310"] else 0 for row in primary],
                     dtype=int)
n_pos = int(y_primary.sum())
assert N == 122, N  # expected ~122; exact n computed from the data
assert n_pos == 49, n_pos
# SECONDARY on the same set: minor-occ rise >= 0.10 (and 0.05 sensitivity)
dminor = np.array([row["ca_minor_occ_310"] - row["ca_minor_occ_240"]
                   for row in primary])  # = 310 value on this set
y_sec10 = (dminor >= 0.10).astype(int)
y_sec05 = (dminor >= 0.05).astype(int)
# auxiliary: secondary on ALL shared residues (n=162), for the record
dminor_all = np.array([row["ca_minor_occ_310"] - row["ca_minor_occ_240"]
                       for row in rows])
y_all10 = (dminor_all >= 0.10).astype(int)
y_all05 = (dminor_all >= 0.05).astype(int)

# predictors on the primary set
absd = np.array([row["abs_dRMSF_A"] for row in primary])
dr = np.array([row["dRMSF_A"] for row in primary])
rsa_arr = np.array([row["rsa"] for row in primary])
wcn_arr = np.array([row["wcn"] for row in primary])
rsa_median = float(np.median(rsa_arr))
buried = rsa_arr < rsa_median
# combined standardized score (z-scored on the primary set)
z1 = (-absd - (-absd).mean()) / (-absd).std(ddof=0)
z2 = (-rsa_arr - (-rsa_arr).mean()) / (-rsa_arr).std(ddof=0)
combined = z1 + z2


def auroc(y, s):
    """Mann-Whitney AUROC; ties get 0.5. Returns nan if one class empty."""
    y = np.asarray(y); s = np.asarray(s)
    if y.sum() == 0 or y.sum() == len(y):
        return float("nan")
    r = rankdata(s)
    n1 = int(y.sum()); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def block_bootstrap_ci(y, s, n_boot=2000, block=10, seed=SEED):
    """Block bootstrap over sequence-contiguous blocks of 10 residues
    (analysis set in resSeq order). Returns (lo, hi, boot array)."""
    rng_b = np.random.default_rng(seed)
    n = len(y)
    blocks = [np.arange(i, min(i + block, n)) for i in range(0, n, block)]
    boots = []
    for _ in range(n_boot):
        idx = np.concatenate(
            [blocks[k] for k in rng_b.integers(0, len(blocks), len(blocks))])
        idx = idx[:n]
        a = auroc(y[idx], s[idx])
        if np.isfinite(a):
            boots.append(a)
    boots = np.array(boots)
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)), boots


def naive_bootstrap_ci(y, s, n_boot=2000, seed=SEED + 1):
    rng_n = np.random.default_rng(seed)
    n = len(y)
    boots = []
    for _ in range(n_boot):
        idx = rng_n.integers(0, n, n)
        a = auroc(y[idx], s[idx])
        if np.isfinite(a):
            boots.append(a)
    boots = np.array(boots)
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def permutation_p(y, s, n_perm=10000, seed=SEED + 2):
    """Two-sided permutation p vs AUROC 0.5."""
    rng_p = np.random.default_rng(seed)
    obs = auroc(y, s)
    cnt = 0
    for _ in range(n_perm):
        a = auroc(rng_p.permutation(y), s)
        if abs(a - 0.5) >= abs(obs - 0.5):
            cnt += 1
    return (cnt + 1) / (n_perm + 1), obs


def evaluate(name, y, s, mask=None, note=""):
    """AUROC + block CI + naive CI + permutation p. mask restricts to a
    subset (e.g. buried-only P2); stats are computed WITHIN that subset."""
    if mask is not None:
        y, s = np.asarray(y)[mask], np.asarray(s)[mask]
    n = len(y); npos = int(np.asarray(y).sum())
    obs = auroc(y, s)
    blo, bhi, _ = block_bootstrap_ci(y, s)
    nlo, nhi = naive_bootstrap_ci(y, s)
    p, _ = permutation_p(y, s)
    return {"predictor": name, "n": n, "n_positive": npos,
            "positive_rate": npos / n if n else float("nan"),
            "auroc": obs, "block_ci_95": [blo, bhi],
            "naive_ci_95": [nlo, nhi], "permutation_p": p,
            "permutation_n": 10000, "note": note}


results = {}
# ---- PRIMARY outcome (gains a CA rotamer, 240 -> 310 K, n=122) ----
results["primary"] = [
    evaluate("P1_-abs_dRMSF", y_primary, -absd,
             note="primary predictor: small amplitude -> more likely to shift"),
    evaluate("P2_-abs_dRMSF_buried_only", y_primary, -absd, mask=buried,
             note="P1 restricted to buried residues (RSA < median); AUROC computed within that subset"),
    evaluate("P3_signed_dRMSF", y_primary, dr,
             note="control: checks the sign"),
    evaluate("B1_-RSA", y_primary, -rsa_arr,
             note="baseline: low RSA -> more likely to shift"),
    evaluate("B2_WCN", y_primary, wcn_arr,
             note="baseline: high WCN = buried -> more likely to shift"),
    evaluate("C1_combined_z", y_primary, combined,
             note="optional combined standardized score (-|dRMSF|_z + (-RSA)_z)"),
]
# ---- SECONDARY outcome (minor-occ rise, same analysis set) ----
results["secondary_ge0.10"] = [
    evaluate("P1_-abs_dRMSF", y_sec10, -absd),
    evaluate("P2_-abs_dRMSF_buried_only", y_sec10, -absd, mask=buried),
    evaluate("P3_signed_dRMSF", y_sec10, dr),
    evaluate("B1_-RSA", y_sec10, -rsa_arr),
    evaluate("B2_WCN", y_sec10, wcn_arr),
    evaluate("C1_combined_z", y_sec10, combined),
]
results["secondary_ge0.05_sensitivity"] = [
    evaluate("P1_-abs_dRMSF", y_sec05, -absd),
    evaluate("P2_-abs_dRMSF_buried_only", y_sec05, -absd, mask=buried),
    evaluate("P3_signed_dRMSF", y_sec05, dr),
    evaluate("B1_-RSA", y_sec05, -rsa_arr),
    evaluate("B2_WCN", y_sec05, wcn_arr),
    evaluate("C1_combined_z", y_sec05, combined),
]
# ---- auxiliary: secondary on ALL shared residues (n=162) ----
results["secondary_all_shared_ge0.10"] = [
    evaluate("P1_-abs_dRMSF", y_all10,
             -np.array([row["abs_dRMSF_A"] for row in rows])),
    evaluate("B1_-RSA", y_all10, np.array([row["rsa"] for row in rows])),
    evaluate("B2_WCN", y_all10, np.array([row["wcn"] for row in rows])),
]
results["secondary_all_shared_ge0.05"] = [
    evaluate("P1_-abs_dRMSF", y_all05,
             -np.array([row["abs_dRMSF_A"] for row in rows])),
    evaluate("B1_-RSA", y_all05, np.array([row["rsa"] for row in rows])),
    evaluate("B2_WCN", y_all05, np.array([row["wcn"] for row in rows])),
]

# descriptive stats
desc = {
    "dRMSF_A": {"median": float(np.median(dr)), "mean": float(np.mean(dr)),
                "min": float(dr.min()), "max": float(dr.max())},
    "abs_dRMSF_A": {"median": float(np.median(absd)),
                    "mean": float(np.mean(absd))},
    "RSA_primary_set": {"median": float(np.median(rsa_arr)),
                        "mean": float(np.mean(rsa_arr))},
    "RSA_median_threshold_buried": rsa_median,
    "n_buried_in_primary_set": int(buried.sum()),
    "dRMSF_gainers_median_A": float(np.median(dr[y_primary == 1])),
    "dRMSF_non_gainers_median_A": float(np.median(dr[y_primary == 0])),
    "abs_dRMSF_gainers_median_A": float(np.median(absd[y_primary == 1])),
    "abs_dRMSF_non_gainers_median_A": float(np.median(absd[y_primary == 0])),
    "RSA_gainers_median": float(np.median(rsa_arr[y_primary == 1])),
    "RSA_non_gainers_median": float(np.median(rsa_arr[y_primary == 0])),
    "WCN_gainers_median": float(np.median(wcn_arr[y_primary == 1])),
    "WCN_non_gainers_median": float(np.median(wcn_arr[y_primary == 0])),
}

out = {
    "test": "TEST H — CypA occupancy prediction",
    "section": "Diagnostic of the Simulation-to-Experiment Temperature Offset (NOT a general calibration function)",
    "seed": SEED,
    "input_structure": "4YUM (300 K synchrotron; same as the CypA leg)",
    "pred_file": "cypa/pred/4YUM.npz (no new inference; stored rmsf_curve used)",
    "curve_formula_check_max_abs_diff_A": formula_check,
    "temps_verified_remark200": {p: TEMP_BY_PDB[p][0] for p in TEMP_BY_PDB},
    "xfel_4YUP_excluded": True,
    "shared_residues_n": 162,
    "shared_residues_note": "resSeqs 2..164 except 156 (absent from the shared set in mapping_fit.json)",
    "window_K": [240, 310],
    "window_reason": ">=240 K window where new conformers appear; 240 K is the mapping T_ref, 310 K the highest synchrotron temp",
    "primary_outcome": "gains a CA rotamer — CA-multiconformer at 310 K but single-conformer at 240 K",
    "primary_analysis_set": "residues single-conformer (CA) at 240 K",
    "primary_n": N,
    "primary_n_positive": n_pos,
    "primary_positive_rate": n_pos / N,
    "secondary_outcome": "CA minor occupancy rises by >=0.10 between 240 K and 310 K, same analysis set (single@240K); sensitivity threshold 0.05",
    "secondary_ge0.10_n_positive": int(y_sec10.sum()),
    "secondary_ge0.05_n_positive": int(y_sec05.sum()),
    "secondary_all_shared_n": 162,
    "secondary_all_shared_ge0.10_n_positive": int(y_all10.sum()),
    "secondary_all_shared_ge0.05_n_positive": int(y_all05.sum()),
    "frac_multi_CA_240K_shared": float(np.mean([_multi(occ240, r) for r in SHARED])),
    "frac_multi_CA_310K_shared": float(np.mean([_multi(occ310, r) for r in SHARED])),
    "rsa_method": "Shrake-Rupley (implemented here; FreeSASA and Biopython/mkdssp unavailable in this environment), probe 1.4 A, Chothia van der Waals radii, 642-point Fibonacci sphere per atom, all heavy atoms of 4YUM, first altloc in file order per atom (matches the model's altloc_choices in 4YUM.npz, e.g. 'B' at res 67 which has only altlocs B/C, 'A' at res 66); RSA = SASA / Tien et al. 2013 max SASA",
    "rsa_reference_max_sasa": MAX_SASA,
    "wcn_method": "WCN_i = sum_j 1/r_ij^2 over CA atoms, j != i, from 4YUM CA coordinates (Angstrom); correlation with the WCN stored in 4YUM.npz = %.4f" % wcn_corr,
    "dRMSF_definition": "Meltra RMSF(310 K) - RMSF(240 K), Angstrom, model native (never x10), from stored rmsf_curve of 4YUM.npz",
    "ci_method": "block bootstrap over sequence-contiguous blocks of 10 residues (analysis set in resSeq order), 2,000 resamples; naive per-residue bootstrap (2,000) for comparison",
    "p_method": "permutation test, 10,000 shuffles of outcome labels, two-sided vs AUROC 0.5, p = (count+1)/(10000+1)",
    "results": results,
    "descriptive": desc,
    "per_residue": rows,
    "caveats": [
        "n = 1 protein, single crystal form (P212121).",
        "Analysis set is a single-conformer subset (n=122 of 162 shared residues); gainers are common (40.2% positive rate), so AUROC is on a balanced-ish outcome, not a rare event.",
        "Occupancy/B-factor degeneracy: occupancies are model-dependent (qFit + refinement) and B-factors conflate static disorder, lattice disorder and dynamics.",
        "The 240 K point is 80 K below Meltra's 320 K training floor: RMSF(240 K) and RMSF(310 K) are both extrapolations, not interpolations.",
        "Post-hoc outcome definition: the outcome (gains a CA rotamer, 240->310 K) was defined on the same data that motivated the test (the -0.32 flipped signal); this is a caveat, not a crime, but it means the result is hypothesis-generating, not confirmatory.",
        "Only the pre-registered window (240->310 K) and thresholds (0.10, sensitivity 0.05) were tried; no other windows/thresholds were explored.",
        "Block-bootstrap CI is the primary CI (residues within one protein are correlated); the naive per-residue CI overstates significance.",
        "Tm50 is constrained to [300, 470] K by the model architecture, so Meltra dRMSF over 240->310 K is a small tail effect of the sigmoid (median dRMSF is small); the test ranks that tail, not a threshold crossing.",
    ],
}

with open(os.path.join(OUTDIR, "test_h_cypa_occupancy.json"), "w") as f:
    json.dump(out, f, indent=1)

print("temps verified (REMARK 200 == JSON):", TEMP_BY_PDB)
print("formula-vs-stored max abs diff (A):", formula_check)
print("WCN corr vs stored npz wcn: %.4f" % wcn_corr)
print("PRIMARY n=%d positives=%d rate=%.4f" % (N, n_pos, n_pos / N))
print("SECONDARY >=0.10 positives=%d ; >=0.05 positives=%d"
      % (int(y_sec10.sum()), int(y_sec05.sum())))
for r in results["primary"]:
    print("%-28s AUROC %.4f  blockCI [%.4f, %.4f]  naiveCI [%.4f, %.4f]  p=%.4g  (n=%d, pos=%d)"
          % (r["predictor"], r["auroc"], r["block_ci_95"][0], r["block_ci_95"][1],
             r["naive_ci_95"][0], r["naive_ci_95"][1], r["permutation_p"],
             r["n"], r["n_positive"]))
print("WROTE", os.path.join(OUTDIR, "test_h_cypa_occupancy.json"))
