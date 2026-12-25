#!/usr/bin/env python3
"""
TEST H replication — E. coli dihydrofolate reductase (DHFR) occupancy
prediction test.

Same method as TEST H on CypA (test_h_cypa_occupancy.py) and the PK /
PTP1B replications (test_h_pk_occupancy.py, test_h_ptp1b_occupancy.py),
applied to the Keedy 2014 Structure 2-temperature multiconformer pair
of the DHFR Michaelis complex (4PSS/4PST; 100/277 K;
DOI 10.1016/j.str.2014.04.016). This is the THIRD replication of the
CypA weak positive (AUROC 0.6374, p=0.0097, n=122, 49 positives —
does NOT survive Bonferroni across 6 predictors, alpha=0.0083).
Replication, not stronger correction, is the fix: if AUROC ~0.6+ is
consistent across systems, the multiple-testing problem disappears.

CONDITIONAL FALLBACK, NOT A CLEAN SYSTEM #3 (scout verdict): DHFR has
only 2 temperatures, a FLAT net multiconformer fraction (105 -> 104)
with 25 gains offset by 26 losses (churn, matching the paper's own
cryo-artifact conclusion), is a ligand-bound Michaelis complex, and
both temps are below Meltra's 320 K training floor. It tests "which
residues gain a rotamer between 100 K and 277 K", NOT "rotamer gain
grows with T". All five caveats travel with any DHFR result.

Question: does the flipped signal (small |dRMSF| -> more likely to
redistribute rotamers) predict rotamer occupancy shifts on DHFR?

Part of the "Diagnostic of the Simulation-to-Experiment Temperature
Offset" section — NEVER a general calibration function. This test is
about dRMSF ranking of CHANGES (the surviving claim), not ranking the
absolute RMSF at T (dead — Task 7).

Inputs:
  - Occupancies: test_h_system3_scout/dhfr_4PSS.json,
    dhfr_4PST.json (script-85 definitions: ca_multi = >=2 CA altlocs;
    ca_minor_occ = 1 - max CA occupancy, NaN for single). Temps
    verified from REMARK 200 in each PDB. CA-multi counts must
    reproduce the scout's 105/104.
  - Meltra predictions: calibration/pred_4PST.npz (frozen best_val.pt,
    MD5 6cb1ca062df86fc62a9314e5576486ad; input 4PST, 277 K — the
    higher-temp structure, CypA convention). RMSF(100 K) and
    RMSF(277 K) from the stored rmsf_curve rows, cross-checked against
    the curve formula b + A*sigmoid((T-tm50)/w).
  - Input structure for RSA/WCN: 4PST (277 K). The deposited complex
    carries folate + NADP+ + Mn2+ (HETATM); Meltra predicts the apo
    monomer, so the input is the protein chain A only (ligands are
    excluded by construction — parse_backbone_for_model reads ATOM
    records only, and the RSA parse reads chain-A ATOM records only).

Outcomes — window 100 K -> 277 K (the only two temps available):
  - PRIMARY: gains a CA rotamer — CA-multiconformer at 277 K but
    single-conformer at 100 K. Analysis set = residues
    single-conformer (CA) at 100 K.
  - SECONDARY: CA minor occupancy rises by >=0.10 between 100 K and
    277 K, on the SAME analysis set. Sensitivity: threshold 0.05.
  - AUXILIARY: secondary on ALL shared residues (n=158), for the
    record.

Predictors (per residue; dRMSF = Meltra RMSF(277 K) - RMSF(100 K)):
  - P1 (primary): -|dRMSF|
  - P2: -|dRMSF| on buried residues only (RSA below the median)
  - P3 (control): signed Meltra dRMSF
  - B1: -RSA ; B2: WCN (high WCN = buried)
  - C1 (optional combined): (-|dRMSF|_z + (-RSA)_z)

RSA: Shrake-Rupley implementation copied from test_h_cypa_occupancy.py
(probe 1.4 A, Chothia van der Waals radii, 642-point Fibonacci sphere
per atom; RSA = SASA / Tien et al. 2013 max SASA), on the 4PST PDB
(chain A ATOM records, all heavy atoms, first altloc in file order
per atom — same convention as the CypA script).
WCN_i = sum_j 1/r_ij^2 over CA atoms, j != i, recomputed from the 4PST
PDB CA coordinates at the altlocs the model picked (pred_4PST.npz
altloc_choices) and cross-checked against the stored wcn.

Statistics (identical to CypA TEST H):
  - AUROC per predictor/baseline, primary + secondary outcomes.
  - Primary CI: BLOCK bootstrap over sequence-contiguous blocks of 10
    residues (analysis set in resSeq order), 2,000 resamples.
  - Naive per-residue bootstrap CI (2,000 resamples) for comparison.
  - Primary p-value: permutation test, 10,000 shuffles of outcome
    labels, two-sided vs AUROC 0.5. Never reported as p=0.0.

CPU only. Seed fixed (20261206) throughout — same as CypA TEST H.
"""
import json
import math
import os

import numpy as np
from scipy.stats import rankdata

BASE = os.environ.get("MELTRA_RESULTS_DIR", str(pathlib.Path(__file__).resolve().parents[1] / "results" / "full"))
CAL = os.path.join(BASE, "calibration")
SCOUT = os.path.join(CAL, "test_h_system3_scout")
OUTDIR = CAL
SEED = 20261206
rng = np.random.default_rng(SEED)

# ----------------------------------------------------------------- load data
TEMPS = [100, 277]
PDBS = {100: "4PSS", 277: "4PST"}
CA_MULTI_COUNT_EXPECTED = {100: 105, 277: 104}
EXT = {}
for t in TEMPS:
    d = json.load(open(os.path.join(SCOUT, f"dhfr_{PDBS[t]}.json")))
    assert d["pdb_id"] == PDBS[t], (t, d["pdb_id"])
    assert int(d["temperature_K"]) == t, (t, d["temperature_K"])
    assert d["temp_source"] == "REMARK 200 TEMPERATURE (KELVIN)", \
        (t, d["temp_source"])
    assert int(sum(d["ca_multi"])) == CA_MULTI_COUNT_EXPECTED[t], \
        (t, sum(d["ca_multi"]))
    EXT[t] = d
print("CA-multi counts reproduce the scout exactly:",
      {t: int(sum(EXT[t]["ca_multi"])) for t in TEMPS})

# shared residue set = intersection of resSeqs across both temps
shared = sorted(set(EXT[100]["res_seqs"]) & set(EXT[277]["res_seqs"]))
print("shared n:", len(shared), "resSeqs:", shared[0], "-", shared[-1])
# resSeq 152 is absent from BOTH structures (no CA ATOM — disordered /
# unmodelled in the deposited models, verified in the raw PDBs); the
# shared set is 1..159 minus 152.
MISSING_RES = sorted(set(range(1, 160)) - set(shared))
assert MISSING_RES == [152], MISSING_RES
assert shared == [r for r in range(1, 160) if r != 152], shared[:5]
assert EXT[100]["seq"] == EXT[277]["seq"], "sequences disagree"
SEQ = EXT[100]["seq"]
assert len(SEQ) == len(shared) == 158

# CA-multi / CA-minor-occ on the shared set, script-85 definitions
CA = {}
for t in TEMPS:
    m = {r: (bool(cm), mo) for r, cm, mo in
         zip(EXT[t]["res_seqs"], EXT[t]["ca_multi"], EXT[t]["ca_minor_occ"])}
    CA[t] = {"multi": np.array([m[r][0] for r in shared], dtype=bool),
             "minor": np.array([m[r][1] for r in shared], dtype=float)}
print("CA-multi on shared set:",
      {t: int(CA[t]["multi"].sum()) for t in TEMPS})
# churn check: gains vs losses (the paper's cryo-artifact pattern)
gains = int((~CA[100]["multi"] & CA[277]["multi"]).sum())
losses = int((CA[100]["multi"] & ~CA[277]["multi"]).sum())
print("gains (single->multi):", gains, "; losses (multi->single):", losses)
assert gains == 25 and losses == 26, (gains, losses)

# --- Meltra predictions from pred_4PST.npz (fresh inference, this task) ---
z = np.load(os.path.join(CAL, "pred_4PST.npz"))
assert str(z["pdb_id"]) == "4PST"
assert list(map(int, z["curve_temps"])) == \
    [100, 277, 320, 348, 379, 413, 450]
assert list(map(int, z["res_seqs"])) == shared
assert str(z["seq"]) == SEQ
b, A, tm50, w = (np.asarray(z["b"], float),
                 np.asarray(z["A"], float),
                 np.asarray(z["tm50"], float),
                 np.asarray(z["w"], float))
assert len(b) == 158
rmsf_curve = np.asarray(z["rmsf_curve"], float)  # (7 temps, 158 res)


def rmsf_from_curve(T):
    return b + A / (1.0 + np.exp(-(T - tm50) / w))


formula_check = max(
    float(np.max(np.abs(rmsf_from_curve(100.0) - rmsf_curve[0]))),
    float(np.max(np.abs(rmsf_from_curve(277.0) - rmsf_curve[1]))))
assert formula_check < 1e-5, formula_check
rmsf100 = rmsf_curve[0]
rmsf277 = rmsf_curve[1]
d_rmsf = rmsf277 - rmsf100
print("formula-vs-stored max abs diff (A):", formula_check)
print("dRMSF min/median/max (A): %.4f / %.4f / %.4f"
      % (float(d_rmsf.min()), float(np.median(d_rmsf)),
         float(d_rmsf.max())))
print("fraction dRMSF > 0: %.4f" % float(np.mean(d_rmsf > 0)))

# ------------------------------------------------- 4PST PDB: CA + SASA
# Same Shrake-Rupley implementation as test_h_cypa_occupancy.py.
VDW = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "H": 1.09,
       "P": 1.80, "FE": 1.94, "ZN": 1.39}  # Chothia radii (Angstrom)
MAX_SASA = {"ALA": 129, "ARG": 274, "ASN": 195, "ASP": 193, "CYS": 167,
            "GLN": 225, "GLU": 223, "GLY": 104, "HIS": 224, "ILE": 197,
            "LEU": 201, "LYS": 236, "MET": 224, "PHE": 240, "PRO": 159,
            "SER": 155, "THR": 172, "TRP": 285, "TYR": 263, "VAL": 174}
PROBE = 1.4
NPTS = 642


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


# Parse 4PST.pdb ATOM records, chain A, fixed-width columns; first
# altloc in file order per atom (same convention as the CypA script),
# heavy atoms only (element column 77-78 != 'H'). HETATM ligands
# (FOL, NAP, MN, HOH) are excluded by construction.
PDB = "/tmp/4PST.pdb"
atoms, atom_res, atom_name = [], [], []
ca_coords = {}
ca_by_alt = {}
resname_pdb = {}
seen_atom = set()
for line in open(PDB):
    if not line.startswith("ATOM"):
        continue
    if line[21] != "A":
        continue
    name = line[12:16].strip()
    altloc = line[16]
    resname = line[17:20].strip()
    resseq = int(line[22:26])
    elem = line[76:78].strip() or name[0]
    if elem == "H":
        continue
    key = (resseq, name)
    xyz = np.array([float(line[30:38]), float(line[38:46]),
                    float(line[46:54])])
    if key in seen_atom:
        if name == "CA":
            ca_by_alt.setdefault(resseq, {})[altloc] = xyz
        continue
    seen_atom.add(key)
    atoms.append((xyz, VDW.get(elem, 1.70)))
    atom_res.append(resseq)
    atom_name.append(name)
    resname_pdb[resseq] = resname
    if name == "CA":
        if resseq not in ca_coords:
            ca_coords[resseq] = xyz
        ca_by_alt.setdefault(resseq, {})[altloc] = xyz
assert sorted(ca_coords) == shared, "PDB CA resSeqs != shared set"
AA3_TO_1 = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
            "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
            "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
            "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}
assert all(AA3_TO_1.get(resname_pdb[r], "X") == a
           for r, a in zip(shared, SEQ)), \
    "PDB comp != extract seq on shared set"
atom_sasa = shrake_rupley_sasa(atoms)
res_sasa = {}
for resseq, s in zip(atom_res, atom_sasa):
    res_sasa[resseq] = res_sasa.get(resseq, 0.0) + float(s)
rsa = {r: res_sasa[r] / MAX_SASA[resname_pdb[r]] for r in shared}
assert all(r in rsa for r in shared)

# WCN recomputed from the PDB CA coords at the altlocs the model picked
# (pred_4PST.npz altloc_choices), cross-checked vs the stored wcn.
# NOTE: WCN sums over ALL residues in the structure (158 = the shared
# set here), so no subset correction is needed.
alt_choices = [str(a) for a in z["altloc_choices"]]
assert len(alt_choices) == 158
wcn_stored = np.asarray(z["wcn"], float)
C = np.zeros((len(shared), 3))
n_first_differs = 0
for i, r in enumerate(shared):
    picked = alt_choices[i]  # model index = position in shared (resSeqs 1..159)
    assert len(picked) == 3, (r, picked)
    ca_pick = picked[1]
    assert ca_pick in ca_by_alt[r], (r, ca_pick, sorted(ca_by_alt[r]))
    C[i] = ca_by_alt[r][ca_pick]
    first_alt = sorted(ca_by_alt[r])[0]
    if ca_pick != first_alt:
        n_first_differs += 1
D2 = ((C[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
np.fill_diagonal(D2, np.inf)
wcn_recomp = np.array([(1.0 / D2[i]).sum() for i in range(len(shared))])
wcn_check = float(np.max(np.abs(wcn_recomp - wcn_stored)))
assert wcn_check < 1e-6, wcn_check
print("WCN cross-check: recomputed == stored wcn "
      "(max |diff| %.2e); alt_choices differs from first-in-file-order "
      "at %d/%d shared residues (RSA uses first-in-file-order, CypA convention)"
      % (wcn_check, n_first_differs, len(shared)))
wcn = {r: float(v) for r, v in zip(shared, wcn_recomp)}

# ------------------------------------------------------------- analysis table
pos_of = {r: i for i, r in enumerate(shared)}
rows = []
for r in shared:
    i = pos_of[r]
    rows.append({
        "resSeq": r,
        "resname": SEQ[i],
        "rmsf100_A": float(rmsf100[i]),
        "rmsf277_A": float(rmsf277[i]),
        "dRMSF_A": float(d_rmsf[i]),
        "abs_dRMSF_A": float(abs(d_rmsf[i])),
        "rsa": float(rsa[r]),
        "sasa_A2": float(res_sasa[r]),
        "wcn": float(wcn[r]),
        "ca_multi_100": bool(CA[100]["multi"][i]),
        "ca_multi_277": bool(CA[277]["multi"][i]),
        "ca_minor_occ_100": (None if np.isnan(CA[100]["minor"][i])
                             else float(CA[100]["minor"][i])),
        "ca_minor_occ_277": (None if np.isnan(CA[277]["minor"][i])
                             else float(CA[277]["minor"][i])),
    })
# PRIMARY analysis set: single-conformer (CA) at 100 K
primary = [row for row in rows if not row["ca_multi_100"]]
N = len(primary)
y_primary = np.array([1 if row["ca_multi_277"] else 0 for row in primary],
                     dtype=int)
n_pos = int(y_primary.sum())
# SECONDARY on the same set: minor-occ rise >= 0.10 (and 0.05 sensitivity)
dminor = np.array([(row["ca_minor_occ_277"] or 0.0)
                   - (row["ca_minor_occ_100"] or 0.0)
                   for row in primary])
y_sec10 = (dminor >= 0.10).astype(int)
y_sec05 = (dminor >= 0.05).astype(int)
# auxiliary: secondary on ALL shared residues (n=158), for the record
dminor_all = np.array([(row["ca_minor_occ_277"] or 0.0)
                       - (row["ca_minor_occ_100"] or 0.0)
                       for row in rows])
y_all10 = (dminor_all >= 0.10).astype(int)
y_all05 = (dminor_all >= 0.05).astype(int)

# predictors on the primary set
absd = np.array([row["abs_dRMSF_A"] for row in primary])
dr = np.array([row["dRMSF_A"] for row in primary])
rsa_arr = np.array([row["rsa"] for row in primary])
wcn_arr = np.array([row["wcn"] for row in primary])
rsa_median = float(np.median(rsa_arr)) if N else float("nan")
buried = rsa_arr < rsa_median
z1 = (-absd - (-absd).mean()) / (-absd).std(ddof=0) if N else np.array([])
z2 = (-rsa_arr - (-rsa_arr).mean()) / (-rsa_arr).std(ddof=0) if N else np.array([])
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
    if npos == 0 or npos == n:
        return {"predictor": name, "n": n, "n_positive": npos,
                "positive_rate": npos / n if n else float("nan"),
                "auroc": obs, "block_ci_95": [float("nan"), float("nan")],
                "naive_ci_95": [float("nan"), float("nan")],
                "permutation_p": float("nan"), "permutation_n": 10000,
                "note": note + " — one class empty, CI/p undefined"}
    blo, bhi, _ = block_bootstrap_ci(y, s)
    nlo, nhi = naive_bootstrap_ci(y, s)
    p, _ = permutation_p(y, s)
    return {"predictor": name, "n": n, "n_positive": npos,
            "positive_rate": npos / n if n else float("nan"),
            "auroc": obs, "block_ci_95": [blo, bhi],
            "naive_ci_95": [nlo, nhi], "permutation_p": p,
            "permutation_n": 10000, "note": note}


results = {}
# ---- PRIMARY outcome (gains a CA rotamer, 100 -> 277 K) ----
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
# ---- auxiliary: secondary on ALL shared residues (n=158) ----
results["secondary_all_shared_ge0.10"] = [
    evaluate("P1_-abs_dRMSF", y_all10,
             -np.array([row["abs_dRMSF_A"] for row in rows])),
    evaluate("P3_signed_dRMSF", y_all10,
             np.array([row["dRMSF_A"] for row in rows])),
    evaluate("B1_-RSA", y_all10, np.array([row["rsa"] for row in rows])),
    evaluate("B2_WCN", y_all10, np.array([row["wcn"] for row in rows])),
]
results["secondary_all_shared_ge0.05"] = [
    evaluate("P1_-abs_dRMSF", y_all05,
             -np.array([row["abs_dRMSF_A"] for row in rows])),
    evaluate("P3_signed_dRMSF", y_all05,
             np.array([row["dRMSF_A"] for row in rows])),
    evaluate("B1_-RSA", y_all05, np.array([row["rsa"] for row in rows])),
    evaluate("B2_WCN", y_all05, np.array([row["wcn"] for row in rows])),
]

# descriptive stats
desc = {
    "dRMSF_A": {"median": float(np.median(dr)) if N else float("nan"),
                "mean": float(np.mean(dr)) if N else float("nan"),
                "min": float(dr.min()) if N else float("nan"),
                "max": float(dr.max()) if N else float("nan")},
    "abs_dRMSF_A": {"median": float(np.median(absd)) if N else float("nan"),
                    "mean": float(np.mean(absd)) if N else float("nan")},
    "RSA_primary_set": {"median": float(np.median(rsa_arr)) if N else float("nan"),
                        "mean": float(np.mean(rsa_arr)) if N else float("nan")},
    "RSA_median_threshold_buried": rsa_median,
    "n_buried_in_primary_set": int(buried.sum()) if N else 0,
    "dRMSF_gainers_median_A": float(np.median(dr[y_primary == 1])) if n_pos else float("nan"),
    "dRMSF_non_gainers_median_A": float(np.median(dr[y_primary == 0])) if (N - n_pos) else float("nan"),
    "abs_dRMSF_gainers_median_A": float(np.median(absd[y_primary == 1])) if n_pos else float("nan"),
    "abs_dRMSF_non_gainers_median_A": float(np.median(absd[y_primary == 0])) if (N - n_pos) else float("nan"),
    "RSA_gainers_median": float(np.median(rsa_arr[y_primary == 1])) if n_pos else float("nan"),
    "RSA_non_gainers_median": float(np.median(rsa_arr[y_primary == 0])) if (N - n_pos) else float("nan"),
    "WCN_gainers_median": float(np.median(wcn_arr[y_primary == 1])) if n_pos else float("nan"),
    "WCN_non_gainers_median": float(np.median(wcn_arr[y_primary == 0])) if (N - n_pos) else float("nan"),
}

out = {
    "test": "TEST H replication — DHFR occupancy prediction (CONDITIONAL 2-POINT FALLBACK, NOT a clean system #3)",
    "section": "Diagnostic of the Simulation-to-Experiment Temperature Offset (NOT a general calibration function)",
    "seed": SEED,
    "input_structure": "4PST (277 K; higher-temp structure, CypA convention)",
    "pred_file": "calibration/pred_4PST.npz (fresh inference this task, test_h_infer.py)",
    "model_checkpoint_md5": "6cb1ca062df86fc62a9314e5576486ad",
    "curve_formula_check_max_abs_diff_A": formula_check,
    "wcn_crosscheck_max_abs_diff": wcn_check,
    "temps_K": TEMPS,
    "temps_verified_vs_REMARK_200": True,
    "source": "Keedy et al., Structure 2014, 22:899-910 (DOI 10.1016/j.str.2014.04.016, PMID 24882744); PDB 4PSS/4PST, E. coli DHFR Michaelis complex (folate + NADP+ + Mn2+), multiconformer models",
    "occupancy_extracts": "test_h_system3_scout/dhfr_4PSS.json, dhfr_4PST.json (script-85 definitions; ca_multi = >=2 CA altlocs; ca_minor_occ = 1 - max CA occupancy, NaN for single)",
    "ca_multi_counts_verified": {str(t): int(CA[t]["multi"].sum())
                                 for t in TEMPS},
    "ca_multi_counts_expected": {str(t): CA_MULTI_COUNT_EXPECTED[t]
                                 for t in TEMPS},
    "churn_gains_100_to_277K": gains,
    "churn_losses_100_to_277K": losses,
    "shared_residues_n": len(shared),
    "shared_residues_note": "resSeqs 1..159 present at both temps except resSeq 152, absent from both structures (no CA ATOM — disordered/unmodelled in the deposited models, verified in the raw PDBs); residue 160 absent; sequences identical; model seq (4PST) == extract seq",
    "missing_residues": {"resSeqs": MISSING_RES,
                         "reason": "no CA ATOM in either deposited structure (disordered/unmodelled)"},
    "window_K": [100, 277],
    "window_reason": "the only two temps available (2-point pair, no series)",
    "primary_outcome": "gains a CA rotamer — CA-multiconformer at 277 K but single-conformer at 100 K",
    "primary_analysis_set": "residues single-conformer (CA) at 100 K",
    "primary_n": N,
    "primary_n_positive": n_pos,
    "primary_positive_rate": n_pos / N if N else float("nan"),
    "secondary_outcome": "CA minor occupancy rises by >=0.10 between 100 K and 277 K, same analysis set (single@100K); sensitivity threshold 0.05",
    "secondary_ge0.10_n_positive": int(y_sec10.sum()),
    "secondary_ge0.05_n_positive": int(y_sec05.sum()),
    "secondary_all_shared_n": len(shared),
    "secondary_all_shared_ge0.10_n_positive": int(y_all10.sum()),
    "secondary_all_shared_ge0.05_n_positive": int(y_all05.sum()),
    "frac_multi_CA_100K_shared": float(np.mean(CA[100]["multi"])),
    "frac_multi_CA_277K_shared": float(np.mean(CA[277]["multi"])),
    "rsa_method": "Shrake-Rupley (copied from test_h_cypa_occupancy.py), probe 1.4 A, Chothia van der Waals radii, 642-point Fibonacci sphere per atom, all heavy atoms of 4PST PDB (chain A ATOM records; HETATM ligands FOL/NAP/MN/HOH excluded), first altloc in file order per atom; RSA = SASA / Tien et al. 2013 max SASA",
    "rsa_reference_max_sasa": MAX_SASA,
    "wcn_method": "WCN_i = sum_j 1/r_ij^2 over CA atoms, j != i, recomputed from the 4PST PDB CA coords at the altlocs the model picked (pred_4PST.npz altloc_choices); cross-checked vs the stored wcn (max |diff| < 1e-6)",
    "dRMSF_definition": "Meltra RMSF(277 K) - RMSF(100 K), Angstrom, model native (never x10), from stored rmsf_curve of pred_4PST.npz",
    "ci_method": "block bootstrap over sequence-contiguous blocks of 10 residues (analysis set in resSeq order), 2,000 resamples; naive per-residue bootstrap (2,000) for comparison",
    "p_method": "permutation test, 10,000 shuffles of outcome labels, two-sided vs AUROC 0.5, p = (count+1)/(10000+1)",
    "results": results,
    "descriptive": desc,
    "per_residue": rows,
    "caveats": [
        "CONDITIONAL FALLBACK ONLY: DHFR has only 2 temperatures — no series, no trend, no window choice, no cross-window replication. It tests 'which residues gain a rotamer between 100 K and 277 K', NOT 'rotamer gain grows with T'.",
        "CHURN, NOT GROWTH: net CA-multi fraction is FLAT (105 -> 104 on the shared set); 25 gains are offset by 26 losses. Gains may reflect cryo-artifact conformations / refinement differences between the two datasets as much as thermal population growth (the paper's own conclusion is that cryocooling creates conformations not present at room temperature).",
        "LIGAND-BOUND Michaelis complex (folate + NADP+ + Mn2+), not apo; Meltra predicts the apo monomer, so the input structure is ligand-stripped by construction (HETATM excluded).",
        "Both temps (100 K, 277 K) are below Meltra's 320 K training floor — the whole window is extrapolation, same as CypA (240->310 K).",
        "Baseline CA-multi fraction at 100 K is 66.5% (qFit-heavy modelling at 0.85 A) — the analysis set (n=53) is a selected minority of residues.",
        "n = 1 protein, single crystal form.",
        "Occupancy/B-factor degeneracy: occupancies are model-dependent (qFit + refinement) and B-factors conflate static disorder, lattice disorder and dynamics.",
        "Only the pre-registered window (100->277 K) and thresholds (0.10, sensitivity 0.05) were tried; no other windows/thresholds were explored (there are no other temps).",
        "Block-bootstrap CI is the primary CI (residues within one protein are correlated); the naive per-residue CI overstates significance.",
    ],
}

with open(os.path.join(OUTDIR, "test_h_dhfr_occupancy.json"), "w") as f:
    json.dump(out, f, indent=1)

print("CA-multi counts (verified vs scout):",
      {t: int(CA[t]["multi"].sum()) for t in TEMPS})
print("gains:", gains, "losses:", losses)
print("formula-vs-stored max abs diff (A):", formula_check)
print("PRIMARY n=%d positives=%d rate=%.4f" % (N, n_pos,
                                                n_pos / N if N else float("nan")))
print("SECONDARY >=0.10 positives=%d ; >=0.05 positives=%d"
      % (int(y_sec10.sum()), int(y_sec05.sum())))
print("SECONDARY all-shared >=0.10 positives=%d ; >=0.05 positives=%d"
      % (int(y_all10.sum()), int(y_all05.sum())))
for r in results["primary"]:
    print("%-28s AUROC %.4f  blockCI [%.4f, %.4f]  naiveCI [%.4f, %.4f]  p=%.4g  (n=%d, pos=%d)"
          % (r["predictor"], r["auroc"], r["block_ci_95"][0], r["block_ci_95"][1],
             r["naive_ci_95"][0], r["naive_ci_95"][1], r["permutation_p"],
             r["n"], r["n_positive"]))
print("WROTE", os.path.join(OUTDIR, "test_h_dhfr_occupancy.json"))
