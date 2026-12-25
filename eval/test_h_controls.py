#!/usr/bin/env python3
"""GAP 2 — TEST H controls + pooled WITHOUT CypA.

TEST H was discovered on CypA, so pooling all four systems (including CypA)
risks a double-dipping accusation. Close it two ways:
  (a) FIXED CONTROLS: AUROC for -Meltra RMSF(320K) and -ANM (same outcome
      definition, same 4 systems, same n). If a fixed (single-temperature)
      predictor scores like P1 (-|Meltra dRMSF|), the TEST H signal is NOT
      temperature-specific and that must be stated.
  (b) POOLED WITHOUT CypA: pooled AUROC (with CI) and Fisher's combined p on
      the 3 replicated systems ONLY (PK, PTP1B, DHFR), excluding CypA entirely.
      Same pooling method as the original: fixed-effect inverse-variance on
      the logit scale, SE from the block-bootstrap CI width.

Powered analysis per system (reconstructed from the per-residue files;
n and positives verified against the published values before any AUROC):
  CypA: primary, gains CA rotamer 240->310K, n=122, 49 pos.
  PK: secondary_all_shared_ge0.10 (minor-occ rise >=0.10, 313->363K), n=279, 31 pos.
  PTP1B: primary, gains CA rotamer 100->278K, n=267, 37 pos.
  DHFR: primary, gains CA rotamer 100->277K, n=53, 25 pos.

Meltra RMSF(320K) from the stored prediction curves (no new inference):
  CypA 4YUM rmsf_curve[9] (curve_temps[9]=320); PK 8SOG rmsf_native_A[0]
  (temps_native[0]=320); PTP1B 6B8X rmsf_curve[4] (curve_temps[4]=320);
  DHFR 4PST rmsf_curve[2] (curve_temps[2]=320). Aligned by resSeq.
ANM RMSF: script-33 method (Hessian, uniform springs gamma=1, cutoff 15 A,
eigendecompose, exclude 6 rigid-body modes, C_i = sum v v^T/lambda,
RMSF = sqrt(trace C_i)). CA coords: 4YUM.pdb (script-33 read_ca_pdb),
parsed_8SOG.npz `ca`, 6B8X.cif + 4PST.cif (Biopython MMCIFParser, first
altloc / highest-occupancy altloc for disordered CA). ANM RMSF is
rotation-invariant (trace), so no frame correction is needed.
AUROC/CI/p copied exactly from the TEST H scripts (Mann-Whitney AUROC;
block bootstrap, blocks of 10, 2000 resamples, seed 20261206; permutation
10,000 shuffles, seed 20261206+2, two-sided vs 0.5).

CPU only. No training. No new inference. Re-derives from the raw files.
"""
import json
import os

import numpy as np
from scipy.stats import rankdata

ROOT = os.environ.get("MELTRA_BENCH_ROOT", str(pathlib.Path(__file__).resolve().parents[1]))
CAL = os.path.join(ROOT, "results/full/calibration")
SEED = 20261206

# ---------------------------------------------------------------- statistics
def auroc(y, s):
    y = np.asarray(y); s = np.asarray(s)
    if y.sum() == 0 or y.sum() == len(y):
        return float("nan")
    r = rankdata(s)
    n1 = int(y.sum()); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def block_bootstrap_ci(y, s, n_boot=2000, block=10, seed=SEED):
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
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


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
    rng_p = np.random.default_rng(seed)
    obs = auroc(y, s)
    cnt = 0
    for _ in range(n_perm):
        a = auroc(rng_p.permutation(y), s)
        if abs(a - 0.5) >= abs(obs - 0.5):
            cnt += 1
    return (cnt + 1) / (n_perm + 1), obs


def evaluate(name, y, s, note=""):
    n = len(y); npos = int(np.asarray(y).sum())
    obs = auroc(y, s)
    blo, bhi = block_bootstrap_ci(y, s)
    nlo, nhi = naive_bootstrap_ci(y, s)
    p, _ = permutation_p(y, s)
    return {"predictor": name, "n": n, "n_positive": npos,
            "positive_rate": npos / n if n else float("nan"),
            "auroc": obs, "block_ci_95": [blo, bhi],
            "naive_ci_95": [nlo, nhi], "permutation_p": p,
            "permutation_n": 10000, "note": note}


# ---------------------------------------------------------------- ANM (script 33)
def anm_covariance(ca, cutoff=15.0):
    n = len(ca)
    diff = ca[:, None, :] - ca[None, :, :]
    dist2 = np.einsum("ijk,ijk->ij", diff, diff)
    neigh = (dist2 < cutoff * cutoff) & (dist2 > 0.0)
    dist = np.sqrt(np.where(neigh, dist2, 1.0))
    unit = diff / dist[:, :, None]
    outer = np.einsum("ijk,ijl->ijkl", unit, unit)
    outer = np.where(neigh[:, :, None, None], outer, 0.0)
    h4 = -outer.copy()
    diag = outer.sum(axis=1)
    idx = np.arange(n)
    h4[idx, idx, :, :] += diag
    h = h4.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
    h = 0.5 * (h + h.T)
    w, q = np.linalg.eigh(h)
    keep = [k for k in range(6, 3 * n) if w[k] > 1e-10]
    cov = np.zeros((n, 3, 3))
    for k in keep:
        v = q[:, k].reshape(n, 3)
        cov += np.einsum("ij,ik->ijk", v, v) / w[k]
    return cov


def anm_rmsf(ca):
    cov = anm_covariance(np.asarray(ca, dtype=float))
    return np.sqrt(np.einsum("ijj->i", cov))


def read_ca_pdb(pdb_path):
    atoms = {}
    order = []
    for ln in open(pdb_path).read().splitlines():
        if not ln.startswith("ATOM"):
            continue
        name = ln[12:16].strip()
        if name not in ("CA", "CAY"):
            continue
        chain = ln[21]
        resseq = ln[22:26].strip()
        icode = ln[26].strip()
        key = (chain, resseq, icode)
        if key not in atoms:
            atoms[key] = {}
            order.append(key)
        atoms[key][name] = np.array(
            [float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
    chains = {}
    for (chain, _, _), d in atoms.items():
        if "CA" in d or "CAY" in d:
            chains[chain] = chains.get(chain, 0) + 1
    if len(chains) != 1:
        raise ValueError(f"{pdb_path}: CA chains {chains}")
    prot = next(iter(chains))
    coords, labels = [], []
    for (chain, resseq, icode) in order:
        if chain != prot:
            continue
        d = atoms[(chain, resseq, icode)]
        ca = d.get("CA", d.get("CAY"))
        if ca is None:
            continue
        coords.append(ca)
        labels.append(resseq + icode)
    return np.stack(coords), labels


def read_ca_cif(cif_path):
    """CA coords + resSeqs from an mmCIF file (Biopython). First model,
    first chain with CA atoms; for a disordered CA take the altloc with the
    highest occupancy."""
    from Bio.PDB import MMCIFParser
    parser = MMCIFParser(QUIET=True)
    st = parser.get_structure("s", cif_path)
    model = next(st.get_models())
    # find the chain with the most CA atoms
    best = None
    for chain in model.get_chains():
        cas = []
        for res in chain.get_residues():
            if "CA" not in res:
                continue
            a = res["CA"]
            if a.is_disordered():
                # pick highest-occupancy altloc
                alts = [(alt, at) for alt, at in a.child_dict.items()]
                alts.sort(key=lambda kv: -float(kv[1].get_occupancy()))
                a = alts[0][1]
            cas.append((int(res.id[1]), a.get_coord()))
        if best is None or len(cas) > len(best[1]):
            best = (chain.id, cas)
    chain_id, cas = best
    cas.sort(key=lambda t: t[0])
    res_seqs = [int(r) for r, _ in cas]
    coords = np.stack([c for _, c in cas])
    return coords, res_seqs, chain_id


# ---------------------------------------------------------------- per-system data
SYSTEMS = {
    "CypA": {
        "json": os.path.join(CAL, "test_h_cypa_occupancy.json"),
        "set": lambda r: not r["ca_multi_240"],
        "out": lambda r: bool(r["ca_multi_310"]),
        "exp_n": 122, "exp_pos": 49,
        "meltra320": ("results/full/cypa/pred/4YUM.npz", "curve", 9),
        "ca_source": ("pdb", os.path.join(ROOT, "results/full/cypa/pdb/4YUM.pdb")),
    },
    "Proteinase K": {
        "json": os.path.join(CAL, "test_h_pk_occupancy.json"),
        "set": lambda r: True,
        "out": lambda r: ((r["ca_minor_occ_363"] or 0.0) - (r["ca_minor_occ_313"] or 0.0)) >= 0.10,
        "exp_n": 279, "exp_pos": 31,
        "meltra320": ("results/full/proteinase_k_anisou/pred_8SOG.npz", "native", 0),
        "ca_source": ("parsed_npz", os.path.join(ROOT, "results/full/proteinase_k_anisou/parsed_8SOG.npz")),
    },
    "PTP1B": {
        "json": os.path.join(CAL, "test_h_ptp1b_occupancy.json"),
        "set": lambda r: not r["ca_multi_100"],
        "out": lambda r: bool(r["ca_multi_278"]),
        "exp_n": 267, "exp_pos": 37,
        "meltra320": (os.path.join(CAL, "pred_6B8X.npz"), "curve", 4),
        "ca_source": ("cif", os.path.join(ROOT, "results/full/adp_expansion/cif/6B8X.cif")),
    },
    "DHFR": {
        "json": os.path.join(CAL, "test_h_dhfr_occupancy.json"),
        "set": lambda r: not r["ca_multi_100"],
        "out": lambda r: bool(r["ca_multi_277"]),
        "exp_n": 53, "exp_pos": 25,
        "meltra320": (os.path.join(CAL, "pred_4PST.npz"), "curve", 2),
        "ca_source": ("cif", os.path.join(ROOT, "results/full/adp_expansion/cif/4PST.cif")),
    },
}

results = {}
for name, cfg in SYSTEMS.items():
    with open(cfg["json"]) as f:
        d = json.load(f)
    rows = d["per_residue"]
    mask = np.array([cfg["set"](r) for r in rows], dtype=bool)
    y = np.array([cfg["out"](r) for r in rows], dtype=bool)
    n = int(mask.sum()); pos = int((y & mask).sum())
    assert n == cfg["exp_n"], (name, "n", n, cfg["exp_n"])
    assert pos == cfg["exp_pos"], (name, "pos", pos, cfg["exp_pos"])
    # analysis-set rows in resSeq order (they already are, but sort to be safe)
    idx = np.where(mask)[0]
    res_seqs = np.array([rows[i]["resSeq"] for i in idx])
    order = np.argsort(res_seqs)
    idx = idx[order]
    res_seqs = res_seqs[order]
    yset = y[idx].astype(int)
    absd = np.array([rows[i]["abs_dRMSF_A"] for i in idx])
    # --- Meltra RMSF(320K), aligned by resSeq ---
    pred_path, kind, ci = cfg["meltra320"]
    z = np.load(pred_path)
    if kind == "curve":
        ct = list(z["curve_temps"])
        assert ct[ci] == 320, (name, ct)
        rmsf_all = z["rmsf_curve"][ci]
        rs_all = [int(v) for v in z["res_seqs"]]
    else:  # native (PK)
        assert list(z["temps_native"])[ci] == 320, (name, list(z["temps_native"]))
        rmsf_all = z["rmsf_native_A"][ci]
        rs_all = list(range(1, len(rmsf_all) + 1))
    m320_map = {int(r): float(v) for r, v in zip(rs_all, rmsf_all)}
    missing_m = [int(r) for r in res_seqs if int(r) not in m320_map]
    assert not missing_m, (name, "meltra320 missing resSeqs", missing_m)
    m320 = np.array([m320_map[int(r)] for r in res_seqs])
    # --- ANM RMSF, aligned by resSeq ---
    kind_ca, ca_path = cfg["ca_source"]
    if kind_ca == "pdb":
        ca, labels = read_ca_pdb(ca_path)
        ca_rs = [int(l) for l in labels]
    elif kind_ca == "parsed_npz":
        pz = np.load(ca_path)
        ca = pz["ca"]
        ca_rs = [int(v) for v in pz["seq_ids"]]
    else:  # cif
        ca, ca_rs, chain_id = read_ca_cif(ca_path)
    anm_all = anm_rmsf(ca)
    anm_map = {int(r): float(v) for r, v in zip(ca_rs, anm_all)}
    missing_a = [int(r) for r in res_seqs if int(r) not in anm_map]
    assert not missing_a, (name, "ANM missing resSeqs", missing_a)
    anm = np.array([anm_map[int(r)] for r in res_seqs])
    # --- evaluate ---
    ev = {
        "system": name, "n": n, "n_positive": pos,
        "resSeq_range": [int(res_seqs.min()), int(res_seqs.max())],
        "P1_-abs_dRMSF_confirm": evaluate("P1_-abs_dRMSF", yset, -absd,
            note="recomputed from per-residue file; must match the published P1"),
        "C_meltra320_neg": evaluate("-Meltra_RMSF_320K", yset, -m320,
            note="FIXED control: static Meltra RMSF at 320K, negated (low 320K RMSF -> more likely to gain)"),
        "C_meltra320_pos": evaluate("+Meltra_RMSF_320K", yset, m320,
            note="same control, opposite sign (for reference)"),
        "C_anm_neg": evaluate("-ANM_RMSF", yset, -anm,
            note="FIXED control: ANM RMSF (static, script-33 method), negated"),
        "C_anm_pos": evaluate("+ANM_RMSF", yset, anm,
            note="same control, opposite sign (for reference)"),
    }
    results[name] = ev
    print(f"{name}: n={n} pos={pos} | P1 {ev['P1_-abs_dRMSF_confirm']['auroc']:.4f} "
          f"| -Meltra320 {ev['C_meltra320_neg']['auroc']:.4f} "
          f"| +Meltra320 {ev['C_meltra320_pos']['auroc']:.4f} "
          f"| -ANM {ev['C_anm_neg']['auroc']:.4f} | +ANM {ev['C_anm_pos']['auroc']:.4f}")

# ---------------------------------------------------------------- pooling
def logit(a):
    a = float(np.clip(a, 1e-6, 1 - 1e-6))
    return float(np.log(a / (1 - a)))


def pooled_logit_fixed_effect(entries):
    """entries: list of dicts with auroc + block_ci_95. Same method as the
    original consolidated verdict: SE from CI width, inverse-variance
    weights on the logit scale, back-transformed. The CI width gives the SE
    on the AUROC scale; it is converted to the logit scale by the delta
    method: SE_logit = SE_auroc / (p*(1-p)). (Without this conversion the
    pooled SE is ~4x too small and the CI far too narrow — caught because
    the 4-system confirm did not reproduce the published CI [0.5659, 0.6757]
    / se_logit 0.1197.)"""
    ls, ses = [], []
    for e in entries:
        lo, hi = e["block_ci_95"]
        se_auroc = (hi - lo) / (2 * 1.96)
        p = float(e["auroc"])
        se_logit = se_auroc / (p * (1 - p))
        ls.append(logit(p))
        ses.append(se_logit)
    ls = np.array(ls); ses = np.array(ses)
    w = 1.0 / ses ** 2
    mu = float((w * ls).sum() / w.sum())
    se_mu = float(np.sqrt(1.0 / w.sum()))
    pooled = 1.0 / (1.0 + np.exp(-mu))
    lo = 1.0 / (1.0 + np.exp(-(mu - 1.96 * se_mu)))
    hi = 1.0 / (1.0 + np.exp(-(mu + 1.96 * se_mu)))
    z = mu / se_mu
    from scipy.stats import norm
    p = float(2 * (1 - norm.cdf(abs(z))))
    return {"pooled_auroc": pooled, "ci_95": [lo, hi], "se_logit": se_mu,
            "z": z, "p": p, "n_systems": len(entries)}


def fisher_combined(ps):
    from scipy.stats import chi2
    ps = np.asarray(ps, dtype=float)
    x2 = float(-2 * np.sum(np.log(ps)))
    df = 2 * len(ps)
    p = float(chi2.sf(x2, df))
    return {"X2": x2, "df": df, "p": p, "individual_p": [float(v) for v in ps]}


def pool_block(systems, key):
    entries = [results[s][key] for s in systems]
    pooled = pooled_logit_fixed_effect(entries)
    fisher = fisher_combined([results[s][key]["permutation_p"] for s in systems])
    return {"systems": systems, "predictor": key, "pooled": pooled,
            "fisher_combined_p": fisher,
            "per_system": [{"system": s, "auroc": results[s][key]["auroc"],
                            "block_ci_95": results[s][key]["block_ci_95"],
                            "permutation_p": results[s][key]["permutation_p"],
                            "n": results[s][key]["n"],
                            "n_positive": results[s][key]["n_positive"]}
                           for s in systems]}

ALL4 = ["CypA", "Proteinase K", "PTP1B", "DHFR"]
NO_CYPA = ["Proteinase K", "PTP1B", "DHFR"]

out = {
    "task": "GAP 2 — TEST H controls + pooled WITHOUT CypA",
    "seed": SEED,
    "method": {
        "controls": "-Meltra RMSF(320K) and -ANM are FIXED (single-temperature) predictors; same outcome, same analysis set, same n as P1 in each system",
        "meltra320": "from stored prediction curves (no new inference); CypA 4YUM rmsf_curve[320K], PK 8SOG rmsf_native_A[320K], PTP1B 6B8X rmsf_curve[320K], DHFR 4PST rmsf_curve[320K]; aligned by resSeq",
        "anm": "script-33 method (Hessian gamma=1, cutoff 15 A, exclude 6 rigid-body modes, RMSF=sqrt(trace C)); CA from 4YUM.pdb / parsed_8SOG.npz / 6B8X.cif / 4PST.cif (Biopython, first/highest-occupancy altloc); rotation-invariant (trace), no frame correction needed",
        "stats": "AUROC (Mann-Whitney) + block bootstrap CI (blocks of 10, 2000 resamples, seed 20261206) + permutation p (10,000 shuffles, seed 20261206+2), copied exactly from the TEST H scripts",
        "pooled": "fixed-effect inverse-variance on the logit scale, SE from block-CI width, back-transformed (same as the original consolidated verdict)",
        "fisher": "Fisher's method on the independent permutation p-values",
    },
    "per_system": results,
    "pooled_4_systems_P1_confirm": pool_block(ALL4, "P1_-abs_dRMSF_confirm"),
    "pooled_3_systems_no_cypa_P1": pool_block(NO_CYPA, "P1_-abs_dRMSF_confirm"),
    "pooled_3_systems_no_cypa_meltra320_neg": pool_block(NO_CYPA, "C_meltra320_neg"),
    "pooled_3_systems_no_cypa_anm_neg": pool_block(NO_CYPA, "C_anm_neg"),
    "pooled_4_systems_meltra320_neg": pool_block(ALL4, "C_meltra320_neg"),
    "pooled_4_systems_anm_neg": pool_block(ALL4, "C_anm_neg"),
    "totals": {
        "four_systems": {"n": sum(results[s]["n"] for s in ALL4),
                         "n_positive": sum(results[s]["n_positive"] for s in ALL4)},
        "three_systems_no_cypa": {"n": sum(results[s]["n"] for s in NO_CYPA),
                                  "n_positive": sum(results[s]["n_positive"] for s in NO_CYPA)},
    },
}

with open(os.path.join(CAL, "test_h_controls_20261206.json"), "w") as f:
    json.dump(out, f, indent=1)

print("\n--- POOLED (confirm 4-system P1) ---")
p4 = out["pooled_4_systems_P1_confirm"]
print("P1 4-system: pooled %.4f %s p=%.3g | Fisher X2=%.2f df=%d p=%.3g" % (
    p4["pooled"]["pooled_auroc"], p4["pooled"]["ci_95"], p4["pooled"]["p"],
    p4["fisher_combined_p"]["X2"], p4["fisher_combined_p"]["df"], p4["fisher_combined_p"]["p"]))
print("(published: pooled 0.6224 [0.5659, 0.6757] p=2.95e-05; Fisher X2=27.45 df=8 p=0.00059)")
print("\n--- POOLED WITHOUT CypA (3 systems) ---")
p3 = out["pooled_3_systems_no_cypa_P1"]
print("P1 3-system: pooled %.4f %s p=%.3g | Fisher X2=%.2f df=%d p=%.3g" % (
    p3["pooled"]["pooled_auroc"], p3["pooled"]["ci_95"], p3["pooled"]["p"],
    p3["fisher_combined_p"]["X2"], p3["fisher_combined_p"]["df"], p3["fisher_combined_p"]["p"]))
print("n=%d positives=%d" % (out["totals"]["three_systems_no_cypa"]["n"],
                              out["totals"]["three_systems_no_cypa"]["n_positive"]))
for key in ["pooled_3_systems_no_cypa_meltra320_neg", "pooled_3_systems_no_cypa_anm_neg"]:
    q = out[key]
    print("%s: pooled %.4f %s p=%.3g | Fisher p=%.3g" % (
        q["predictor"], q["pooled"]["pooled_auroc"], q["pooled"]["ci_95"],
        q["pooled"]["p"], q["fisher_combined_p"]["p"]))
for key in ["pooled_4_systems_meltra320_neg", "pooled_4_systems_anm_neg"]:
    q = out[key]
    print("%s (4-system): pooled %.4f %s p=%.3g | Fisher p=%.3g" % (
        q["predictor"], q["pooled"]["pooled_auroc"], q["pooled"]["ci_95"],
        q["pooled"]["p"], q["fisher_combined_p"]["p"]))
