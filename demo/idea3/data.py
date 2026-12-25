"""Data loading for Idea 3: mdCATH RMSF(T) + structures.

Per domain the extracted files are:
  data/mdcath/extracted/<domain>/<domain>.pdb            (full system text;
      the loader keeps only the protein chain = the chain with CA atoms)
  data/mdcath/extracted/<domain>/<domain>_RMSF_allT.npz (rmsf (5,5,n) in
      Angstrom, temps [320,348,379,413,450], seq)

Auxiliary targets at 320 K only (from the BackFlip processed .npz, when
present): per-residue anisotropy from per_res_covariance eigenvalues and
pairwise DCCM. Other temperatures have no covariance/DCCM labels, so the
auxiliary heads train on 320 K only.

FINAL IDEA heads (locked 2026-11-28): the curve head trains on
INDIVIDUAL replica RMSF values (per-replica training, locked
2026-11-28: 5,398 domains x 5 temps x 5 replicas = 134,950 samples);
the spread head is trained by per-replica Gaussian NLL (literature
P0 B1, 2026-11-28): mean = curve RMSF, std = spread head, one NLL
term per (temp, replica) sample — NOT a regression on the noisy
empirical std (5 samples). The replica-mean (rmsf_mean, shape
(5, n)) is for EVALUATION only (persistence baseline) — it is never
a training target. domain_samples() below yields the individual
(domain, temperature, replica) samples of one domain, with the
replica index part of the sample identity.

Sigma(T) labels (FINAL IDEA head 3): full-scale core-aligned
covariances in data/mdcath/sigma_core/ (<domain>_COV_allT.npz,
5,398/5,398 domains; cov_pooled (5, n, 3, 3) in nm^2 is the training
target, cov_rep (5, 5, n, 3, 3) the replica-noise reference). The
matrix log of the target is precomputed once at load time so the
log-Frobenius loss needs no eigendecomposition of the target at every
step. Storage: legacy files hold full 3x3 matrices; packed files hold
upper triangles (..., 6) + triu_order metadata (TRIU_ORDER rule) and
are unpacked by read_sigma_cov with the STORED order. The 26 pilot
files in data/mdcath/covariance/ are GLOBAL-aligned and are NEVER
training labels — do not point COV_DIR at them. Domains without a
covariance file simply have no cov_* keys and the Sigma loss is
masked for them.

Splits are by CATH superfamily (whole superfamilies to one split; seed 42),
never by domain — the same zero-leakage discipline as the SAFR strict
split. Held-out-temperature evaluation is a separate protocol in the train
script (--holdout-temp), not the split.
"""
import json
import os
import pathlib
import random

import numpy as np
import torch

from .backflip_npz import npz_member
from .cov_pack import read_triu_order, unpack_upper_tri
from .model import AA_TO_IDX, TEMPS, compute_frames

# --- DEMO PATCH (meltra-bench/demo only) ---
# The demo ships its own example inputs under demo/inputs/, so EXTRACTED
# points there instead of the project tree's data/mdcath/extracted/.
# This is the ONLY difference from src/idea3/data.py (source MD5
# 2e3ce83ff43efecb577b3d25eebd9bc8); all parsing, frame, and sequence code below is
# byte-identical to the project file.
DEMO_ROOT = pathlib.Path(__file__).resolve().parents[1]  # demo/
ROOT = DEMO_ROOT
EXTRACTED = DEMO_ROOT / "inputs"
# Run 1c: override with MELTRA_COV_DIR to point training at the
# frame-corrected labels (data/mdcath/sigma_core_pdb) without touching
# the originals. Default = the original sigma_core/.
COV_DIR = pathlib.Path(os.environ.get(
    "MELTRA_COV_DIR", ROOT / "data" / "mdcath" / "sigma_core"))
# Peer-review M6: ~1/3 of mdCATH domains are already disordered at 320 K
# (mean RMSF >= 3 A) and carry no melting signal — the kill-test at n=32
# is AMBIGUOUS overall but PASSES on the folded subset. The regime flag
# below lets training/eval stratify instead of silently dropping them.
FOLDED_RMSF320_THRESHOLD_A = 3.0

N_REPLICAS = 5  # mdCATH replicas per (domain, temperature)

# F16 (review 2026-12-07): the auxiliary 320 K targets (aniso320, dccm320)
# used to drop SILENTLY when the BackFlip .npz was missing or malformed
# (a bare `except Exception: pass` in load_domain). Domains then trained
# with different supervision and nobody could tell how many. This counter
# records, per target, how many domains fell back; it is printed by the
# training script after loading (scripts/24) and readable from any caller
# via AUX_FALLBACK_COUNT. It never changes training behaviour — counting
# and logging only.
AUX_FALLBACK_COUNT = {"aniso320": 0, "dccm320": 0, "domains_loaded": 0}


def domain_samples(fit_idx, n_replicas=N_REPLICAS):
    """Yield the individual training samples of one domain.

    Each sample is (temp_index, replica_index, temp_K) — one
    (domain, temperature, replica) triple with its own RMSF vector
    (rmsf[temp_index, replica_index], shape (n,)). Per-replica
    training (locked 2026-11-28): the full training set is 5,398
    domains x 5 temps x 5 replicas = 134,950 such samples. The
    trunk runs once per domain (curve params are
    temp/replica-independent); the loss then visits every sample
    the iterator yields. fit_idx lists the temperature indices the
    curve is fitted on (all 5, or 4 under --holdout-temp).
    """
    for ti in fit_idx:
        for ri in range(n_replicas):
            yield ti, ri, TEMPS[ti]


def read_protein_backbone(pdb_path):
    """N/CA/C coordinates (n,3) each + residue order, protein chain only.

    mdCATH PDB text is the full system (protein chain '0' + water 'W' +
    ions 'I'). The protein chain is the one containing CA atoms. CHARMM
    names residue 1's CA both 'CAY' and 'CA': prefer 'CA', fall back to
    'CAY'. Returns coords in the PDB's residue order (== RMSF order).
    Residues are keyed by (chain, resSeq, insertion code): 16 mdCATH
    domains carry insertion codes (e.g. 1a6tB01: 52A, 82A/B/C) and
    keying by resSeq alone collapses them (117 -> 113 on 1a6tB01).
    """
    atoms = {}  # (chain, resid, icode) -> {name: xyz}
    order = []
    for ln in pathlib.Path(pdb_path).read_text().splitlines():
        if not ln.startswith("ATOM"):
            continue
        name = ln[12:16].strip()
        if name not in ("N", "CA", "C", "CAY"):
            continue
        chain, resid = ln[21], ln[22:26].strip()
        icode = ln[26] if len(ln) > 26 else " "
        key = (chain, resid, icode)
        if key not in atoms:
            atoms[key] = {}
            order.append(key)
        atoms[key][name] = np.array(
            [float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
    # Protein chain = the chain with CA atoms.
    chains = {}
    for (chain, _, _), d in atoms.items():
        if "CA" in d or "CAY" in d:
            chains[chain] = chains.get(chain, 0) + 1
    assert len(chains) == 1, f"{pdb_path}: CA chains {chains}"
    prot = next(iter(chains))
    n_xyz, ca_xyz, c_xyz = [], [], []
    for key in order:
        if key[0] != prot:
            continue
        d = atoms[key]
        ca = d.get("CA", d.get("CAY"))
        if "N" not in d or ca is None or "C" not in d:
            continue
        n_xyz.append(d["N"])
        ca_xyz.append(ca)
        c_xyz.append(d["C"])
    return (np.stack(n_xyz), np.stack(ca_xyz), np.stack(c_xyz))


def _matrix_log_spd_np(cov, eig_floor=1e-6):
    """Matrix log of (..., 3, 3) SPD covariances (numpy, at load time).

    Eigenvalues floored before the log; the floor (1e-6 nm^2) sits
    below the smallest observed label eigenvalue (1.8e-3 nm^2 at
    320 K), so it almost never binds on labels.
    """
    cov = 0.5 * (cov + np.swapaxes(cov, -1, -2))
    w, q = np.linalg.eigh(cov)
    w = np.maximum(w, eig_floor)
    return np.einsum("...ij,...j,...kj->...ik", q, np.log(w), q)


def read_sigma_cov(zc):
    """Read Sigma(T) covariance arrays from an opened _COV_allT.npz.

    Returns (cov_pooled, cov_rep) as float64 arrays with shapes
    (5, n, 3, 3) and (5, 5, n, 3, 3); cov_rep is None when the file
    has no replica array. Two storage formats, both handled here:
    - Legacy (26 pilot files, data/mdcath/covariance/): full 3x3
      cov_pooled / cov_rep, NO triu key. Loads unchanged.
    - Packed (script 29 --pack-upper, script 39): cov_pooled_ut /
      cov_rep_ut (..., 6) + triu_order metadata. Unpacked with the
      STORED order -- never an assumed one.
    A packed file WITHOUT triu_order metadata raises ValueError: a
    silent xz/yz swap on unpack scrambles motion directions and NO
    check (trace, symmetry, eigenvalues) catches it, so the order is
    never guessed.
    """
    if "cov_pooled_ut" in zc.files:
        order = read_triu_order(
            zc["triu_order"] if "triu_order" in zc.files else None)
        pooled = unpack_upper_tri(
            np.asarray(zc["cov_pooled_ut"], dtype=np.float64), order)
        rep = None
        if "cov_rep_ut" in zc.files:
            rep = unpack_upper_tri(
                np.asarray(zc["cov_rep_ut"], dtype=np.float64), order)
        return pooled, rep
    pooled = np.asarray(zc["cov_pooled"], dtype=np.float64)
    rep = (np.asarray(zc["cov_rep"], dtype=np.float64)
           if "cov_rep" in zc.files else None)
    return pooled, rep


def load_domain(domain):
    """Return dict with tensors for one domain, or None if files missing."""
    ddir = EXTRACTED / domain
    npz_path = ddir / f"{domain}_RMSF_allT.npz"
    pdb_path = ddir / f"{domain}.pdb"
    if not npz_path.exists() or not pdb_path.exists():
        return None
    z = np.load(npz_path)
    rmsf = z["rmsf"].astype(np.float32)  # (5 temps, 5 reps, n)
    seq = str(z["seq"])
    n_xyz, ca_xyz, c_xyz = read_protein_backbone(pdb_path)
    n = rmsf.shape[2]
    assert ca_xyz.shape[0] == n, (
        f"{domain}: backbone residues {ca_xyz.shape[0]} != RMSF {n}")
    R, t = compute_frames(
        torch.tensor(n_xyz, dtype=torch.float32),
        torch.tensor(ca_xyz, dtype=torch.float32),
        torch.tensor(c_xyz, dtype=torch.float32))
    seq_idx = torch.tensor(
        [AA_TO_IDX.get(aa, 20) for aa in seq], dtype=torch.long)
    out = {"domain": domain, "n": n, "R": R, "t": t, "seq_idx": seq_idx,
           "rmsf": torch.tensor(rmsf), "temps": list(TEMPS),
           # rmsf_mean is EVALUATION ONLY (persistence baseline) —
           # training never sees a replica-mean. rmsf_std is the
           # empirical per-replica std (spread-head target), both
           # (5 temps, n). Raw per-replica values stay in "rmsf".
           "rmsf_mean": torch.tensor(rmsf.mean(axis=1)),
           "rmsf_std": torch.tensor(rmsf.std(axis=1)),
           # Regime flag (peer-review M6): mean replica-mean RMSF at
           # 320 K; folded domains are the ones that can melt at all.
           "mean_rmsf_320_A": float(rmsf[0].mean()),
           "median_rmsf_320_A": float(np.median(rmsf[0])),
           "folded320": bool(rmsf[0].mean() < FOLDED_RMSF320_THRESHOLD_A)}
    # Auxiliary 320 K targets from the BackFlip .npz (if present).
    # F16: two separate try/except blocks (one per target) so a failure
    # of one does not hide the other, and each fallback is COUNTED in
    # AUX_FALLBACK_COUNT. Behaviour is unchanged: a target that loads is
    # set, one that fails is absent — exactly as the old single block did
    # (aniso320 was already set before a dccm320 failure raised).
    try:
        npz = npz_member(domain)
        cov = np.asarray(npz["per_res_covariance"], dtype=float)
        w = np.linalg.eigvalsh(cov)  # (n,3) ascending
        out["aniso320"] = torch.tensor(
            (w[:, 2] / np.maximum(w[:, 0], 1e-9)).astype(np.float32))
    except Exception:  # noqa: BLE001 - auxiliary target is optional
        AUX_FALLBACK_COUNT["aniso320"] += 1
    try:
        npz = npz_member(domain)
        out["dccm320"] = torch.tensor(
            np.asarray(npz["pairwise_DCCM"], dtype=np.float32))
    except Exception:  # noqa: BLE001 - auxiliary target is optional
        AUX_FALLBACK_COUNT["dccm320"] += 1
    AUX_FALLBACK_COUNT["domains_loaded"] += 1
    # Sigma(T) labels (FINAL IDEA head 3): full-scale core-aligned
    # covariances from data/mdcath/sigma_core/ (5,398/5,398 domains).
    # Masked in training when absent. A shape mismatch is a data bug:
    # warn and skip the labels for this domain rather than crashing the
    # run (the file is still there to investigate). Both storage
    # formats are read via read_sigma_cov (full 3x3 legacy files and
    # upper-triangle packed files with stored triu_order).
    cov_path = COV_DIR / f"{domain}_COV_allT.npz"
    if cov_path.exists():
        zc = np.load(cov_path)
        try:
            cov, cov_rep = read_sigma_cov(zc)
        except ValueError as exc:
            print(f"WARNING {domain}: Sigma file unreadable ({exc}) — "
                  f"labels skipped")
            cov, cov_rep = None, None
        if cov is not None and cov.shape == (len(TEMPS), n, 3, 3):
            out["cov_pooled"] = torch.tensor(cov.astype(np.float32))
            out["cov_pooled_log"] = torch.tensor(
                _matrix_log_spd_np(cov).astype(np.float32))
            if cov_rep is not None:
                out["cov_rep"] = torch.tensor(
                    np.asarray(cov_rep, dtype=np.float32))
        elif cov is not None:
            print(f"WARNING {domain}: cov shape {cov.shape} != "
                  f"({len(TEMPS)}, {n}, 3, 3) — Sigma labels skipped")
    return out


def build_splits(domains, superfamily_map_path, seed=42,
                 fracs=(0.8, 0.1, 0.1)):
    """Superfamily-grouped train/val/test split. Returns dict of lists."""
    sf_map = json.loads(pathlib.Path(superfamily_map_path).read_text())
    # F15 (review 2026-12-07): fail LOUDLY if the superfamily map degrades.
    # (a) If the map format changed from dicts to plain strings, the old
    # code silently treated EVERY domain as a singleton group (fam=None)
    # and the split became random-by-domain with no warning. A non-dict
    # entry is now a hard error.
    # (b) Domains with no superfamily become singleton groups
    # (f"__none__{d}") with zero protection. On the full 5,398 there are
    # 59 such domains (coverage 5339/5398 = 0.98907; 51 of them are in the
    # train/val/test splits, 8 are among the 17 quarantined). If coverage
    # ever drops below 0.98 the map is broken or the domain list changed
    # — refuse to split.
    n_with_sf = 0
    for d in domains:
        v = sf_map.get(d)
        if v is not None and not isinstance(v, dict):
            raise ValueError(
                f"superfamily map entry for {d} is {type(v).__name__}, "
                "not a dict — map format changed; refusing to split")
        if isinstance(v, dict) and v.get("superfamily"):
            n_with_sf += 1
    frac_with_sf = n_with_sf / max(len(domains), 1)
    assert frac_with_sf >= 0.98, (
        f"superfamily coverage {frac_with_sf:.4f} < 0.98 "
        f"({n_with_sf}/{len(domains)} domains have a superfamily) — "
        "map degraded; refusing to split")
    groups = {}
    for d in domains:
        v = sf_map.get(d) or {}
        fam = v.get("superfamily") if isinstance(v, dict) else None
        groups.setdefault(fam or f"__none__{d}", []).append(d)
    rng = random.Random(seed)
    items = list(groups.values())
    rng.shuffle(items)
    # Greedy fill to hit the fractions by domain count.
    total = len(domains)
    targets = [int(total * f) for f in fracs]
    splits, counts = {"train": [], "val": [], "test": []}, [0, 0, 0]
    for g in sorted(items, key=len, reverse=True):
        # Put the group in the split furthest below its target.
        order = sorted(range(3), key=lambda k: counts[k] - targets[k])
        k = order[0]
        splits[["train", "val", "test"][k]].extend(g)
        counts[k] += len(g)
    return splits


def temp_norm(temp_K):
    """Normalise temperature to roughly [-1, 1] over 320-450 K."""
    return (float(temp_K) - 385.0) / 65.0
