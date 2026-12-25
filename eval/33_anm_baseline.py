#!/usr/bin/env python3
"""ANM baseline for the Meltra Sigma(T) head (review point R4).

Implements an anisotropic network model (ANM) from CA coordinates and
compares its per-residue 3x3 covariance against the MD pooled Sigma(T)
labels on the 26 pilot domains in data/mdcath/covariance/.

Method (per domain):
  * CA coordinates from the extracted PDB (data/mdcath/extracted/<d>/<d>.pdb),
    protein chain only, preferring 'CA' over 'CAY' (CHARMM names residue 1's
    alpha carbon both). Residues grouped by (chain, resSeq, insertion code);
    the CA count and residue labels must match the covariance file's resids.
  * FALLBACK: 6 of the 26 pilot domains have no extracted PDB yet
    (extraction had not reached them). For those, CA coordinates are taken
    from the BackFlip-processed mdCATH tarball (same mdCATH 320 K structure,
    `coords`/`atom_name`/`res_id` fields); the CA residue labels are checked
    against the covariance file's resids. The source used is recorded per
    domain in the JSON ("ca_source"). No numbers are invented: a domain
    whose CA labels do not match its covariance labels is reported as a
    failure, not evaluated.
  * Hessian with uniform springs (gamma = 1), cutoff 15 A. Eigendecompose,
    exclude the 6 zero (rigid-body) modes, per-residue covariance
        C_i = sum_k v_k[i] v_k[i]^T / lambda_k   (kT = 1, gamma = 1).
  * Compared against MD pooled Sigma at 320 K and at 450 K. ANM is
    temperature-independent -- that is the point of the baseline: any
    T-dependence in the MD labels is invisible to ANM.

Scale: ANM covariance is arbitrary up to a constant (gamma/kT) and is in
A^2 while the MD labels are in nm^2. Directions (principal-axis cosine)
and anisotropy (lambda_max/lambda_min) are scale-free and are the primary
comparison. Log-Frobenius distance is reported scale-normalised: the ANM
covariance is rescaled per domain per temperature so its median trace
matches the MD median trace (the rescale factor absorbs both the A^2->nm^2
unit change and the arbitrary gamma/kT). The raw (unscaled) log-Frobenius
is also reported for transparency but is dominated by the unit factor.

Chance level for |cos| between two random unit vectors in 3D is 0.5.

FRAME CORRECTION (2026-11-29, scripts/36_anm_audit.py verdict BUG):
the original version of this script built the ANM from CA coordinates in
the PDB/BackFlip-tarball frame, while the MD Sigma(T) labels live in the
trajectory reference frame (replica 0 frame 0, per temperature). Median
rotation between the frames is 74.8 deg at 320 K (range 21.4-167.8 deg),
which dragged the 320 K |cos| down to chance (0.543). The fix, applied
here: per temperature, compute the Kabsch rotation R mapping the ANM CA
coords onto the MD reference-frame CA coords (replica 0 frame 0, fetched
from the .h5 via scripts/29's open_h5/ca_indices) and rotate the ANM
covariance into the MD frame, Sigma' = R Sigma R^T, before comparing.
Approach chosen: ROTATION of the ANM covariance (not rebuilding the ANM
from frame-0 coords) -- it keeps the ANM itself byte-identical to the
original and reproduces the audit's corrected values exactly. The
corrected 320 K |cos| is 0.652 (audit: results/full/anm_audit.json).
The pre-fix numbers are preserved in results/full/anm_baseline_preframefix.json.

CPU-only. Usage:
    python3 scripts/33_anm_baseline.py [--out results/full/anm_baseline.json]
"""

import argparse
import importlib.util
import io
import json
import pathlib
import tarfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
COV_DIR = ROOT / "data" / "mdcath" / "covariance"
EXTRACTED = ROOT / "data" / "mdcath" / "extracted"
TARBALL = pathlib.Path.home() / "workspace" / "downloads" / "backflip_mdcath_dataset.tar"
TEMPS = [320, 348, 379, 413, 450]
CUTOFF_A = 15.0
EIG_FLOOR_NM2 = 1e-6  # same floor as src/idea3/data.py _matrix_log_spd_np

# scripts/29 (covariance extraction): open_h5 + ca_indices give the MD
# reference-frame CA coords (replica 0 frame 0) used for the frame fix.
_spec29 = importlib.util.spec_from_file_location(
    "r29", ROOT / "scripts" / "29_covariance_pilot.py")
r29 = importlib.util.module_from_spec(_spec29)
_spec29.loader.exec_module(r29)


# ---------------------------------------------------------------- Kabsch (copied verbatim from scripts/36_anm_audit.py)
def kabsch_rotation(x, ref):
    """Rotation R (3,3) mapping the frame of x onto the frame of ref.

    Same SVD convention as scripts/29 kabsch_align: aligned row-vectors
    are (x - mean_x) @ R.T + mean_ref, i.e. in column-vector convention
    v_ref = R @ v_x, so a covariance transforms as Sigma' = R Sigma R^T.
    """
    xc = np.asarray(x, dtype=float) - np.asarray(x, dtype=float).mean(axis=0)
    rc = np.asarray(ref, dtype=float) - np.asarray(ref, dtype=float).mean(axis=0)
    h = xc.T @ rc
    u, _, vt = np.linalg.svd(h)
    vut = vt.T @ u.T
    d = float(np.sign(np.linalg.det(vut)))
    if d == 0.0:
        d = 1.0
    corr = np.diag([1.0, 1.0, d])
    return vt.T @ corr @ u.T


def rotation_angle_deg(R):
    c = (np.trace(R) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def fetch_ref_frame0(f, domain, temp, ca_idx):
    """Replica 0 frame 0 CA coords (n,3) in ANGSTROM for one temperature.

    Reads a single frame only (all atoms, then CA columns) -- a few KB
    of range reads, not the whole trajectory. Units are Angstrom (the
    .h5 coords are in A); the rotation is scale-invariant, so no
    conversion is needed here.
    """
    dset = f[domain][str(temp)]["0"]["coords"]
    frame0 = np.asarray(dset[0, :, :], dtype=np.float64)  # (n_atoms,3) A
    return frame0[ca_idx, :]


# ---------------------------------------------------------------- CA parsing
def read_ca_pdb(pdb_path):
    """CA coords (n,3) float + residue labels, protein chain only.

    Mirrors src/idea3/data.py read_protein_backbone, plus insertion-code
    handling: residues are grouped by (chain, resSeq, insertion code).
    Labels are resSeq with the insertion code appended when present
    (e.g. '243A'), matching the covariance files' resids strings.
    """
    atoms = {}  # (chain, resseq, icode) -> {name: xyz}
    order = []
    for ln in pathlib.Path(pdb_path).read_text().splitlines():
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
    # Protein chain = the chain with CA atoms.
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


def read_ca_tarball(tar, domain):
    """CA coords + residue labels from the BackFlip tarball npz."""
    f = tar.extractfile(f"backflip_mdcath_dataset/{domain}.npz")
    if f is None:
        raise FileNotFoundError(f"{domain}.npz not in tarball")
    z = np.load(io.BytesIO(f.read()))
    mask = z["atom_name"] == "CA"
    coords = np.asarray(z["coords"][mask], dtype=float)
    labels = [str(int(r)) for r in z["res_id"][mask]]
    return coords, labels


# ---------------------------------------------------------------- ANM
def anm_covariance(ca, cutoff=CUTOFF_A):
    """Per-residue 3x3 ANM covariance (n,3,3), arbitrary scale (kT=gamma=1).

    Hessian blocks: H_ij = -outer(u_ij, u_ij) for neighbours (r < cutoff),
    H_ii = sum_j outer(u_ij, u_ij); u_ij = unit vector i->j. Modes are the
    eigenvectors of H; the 6 zero (rigid-body) modes are excluded.
    """
    n = len(ca)
    diff = ca[:, None, :] - ca[None, :, :]          # (n,n,3) r_i - r_j
    dist2 = np.einsum("ijk,ijk->ij", diff, diff)
    neigh = (dist2 < cutoff * cutoff) & (dist2 > 0.0)
    dist = np.sqrt(np.where(neigh, dist2, 1.0))
    unit = diff / dist[:, :, None]                  # (n,n,3)
    outer = np.einsum("ijk,ijl->ijkl", unit, unit)  # (n,n,3,3)
    outer = np.where(neigh[:, :, None, None], outer, 0.0)
    h4 = -outer.copy()                              # (n,n,3,3) blocks
    diag = outer.sum(axis=1)                        # (n,3,3)
    idx = np.arange(n)
    h4[idx, idx, :, :] += diag
    h = h4.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)  # row (i,a), col (j,b)
    h = 0.5 * (h + h.T)
    w, q = np.linalg.eigh(h)
    # Modes 0..5 are the rigid-body zero modes (w ~ 0). Keep the rest.
    keep = [k for k in range(6, 3 * n) if w[k] > 1e-10]
    if len(keep) < 3 * n - 6:
        print(f"  warning: {3*n-6-len(keep)} non-rigid modes dropped (lambda<=1e-10)")
    cov = np.zeros((n, 3, 3))
    for k in keep:
        v = q[:, k].reshape(n, 3)                   # mode k, per-residue 3-vec
        cov += np.einsum("ij,ik->ijk", v, v) / w[k]
    return cov


# ---------------------------------------------------------------- metrics
def _eig_sym(cov):
    """Eigenvalues/vectors of (...,3,3) symmetric matrices, ascending."""
    cov = 0.5 * (cov + np.swapaxes(cov, -1, -2))
    return np.linalg.eigh(cov)


def _matrix_log_spd(cov, eig_floor=EIG_FLOOR_NM2):
    cov = 0.5 * (cov + np.swapaxes(cov, -1, -2))
    w, q = np.linalg.eigh(cov)
    w = np.maximum(w, eig_floor)
    return np.einsum("...ij,...j,...kj->...ik", q, np.log(w), q)


def compare(anm_cov, md_cov):
    """Per-residue metrics of ANM vs MD covariance (both (n,3,3)).

    Returns dict of per-residue arrays + scalar medians. The ANM covariance
    is rescaled so its median trace matches the MD median trace before the
    log-Frobenius distance (scale-normalised); the raw distance is also
    returned.
    """
    n = len(anm_cov)
    w_a, q_a = _eig_sym(anm_cov)
    w_m, q_m = _eig_sym(md_cov)
    # Principal-axis cosine: |top eigenvector . top eigenvector|.
    top_a = q_a[:, :, -1]
    top_m = q_m[:, :, -1]
    cos = np.abs(np.einsum("ij,ij->i", top_a, top_m))
    # Anisotropy lambda_max / lambda_min (eigenvalues floored at 1e-12).
    aniso_a = np.maximum(w_a[:, -1], 1e-12) / np.maximum(w_a[:, 0], 1e-12)
    aniso_m = np.maximum(w_m[:, -1], 1e-12) / np.maximum(w_m[:, 0], 1e-12)
    # Traces.
    tr_a = np.trace(anm_cov, axis1=1, axis2=2)
    tr_m = np.trace(md_cov, axis1=1, axis2=2)
    scale = float(np.median(tr_m) / np.median(tr_a))
    anm_scaled = anm_cov * scale
    # Log-Frobenius distances (eigenvalue floor 1e-6 nm^2, as in data.py).
    log_a = _matrix_log_spd(anm_scaled)
    log_m = _matrix_log_spd(md_cov)
    logfrob_scaled = np.linalg.norm(log_a - log_m, axis=(1, 2))
    log_a_raw = _matrix_log_spd(anm_cov)
    logfrob_raw = np.linalg.norm(log_a_raw - log_m, axis=(1, 2))
    return {
        "n_residues": n,
        "cos_mean": float(np.mean(cos)),
        "cos_median": float(np.median(cos)),
        "aniso_anm_median": float(np.median(aniso_a)),
        "aniso_md_median": float(np.median(aniso_m)),
        "trace_md_median_nm2": float(np.median(tr_m)),
        "trace_anm_median_raw": float(np.median(tr_a)),
        "scale_factor": scale,
        "logfrob_scaled_median": float(np.median(logfrob_scaled)),
        "logfrob_raw_median": float(np.median(logfrob_raw)),
    }


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/full/anm_baseline.json")
    args = ap.parse_args()

    cov_files = sorted(COV_DIR.glob("*_COV_allT.npz"))
    domains = [p.name.replace("_COV_allT.npz", "") for p in cov_files]
    print(f"{len(domains)} pilot domains with covariance labels")

    tar = tarfile.open(TARBALL) if TARBALL.exists() else None
    if tar is None:
        print(f"WARNING: tarball not found at {TARBALL}; no fallback for missing PDBs")

    rows, failures = [], []
    for domain in domains:
        try:
            z = np.load(COV_DIR / f"{domain}_COV_allT.npz")
            pooled = np.asarray(z["cov_pooled"], dtype=float)  # (5,n,3,3) nm^2
            resids = [str(r) for r in z["resids"]]
            pdb_path = EXTRACTED / domain / f"{domain}.pdb"
            if pdb_path.exists():
                ca, labels = read_ca_pdb(pdb_path)
                ca_source = "extracted_pdb"
            elif tar is not None:
                ca, labels = read_ca_tarball(tar, domain)
                ca_source = "backflip_tarball"
            else:
                raise FileNotFoundError(f"no PDB for {domain} and no tarball")
            if len(ca) != len(resids):
                raise ValueError(
                    f"CA count {len(ca)} != covariance residues {len(resids)}")
            if labels != resids:
                raise ValueError(
                    f"CA residue labels {labels[:5]}... != cov resids "
                    f"{resids[:5]}...")
            anm = anm_covariance(ca)
            # ---- FRAME CORRECTION (audit scripts/36, verdict BUG) ----
            # Rotate the ANM covariance into the MD reference frame
            # (replica 0 frame 0) per temperature: Sigma' = R Sigma R^T,
            # with R the Kabsch rotation mapping the ANM CA coords onto
            # the MD reference-frame CA coords. The ANM itself is
            # unchanged; only its frame is corrected.
            fobj, f = r29.open_h5(domain)
            try:
                ca_idx, ca_res = r29.ca_indices(f, domain)
                assert ca_res == resids, "h5 ca_res != cov resids"
                rot_angle = {}
                anm_rot = {}
                for temp in TEMPS:
                    ref0 = fetch_ref_frame0(f, domain, temp, ca_idx)
                    R = kabsch_rotation(ca, ref0)
                    rot_angle[temp] = rotation_angle_deg(R)
                    anm_rot[temp] = np.einsum("ij,njk,lk->nil", R, anm, R)
            finally:
                f.close()
            row = {"domain": domain, "n_residues": len(ca),
                   "ca_source": ca_source,
                   "rot_angle_deg": {str(t): rot_angle[t] for t in TEMPS}}
            for t_idx, temp in enumerate(TEMPS):
                m = compare(anm_rot[temp], pooled[t_idx])
                row[f"T{temp}"] = m
            rows.append(row)
            print(f"{domain}: n={len(ca)} src={ca_source} "
                  f"angle320={rot_angle[320]:.1f}deg "
                  f"cos320={row['T320']['cos_median']:.3f} "
                  f"cos348={row['T348']['cos_median']:.3f} "
                  f"cos379={row['T379']['cos_median']:.3f} "
                  f"cos413={row['T413']['cos_median']:.3f} "
                  f"cos450={row['T450']['cos_median']:.3f} "
                  f"aniso_anm={row['T320']['aniso_anm_median']:.2f} "
                  f"aniso_md320={row['T320']['aniso_md_median']:.2f} "
                  f"aniso_md450={row['T450']['aniso_md_median']:.2f}",
                  flush=True)
        except Exception as exc:  # noqa: BLE001 - report, don't crash the run
            failures.append({"domain": domain, "reason": str(exc)})
            print(f"{domain}: FAILED - {exc}", flush=True)

    def med(key, temp=None):
        vals = []
        for r in rows:
            vals.append(r[f"T{temp}"][key] if temp else r[key])
        return float(np.median(vals)) if vals else None

    def mean(key, temp=None):
        vals = []
        for r in rows:
            vals.append(r[f"T{temp}"][key] if temp else r[key])
        return float(np.mean(vals)) if vals else None

    summary = {
        "frame_corrected": True,
        "frame_correction": "ANM covariance rotated into the MD reference "
                            "frame (replica 0 frame 0) per temperature, "
                            "Sigma' = R Sigma R^T, R from Kabsch(ANM CA, "
                            "MD ref-frame CA); audit scripts/36 verdict BUG",
        "n_domains": len(rows),
        "n_failed": len(failures),
        "ca_sources": {s: sum(1 for r in rows if r["ca_source"] == s)
                       for s in ("extracted_pdb", "backflip_tarball")},
        "rot_angle_deg_median_of_medians": {
            t: float(np.median([r["rot_angle_deg"][str(t)] for r in rows]))
            for t in TEMPS},
        "cos_median_of_medians": {t: med("cos_median", t) for t in TEMPS},
        "cos_mean_of_means": {t: mean("cos_mean", t) for t in TEMPS},
        "aniso_anm_median_of_medians": med("aniso_anm_median", 320),
        "aniso_md_median_of_medians": {t: med("aniso_md_median", t)
                                       for t in TEMPS},
        "logfrob_scaled_median_of_medians": {
            t: med("logfrob_scaled_median", t) for t in TEMPS},
        "logfrob_raw_median_of_medians": {
            t: med("logfrob_raw_median", t) for t in TEMPS},
        "chance_level_cos": 0.5,
    }
    out = {
        "method": {
            "model": "ANM, uniform springs gamma=1, cutoff 15 A, "
                     "6 rigid-body modes excluded, kT=1",
            "labels": "MD pooled Sigma(T), cov_pooled (5,n,3,3) nm^2, "
                      "temps 320/348/379/413/450 K; compared at 320 K and 450 K",
            "primary_metrics": "principal-axis |cos| (chance 0.5) and "
                               "anisotropy lambda_max/lambda_min "
                               "(scale-free)",
            "secondary_metric": "log-Frobenius distance after rescaling ANM "
                                "so its median trace matches MD median trace "
                                "per domain per temperature (absorbs A^2->nm^2 "
                                "and the arbitrary gamma/kT); eigenvalue floor "
                                "1e-6 nm^2 as in src/idea3/data.py",
            "ca_source_note": "extracted PDB preferred; 6 pilot domains had "
                              "no extracted PDB yet, so CA coords came from "
                              "the BackFlip tarball (same mdCATH 320 K "
                              "structure); residue labels verified against "
                              "the covariance file per domain",
            "frame_correction": "FRAME-CORRECTED (2026-11-29, audit "
                                "scripts/36 verdict BUG): per temperature, "
                                "the ANM covariance is rotated into the MD "
                                "reference frame (replica 0 frame 0) via "
                                "the Kabsch rotation R between the ANM CA "
                                "coords and the MD reference-frame CA coords "
                                "(fetched from the .h5 with scripts/29 "
                                "open_h5/ca_indices), Sigma' = R Sigma R^T. "
                                "The original (uncorrected) numbers are in "
                                "results/full/anm_baseline_preframefix.json.",
        },
        "domains": rows,
        "failures": failures,
        "summary": summary,
    }
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {out_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
