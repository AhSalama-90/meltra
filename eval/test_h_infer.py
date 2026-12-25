#!/usr/bin/env python3
"""TEST H replication — frozen-model inference for PTP1B + DHFR inputs.

Reuses the EXACT inference path of scripts/85_cypa_multitemp.py
(parse_backbone_for_model altloc preference, Meltra curve, WCN from
script 72) but parameterized by PDB path / curve temps / output, so the
CypA constants are not baked in. CPU only.

Inputs (highest-temp structure of each series, CypA convention):
  PTP1B 6B8X (278 K) — curve temps [100,180,240,278,320,348,379,413,450]
  DHFR  4PST (277 K) — curve temps [100,277,320,348,379,413,450]

Outputs: calibration/pred_6B8X.npz, calibration/pred_4PST.npz in the
4YUM.npz format (rmsf_curve rows = curve temps; rmsf_train_temps =
model RMSF at [320,348,379,413,450]; wcn; altloc_choices).
Checkpoint: results/full/model/best_val.pt, MD5 verified.
"""
import hashlib
import importlib.util
import inspect
import json
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
CAL = ROOT / "results" / "full" / "calibration"
CHECKPOINT = ROOT / "results" / "full" / "model" / "best_val.pt"
MD5_EXPECTED = "6cb1ca062df86fc62a9314e5576486ad"


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s85 = _load_module("s85", ROOT / "scripts" / "85_cypa_multitemp.py")
parse_backbone_for_model = s85.parse_backbone_for_model


def _md5(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def infer_one(pdb_path, pdb_id, temp_k, curve_temps, out_npz, model, r72,
              device):
    import torch
    from idea3.model import AA_TO_IDX, Meltra, compute_frames

    t0 = time.time()
    res_seqs, seq, n_xyz, ca_xyz, c_xyz, n_skip, choices = \
        parse_backbone_for_model(pdb_path)
    n = len(res_seqs)
    assert n >= 100, f"{pdb_id}: only {n} complete residues"
    R, t = compute_frames(
        torch.tensor(n_xyz, dtype=torch.float32),
        torch.tensor(ca_xyz, dtype=torch.float32),
        torch.tensor(c_xyz, dtype=torch.float32))
    seq_idx = torch.tensor(
        [AA_TO_IDX.get(aa, 20) for aa in seq], dtype=torch.long)
    with torch.no_grad():
        out = model(seq_idx.to(device), R.to(device), t.to(device))
        curve = {k: v.detach().cpu().numpy().astype(np.float32)
                 for k, v in out["curve"].items()}
        rmsf_curve = Meltra.curve_rmsf(
            {k: v.detach() for k, v in out["curve"].items()},
            list(curve_temps)).detach().cpu().numpy().astype(np.float32)
    wcn = r72.compute_wcn(ca_xyz.astype(np.float64))
    for nm, arr in (("rmsf_curve", rmsf_curve), ("wcn", wcn)):
        assert np.isfinite(arr).all(), f"{pdb_id}: non-finite {nm}"
    # self-check: curve rows reproduce the closed-form formula
    b, A, tm50, w = curve["b"], curve["A"], curve["tm50"], curve["w"]
    form = (b[None, :] + A[None, :]
            * (1.0 / (1.0 + np.exp(-(np.array(curve_temps, dtype=np.float64)
                                     [:, None] - tm50[None, :])
                                    / w[None, :]))))
    max_formula_diff = float(np.abs(form - rmsf_curve.astype(np.float64)).max())
    assert max_formula_diff < 1e-4, f"{pdb_id}: formula diff {max_formula_diff}"
    tmp = pathlib.Path(str(out_npz) + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez_compressed(
            fh,
            pdb_id=np.array(pdb_id),
            temperature_K=np.array(temp_k),
            n=np.array(n), res_seqs=np.array(res_seqs),
            seq=np.array(seq), n_skipped_no_backbone=np.array(n_skip),
            curve_temps=np.array(curve_temps),
            rmsf_curve=rmsf_curve,
            rmsf_train_temps=out["rmsf_at_temps"].detach().cpu()
            .numpy().astype(np.float32),
            b=curve["b"], A=curve["A"], tm50=curve["tm50"],
            w=curve["w"], wcn=wcn,
            units_rmsf=np.array("A"),
            altloc_choices=np.array(
                [f"{c['N']}{c['CA']}{c['C']}" for c in choices]),
        )
    import os
    os.replace(tmp, out_npz)
    print(f"  {pdb_id}: n={n} residues, skipped={n_skip}, "
          f"formula_diff={max_formula_diff:.2e} A, {time.time()-t0:.1f}s",
          flush=True)
    return {"pdb_id": pdb_id, "n": n, "n_skipped_no_backbone": n_skip,
            "curve_temps": list(curve_temps),
            "max_formula_diff_A": max_formula_diff,
            "rmsf_curve_mean_A": [float(x) for x in rmsf_curve.mean(axis=1)]}


def main():
    import torch
    from idea3.model import Meltra

    md5 = _md5(CHECKPOINT)
    assert md5 == MD5_EXPECTED, f"checkpoint MD5 {md5} != {MD5_EXPECTED}"
    print(f"checkpoint MD5 ok: {md5}", flush=True)
    torch.set_num_threads(2)
    torch.set_grad_enabled(False)
    device = torch.device("cpu")
    ckpt = torch.load(CHECKPOINT, map_location=device, weights_only=True)
    cargs = ckpt.get("args", {}) or {}
    mk = {"hidden": int(cargs.get("hidden", 288)),
          "n_layers": int(cargs.get("layers", 8))}
    if "separate_trunk" in inspect.signature(Meltra).parameters:
        mk["separate_trunk"] = bool(cargs.get("separate_trunk", False))
    model = Meltra(**mk).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"checkpoint epoch {ckpt.get('epoch')}, params {n_params:,}",
          flush=True)
    assert 4_000_000 <= n_params <= 6_000_000

    r72 = _load_module("r72", ROOT / "scripts" / "72_prep_plddt_wcn_rsa.py")
    jobs = [
        ("/tmp/testh_fetch/6B8X.pdb", "6B8X", 278,
         [100, 180, 240, 278, 320, 348, 379, 413, 450],
         CAL / "pred_6B8X.npz"),
        ("/tmp/4PST.pdb", "4PST", 277,
         [100, 277, 320, 348, 379, 413, 450],
         CAL / "pred_4PST.npz"),
    ]
    results = []
    for pdb_path, pid, temp_k, curve_temps, out_npz in jobs:
        results.append(infer_one(pdb_path, pid, temp_k, curve_temps,
                                 out_npz, model, r72, device))
    meta = {"checkpoint_md5": md5, "checkpoint_epoch": ckpt.get("epoch"),
            "n_params": n_params, "jobs": results}
    (CAL / "test_h_infer_meta.json").write_text(
        json.dumps(meta, indent=1), encoding="utf-8")
    print("done:", json.dumps(meta, indent=1), flush=True)


if __name__ == "__main__":
    main()
