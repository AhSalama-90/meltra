"""Load one domain's processed .npz from the BackFlip mdCATH tarball.

Copied from SAFR's scripts/18_directional_pilot.py (npz_member) on
2026-11-28 when the SAFR project was closed, so Meltra no longer depends
on the SAFR folder. The .npz files carry the 320 K-only auxiliary targets
(per_res_covariance, pairwise_DCCM, global_rmsf); the tarball is streamed
one member at a time and never extracted in full.
"""

import io
import pathlib
import subprocess

import numpy as np

TARBALL = pathlib.Path.home() / "workspace" / "downloads" / "backflip_mdcath_dataset.tar"


def npz_member(domain):
    """Load one domain's .npz from the tarball without extracting it."""
    # Members live at backflip_mdcath_dataset/<domain>.npz (verified
    # 2026-11-27 via tar -tf); fall back to a full listing if the
    # direct path ever changes.
    direct = f"backflip_mdcath_dataset/{domain}.npz"
    try:
        raw = subprocess.run(
            ["tar", "-xOf", str(TARBALL), direct],
            capture_output=True, check=True,
        ).stdout
        return dict(np.load(io.BytesIO(raw), allow_pickle=False))
    except subprocess.CalledProcessError:
        pass  # expected fallback: member path differs, search tarball below
    out = subprocess.run(
        ["tar", "-tf", str(TARBALL)], capture_output=True, text=True, check=True
    )
    member = None
    for line in out.stdout.splitlines():
        if line.rstrip("/").endswith(f"{domain}.npz"):
            member = line
            break
    if member is None:
        raise FileNotFoundError(f"{domain}.npz not in tarball")
    raw = subprocess.run(
        ["tar", "-xOf", str(TARBALL), member],
        capture_output=True, check=True,
    ).stdout
    return dict(np.load(io.BytesIO(raw), allow_pickle=False))
