"""Upper-triangle packing for symmetric 3x3 Sigma covariances.

A symmetric 3x3 matrix has 6 independent values, not 9. Storing only
the upper triangle as 6 float32 values is LOSSLESS (selection only, no
arithmetic) and saves 33% of the covariance payload (9 -> 6 floats).

TRIU_ORDER RULE (Ahmed, 2026-11-30): the element order MUST be pinned
explicitly as metadata inside the .npz (triu_order = ["xx", "xy", "xz",
"yy", "yz", "zz"]). A silent xz/yz swap on unpack scrambles motion
directions and NO check (trace, symmetry, eigenvalues) catches it --
so NO code path may rely on an implicit convention: writers store the
order, readers unpack with the STORED order, and a packed file WITHOUT
triu_order metadata is a data bug (raise, never assume).

Canonical order (the only order any writer in this repo emits):
    TRIU_ORDER = ["xx", "xy", "xz", "yy", "yz", "zz"]
i.e. row-major upper triangle: (0,0), (0,1), (0,2), (1,1), (1,2), (2,2).

Storage formats (see read_sigma_cov in src/idea3/data.py):
- Legacy (26 pilot files, data/mdcath/covariance/): full (5, n, 3, 3)
  cov_pooled + (5, 5, n, 3, 3) cov_rep, NO triu key. Loads unchanged.
- Packed (script 29 --pack-upper, script 39): cov_pooled_ut (5, n, 6)
  + cov_rep_ut (5, 5, n, 6) + triu_order metadata. The reader unpacks
  with the STORED order.
- Script 29's DEFAULT format is still full 3x3: scripts/41's validator
  requires the cov_rep / cov_pooled keys at exactly (5,5,n,3,3) /
  (5,n,3,3), so packing is opt-in there (--pack-upper) until the
  driver + loader adoption is decided.
"""

import numpy as np

TRIU_ORDER = ["xx", "xy", "xz", "yy", "yz", "zz"]
_LABEL_TO_PAIR = {"xx": (0, 0), "xy": (0, 1), "xz": (0, 2),
                  "yy": (1, 1), "yz": (1, 2), "zz": (2, 2)}


def validate_triu_order(order):
    """Validate an element order: must be a permutation of the 6
    canonical labels. Returns the order as a plain list of str.
    Raises ValueError on anything else (missing, duplicated, unknown
    or extra labels) -- a bad order is a data bug, never silently
    repaired, because an xz/yz swap is invisible to every other check.
    """
    if order is None:
        raise ValueError("triu_order is missing (None)")
    labels = [str(x) for x in np.asarray(order).reshape(-1)]
    if sorted(labels) != sorted(TRIU_ORDER):
        raise ValueError(
            f"triu_order {labels} is not a permutation of {TRIU_ORDER}")
    return labels


def read_triu_order(stored):
    """Decode stored triu_order metadata (an .npz array of 6 labels)
    and validate it. `stored` is the raw array from the file."""
    if stored is None:
        raise ValueError("triu_order metadata is missing from the file")
    return validate_triu_order(stored)


def _order_indices(order):
    """(rows, cols) index arrays for a validated order. Default order
    is the canonical TRIU_ORDER; callers that read a file MUST pass
    the STORED order, never rely on this default."""
    labels = validate_triu_order(
        TRIU_ORDER if order is None else order)
    rows = np.array([_LABEL_TO_PAIR[l][0] for l in labels])
    cols = np.array([_LABEL_TO_PAIR[l][1] for l in labels])
    return rows, cols


def pack_upper_tri(cov, order=None):
    """(..., 3, 3) symmetric -> (..., 6) upper triangle, in `order`.

    Exact: element selection only. `order` defaults to the canonical
    TRIU_ORDER; writers MUST pass it explicitly and store it in the
    file alongside the packed array.
    """
    cov = np.asarray(cov)
    if cov.shape[-2:] != (3, 3):
        raise ValueError(f"expected (..., 3, 3), got shape {cov.shape}")
    rows, cols = _order_indices(order)
    return np.ascontiguousarray(cov[..., rows, cols])


def unpack_upper_tri(packed, order=None):
    """(..., 6) upper triangle -> (..., 3, 3) symmetric matrix, in
    `order`.

    Exact inverse of pack_upper_tri with the SAME order (round-trips
    bit-identically). `order` defaults to the canonical TRIU_ORDER;
    readers MUST pass the order STORED in the file, never assume it.
    """
    packed = np.asarray(packed)
    if packed.shape[-1] != 6:
        raise ValueError(f"expected (..., 6), got shape {packed.shape}")
    rows, cols = _order_indices(order)
    out = np.zeros(packed.shape[:-1] + (3, 3), dtype=packed.dtype)
    out[..., rows, cols] = packed
    out[..., cols, rows] = packed
    return out


def as_full_cov(arr, order=None):
    """Return a (..., 3, 3) covariance array from either storage form.

    Passes (..., 3, 3) through unchanged; unpacks (..., 6) with the
    given (stored) order. Raises on anything else.
    """
    arr = np.asarray(arr)
    if arr.shape[-2:] == (3, 3):
        return arr
    if arr.shape[-1] == 6:
        return unpack_upper_tri(arr, order)
    raise ValueError(f"unrecognised covariance storage shape {arr.shape}")
