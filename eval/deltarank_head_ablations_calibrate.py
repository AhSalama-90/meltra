#!/usr/bin/env python3
"""Calibration: time a HistGB head fit on the 62k-row test-529 features
(71 cols) to extrapolate the 612k-row train fit cost. Also times the
rank-only (2-col) fit. Diagnostic only; writes nothing except stdout.
"""
import json
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "results" / "full"))
import deltarank_head_train as dh  # noqa: E402


def main():
    cath_map = json.loads((ROOT / "data" / "mdcath" / "cath_superfamily_map.json").read_text())
    splits = json.loads((ROOT / "results" / "full" / "gate3_full" / "splits_clean.json").read_text())
    test_domains = sorted(splits["test"])
    t0 = time.time()
    te = dh.load_split_features(test_domains,
                                str(ROOT / "results" / "full" / "model" / "test529_pred_dump"),
                                dh.T_IDX[450], cath_map)
    print(f"CAL test features loaded in {time.time() - t0:.0f}s; "
          f"X shape {te['X'].shape}", flush=True)
    X, y = te["X"], te["y_signed"]
    t0 = time.time()
    m = dh.make_head()
    m.fit(X, y)
    dt = time.time() - t0
    print(f"CAL 71-col fit on {len(y)} rows: {dt:.0f}s, n_iter={m.n_iter_} "
          f"-> {dt / max(m.n_iter_, 1):.2f}s/iter", flush=True)
    print(f"CAL extrapolated 612k-row fit: ~{dt * 612793 / len(y):.0f}s "
          f"(linear in rows)", flush=True)
    rf = np.concatenate([dh._rank_frac(p) for p in te["pred320_list"]])
    X2 = np.column_stack([rf, np.full(len(rf), 450.0)])
    t0 = time.time()
    m2 = dh.make_head()
    m2.fit(X2, y)
    dt2 = time.time() - t0
    print(f"CAL 2-col (rank-only) fit on {len(y)} rows: {dt2:.0f}s, "
          f"n_iter={m2.n_iter_}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
