"""Recompute ablation-A (and control) headroom capture at FULL precision.

Question: Table 8 fn (i) / ablations table print ablation-A capture as -19.2%,
but the stored key `deltarank_head_ablations_20261209.json::
T450/ablation_A_rank_only_prior/capture_vs_oracle` = -0.1915 prints -19.1%
at .1%. Which is correct?

Cause (already established by reading the code): `deltarank_head_train.py::summ`
rounds every median to 4 decimals, and `deltarank_head_ablations_train.py`
computes capture from those ROUNDED medians:
    capture = round((corr - oracle) / HEADROOM[T], 4)
with corr = 0.4856, oracle = 0.5603, HEADROOM[450] = 0.3901 (all rounded).
(0.4856 - 0.5603) / 0.3901 = -0.19149 -> -0.1915 -> prints -19.1%.

This script re-derives the capture from the RAW per-domain values at full
precision, bypassing summ() rounding:
  - per-domain corrected Spearman = _spearman(rank_frac(pred320) + pred_drank,
    true450), with pred_drank from the saved test-pred .npz and pred320/true
    from the mdCATH + pred-dump npz files (same loader inputs as
    load_split_features, without the PDB feature building);
  - per-domain oracle Spearman = _spearman(true320, true450);
  - headroom median = median over test-529 of (ceil_pred_450 - oracle_320_vs_450)
    from headroom_379_413_450.json per_domain (6-decimal values; median error
    <= ~5e-7, negligible for a .1% capture verdict);
  - capture = (median_corrected - median_oracle) / median_headroom.

Controls: the production head and ablation B are recomputed the same way;
they must reproduce the paper's 29.3% and +0.6% (validating the method).
"""
import os
import json
import pathlib

import numpy as np
from scipy.stats import rankdata, spearmanr

ROOT = pathlib.Path(os.environ.get("MELTRA_BENCH_ROOT", pathlib.Path(__file__).resolve().parents[1]))
FULL = ROOT / "results" / "full"


def _rank_frac(x):
    return rankdata(x) / len(x)


def _spearman(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = ~(np.isnan(x) | np.isnan(y))
    if ok.sum() < 3 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
        return float("nan")
    return float(spearmanr(x[ok], y[ok]).statistic)


def recompute(fname_mid):
    splits = json.loads((FULL / "gate3_full" / "splits_clean.json").read_text())
    test_domains = sorted(splits["test"])
    assert len(test_domains) == 529
    z = np.load(FULL / f"deltarank_head_{fname_mid}_test_pred.npz")
    assert list(z["domains"]) == test_domains, "domain order mismatch"
    pred_drank = np.asarray(z["pred_signed_drank"], dtype=np.float64)
    dom_idx = np.asarray(z["dom_idx"])
    corrected, oracle = [], []
    offset = 0
    for di, d in enumerate(test_domains):
        zz = np.load(ROOT / "data" / "mdcath" / "extracted" / d / f"{d}_RMSF_allT.npz")
        true = zz["rmsf"].astype(np.float64).mean(axis=1)
        p = np.load(FULL / "model" / "test529_pred_dump" / f"{d}.npz")
        pred = np.asarray(p["rmsf_at_temps"], dtype=np.float64)
        n = true.shape[1]
        drank = pred_drank[offset:offset + n]
        offset += n
        assert (dom_idx[offset - n:offset] == di).all()
        score = _rank_frac(pred[0]) + drank
        corrected.append(_spearman(score, true[4]))
        oracle.append(_spearman(true[0], true[4]))
    corr_med = float(np.median(corrected))
    orc_med = float(np.median(oracle))
    return corr_med, orc_med


def main():
    hj = json.loads((FULL / "headroom_379_413_450" / "headroom_379_413_450.json").read_text())
    head = [r["ceil_pred_450"] - r["oracle_320_vs_450"] for r in hj["per_domain"]]
    head_med = float(np.median(head))
    print("headroom median (full precision, from per_domain 6-dec values):", repr(head_med))
    print("headroom median rounded 4dp:", round(head_med, 4))
    for fname_mid, label in [("ablationA_450", "Ablation A (rank-only prior)"),
                           ("ablationB_450", "Ablation B (truth-320K full 71)"),
                           ("450", "Production head")]:
        corr_med, orc_med = recompute(fname_mid)
        capture = (corr_med - orc_med) / head_med
        print(f"\n{label}:")
        print("  corrected median (full precision):", repr(corr_med))
        print("  corrected median rounded 4dp:", round(corr_med, 4))
        print("  oracle median (full precision):", repr(orc_med))
        print("  oracle median rounded 4dp:", round(orc_med, 4))
        print("  capture (full precision):", repr(capture))
        print("  capture at .1%:", f"{capture:.1%}")
        print("  capture at .4f:", f"{capture:.4f}")


if __name__ == "__main__":
    main()
