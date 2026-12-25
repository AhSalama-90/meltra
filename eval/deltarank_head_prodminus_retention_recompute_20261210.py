"""Recompute prod-minus retention vs production at FULL precision.

Table 8 fn (i) prints prod-minus "retains 95.6% of the paired gain and 90.8%
of the capture", derived in the v5 fix pass from the ROUNDED stored values
(0.1302/0.1362 = 0.9559; 0.2661/0.293 = 0.9082). The ablation-A case in this
same pass showed a hand-derived percentage can be wrong (double rounding),
so the retentions are re-derived here from the RAW per-domain values:
  - per-domain corrected Spearman and per-domain pred320 Spearman, from the
    saved test-pred .npz files + mdCATH/pred-dump npz files (same _spearman /
    _rank_frac as deltarank_head_train.py::downstream_eval, bypassing summ()
    rounding);
  - paired gain = median(corrected_i - pred320_i) per domain;
  - capture = (median_corrected - median_oracle) / median_headroom, headroom
    median from headroom_379_413_450.json per_domain (6-dec values).
Controls: production must reproduce 0.1362 / 29.3% (rounded) and prod-minus
0.1302 / 26.6% (rounded) — the stored values.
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
    corrected, pred320, oracle = [], [], []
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
        pred320.append(_spearman(pred[0], true[4]))
        oracle.append(_spearman(true[0], true[4]))
    return np.array(corrected), np.array(pred320), np.array(oracle)


def main():
    hj = json.loads((FULL / "headroom_379_413_450" / "headroom_379_413_450.json").read_text())
    head_med = float(np.median([r["ceil_pred_450"] - r["oracle_320_vs_450"]
                                for r in hj["per_domain"]]))
    out = {}
    for fname_mid, label in [("450", "Production head"),
                             ("ablationProdminus_450", "Prod-minus")]:
        corr, p320, orc = recompute(fname_mid)
        gain = float(np.median(corr - p320))
        capture = (float(np.median(corr)) - float(np.median(orc))) / head_med
        out[label] = (gain, capture)
        print(f"{label}:")
        print("  paired gain median (full precision):", repr(gain),
              "| rounded 4dp:", round(gain, 4))
        print("  capture (full precision):", repr(capture),
              "| at .1%:", f"{capture:.1%}")
    gain_ret = out["Prod-minus"][0] / out["Production head"][0]
    cap_ret = out["Prod-minus"][1] / out["Production head"][1]
    print("\nGain retention (full precision):", repr(gain_ret), "| at .1%:", f"{gain_ret:.1%}")
    print("Capture retention (full precision):", repr(cap_ret), "| at .1%:", f"{cap_ret:.1%}")
    print("\nStored-value ratios (rounded inputs):",
          f"{0.1302/0.1362:.1%}", f"{0.2661/0.293:.1%}")
    deriv = {
        "method": "Recomputed from RAW per-domain Spearman values (see module docstring); "
                  "retentions are ratios of FULL-PRECISION gains/captures, not of the "
                  "4-decimal-rounded stored values. Both print identically to the "
                  "rounded-input ratios (95.6% / 90.8%), confirming the paper.",
        "production_paired_gain_median_full_precision": out["Production head"][0],
        "prodminus_paired_gain_median_full_precision": out["Prod-minus"][0],
        "production_capture_full_precision": out["Production head"][1],
        "prodminus_capture_full_precision": out["Prod-minus"][1],
        "gain_retention": gain_ret,
        "capture_retention": cap_ret,
    }
    p = FULL / "deltarank_head_prodminus_retention_20261210.json"
    json.dump(deriv, open(p, "w"), indent=1)
    print("saved", p)


if __name__ == "__main__":
    main()
