#!/usr/bin/env python3
"""Delta-rank head ablation PROD-MINUS (2026-12-09) — final direct test
of the PRODUCTION head's dependence on its temperature-response features.

Question: production (realistic 67-feature) head: corrected median
0.6747, paired gain +0.1362, capture 29.3% (450K, test-529).
Ablation A (rank-only): 0.4856 / 0.0000 / -19.2% (rejected).
Ablation B (truth-320K, 71 features): 0.5626 / +0.0446 / +0.6%.
B-minus (B minus 7 temp-response features): 0.553 / +0.0282 / -1.9% —
the temp-response features are NOT the carrier of B's gain. But
B-minus tests B's dependence, not production's: B carries 4 true-320K
features production lacks, and still only reaches 0.5626. This run
tests PRODUCTION's own dependence.

PROD-MINUS = the production realistic 67-feature set (71 minus the 4
true-320K features) MINUS the same 7 temperature-response features as
B-minus -> 60 features. Train on the same 4,319 train domains,
evaluate on test-529 at 450K only, identical protocol (HistGB
max_iter=500, lr=0.1, 31 leaves, min_samples_leaf=20, seed 0; same
500-domain inner holdout seed 0; same downstream_eval).

  DROPPED (11 = 4 true320 + 7 temp-response):
    true320, win_true320, dom_mean_true320, dom_median_true320
    predT, pred_delta, pred_ratio, pred_drank,
    pred_abs_drank, dom_mean_predT, dom_mean_pred_delta

Decision rule: stay near production (0.6747) => the carrier is the
structural features / pred320 itself and the temp-response channel is
definitively NOT the carrier. Fall toward B/B-minus (~0.55) => the
temp-response features ARE the carrier in production and the B-minus
inference does not transfer.

Reference constants: oracle 0.5603, headroom 0.3901,
base pred320 median 0.4851, pred450 median 0.4850.

Writes (new files only, nothing existing modified):
  results/full/deltarank_head_ablationProdminus_450.pkl
  results/full/deltarank_head_ablationProdminus_450_test_pred.npz
  results/full/deltarank_head_ablations_20261209_prodminus.json
  results/full/deltarank_head_ablations_20261209_prodminus.md (written by
  hand after this script, from the JSON)
CPU-only. Frozen best_val.pt MD5 verified before training.
"""
import hashlib
import json
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "results" / "full"))
import deltarank_head_train as dh  # noqa: E402
import deltarank_head_ablations_train as ab  # noqa: E402

OUT = ROOT / "results" / "full"
EXPECTED_MD5 = "6cb1ca062df86fc62a9314e5576486ad"
T = 450
HEADROOM_450 = 0.3901
ORACLE_450 = 0.5603

TRUE320 = ["true320", "win_true320", "dom_mean_true320", "dom_median_true320"]
TEMP_RESP = ["predT", "pred_delta", "pred_ratio", "pred_drank",
             "pred_abs_drank", "dom_mean_predT", "dom_mean_pred_delta"]
DROP = TRUE320 + TEMP_RESP


def main():
    t_start = time.time()
    # --- frozen checkpoint check (fail loudly, train nothing) ---
    ckpt = ROOT / "results" / "full" / "model" / "best_val.pt"
    md5 = hashlib.md5(ckpt.read_bytes()).hexdigest()
    assert md5 == EXPECTED_MD5, f"best_val.pt MD5 {md5} != {EXPECTED_MD5}"
    print(f"[prod-minus] best_val.pt MD5 verified {md5}", flush=True)

    cath_map = json.loads((ROOT / "data" / "mdcath" / "cath_superfamily_map.json").read_text())
    splits = json.loads((ROOT / "results" / "full" / "gate3_full" / "splits_clean.json").read_text())
    train_domains = sorted(splits["train"])
    test_domains = sorted(splits["test"])
    assert len(train_domains) == 4319 and len(test_domains) == 529

    t_idx = dh.T_IDX[T]
    print(f"[prod-minus] loading TRAIN features (450K, t_idx={t_idx}) ...", flush=True)
    tr = dh.load_split_features(train_domains,
                                str(ROOT / "results" / "full" / "model" / "train_pred_dump"),
                                t_idx, cath_map)
    print("[prod-minus] loading TEST features ...", flush=True)
    te = dh.load_split_features(test_domains,
                                str(ROOT / "results" / "full" / "model" / "test529_pred_dump"),
                                t_idx, cath_map)
    assert tr["feat_names"] == te["feat_names"]
    assert len(tr["feat_names"]) == 71, tr["feat_names"]
    for d in DROP:
        assert d in tr["feat_names"], f"drop feature {d} not in feature list"
    assert len(set(DROP)) == 11, "drop list has duplicates"

    keep_idx = [i for i, n in enumerate(tr["feat_names"]) if n not in DROP]
    keep_names = [tr["feat_names"][i] for i in keep_idx]
    assert len(keep_idx) == 60, len(keep_idx)
    print(f"[prod-minus] features: 71 - {len(DROP)} dropped = {len(keep_idx)} kept",
          flush=True)
    print(f"[prod-minus] dropped: {DROP}", flush=True)
    # Production sanity: kept set must equal production 67 minus the 7
    # temp-response features.
    prod_keep = [n for n in tr["feat_names"] if n not in TRUE320]
    assert len(prod_keep) == 67, len(prod_keep)
    assert sorted(set(prod_keep) - set(keep_names)) == sorted(TEMP_RESP)

    res = ab.run_ablation("Prodminus", tr, te,
                          tr["X"][:, keep_idx], te["X"][:, keep_idx],
                          keep_names, T)
    down = res["downstream_test529"]
    corr = down["corrected_probe"]["median"]
    gain = down["paired_gain_corrected_probe_minus_pred320"]["median"]
    gain_p = down["paired_gain_corrected_probe_minus_pred320"]["wilcoxon_p"]
    capture = round((corr - ORACLE_450) / HEADROOM_450, 4)

    results = {
        "mode": "ablation_prodminus",
        "target_temp": 450,
        "n_train_domains": 4319,
        "n_test_domains": 529,
        "method": "HistGradientBoostingRegressor(max_iter=500, lr=0.1, "
                  "max_leaf_nodes=31, min_samples_leaf=20, random_state=0) — "
                  "identical to production head and ablations A/B/B-minus",
        "checkpoint_md5": md5,
        "dropped_features": {
            "true320_features_production_lacks": TRUE320,
            "temp_response_features": TEMP_RESP,
            "n_dropped": 11,
            "reason": "TEMP_RESP are the same 7 features removed in "
                      "B-minus (pred_abs_drank is |pred_drank|; "
                      "dom_mean_predT / dom_mean_pred_delta are domain "
                      "aggregates of predT / pred_delta). TRUE320 are "
                      "the 4 features the realistic production set "
                      "already drops. Kept set (60) = production 67 "
                      "minus the 7 temp-response features, verified by "
                      "set difference.",
        },
        "n_features_kept": 60,
        "kept_features": keep_names,
        "references_450K": {
            "production_head_67feat": {"corrected_median": 0.6747,
                                       "paired_gain_vs_pred320_median": 0.1362,
                                       "capture": 0.293},
            "ablation_A_rank_only_prior": {"corrected_median": 0.4856,
                                           "paired_gain_vs_pred320_median": 0.0,
                                           "capture": -0.1915},
            "ablation_B_truth320_full71": {"corrected_median": 0.5626,
                                           "paired_gain_vs_pred320_median": 0.0446,
                                           "capture": 0.0059},
            "ablation_Bminus_64feat": {"corrected_median": 0.553,
                                        "paired_gain_vs_pred320_median": 0.0282,
                                        "capture": -0.019},
            "oracle_median": ORACLE_450,
            "headroom_denominator": HEADROOM_450,
            "base_pred320_median": 0.4851,
            "base_pred450_median": 0.485,
        },
        "ablation_prodminus": res,
        "headline": {
            "corrected_median": corr,
            "paired_gain_vs_pred320_median": gain,
            "paired_gain_vs_pred320_wilcoxon_p": gain_p,
            "capture_vs_oracle": capture,
            "capture_numerator_corrected_minus_oracle": round(corr - ORACLE_450, 4),
            "capture_denominator_headroom": HEADROOM_450,
        },
        "elapsed_s": round(time.time() - t_start, 1),
    }
    out_json = OUT / "deltarank_head_ablations_20261209_prodminus.json"
    out_json.write_text(json.dumps(results, indent=2))
    print(f"[prod-minus 450K] corrected median {corr} paired gain {gain} "
          f"(p={gain_p}) capture ({corr}-{ORACLE_450})/{HEADROOM_450} = {capture}",
          flush=True)
    print(f"[prod-minus] wrote {out_json} ({results['elapsed_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
