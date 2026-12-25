#!/usr/bin/env python3
"""Delta-rank head ablation B-minus (2026-12-09) — which Meltra output
carries the signal?

Question: production head corrected median 0.6747, paired gain +0.1362,
capture 29.3% (450K, test-529). Ablation A (rank-only prior) gave 0.4856 /
gain 0.0000 / capture -19.2% (rejected). Ablation B (truth-320K head, full
71 features) gave 0.5626 / +0.0446 / +0.6% — only ~33% of the production
gain, so the signal is in Meltra's own outputs, not true baseline
flexibility. This run isolates WHICH Meltra outputs carry it.

B-minus = the SAME 71-feature HistGB head as B, MINUS every feature
derived from Meltra's own predicted temperature response (pred[t_idx]
vs pred[320K]). The task names four per-residue features; three more are
the SAME signal in different form and are removed as well, because
keeping them would leave the channel under test inside the model and
break the decision rule (fall to A => temp-response features are the
carrier; stay near B => carrier is elsewhere):

  REMOVED (7):
    predT, pred_delta, pred_ratio, pred_drank   (named in the task)
    pred_abs_drank   (= |pred_drank|, same signal unsigned)
    dom_mean_predT, dom_mean_pred_delta
                     (domain-level aggregates of predT / pred_delta)

  KEPT (64): everything else from B, INCLUDING the true-320K features
  (true320, win_true320, dom_mean_true320, dom_median_true320) and
  pred320 / win_pred320 / dom_mean_pred320 — so B vs B-minus isolates
  the temperature-response contribution only. Caveat: if B-minus stays
  near B, the carrier could be the true-320K features as well as
  structural features / pred320 itself.

Protocol identical to A/B: train on the same 4,319 train domains,
evaluate on test-529 at 450K only, same HistGB hyperparams
(max_iter=500, lr=0.1, 31 leaves, min_samples_leaf=20, seed 0),
same 500-domain inner holdout (seed 0), same downstream_eval.
Reference constants: oracle 0.5603, headroom 0.3901,
base pred320 median 0.4851, pred450 median 0.4850.

Writes (new files only, nothing existing modified):
  results/full/deltarank_head_ablationBminus_450.pkl
  results/full/deltarank_head_ablationBminus_450_test_pred.npz
  results/full/deltarank_head_ablations_20261209_Bminus.json
  results/full/deltarank_head_ablations_20261209_Bminus.md (written by hand
  after this script, from the JSON)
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

# Every feature derived from Meltra's own predicted temperature response.
DROP = ["predT", "pred_delta", "pred_ratio", "pred_drank",
        "pred_abs_drank", "dom_mean_predT", "dom_mean_pred_delta"]


def main():
    t_start = time.time()
    # --- frozen checkpoint check (fail loudly, train nothing) ---
    ckpt = ROOT / "results" / "full" / "model" / "best_val.pt"
    md5 = hashlib.md5(ckpt.read_bytes()).hexdigest()
    assert md5 == EXPECTED_MD5, f"best_val.pt MD5 {md5} != {EXPECTED_MD5}"
    print(f"[B-minus] best_val.pt MD5 verified {md5}", flush=True)

    cath_map = json.loads((ROOT / "data" / "mdcath" / "cath_superfamily_map.json").read_text())
    splits = json.loads((ROOT / "results" / "full" / "gate3_full" / "splits_clean.json").read_text())
    train_domains = sorted(splits["train"])
    test_domains = sorted(splits["test"])
    assert len(train_domains) == 4319 and len(test_domains) == 529

    t_idx = dh.T_IDX[T]
    print(f"[B-minus] loading TRAIN features (450K, t_idx={t_idx}) ...", flush=True)
    tr = dh.load_split_features(train_domains,
                                str(ROOT / "results" / "full" / "model" / "train_pred_dump"),
                                t_idx, cath_map)
    print("[B-minus] loading TEST features ...", flush=True)
    te = dh.load_split_features(test_domains,
                                str(ROOT / "results" / "full" / "model" / "test529_pred_dump"),
                                t_idx, cath_map)
    assert tr["feat_names"] == te["feat_names"]
    assert len(tr["feat_names"]) == 71, tr["feat_names"]
    for d in DROP:
        assert d in tr["feat_names"], f"drop feature {d} not in feature list"

    keep_idx = [i for i, n in enumerate(tr["feat_names"]) if n not in DROP]
    keep_names = [tr["feat_names"][i] for i in keep_idx]
    assert len(keep_idx) == 64, len(keep_idx)
    print(f"[B-minus] features: 71 - {len(DROP)} dropped = {len(keep_idx)} kept",
          flush=True)
    print(f"[B-minus] dropped: {DROP}", flush=True)

    res = ab.run_ablation("Bminus", tr, te,
                          tr["X"][:, keep_idx], te["X"][:, keep_idx],
                          keep_names, T)
    down = res["downstream_test529"]
    corr = down["corrected_probe"]["median"]
    gain = down["paired_gain_corrected_probe_minus_pred320"]["median"]
    gain_p = down["paired_gain_corrected_probe_minus_pred320"]["wilcoxon_p"]
    capture = round((corr - ORACLE_450) / HEADROOM_450, 4)

    results = {
        "mode": "ablation_Bminus",
        "target_temp": 450,
        "n_train_domains": 4319,
        "n_test_domains": 529,
        "method": "HistGradientBoostingRegressor(max_iter=500, lr=0.1, "
                  "max_leaf_nodes=31, min_samples_leaf=20, random_state=0) — "
                  "identical to production head and ablations A/B",
        "checkpoint_md5": md5,
        "dropped_features": {
            "named_in_task": ["predT", "pred_delta", "pred_ratio", "pred_drank"],
            "same_signal_other_form": ["pred_abs_drank",
                                       "dom_mean_predT", "dom_mean_pred_delta"],
            "reason": "pred_abs_drank is |pred_drank|; dom_mean_predT / "
                      "dom_mean_pred_delta are domain aggregates of predT / "
                      "pred_delta. Keeping any of them would leave the "
                      "temperature-response channel under test inside the "
                      "model and break the decision rule.",
            "n_dropped": 7,
        },
        "n_features_kept": 64,
        "kept_features": keep_names,
        "kept_true320_features": ["true320", "win_true320",
                                  "dom_mean_true320", "dom_median_true320"],
        "references_450K": {
            "production_head": {"corrected_median": 0.6747,
                                "paired_gain_vs_pred320_median": 0.1362,
                                "capture": 0.293},
            "ablation_A_rank_only_prior": {"corrected_median": 0.4856,
                                           "paired_gain_vs_pred320_median": 0.0,
                                           "capture": -0.1915},
            "ablation_B_truth320_full71": {"corrected_median": 0.5626,
                                           "paired_gain_vs_pred320_median": 0.0446,
                                           "capture": 0.0059},
            "oracle_median": ORACLE_450,
            "headroom_denominator": HEADROOM_450,
            "base_pred320_median": 0.4851,
            "base_pred450_median": 0.485,
        },
        "ablation_Bminus": res,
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
    out_json = OUT / "deltarank_head_ablations_20261209_Bminus.json"
    out_json.write_text(json.dumps(results, indent=2))
    print(f"[B-minus 450K] corrected median {corr} paired gain {gain} "
          f"(p={gain_p}) capture ({corr}-{ORACLE_450})/{HEADROOM_450} = {capture}",
          flush=True)
    print(f"[B-minus] wrote {out_json} ({results['elapsed_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
