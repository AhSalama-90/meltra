#!/usr/bin/env python3
"""Sanity check: reproduce production 450K corrected median 0.6747 from
the SAVED pickle (results/full/deltarank_head_450.pkl), using the
production train script's own feature loader + downstream_eval.
Also verifies best_val.pt MD5 is unchanged.
"""
import hashlib
import json
import pathlib
import pickle
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "results" / "full"))
import deltarank_head_train as dh  # noqa: E402

OUT = ROOT / "results" / "full"


def md5(path):
    return hashlib.md5(pathlib.Path(path).read_bytes()).hexdigest()


def main():
    print("best_val.pt MD5:", md5(ROOT / "results" / "full" / "model" / "best_val.pt"),
          "(expect 6cb1ca062df86fc62a9314e5576486ad)", flush=True)
    pkl_path = OUT / "deltarank_head_450.pkl"
    pkl_md5 = md5(pkl_path)
    print("deltarank_head_450.pkl MD5:", pkl_md5,
          "(expect a333b5dbbc133ad12eec889fd8938084)", flush=True)
    assert pkl_md5 == "a333b5dbbc133ad12eec889fd8938084", \
        f"refusing pickle.load: MD5 {pkl_md5} != audited hash"
    with open(pkl_path, "rb") as fh:
        saved = pickle.load(fh)
    print("pkl keys:", sorted(saved.keys()), "target_temp:", saved["target_temp"],
          "n_train_domains:", saved["n_train_domains"], flush=True)
    print("pkl features (n=%d): %s" % (len(saved["features"]), saved["features"][:5]),
          flush=True)
    model = saved["model"]

    cath_map = json.loads((ROOT / "data" / "mdcath" / "cath_superfamily_map.json").read_text())
    splits = json.loads((ROOT / "results" / "full" / "gate3_full" / "splits_clean.json").read_text())
    test_domains = sorted(splits["test"])
    assert len(test_domains) == 529

    te = dh.load_split_features(test_domains, str(ROOT / "results" / "full" / "model" / "test529_pred_dump"),
                                dh.T_IDX[450], cath_map)
    keep = [te["feat_names"].index(f) for f in saved["features"]]
    assert len(keep) == 67, len(keep)
    pr = model.predict(te["X"][:, keep])
    down = dh.downstream_eval(te, pr, None, "sanity-450K-from-pkl")
    print("SANITY corrected median:", down["corrected_probe"]["median"],
          "mean:", down["corrected_probe"]["mean"], flush=True)
    print("SANITY paired gain vs pred320 median:",
          down["paired_gain_corrected_probe_minus_pred320"]["median"],
          "p:", down["paired_gain_corrected_probe_minus_pred320"]["wilcoxon_p"], flush=True)
    print("EXPECT corrected median 0.6747, mean 0.6408, gain +0.1362, p=1.95e-55", flush=True)
    ok = (down["corrected_probe"]["median"] == 0.6747
          and down["paired_gain_corrected_probe_minus_pred320"]["median"] == 0.1362)
    print("SANITY", "PASS" if ok else "FAIL", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
