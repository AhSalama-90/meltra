#!/usr/bin/env python3
"""Post-training evaluation of a Meltra checkpoint (Run 1 and later).

Three parts, all from one checkpoint (no retraining):
  (1) TEST-set evaluation (clean 529) — reuses scripts/24's evaluate():
      per-temp Spearman/MAE for the model AND the persistence baseline,
      split by regime (folded/disordered), Tm50 saturation, Sigma head.
  (2) Delta-RMSF(T): per-domain Spearman between predicted
      RMSF(T)-RMSF(320K) and replica-mean RMSF(T)-RMSF(320K), for
      T in {348, 379, 413, 450} K. Persistence is 0 here by
      construction, so any positive Meltra correlation is a win.
  (3) Meltome comparison on the unseen stratum (227; the fold-novelty
      exclusions 2kzhA00 + 3i32A02 are quarantined so they never
      enter the val/test filter): predicted Tm50 vs
      experimental Tm. PRIMARY = 50%-rise temperature of the
      domain-mean predicted RMSF(T) curve (50% measured against the
      curve's asymptotes, root-finding in [300, 470] K; flat domains
      undefined, coverage reported). SENSITIVITY = A-weighted median
      of per-residue Tm50. Spearman + Pearson with a 95% bootstrap CI.

Usage (Colab GPU, after copying the checkpoint to Drive):
  !cp /content/drive/MyDrive/meltra/all_code/55_48_posttrain_eval.py \
      /content/meltra/scripts/48_posttrain_eval.py
  !cd /content/meltra && python3 scripts/48_posttrain_eval.py \
      --checkpoint results/full/idea3_run1/checkpoint.pt \
      --out results/full/idea3_run1_posttrain_eval.json

Meltome is OFF by default (part 3 runs only with --meltome).
Run it only ONCE, on the final checkpoint, after the val/test
decision — never during val diagnostics.

Mechanical dry run (CPU, untrained weights — numbers meaningless):
  python3 scripts/48_posttrain_eval.py --random --limit-domains 2 \
      --bootstrap 100 --out /tmp/dry_eval.json
"""
import argparse
import importlib.util
import json
import pathlib
import sys
import time

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from idea3.data import load_domain  # noqa: E402
from idea3.model import Meltra  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "s24", ROOT / "scripts" / "24_train_idea3.py")
s24 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s24)
TEMPS = s24.TEMPS  # [320, 348, 379, 413, 450]

SPLITS = ROOT / "results" / "full" / "gate3_full" / "splits_clean.json"
MELTOME_MAP = ROOT / "data" / "meltome" / "mdcath_meltome_map.json"
EXCLUSIONS = ROOT / "results" / "full" / "meltome_unseen_exclusions.json"
TM_GRID = np.arange(300.0, 470.0 + 0.25, 0.25)  # K, for Tm50 root-finding


def weighted_median(values, weights):
    """Weighted median of values with non-negative weights."""
    order = np.argsort(values)
    v, w = np.asarray(values)[order], np.asarray(weights)[order]
    cw = np.cumsum(w)
    if cw[-1] <= 0:
        return None
    return float(v[np.searchsorted(cw, 0.5 * cw[-1])])


def tm50_50pct_rise(curve, device):
    """50%-rise Tm50 (K) of the domain-mean predicted RMSF(T) curve.

    curve: dict of (n,) tensors {"b","A","tm50","w"}. Returns
    (tm50_K or None, boundary_flag). None = flat domain (amplitude
    ~ 0, no rise to halve). boundary_flag = True when the crossing
    sits exactly on the 300/470 K edge (clipped, still counted).
    """
    with torch.no_grad():
        grid = torch.tensor(TM_GRID, dtype=torch.float32, device=device)
        mean_curve = Meltra.curve_rmsf(curve, grid).mean(dim=1)
        mean_curve = mean_curve.detach().cpu().numpy()
    low, high = float(mean_curve[0]), float(mean_curve[-1])
    if high - low < 1e-6:
        return None, False
    mid = 0.5 * (low + high)
    if mid <= low:
        return 300.0, True
    if mid >= high:
        return 470.0, True
    idx = int(np.searchsorted(mean_curve, mid))
    t0, t1 = TM_GRID[idx - 1], TM_GRID[idx]
    c0, c1 = mean_curve[idx - 1], mean_curve[idx]
    frac = (mid - c0) / (c1 - c0) if c1 > c0 else 0.0
    return float(t0 + frac * (t1 - t0)), False


def bootstrap_ci(x, y, n_boot=1000, seed=42):
    """95% percentile bootstrap CI for Spearman rho."""
    x, y = np.asarray(x), np.asarray(y)
    n = len(x)
    if n < 5:
        return None
    rng = np.random.default_rng(seed)
    rhos = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        r = spearmanr(x[idx], y[idx]).statistic
        if np.isfinite(r):
            rhos.append(r)
    if len(rhos) < 10:
        return None
    return [float(np.percentile(rhos, 2.5)),
            float(np.percentile(rhos, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=None,
                    help="checkpoint .pt (from scripts/24)")
    ap.add_argument("--random", action="store_true",
                    help="mechanical dry run with untrained weights")
    ap.add_argument("--out", default="results/full/posttrain_eval.json")
    ap.add_argument("--splits", default=str(SPLITS))
    ap.add_argument("--meltome-map", default=str(MELTOME_MAP))
    ap.add_argument("--exclusions", default=str(EXCLUSIONS))
    ap.add_argument("--limit-domains", type=int, default=0,
                    help="0 = all; >0 = first N test domains (dry run)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--meltome", action="store_true",
                    help="run part (3), the Meltome-227 comparison. OFF by "
                    "default: run it only ONCE, on the final checkpoint, "
                    "after the val/test decision — never during val "
                    "diagnostics, or the zero-shot comparison is burned.")
    args = ap.parse_args()

    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available())
        else args.device if args.device in ("cpu", "cuda") else "cpu")
    print(f"device: {device}", flush=True)
    t_start = time.time()

    # --- splits (scripts/43: {"train": [...], "val": [...],
    # "test": [...], "quarantined": [...], "masks": {...}}) ---
    splits = json.load(open(args.splits))
    test = sorted(splits["test"])
    if args.limit_domains == 0:
        assert len(test) == 529, f"test split is {len(test)}, expected 529"
    else:
        test = test[:args.limit_domains]
    print(f"test domains: {len(test)}", flush=True)
    split_of = {}
    for sname in ("train", "val", "test"):
        for d in splits[sname]:
            split_of[d] = sname

    # --- model ---
    if args.random:
        model = Meltra(hidden=288, n_layers=8).to(device)
        print("DRY RUN: random weights (numbers meaningless)", flush=True)
    else:
        assert args.checkpoint, "--checkpoint or --random required"
        ckpt = torch.load(args.checkpoint, map_location=device,
                          weights_only=True)
        cargs = ckpt.get("args", {})
        model = Meltra(hidden=cargs.get("hidden", 288),
                       n_layers=cargs.get("layers", 8)).to(device)
        model.load_state_dict(ckpt["state_dict"])
        print(f"loaded {args.checkpoint} "
              f"(val loss in checkpoint: "
              f"{ckpt.get('val_metrics', {}).get('model', {})})", flush=True)
    model.eval()

    # --- load test domains ---
    # Review F19 fix (2026-12-07): record n_loaded / n_failed and the
    # failed-domain list in the output JSON, and FAIL if not all 529 load.
    # The old code only printed "loaded N/529" to stdout — a single failed
    # domain would leave the eval running on 528 with only a log line.
    loaded = {}
    failed_domains = []
    for d in test:
        data = load_domain(d)
        if data is None:
            failed_domains.append(d)
            continue
        loaded[d] = data
    print(f"loaded {len(loaded)}/{len(test)} test domains "
          f"({time.time() - t_start:.0f}s)", flush=True)
    assert len(loaded) == len(test), (
        f"F19: loaded {len(loaded)}/{len(test)} test domains — "
        f"failed: {failed_domains}")
    # Snapshot the test-load counts here: `loaded` is later reused for the
    # val domains (Meltome), so len(loaded) at report time is NOT the test n.
    n_test_loaded, n_test_failed = len(loaded), len(failed_domains)

    # --- (1) test-set evaluation (scripts/24 evaluate) ---
    items = [(loaded[d], t) for d in test for t in TEMPS]
    test_metrics = s24.evaluate(model, items, device)
    print("test:", json.dumps(test_metrics), flush=True)

    # --- (2) delta-RMSF(T) ---
    delta = {}
    with torch.no_grad():
        for temp in TEMPS[1:]:
            ti = TEMPS.index(temp)
            rhos, maes, n_used = [], [], 0
            for d in test:
                data = loaded[d]
                out = model(data["seq_idx"].to(device),
                            data["R"].to(device), data["t"].to(device))
                pred = out["rmsf_at_temps"].detach().cpu().numpy()
                tgt = data["rmsf_mean"].cpu().numpy()
                dp = pred[ti] - pred[0]
                dt = tgt[ti] - tgt[0]
                if np.std(dt) == 0 or np.std(dp) == 0:
                    continue
                r = spearmanr(dp, dt).statistic
                if np.isfinite(r):
                    rhos.append(float(r))
                    maes.append(float(np.mean(np.abs(dp - dt))))
                    n_used += 1
            delta[str(temp)] = {
                "spearman_mean": round(float(np.mean(rhos)), 4) if rhos else None,
                "mae_A_mean": round(float(np.mean(maes)), 4) if maes else None,
                "frac_positive": round(float(np.mean(np.array(rhos) > 0)), 4) if rhos else None,
                "n_domains": n_used}
    print("delta_rmsf:", json.dumps(delta), flush=True)

    meltome_out = None  # stays None unless --meltome is passed
    if args.meltome:
        # --- (3) Meltome comparison (unseen 227) ---
        # NOTE (2026-12-02 fix): raw is 227, NOT 229. The 2 fold-novelty
        # exclusions (2kzhA00, 3i32A02) are in the quarantined split,
        # so they never enter the val/test filter; the exclusion set
        # is kept as a safety check but removes nothing here.
        meltome = json.load(open(args.meltome_map))["matched"]
        excl = {e["domain"] for e in
                json.load(open(args.exclusions))["excluded_domains"]}
        unseen_raw = [e for e in meltome
                      if split_of.get(e["domain"]) in ("val", "test")]
        if args.limit_domains == 0:
            assert len(unseen_raw) == 227, \
                f"unseen raw is {len(unseen_raw)}, expected 227"
        unseen = [e for e in unseen_raw if e["domain"] not in excl]
        if args.limit_domains == 0:
            assert len(unseen) == 227, \
                f"unseen is {len(unseen)}, expected 227"
        else:
            unseen = unseen[:args.limit_domains]
        print(f"meltome unseen: {len(unseen_raw)} raw -> {len(unseen)} "
              f"after exclusions {sorted(excl)}", flush=True)

        # Load the unseen val domains not already in `loaded`.
        for e in unseen:
            d = e["domain"]
            if d not in loaded:
                data = load_domain(d)
                assert data is not None, f"load_domain failed for {d}"
                loaded[d] = data

        rows, n_undef, n_bound = [], 0, 0
        with torch.no_grad():
            for e in unseen:
                data = loaded[e["domain"]]
                out = model(data["seq_idx"].to(device),
                            data["R"].to(device), data["t"].to(device))
                curve = {k: v.detach() for k, v in out["curve"].items()}
                tm50_k, boundary = tm50_50pct_rise(curve, device)
                if tm50_k is None:
                    n_undef += 1
                    continue
                n_bound += int(boundary)
                tm50_c = tm50_k - 273.15
                sens = weighted_median(
                    curve["tm50"].cpu().numpy(), curve["A"].cpu().numpy())
                rows.append({"domain": e["domain"], "tm_exp_C": e["tm_exp"],
                             "tm50_50pct_C": tm50_c,
                             "tm50_weighted_median_C": sens})
        pred = np.array([r["tm50_50pct_C"] for r in rows])
        pred_s = np.array([r["tm50_weighted_median_C"] for r in rows
                           if r["tm50_weighted_median_C"] is not None])
        exp = np.array([r["tm_exp_C"] for r in rows])
        exp_s = np.array([r["tm_exp_C"] for r in rows
                          if r["tm50_weighted_median_C"] is not None])
        meltome_out = {
            "n_unseen": len(unseen), "n_defined": len(rows),
            "n_undefined_flat": n_undef, "n_boundary_clipped": n_bound,
            "coverage": round(len(rows) / max(len(unseen), 1), 4),
            "primary_50pct_rise": {
                "spearman": round(float(spearmanr(pred, exp).statistic), 4),
                "pearson": round(float(pearsonr(pred, exp).statistic), 4),
                "ci95_spearman": bootstrap_ci(pred, exp, args.bootstrap,
                                              args.seed)},
            "sensitivity_weighted_median": {
                "spearman": round(float(spearmanr(pred_s, exp_s).statistic), 4),
                "pearson": round(float(pearsonr(pred_s, exp_s).statistic), 4),
                "ci95_spearman": bootstrap_ci(pred_s, exp_s, args.bootstrap,
                                              args.seed)},
        }
        print("meltome:", json.dumps(meltome_out), flush=True)

    report = {"checkpoint": args.checkpoint, "random_weights": args.random,
              "n_test_domains": len(test),
              "n_loaded": n_test_loaded, "n_failed": n_test_failed,
              "failed_domains": failed_domains,
              "test": test_metrics, "delta_rmsf": delta,
              "meltome": meltome_out,
              "elapsed_s": round(time.time() - t_start, 1)}
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {out_path} ({time.time() - t_start:.0f}s total)",
          flush=True)


if __name__ == "__main__":
    main()
