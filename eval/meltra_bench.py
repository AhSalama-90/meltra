"""meltra-bench — entry-point CLI.

Reproduces the paper's headline numbers from the PACKAGED files only
(no access to the project tree, no re-training, no GPU; CPU-only).

Usage (from the meltra-bench/ directory):
    python eval/meltra_bench.py [--quick]

What it does:
  1. Meltra test-529 (n=529): recomputes the per-temperature mean Spearman and
     the overall mean from benchmark/predictions/meltra/test529_pred_dump/ against
     benchmark/ground_truth/test529_rmsf/ (replica-mean true RMSF). Cross-checks the
     per-temp means against benchmark/predictions/meltra/test_eval.json and the
     overall mean against the mean of its stored per-temp means (0.6543).
  2. FlexPert-3D Q1 (union 196): recomputes per-protein Spearman/Pearson/MAE
     from benchmark/predictions/flexpert/flexpert3d_q1_all.txt (nm) against
     benchmark/ground_truth/flexpert_q1_rmsf_tsv/ (replica-mean R1/R2/R3), following the
     Door 1 Q1 protocol (clip negatives to 0, nm -> A x10 AT SCORING ONLY;
     length mismatch -> skip + log). Cross-checks against
     benchmark/predictions/flexpert/flexpert3d_q1_results.json (Spearman mean 0.7644).
  3. Reports the remaining headline numbers from the packaged JSONs
     (ATLAS, BackFlip-2/DynaProt Q1, aSAMt compare49, headroom, TEST H),
     each with its source file, so the full headline table is reproducible
     from this package alone.

Dependencies: numpy, scipy (same as the project venv). No torch needed
(this CLI scores saved predictions; it does not run the model).
"""
import argparse
import csv
import json
import pathlib
import sys

import numpy as np
from scipy.stats import pearsonr, spearmanr

BENCH = pathlib.Path(__file__).resolve().parent.parent
TEMPS = [320, 348, 379, 413, 450]

PASS = "PASS"
FAIL = "FAIL"


def check(label, got, want, tol=1e-3):
    ok = abs(got - want) <= tol
    print(f"  [{PASS if ok else FAIL}] {label}: got {got:.4f}, want {want:.4f} "
          f"(tol {tol})")
    return ok


def meltra_test529():
    """Full recompute of Meltra test-529 mean Spearman from raw files."""
    print("== 1. Meltra test-529 (n=529) ==")
    pred_dir = BENCH / "benchmark/predictions/meltra/test529_pred_dump"
    gt_dir = BENCH / "benchmark/ground_truth/test529_rmsf"
    splits = json.loads((BENCH / "benchmark/splits/splits_clean.json").read_text())
    test = splits["test"]
    per_temp_rhos = {t: [] for t in TEMPS}
    n_zero_var = 0
    n_scored = 0
    for d in test:
        p = np.load(pred_dir / f"{d}.npz")
        t = np.load(gt_dir / f"{d}_RMSF_allT.npz")
        pred_temps = [int(x) for x in p["temps"]]
        true_temps = [int(x) for x in t["temps"]]
        assert pred_temps == true_temps, f"{d}: temp mismatch {pred_temps} vs {true_temps}"
        pred = p["rmsf_at_temps"]          # (5 temps, n_res)
        # true rmsf is (temps, replicas, n_res): replica-mean is axis 1.
        # (axis 0 is temps — averaging over it flattens the temperature
        #  trend and is WRONG; verified by diagnosis: axis=1 reproduces
        #  the stored per-temp means, axis=0 does not.)
        true = t["rmsf"].mean(axis=1)      # replica-mean (5 temps, n_res)
        assert pred.shape == true.shape, f"{d}: shape {pred.shape} vs {true.shape}"
        for i, temp in enumerate(pred_temps):
            x, y = pred[i], true[i]
            if np.std(x) == 0 or np.std(y) == 0:
                n_zero_var += 1
                continue
            per_temp_rhos[temp].append(float(spearmanr(x, y).statistic))
        n_scored += 1
    per_temp_mean = {t: float(np.mean(v)) for t, v in per_temp_rhos.items()}
    overall = float(np.mean([per_temp_mean[t] for t in TEMPS]))
    print(f"  scored {n_scored}/{len(test)} domains, {n_zero_var} zero-variance (temp,domain) skipped")
    for t in TEMPS:
        print(f"  {t}K mean Spearman: {per_temp_mean[t]:.4f} (n={len(per_temp_rhos[t])})")
    print(f"  overall mean Spearman: {overall:.4f}")
    # cross-check against the stored eval JSON (per-temp means + their mean)
    stored = json.loads((BENCH / "benchmark/predictions/meltra/test_eval.json").read_text())
    ok = True
    stored_overall = float(np.mean(
        [stored["test"]["model"][str(t)]["spearman"] for t in TEMPS]))
    for t in TEMPS:
        ok &= check(f"{t}K mean vs test_eval.json",
                    per_temp_mean[t], stored["test"]["model"][str(t)]["spearman"])
    ok &= check("overall mean vs mean of stored per-temp means",
                overall, stored_overall)
    f18 = json.loads((BENCH / "benchmark/predictions/meltra/test529_eval_f18.json").read_text())
    for t in TEMPS:
        # F18 uses the fixed _agg format (spearman_mean), test_eval.json the old one.
        ok &= check(f"{t}K mean vs test529_eval_f18.json",
                    per_temp_mean[t], f18["test"]["model"][str(t)]["spearman_mean"])
    return ok


def flexpert_q1():
    """Full recompute of FlexPert-3D Q1 (union 196) from raw files."""
    print("== 2. FlexPert-3D Q1 (union 196) ==")
    txt = BENCH / "benchmark/predictions/flexpert/flexpert3d_q1_all.txt"
    tsv_dir = BENCH / "benchmark/ground_truth/flexpert_q1_rmsf_tsv"
    lines = txt.read_text().splitlines()
    pred_nm = {}
    for i in range(0, len(lines), 2):
        pred_nm[lines[i][1:].strip()] = np.array(
            [float(x) for x in lines[i + 1].split(", ")], dtype=np.float64)
    n_neg = sum(int((v < 0).sum()) for v in pred_nm.values())
    print(f"  predictions: {len(pred_nm)} proteins, "
          f"{sum(len(v) for v in pred_nm.values())} values, "
          f"{n_neg} negatives clipped to 0")
    sps, pes, maes = [], [], []
    skipped = []
    for d in sorted(pred_nm):
        pred = np.clip(pred_nm[d], 0.0, None) * 10.0  # nm -> A, scoring only
        rows = list(csv.DictReader(open(tsv_dir / f"{d}_RMSF.tsv"), delimiter="\t"))
        true = np.array([np.mean([float(r["RMSF_R1"]), float(r["RMSF_R2"]),
                                  float(r["RMSF_R3"])]) for r in rows])
        if len(pred) != len(true):
            skipped.append(d)
            continue
        sps.append(float(spearmanr(pred, true).statistic))
        pes.append(float(pearsonr(pred, true).statistic))
        maes.append(float(np.mean(np.abs(pred - true))))
    print(f"  scored {len(sps)}/196, skipped (length mismatch): {skipped}")
    sp_mean, pe_mean, mae_mean = float(np.mean(sps)), float(np.mean(pes)), float(np.mean(maes))
    sp_med, pe_med, mae_med = float(np.median(sps)), float(np.median(pes)), float(np.median(maes))
    print(f"  Spearman mean {sp_mean:.4f} / median {sp_med:.4f}")
    print(f"  Pearson  mean {pe_mean:.4f} / median {pe_med:.4f}")
    print(f"  MAE mean {mae_mean:.4f} A / median {mae_med:.4f} A")
    stored = json.loads((BENCH / "benchmark/predictions/flexpert/flexpert3d_q1_results.json").read_text())
    u = stored["subsets"]["union196"]
    ok = True
    ok &= check("Spearman mean vs flexpert3d_q1_results.json",
                sp_mean, u["spearman"]["mean"])
    ok &= check("Spearman median vs flexpert3d_q1_results.json",
                sp_med, u["spearman"]["median"])
    ok &= check("Pearson mean vs flexpert3d_q1_results.json",
                pe_mean, u["pearson"]["mean"])
    ok &= check("MAE mean vs flexpert3d_q1_results.json",
                mae_mean, u["mae"]["mean"])
    return ok


def headline_table():
    """Remaining headline numbers, read from the packaged JSONs (with sources)."""
    print("== 3. Headline table (from packaged JSONs) ==")

    def load(rel):
        return json.loads((BENCH / rel).read_text())

    atlas = load("benchmark/predictions/meltra/atlas_eval.json")
    f, o = atlas["full"], atlas["strict_ood_866"]
    print(f"  ATLAS full n=1938: Spearman {f['spearman300_mean']:.4f}/"
          f"{f['spearman300_median']:.4f}, Pearson "
          f"{f['pearson300_mean']:.4f}/{f['pearson300_median']:.4f}, "
          f"MAE {f['mae300_A_mean']:.4f}/{f['mae300_A_median']:.4f} A "
          f"[benchmark/predictions/meltra/atlas_eval.json]")
    print(f"  ATLAS Strict OOD n=866: Spearman {o['spearman300_mean']:.4f}/"
          f"{o['spearman300_median']:.4f}, Pearson "
          f"{o['pearson300_mean']:.4f}/{o['pearson300_median']:.4f}, "
          f"MAE {o['mae300_A_mean']:.4f}/{o['mae300_A_median']:.4f} A "
          f"[benchmark/predictions/meltra/atlas_eval.json]")

    for name, key in (("BackFlip-2", "backflip"), ("DynaProt", "dynaprot")):
        res = load(f"benchmark/predictions/{key}/{key}_q1_results.json")
        c = res["dynamode82"]
        mk = "backflip" if key == "backflip" else "dynaprot"
        print(f"  {name} Q1 clean 82: Pearson {c['pearson300'][mk + '_mean']:.4f}, "
              f"Spearman {c['spearman300'][mk + '_mean']:.4f}, "
              f"MAE {c['mae300_A'][mk + '_mean']:.4f} A "
              f"[benchmark/predictions/{key}/{key}_q1_results.json]")

    c49 = load("benchmark/predictions/asamt/compare49.json")
    print(f"  aSAMt vs Meltra (n=49, 300K): Spearman aSAMt "
          f"{c49['asamt']['spearman300']['mean']:.4f} vs Meltra "
          f"{c49['meltra']['spearman300']['mean']:.4f} "
          f"(p={c49['paired_meltra_vs_asamt']['spearman300']['wilcoxon_p']:.2e}); "
          f"MAE Meltra {c49['meltra']['mae300_A']['mean']:.4f} vs aSAMt "
          f"{c49['asamt']['mae300_A']['mean']:.4f} A "
          f"(p={c49['paired_meltra_vs_asamt']['mae300_A']['wilcoxon_p']:.2e}) "
          f"[benchmark/predictions/asamt/compare49.json]")

    hr = load("benchmark/predictions/headroom/headroom_379_413_450.json")
    meds = {t: hr["per_temperature"][t]["true_headroom_primary_ceil_minus_oracle"]["median"]
            for t in ("379", "413", "450")}
    print(f"  True headroom (test-529 medians): 379K {meds['379']:.4f}, "
          f"413K {meds['413']:.4f}, 450K {meds['450']:.4f} "
          f"[benchmark/predictions/headroom/headroom_379_413_450.json]")
    th = load("benchmark/predictions/test_h/test_h_consolidated_verdict.json")
    p1 = th["pooled_auroc_logit_fixed_effect"]["P1_-abs_dRMSF"]
    print(f"  TEST H pooled AUROC {p1['pooled_auroc']:.4f} "
          f"[{p1['ci_95'][0]:.4f}, {p1['ci_95'][1]:.4f}], p={p1['p']:.2e}, "
          f"range {th['P1_auroc_range'][0]:.4f}-{th['P1_auroc_range'][1]:.4f} "
          f"[benchmark/predictions/test_h/test_h_consolidated_verdict.json]")


def main():
    ap = argparse.ArgumentParser(description="meltra-bench headline reproduction")
    ap.add_argument("--quick", action="store_true",
                    help="skip the full Meltra test-529 recompute (still checks FlexPert + table)")
    args = ap.parse_args()
    print("meltra-bench — headline reproduction (packaged files only)")
    print(f"package: {BENCH}")
    ok = True
    if not args.quick:
        ok &= meltra_test529()
    else:
        print("== 1. Meltra test-529: SKIPPED (--quick) ==")
    ok &= flexpert_q1()
    headline_table()
    print()
    print("VERDICT:", "ALL CHECKS PASS" if ok else "FAILURES ABOVE — see [FAIL] lines")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
