"""Door 1 — FlexPert-3D Q1 scoring (unified split, 196 proteins, 300K RMSF).

Scores the FlexPert-3D Kaggle run (flexpert3d_q1.tar.gz, MD5 verified) against
ATLAS replica-mean RMSF @300K, following the Door 1 Q1 protocol exactly as
backflip_run.py did for BackFlip-2:
  - ground truth = replica-mean of RMSF_R1/R2/R3 from the ATLAS RMSF TSVs
    (here: the Q1 bundle's rmsf_tsv/, validated against Meltra's true_median_A
    from results/full/model/atlas_eval.jsonl, max |diff| reported)
  - predictions in nm -> clip negatives to 0 -> x10 to Angstrom AT SCORING ONLY
    (raw flexpert3d_q1_all.txt is never edited)
  - length mismatch (pred len != TSV rows) -> skip + log (same rule as BackFlip-2)
  - per-protein Spearman, Pearson, MAE; mean AND median; bootstrap 95% CI
    (10,000 resamples, seed 20261206, same as the BackFlip-2/DynaProt Q1 reports)
  - paired Wilcoxon signed-rank vs Meltra on the same proteins (Meltra rows from
    results/full/unified_split/meltra_rows_*.csv, merged, deduped)
Outputs (results/full/door1/flexpert3d_q1/):
  flexpert3d_rows_union196.csv, flexpert3d_q1_results.json, flexpert3d_q1_scoring.log
"""
import os
import csv
import json
import pathlib

import numpy as np
from scipy.stats import pearsonr, spearmanr, wilcoxon

ROOT = pathlib.Path(os.environ.get("MELTRA_BENCH_ROOT", pathlib.Path(__file__).resolve().parents[1]))
DOOR1 = ROOT / "results/full/door1"
OUT = DOOR1 / "flexpert3d_q1"
BUNDLE_TSV = pathlib.Path("/tmp/fx_bundle/rmsf_tsv")  # extracted flexpert_q1_bundle.zip
SEED = 20261206
rng = np.random.default_rng(SEED)

log = open(OUT / "flexpert3d_q1_scoring.log", "w")

# ---------- load FlexPert predictions (nm) ----------
pred_nm = {}
lines = (OUT / "flexpert3d_q1_all.txt").read_text().splitlines()
for i in range(0, len(lines), 2):
    name = lines[i][1:].strip()
    vals = [float(x) for x in lines[i + 1].split(", ")]
    pred_nm[name] = np.array(vals, dtype=np.float64)
print(f"FlexPert predictions loaded: {len(pred_nm)} proteins", flush=True)
log.write(f"flexpert predictions: {len(pred_nm)} proteins\n")

# clip negatives to 0, then nm -> Angstrom
n_neg = 0
pred_A = {}
for d, v in pred_nm.items():
    n_neg += int((v < 0).sum())
    pred_A[d] = np.clip(v, 0.0, None) * 10.0
print(f"negative values clipped to 0: {n_neg} (of {sum(len(v) for v in pred_nm.values())})", flush=True)
log.write(f"negative values clipped to 0 before scoring: {n_neg}\n")

# ---------- Meltra true_median_A for ground-truth validation ----------
meltra_true = {}
for line in open(ROOT / "results/full/model/atlas_eval.jsonl"):
    r = json.loads(line)
    meltra_true[r["domain"]] = r

# ---------- score each protein ----------
def true_rmsf(domain):
    rows = list(csv.DictReader(open(BUNDLE_TSV / f"{domain}_RMSF.tsv"), delimiter="\t"))
    rmsf = np.array([np.mean([float(r["RMSF_R1"]), float(r["RMSF_R2"]), float(r["RMSF_R3"])])
                     for r in rows])
    return rows, rmsf

rows_out = []
max_med_diff = 0.0
skipped = []
for d in sorted(pred_nm):
    rows_tsv, rmsf_true = true_rmsf(d)
    med_diff = abs(float(np.median(rmsf_true)) - meltra_true[d]["true_median_A"])
    max_med_diff = max(max_med_diff, med_diff)
    if len(pred_A[d]) != len(rows_tsv):
        print(f"  WARNING {d}: length mismatch pred({len(pred_A[d])}) vs tsv rows({len(rows_tsv)}) — scoring skipped", flush=True)
        log.write(f"{d} LENGTH_MISMATCH pred_len={len(pred_A[d])} tsv_rows={len(rows_tsv)}\n")
        skipped.append(d)
        continue
    sp = float(spearmanr(pred_A[d], rmsf_true).statistic)
    pe = float(pearsonr(pred_A[d], rmsf_true).statistic)
    mae = float(np.mean(np.abs(pred_A[d] - rmsf_true)))
    rows_out.append({"domain": d, "n_residues": len(pred_A[d]),
                     "spearman300": sp, "pearson300": pe, "mae300_A": mae})
    log.write(f"{d} n={len(pred_A[d])} spearman={sp:.4f} pearson={pe:.4f} mae={mae:.4f} med_diff={med_diff:.2e}\n")

print(f"DONE n_scored={len(rows_out)}/{len(pred_nm)} skipped={len(skipped)} "
      f"max|true_median diff vs Meltra|={max_med_diff:.2e}", flush=True)
log.write(f"DONE n_scored={len(rows_out)} skipped={skipped} max_med_diff={max_med_diff:.2e}\n")
log.close()

with open(OUT / "flexpert3d_rows_union196.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["domain", "n_residues", "spearman300", "pearson300", "mae300_A"])
    w.writeheader()
    w.writerows(rows_out)

# ---------- aggregation (mean/median + bootstrap 95% CI, 10k resamples, seed 20261206) ----------
def agg(vals):
    v = np.array(vals, dtype=np.float64)
    bmean = np.array([float(np.mean(rng.choice(v, size=len(v), replace=True))) for _ in range(10000)])
    bmed = np.array([float(np.median(rng.choice(v, size=len(v), replace=True))) for _ in range(10000)])
    return {
        "n": int(len(v)),
        "mean": float(v.mean()),
        "mean_ci95": [float(np.percentile(bmean, 2.5)), float(np.percentile(bmean, 97.5))],
        "median": float(np.median(v)),
        "median_ci95": [float(np.percentile(bmed, 2.5)), float(np.percentile(bmed, 97.5))],
    }

# ---------- subsets ----------
ids82 = [l.strip() for l in open(ROOT / "results/full/unified_split/ids_dynamode82.txt") if l.strip()]
ids139 = [l.strip() for l in open(ROOT / "results/full/unified_split/ids_flexpert139_backflip2_table1.txt") if l.strip()]
by_domain = {r["domain"]: r for r in rows_out}

def subset(ids, label):
    sel = [by_domain[d] for d in ids if d in by_domain]
    missing = [d for d in ids if d not in by_domain]
    print(f"{label}: n={len(sel)} (missing from scored: {missing})", flush=True)
    return {
        "label": label,
        "n": len(sel),
        "missing": missing,
        "spearman": agg([r["spearman300"] for r in sel]),
        "pearson": agg([r["pearson300"] for r in sel]),
        "mae": agg([r["mae300_A"] for r in sel]),
    }

results = {
    "model": "FlexPert-3D (Kouba et al., ICLR 2025)",
    "tarball_md5": "80aedde3a5cca831a57b595861d0a338",
    "units": "predictions nm -> clipped negatives to 0 -> x10 to Angstrom at scoring only",
    "negative_values_clipped": int(n_neg),
    "ground_truth": "ATLAS replica-mean RMSF @300K (bundle rmsf_tsv/, validated vs Meltra true_median_A)",
    "max_true_median_diff_vs_meltra": float(max_med_diff),
    "skipped_length_mismatch": skipped,
    "bootstrap": "10,000 resamples, seed 20261206, percentile CI",
    "subsets": {
        "union196": subset(sorted(pred_nm), "union196 (all scored)"),
        "clean82": subset(ids82, "clean82 (DynaMode 82)"),
        "flexpert139": subset(ids139, "flexpert139 (FlexPert published test set; 5vz0_A excluded)"),
    },
}

# ---------- paired comparison vs Meltra (same proteins) ----------
meltra_rows = {}
for fn in ["meltra_rows_flexpert139_backflip2_table1.csv", "meltra_rows_dynamode82.csv"]:
    with open(ROOT / "results/full/unified_split" / fn) as f:
        for r in csv.DictReader(f):
            meltra_rows[r["domain"]] = r  # dedup the 24 overlap (identical values)

def paired(subset_ids, label):
    sel = [d for d in subset_ids if d in by_domain and d in meltra_rows]
    out = {"label": label, "n": len(sel)}
    for metric in ["spearman300", "pearson300", "mae300_A"]:
        fx = np.array([by_domain[d][metric] for d in sel])
        me = np.array([float(meltra_rows[d][metric]) for d in sel])
        diff = fx - me
        # Wilcoxon: for MAE, lower is better, so test (me - fx) so positive = FlexPert better
        w = wilcoxon(me - fx) if metric == "mae300_A" else wilcoxon(fx - me)
        if metric == "mae300_A":
            wins = int((fx < me).sum())  # FlexPert wins = lower MAE
        else:
            wins = int((fx > me).sum())
        out[metric] = {
            "flexpert_mean": float(fx.mean()), "flexpert_median": float(np.median(fx)),
            "meltra_mean": float(me.mean()), "meltra_median": float(np.median(me)),
            "mean_diff_fx_minus_me": float(diff.mean()),
            "median_diff_fx_minus_me": float(np.median(diff)),
            "wins_flexpert": wins, "n": len(sel),
            "wilcoxon_p": float(w.pvalue),
        }
    return out

results["paired_vs_meltra"] = {
    "union196": paired(sorted(pred_nm), "union196"),
    "clean82": paired(ids82, "clean82"),
    "flexpert139": paired(ids139, "flexpert139"),
}

with open(OUT / "flexpert3d_q1_results.json", "w") as f:
    json.dump(results, f, indent=2)

print(json.dumps({k: v for k, v in results["subsets"].items()}, indent=2)[:0], flush=True)
for k, s in results["subsets"].items():
    print(f"{k}: n={s['n']} spearman mean {s['spearman']['mean']:.4f} [{s['spearman']['mean_ci95'][0]:.4f},{s['spearman']['mean_ci95'][1]:.4f}] "
          f"median {s['spearman']['median']:.4f} | pearson mean {s['pearson']['mean']:.4f} [{s['pearson']['mean_ci95'][0]:.4f},{s['pearson']['mean_ci95'][1]:.4f}] "
          f"median {s['pearson']['median']:.4f} | MAE mean {s['mae']['mean']:.4f} [{s['mae']['mean_ci95'][0]:.4f},{s['mae']['mean_ci95'][1]:.4f}] "
          f"median {s['mae']['median']:.4f}", flush=True)
for k, p in results["paired_vs_meltra"].items():
    print(f"paired {k}: spearman wins {p['spearman300']['wins_flexpert']}/{p['n']} p={p['spearman300']['wilcoxon_p']:.3g} | "
          f"pearson wins {p['pearson300']['wins_flexpert']}/{p['n']} p={p['pearson300']['wilcoxon_p']:.3g} | "
          f"MAE wins {p['mae300_A']['wins_flexpert']}/{p['n']} p={p['mae300_A']['wilcoxon_p']:.3g}", flush=True)
