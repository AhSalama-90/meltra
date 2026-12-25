#!/usr/bin/env python3
"""PocketMiner enrichment analysis (script 84).

Reads script-83 prediction dumps + PocketMiner label dicts (restricted
unpickler only) and tests whether Meltra's per-residue thermal signal
is enriched in labelled cryptic-pocket residues.

Labels: 1 = cryptic-pocket residue, 0 = confirmed negative,
2 = unclassifiable/excluded (DROPPED, never treated as negative).
KEY DESIGN FACT (verified from the label files): NO protein carries
both 1s and 0s — pocket proteins contribute only 1s (+2s), rigid /
MOAD-negative proteins only 0s (+2s). Per-protein AUROC is therefore
impossible; the analysis is pooled with WITHIN-PROTEIN percentile
ranks (primary — removes protein-level baseline-flexibility
differences) plus raw pooled scores (secondary).

Scores per residue (RMSF in A natively):
  dRMSF   = RMSF(450K) - RMSF(320K)            (primary ranker)
  rmsf450, rmsf320
  aniso320, aniso450 = lam_max/lam_min of predicted Sigma(T)
  dAniso  = aniso450 - aniso320

Stats per score: pooled AUROC (Mann-Whitney U, two-sided p) with
95% CIs from (a) stratified residue bootstrap (2000 reps) and
(b) cluster bootstrap over proteins (2000 reps, primary CI);
top-decile odds ratio (within-protein deciles + pooled-raw deciles)
with Woolf logit CI; per-pocket percentile summaries; test/val splits.

Overlap check: PocketMiner (PDB, chain) vs mdCATH domains
(test-529 + all 5,398) and vs ATLAS 1,938 chains (folder names).

Outputs: pocketminer_enrichment.json + pocketminer_enrichment_report.md
in results/full/pocketminer/. No model code is run here.
"""
import json
import os
import pathlib
import sys

import numpy as np
from scipy import stats

ROOT = pathlib.Path(__file__).resolve().parents[1]
PM = ROOT / "results" / "full" / "pocketminer"
REPO = PM / "pocketminer_repo" / "data" / "pm-dataset"
sys.path.insert(0, str(PM))
from inspect_labels import restricted_load_npy  # noqa: E402

PRED = PM / "pred"
TEMPS = (320, 348, 379, 413, 450)
N_BOOT = 2000
RNG = np.random.default_rng(20261205)


def _rank_average(a):
    a = np.asarray(a, dtype=np.float64)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(a.shape[0], dtype=np.float64)
    ranks[order] = np.arange(1, a.shape[0] + 1)
    _, inv, counts = np.unique(a, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    return (sums / counts)[inv]


def _auroc(pos, neg):
    """AUROC = P(pos > neg) + 0.5 P(tie), via rank sums (fast).

    Exact Mann-Whitney U identity: U = R_pos - n1(n1+1)/2 where R_pos
    is the rank sum of positives in the pooled sample. p-value is
    computed once (not in the bootstrap) by scipy in analyse().
    """
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    n1 = len(pos)
    ranks = stats.rankdata(np.concatenate([pos, neg]))
    r_pos = ranks[:n1].sum()
    u = r_pos - n1 * (n1 + 1) / 2.0
    return float(u / (n1 * len(neg)))


def _boot_ci(values_pos, values_neg, kind="residue", groups_pos=None,
             groups_neg=None, n_boot=N_BOOT, rng=RNG):
    """Percentile bootstrap CI for AUROC. kind=residue (stratified) or
    cluster (resample protein groups with replacement)."""
    aucs = []
    n1, n0 = len(values_pos), len(values_neg)
    if kind == "residue":
        for _ in range(n_boot):
            ip = rng.integers(0, n1, n1)
            i0 = rng.integers(0, n0, n0)
            aucs.append(_auroc(values_pos[ip], values_neg[i0]))
    else:
        gp = np.unique(groups_pos)
        g0 = np.unique(groups_neg)
        pos_by_g = {g: values_pos[groups_pos == g] for g in gp}
        neg_by_g = {g: values_neg[groups_neg == g] for g in g0}
        for _ in range(n_boot):
            sp = np.concatenate([pos_by_g[g] for g in
                                 rng.choice(gp, size=len(gp), replace=True)])
            sn = np.concatenate([neg_by_g[g] for g in
                                 rng.choice(g0, size=len(g0), replace=True)])
            aucs.append(_auroc(sp, sn))
    aucs = np.array(aucs)
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def _or_ci(a, b, c, d):
    """Odds ratio (a/b)/(c/d) with Woolf logit 95% CI. Haldane-Anscombe
    0.5 correction if any cell is zero."""
    a, b, c, d = float(a), float(b), float(c), float(d)
    if min(a, b, c, d) == 0:
        a, b, c, d = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    lor = np.log((a * d) / (b * c))
    se = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    return float(np.exp(lor)), float(np.exp(lor - 1.96 * se)), \
        float(np.exp(lor + 1.96 * se))


def _aniso(cov_ut):
    """lam_max/lam_min per residue from packed upper-tri Sigma (n,6),
    triu order xx,xy,xz,yy,yz,zz. Returns (n,) ratio."""
    xx, xy, xz, yy, yz, zz = (cov_ut[:, i] for i in range(6))
    cov = np.stack([
        np.stack([xx, xy, xz], axis=-1),
        np.stack([xy, yy, yz], axis=-1),
        np.stack([xz, yz, zz], axis=-1)], axis=-2)
    w = np.linalg.eigvalsh(cov)  # (n,3) ascending
    return w[:, 2] / np.maximum(w[:, 0], 1e-12)


def main():
    # ---------- load labels + predictions, align by position ----------
    labels, split_of = {}, {}
    for split in ("test", "val"):
        d = restricted_load_npy(REPO / f"{split}_label_dictionary.npy").item()
        for k, v in d.items():
            labels[k] = np.asarray(v)
            split_of[k] = split
    rows = []  # per-residue records
    per_protein = {}
    excluded = []
    for key in sorted(labels):
        z = np.load(PRED / f"{key}.npz")
        lab = labels[key]
        n_model = int(z["n"])
        n_all = int(z["n_res_all"])
        if n_all != len(lab):
            excluded.append({"key": key, "reason": "label length "
                             f"{len(lab)} != ATOM residues {n_all}",
                             "split": split_of[key]})
            continue
        # model residues == resids_all rows (n_skipped==0) except when
        # a residue lacks backbone; align by resids_all position.
        res_all = [tuple(r) for r in z["resids_all"].astype(str)]
        res_mod = [tuple(r) for r in z["resids_model"].astype(str)]
        mod_idx = [res_all.index(r) for r in res_mod]
        rmsf = z["rmsf_at_temps"].astype(np.float64)  # (5,n) A
        cov = z["cov_pooled_ut"].astype(np.float64)   # (5,n,6) nm^2
        lab_m = lab[np.array(mod_idx)]
        scores = {
            "dRMSF": rmsf[4] - rmsf[0],
            "rmsf450": rmsf[4],
            "rmsf320": rmsf[0],
            "aniso320": _aniso(cov[0]),
            "aniso450": _aniso(cov[4]),
        }
        scores["dAniso"] = scores["aniso450"] - scores["aniso320"]
        per_protein[key] = {
            "split": split_of[key], "pdb": str(z["pdb_id"]),
            "chain": str(z["chain"]), "n": n_model,
            "n_pos": int((lab_m == 1).sum()),
            "n_neg": int((lab_m == 0).sum()),
            "n_excl": int((lab_m == 2).sum()),
            "scores": scores, "lab": lab_m,
        }
        for j in range(n_model):
            if lab_m[j] == 2:
                continue
            rows.append({"key": key, "split": split_of[key],
                         "label": int(lab_m[j]),
                         **{s: float(scores[s][j]) for s in scores}})
    print(f"proteins used: {len(per_protein)}; excluded: {excluded}",
          flush=True)
    n_pos = sum(1 for r in rows if r["label"] == 1)
    n_neg = sum(1 for r in rows if r["label"] == 0)
    print(f"residues: pos {n_pos}, neg {n_neg}", flush=True)

    # ---------- within-protein percentile ranks ----------
    for key, pp in per_protein.items():
        for s in pp["scores"]:
            rk = _rank_average(pp["scores"][s])
            pp.setdefault("pct", {})[s] = rk / len(rk)  # (0,1]
    for r in rows:
        pp = per_protein[r["key"]]
        # index of this residue within its protein's modelled residues:
        # rows were appended in residue order per protein, so recover
        # position by counting; simpler: rebuild below.
        pass
    # rebuild rows with percentiles (position tracking)
    rows = []
    for key in sorted(per_protein):
        pp = per_protein[key]
        for j in range(pp["n"]):
            if pp["lab"][j] == 2:
                continue
            rows.append({"key": key, "split": pp["split"],
                         "label": int(pp["lab"][j]),
                         **{s: float(pp["scores"][s][j]) for s in pp["scores"]},
                         **{s + "_pct": float(pp["pct"][s][j])
                            for s in pp["scores"]}})

    # ---------- pooled tests per score ----------
    def analyse(score_field, scope="all"):
        sub = [r for r in rows if scope == "all" or r["split"] == scope]
        pos = np.array([r[score_field] for r in sub if r["label"] == 1])
        neg = np.array([r[score_field] for r in sub if r["label"] == 0])
        gp = np.array([r["key"] for r in sub if r["label"] == 1])
        g0 = np.array([r["key"] for r in sub if r["label"] == 0])
        auc = _auroc(pos, neg)
        # U and two-sided p once, via scipy (not in the bootstrap loop)
        _u, p = stats.mannwhitneyu(pos, neg, alternative="two-sided",
                                   method="asymptotic")
        u = float(_u)
        lo_r, hi_r = _boot_ci(pos, neg, kind="residue")
        lo_c, hi_c = _boot_ci(pos, neg, kind="cluster",
                              groups_pos=gp, groups_neg=g0)
        # top-decile OR on this field
        thr = np.percentile(np.concatenate([pos, neg]), 90)
        a = int((pos >= thr).sum()); b = int((pos < thr).sum())
        c = int((neg >= thr).sum()); d = int((neg < thr).sum())
        orr, or_lo, or_hi = _or_ci(a, b, c, d)
        return {"n_pos": len(pos), "n_neg": len(neg), "auroc": auc,
                "U": u, "p_mwu": p, "ci_residue": [lo_r, hi_r],
                "ci_cluster": [lo_c, hi_c],
                "top_decile": {"threshold": float(thr),
                               "pos_in": a, "pos_out": b,
                               "neg_in": c, "neg_out": d,
                               "or": orr, "ci": [or_lo, or_hi]}}

    results = {"n_proteins_used": len(per_protein),
               "n_proteins_excluded": len(excluded), "excluded": excluded,
               "n_pos_residues": n_pos, "n_neg_residues": n_neg,
               "n_pocket_proteins": sum(1 for pp in per_protein.values()
                                        if pp["n_pos"] > 0),
               "n_negative_proteins": sum(1 for pp in per_protein.values()
                                          if pp["n_neg"] > 0),
               "scores": {}}
    for s in ["dRMSF", "rmsf450", "rmsf320", "aniso320", "aniso450",
              "dAniso"]:
        results["scores"][s] = {
            "raw_pooled": analyse(s, "all"),
            "pct_pooled": analyse(s + "_pct", "all"),
            "pct_test": analyse(s + "_pct", "test"),
            "pct_val": analyse(s + "_pct", "val"),
        }
        r = results["scores"][s]["pct_pooled"]
        print(f"{s:9s} pct AUROC {r['auroc']:.4f} "
              f"clusterCI [{r['ci_cluster'][0]:.3f},{r['ci_cluster'][1]:.3f}] "
              f"p={r['p_mwu']:.3g} topDecOR {r['top_decile']['or']:.2f}",
              flush=True)

    # ---------- within-protein top-decile enrichment (primary OR) ----------
    # For each score: pocket residues in their protein's top decile vs
    # negative residues in their protein's top decile.
    or_rows = {}
    for s in ["dRMSF", "rmsf450", "rmsf320", "aniso320", "aniso450",
              "dAniso"]:
        a = sum(int((pp["pct"][s][pp["lab"] == 1] > 0.9).sum())
                for pp in per_protein.values() if pp["n_pos"] > 0)
        b = sum(int((pp["pct"][s][pp["lab"] == 1] <= 0.9).sum())
                for pp in per_protein.values() if pp["n_pos"] > 0)
        c = sum(int((pp["pct"][s][pp["lab"] == 0] > 0.9).sum())
                for pp in per_protein.values() if pp["n_neg"] > 0)
        d = sum(int((pp["pct"][s][pp["lab"] == 0] <= 0.9).sum())
                for pp in per_protein.values() if pp["n_neg"] > 0)
        orr, lo, hi = _or_ci(a, b, c, d)
        # binomial: pocket residues in top decile vs null 10%
        binom_p = float(stats.binomtest(a, a + b, 0.10,
                                        alternative="greater").pvalue)
        or_rows[s] = {"pos_in_top_decile": a, "pos_total": a + b,
                      "neg_in_top_decile": c, "neg_total": c + d,
                      "or": orr, "ci": [lo, hi], "binom_p_gt10pct": binom_p}
        print(f"{s:9s} within-protein top-decile OR {orr:.2f} "
              f"[{lo:.2f},{hi:.2f}] pocket {a}/{a+b} neg {c}/{c+d} "
              f"binom p={binom_p:.3g}", flush=True)
    results["within_protein_top_decile_or"] = or_rows

    # ---------- per-pocket table (dRMSF primary) ----------
    pockets = []
    for key in sorted(per_protein):
        pp = per_protein[key]
        if pp["n_pos"] == 0:
            continue
        entry = {"key": key, "split": pp["split"], "pdb": pp["pdb"],
                 "chain": pp["chain"], "n": pp["n"],
                 "n_pocket": pp["n_pos"]}
        for s in ["dRMSF", "aniso320"]:
            pct = pp["pct"][s][pp["lab"] == 1]
            entry[s] = {"median_pct": float(np.median(pct)),
                        "mean_pct": float(np.mean(pct)),
                        "frac_top_decile": float((pct > 0.9).mean()),
                        "frac_top_quartile": float((pct > 0.75).mean())}
        pockets.append(entry)
    results["per_pocket"] = pockets
    med = np.median([p["dRMSF"]["median_pct"] for p in pockets])
    frac_half = float(np.mean([p["dRMSF"]["median_pct"] > 0.5
                               for p in pockets]))
    results["per_pocket_summary"] = {
        "n_pockets": len(pockets),
        "median_of_median_pct_dRMSF": float(med),
        "frac_pockets_median_pct_gt_0.5": frac_half,
        "pooled_frac_pocket_top_decile":
            float(np.mean([p["dRMSF"]["frac_top_decile"]
                           for p in pockets])),
    }
    print(f"pockets: {len(pockets)}, median-of-median pct (dRMSF) "
          f"{med:.3f}, frac pockets median>0.5: {frac_half:.2f}", flush=True)

    # ---------- negative-protein summary ----------
    neg_sum = []
    for key in sorted(per_protein):
        pp = per_protein[key]
        if pp["n_neg"] == 0:
            continue
        pct = pp["pct"]["dRMSF"][pp["lab"] == 0]
        neg_sum.append({"key": key, "split": pp["split"], "n_neg": pp["n_neg"],
                        "median_pct": float(np.median(pct)),
                        "frac_top_decile": float((pct > 0.9).mean())})
    results["per_negative_protein"] = neg_sum

    # ---------- overlap check ----------
    pm_pairs = {(pp["pdb"], pp["chain"]) for pp in per_protein.values()}
    pm_pdb = {p for p, _ in pm_pairs}
    # mdCATH domains: PDB = chars 0-3, chain = char 4
    doms = [l.strip() for l in open(
        ROOT / "data" / "mdcath" / "mdCATH_domains.txt") if l.strip()]
    dom_pairs = {(d[:4].lower(), d[4]) for d in doms}
    splits = json.load(open(ROOT / "results" / "full" / "gate3_full"
                            / "splits_clean.json"))
    test_pairs = {(d[:4].lower(), d[4]) for d in splits["test"]}
    trainval_pairs = dom_pairs - test_pairs
    atlas = {f.name for f in pathlib.Path(os.environ.get(
        "ATLAS_FULL_DIR",
        str(pathlib.Path(__file__).resolve().parents[1] / "data/atlas_full/full"))).iterdir()}
    atlas_pairs = set()
    for f in atlas:
        pdb, chain = f.split("_")
        atlas_pairs.add((pdb.lower(), chain))
    ov = {
        "n_pm_pairs": len(pm_pairs),
        "overlap_mdcath_all": sorted(pm_pairs & dom_pairs),
        "overlap_test529": sorted(pm_pairs & test_pairs),
        "overlap_trainval": sorted(pm_pairs & trainval_pairs),
        "overlap_atlas": sorted(pm_pairs & atlas_pairs),
        "n_mdcath_all": len(pm_pairs & dom_pairs),
        "n_test529": len(pm_pairs & test_pairs),
        "n_trainval": len(pm_pairs & trainval_pairs),
        "n_atlas": len(pm_pairs & atlas_pairs),
        "n_atlas_chains_total": len(atlas_pairs),
        "n_mdcath_domains_total": len(doms),
    }
    results["overlap"] = ov
    print("overlap test529:", ov["n_test529"], "trainval:",
          ov["n_trainval"], "atlas:", ov["n_atlas"], flush=True)

    # ---------- sensitivities ----------
    # (a) drop the 3 PocketMiner chains present in Meltra train/val
    # (chain-level mdCATH overlap) and recompute the primary scores.
    ov_keys = {k for k, pp in per_protein.items()
               if (pp["pdb"], pp["chain"]) in
               {tuple(x) for x in ov["overlap_trainval"]}}
    sens = {}
    for s in ["dRMSF", "aniso450"]:
        sub = [r for r in rows if r["key"] not in ov_keys]
        pos = np.array([r[s + "_pct"] for r in sub if r["label"] == 1])
        neg = np.array([r[s + "_pct"] for r in sub if r["label"] == 0])
        gp = np.array([r["key"] for r in sub if r["label"] == 1])
        g0 = np.array([r["key"] for r in sub if r["label"] == 0])
        a = _auroc(pos, neg)
        lo, hi = _boot_ci(pos, neg, kind="cluster",
                          groups_pos=gp, groups_neg=g0)
        sens[s] = {"n_pos": len(pos), "n_neg": len(neg), "auroc": a,
                   "ci_cluster": [lo, hi],
                   "dropped_keys": sorted(ov_keys)}
        print(f"sens excl-overlap {s}: AUROC {a:.4f} [{lo:.3f},{hi:.3f}]",
              flush=True)
    results["sensitivity_excl_trainval_overlap"] = sens
    # (b) WITHIN pocket proteins only: pocket (1) vs excluded (2)
    # residues. If pocket residues are also below the 2s in their own
    # proteins, the anti-enrichment is a within-protein effect, not an
    # artefact of the cross-protein negative set.
    sens12 = {}
    for s in ["dRMSF", "rmsf450", "rmsf320", "aniso320", "aniso450"]:
        pos, neg2, gp = [], [], []
        for key, pp in per_protein.items():
            if pp["n_pos"] == 0:
                continue
            pos.append(pp["pct"][s][pp["lab"] == 1])
            neg2.append(pp["pct"][s][pp["lab"] == 2])
            gp.append(np.full(int((pp["lab"] == 1).sum()), key))
        pos = np.concatenate(pos)
        neg2 = np.concatenate(neg2)
        gp = np.concatenate(gp)
        g2 = np.concatenate([np.full(int((pp["lab"] == 2).sum()), key)
                             for key, pp in per_protein.items()
                             if pp["n_pos"] > 0])
        a = _auroc(pos, neg2)
        lo, hi = _boot_ci(pos, neg2, kind="cluster",
                          groups_pos=gp, groups_neg=g2)
        sens12[s] = {"n_pos": len(pos), "n_excl": len(neg2), "auroc": a,
                     "ci_cluster": [lo, hi]}
        print(f"sens 1-vs-2 {s}: AUROC {a:.4f} [{lo:.3f},{hi:.3f}]",
              flush=True)
    results["sensitivity_pocket_vs_excluded_within_protein"] = sens12

    with open(PM / "pocketminer_enrichment.json", "w") as fh:
        json.dump(results, fh, indent=2)
    print("wrote pocketminer_enrichment.json", flush=True)
    return results


if __name__ == "__main__":
    main()
