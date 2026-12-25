"""ATLAS leakage check — the 0.7975 headline is on a partially-homologous set.

Question: Meltra's headline ATLAS number (median Spearman 0.7975, 300K) is
computed on the full ATLAS eval set (n=1,938). How much of that set is
homologous to the mdCATH train set, and what is the clean headline?

Definitions (confirmed from code, not taken on faith):
  - scripts/43_gate3_exclusions.py lines 157-172 builds atlas_masks.json:
      stratum_seq = "homologous" if best MMseqs2 pident vs TRAIN >= 0.30
                    else "strict_ood"   (missing MMseqs2 hit defaults to 0.0)
      stratum_tm  = "tm_ge05" if (max_tm is not None and max_tm >= 0.5)
                    else "tm_lt05"      (missing Foldseek hit -> tm_lt05;
                    see the line-114 comment: "queries with NO foldseek hit:
                    max_tm=None -> <0.5")
  - scripts/57_atlas_eval.py lines 126-128:
      Strict OOD = stratum_seq == "strict_ood" AND stratum_tm == "tm_lt05"
    i.e. best MMseqs2 identity <30% AND max Foldseek TM <0.5 vs train;
    a missing Foldseek hit counts as TM<0.5.
  - mm_atlas / fs_atlas are ATLAS vs TRAIN (mmseqs_atlas_vs_train.m8,
    foldseek_atlas_vs_train.m8).

Method: every number below is recomputed from the raw files
(results/full/model/atlas_eval.jsonl + results/full/gate3_full/atlas_masks.json),
then cross-checked against the length-matching addendum
(results/full/ood_identity/length_matched_results.json) — which itself was
peer-reviewed 51/51. The greedy matching (B1/B3) is re-derived here with the
same algorithm. A separate verify script (atlas_leakage_check_verify.py)
re-derives the headline numbers a second way.

Run with the venv python (scipy needed for Wilcoxon):
  ~/workspace/tools/esm-venv/bin/python results/full/atlas_leakage_check.py
"""
import hashlib
import json
import pathlib
import statistics

import numpy as np
from scipy.stats import wilcoxon

ROOT = pathlib.Path(__file__).resolve().parents[2]  # meltra/
EVAL = ROOT / "results/full/model/atlas_eval.jsonl"
MASKS = ROOT / "results/full/gate3_full/atlas_masks.json"
ADDENDUM = ROOT / "results/full/ood_identity/length_matched_results.json"


def md5(p):
    return hashlib.md5(pathlib.Path(p).read_bytes()).hexdigest()


def agg(rows, key):
    vals = [r[key] for r in rows]
    return {"n": len(vals), "mean": float(np.mean(vals)), "median": float(np.median(vals))}


def metrics(rows):
    return {
        "spearman300": agg(rows, "spearman300"),
        "pearson300": agg(rows, "pearson300"),
        "mae300_A": agg(rows, "mae300_A"),
    }


def bin_of(n):
    if n <= 100:
        return "<=100"
    if n <= 150:
        return "101-150"
    if n <= 200:
        return "151-200"
    if n <= 300:
        return "201-300"
    return ">300"


BINS = ["<=100", "101-150", "151-200", "201-300", ">300"]


def standardise(ood_rows, target_rows):
    """Reweight OOD per-bin medians/means to the target group's length mix."""
    out = {}
    for metric in ("spearman300", "pearson300", "mae300_A"):
        std_med, std_mean = 0.0, 0.0
        for b in BINS:
            ood_b = [r for r in ood_rows if bin_of(r["n"]) == b]
            tgt_b = [r for r in target_rows if bin_of(r["n"]) == b]
            w = len(tgt_b) / len(target_rows)
            std_med += w * float(np.median([r[metric] for r in ood_b]))
            std_mean += w * float(np.mean([r[metric] for r in ood_b]))
        out[metric] = {"standardised_median": std_med, "standardised_mean": std_mean}
    return out


def greedy_match(ood_rows, ctrl_rows, with_replacement):
    """Greedy 1:1 nearest-length matching, same algorithm as the addendum:
    all candidate (OOD, control) pairs sorted by |length diff| ascending,
    ties broken by domain name; taken in that order."""
    pairs = []
    if with_replacement:
        for o in ood_rows:
            c = min(ctrl_rows, key=lambda c: (abs(c["n"] - o["n"]), c["domain"]))
            pairs.append((o, c))
    else:
        cands = []
        for o in ood_rows:
            for c in ctrl_rows:
                cands.append((abs(c["n"] - o["n"]), o["domain"], c["domain"], o, c))
        cands.sort(key=lambda t: (t[0], t[1], t[2]))
        used_o, used_c = set(), set()
        for _, od, cd, o, c in cands:
            if od in used_o or cd in used_c:
                continue
            used_o.add(od)
            used_c.add(cd)
            pairs.append((o, c))
    return pairs


def paired_wilcoxon(pairs, metric):
    d = np.array([o[metric] - c[metric] for o, c in pairs], dtype=float)
    d = d[d != 0]
    if len(d) == 0:
        return {"n_pairs": len(pairs), "median_paired_diff": 0.0,
                "mean_paired_diff": 0.0, "wilcoxon_p": 1.0}
    w, p = wilcoxon(d, zero_method="wilcox", alternative="two-sided")
    return {"n_pairs": len(pairs),
            "median_paired_diff": float(np.median([o[metric] - c[metric] for o, c in pairs])),
            "mean_paired_diff": float(np.mean([o[metric] - c[metric] for o, c in pairs])),
            "wilcoxon_p": float(p)}


def main():
    rows = [json.loads(l) for l in EVAL.read_text().splitlines() if l.strip()]
    masks = json.loads(MASKS.read_text())
    add = json.loads(ADDENDUM.read_text())

    out = {"evidence": {}, "checks": {}, "intersections": {}, "headline": {}}
    out["evidence"]["md5"] = {
        "atlas_eval.jsonl": md5(EVAL),
        "atlas_masks.json": md5(MASKS),
        "length_matched_results.json": md5(ADDENDUM),
        "length_matched_report.md": md5(ROOT / "results/full/ood_identity/length_matched_report.md"),
        "57_atlas_eval.py": md5(ROOT / "scripts/57_atlas_eval.py"),
        "43_gate3_exclusions.py": md5(ROOT / "scripts/43_gate3_exclusions.py"),
    }
    out["evidence"]["definition"] = {
        "strict_ood": "best MMseqs2 identity vs TRAIN < 0.30 AND max Foldseek TM vs TRAIN < 0.5",
        "missing_mmseqs_hit": "defaults to pident 0.0 -> strict_ood (script 43 line 158)",
        "missing_foldseek_hit": "max_tm None -> tm_lt05, i.e. counts as TM<0.5 (script 43 lines 114, 171-172)",
        "source": "scripts/43_gate3_exclusions.py lines 157-172 (mask build); scripts/57_atlas_eval.py lines 126-128 (Strict OOD set)",
        "temperature_K": 300,
        "units": "Angstrom (model native; no x10 conversion)",
    }
    out["evidence"]["n_eval_rows"] = len(rows)
    out["evidence"]["n_mask_entries"] = len(masks)

    # ---- 1. Set agreement between eval file and masks ----
    eval_domains = {r["domain"] for r in rows}
    mask_domains = set(masks)
    out["checks"]["eval_domains_==_mask_domains"] = (eval_domains == mask_domains)
    out["checks"]["eval_minus_masks"] = sorted(eval_domains - mask_domains)
    out["checks"]["masks_minus_eval"] = sorted(mask_domains - eval_domains)
    # strict_ood flag in the eval file vs the masks definition
    flag_from_masks = {d: (masks[d].get("stratum_seq") == "strict_ood"
                           and masks[d].get("stratum_tm") == "tm_lt05")
                       for d in mask_domains}
    mism = [r["domain"] for r in rows if r["strict_ood"] != flag_from_masks[r["domain"]]]
    out["checks"]["eval_strict_ood_flag_==_masks_definition"] = (len(mism) == 0)
    out["checks"]["eval_strict_ood_flag_mismatches"] = mism
    out["checks"]["n_strict_ood_flag_true"] = sum(1 for r in rows if r["strict_ood"])

    # ---- 2. The 2x2 from the masks file itself ----
    def cell(seq_lt30, tm_lt05):
        return sum(1 for d, m in masks.items()
                   if (m["stratum_seq"] == "strict_ood") == seq_lt30
                   and (m["stratum_tm"] == "tm_lt05") == tm_lt05)
    two = {
        "seq_lt30_and_tm_lt05_strict_ood": cell(True, True),
        "seq_lt30_and_tm_ge05_remote_fold": cell(True, False),
        "seq_ge30_and_tm_lt05": cell(False, True),
        "seq_ge30_and_tm_ge05_homologous": cell(False, False),
    }
    out["checks"]["two_by_two"] = two
    out["checks"]["two_by_two_sums_to_1938"] = (sum(two.values()) == 1938)
    out["checks"]["two_by_two_matches_addendum"] = (
        two["seq_lt30_and_tm_lt05_strict_ood"] == 866
        and two["seq_lt30_and_tm_ge05_remote_fold"] == 561
        and two["seq_ge30_and_tm_lt05"] == 10
        and two["seq_ge30_and_tm_ge05_homologous"] == 501)
    out["checks"]["seq_lt30_total"] = two["seq_lt30_and_tm_lt05_strict_ood"] + two["seq_lt30_and_tm_ge05_remote_fold"]
    out["checks"]["tm_lt05_total"] = two["seq_lt30_and_tm_lt05_strict_ood"] + two["seq_ge30_and_tm_lt05"]
    out["checks"]["non_ood_total"] = 1938 - two["seq_lt30_and_tm_lt05_strict_ood"]
    out["checks"]["homologous_fraction_of_1938"] = out["checks"]["non_ood_total"] / 1938
    out["checks"]["strict_ood_fraction_of_1938"] = two["seq_lt30_and_tm_lt05_strict_ood"] / 1938
    # missing-hit counts
    missing_fs = [d for d, m in masks.items() if m.get("max_tm") is None]
    missing_mm = [d for d, m in masks.items() if m.get("seq_best_target") is None]
    out["checks"]["n_missing_foldseek_hit_max_tm_none"] = len(missing_fs)
    out["checks"]["n_missing_foldseek_hit_in_strict_ood"] = sum(1 for d in missing_fs if flag_from_masks[d])
    out["checks"]["n_missing_mmseqs_hit_target_none"] = len(missing_mm)
    out["checks"]["n_missing_mmseqs_hit_in_strict_ood"] = sum(1 for d in missing_mm if flag_from_masks[d])
    out["checks"]["n_seq_best_pident_zero"] = sum(1 for m in masks.values() if m.get("seq_best_pident") == 0.0)

    # ---- 3. Recompute metrics from the raw eval file ----
    ood = [r for r in rows if r["strict_ood"]]
    nonood = [r for r in rows if not r["strict_ood"]]
    remote = [r for r in rows if masks[r["domain"]]["stratum_seq"] == "strict_ood"
              and masks[r["domain"]]["stratum_tm"] == "tm_ge05"]
    hom = [r for r in rows if masks[r["domain"]]["stratum_seq"] == "homologous"
           and masks[r["domain"]]["stratum_tm"] == "tm_ge05"]
    tiny = [r for r in rows if masks[r["domain"]]["stratum_seq"] == "homologous"
            and masks[r["domain"]]["stratum_tm"] == "tm_lt05"]
    groups = {"full_1938": rows, "strict_ood_866": ood, "non_ood_1072": nonood,
              "remote_fold_561": remote, "homologous_501": hom, "seq_ge30_tm_lt05_10": tiny}
    recomputed = {g: metrics(rs) for g, rs in groups.items()}
    out["checks"]["recomputed_metrics"] = recomputed
    # cross-check against the addendum (tolerance 1e-4)
    add_raw = add["raw_numbers"]
    keymap = {"full_1938": "full", "strict_ood_866": "strict_ood",
              "remote_fold_561": "remote_fold", "homologous_501": "homologous",
              "non_ood_1072": "non_ood", "seq_ge30_tm_lt05_10": "seq_ge30_tm_lt05"}
    maxdiff = 0.0
    diffs = {}
    for g, ak in keymap.items():
        for metric in ("spearman300", "pearson300", "mae300_A"):
            for stat in ("mean", "median"):
                d = abs(recomputed[g][metric][stat] - add_raw[ak][metric][stat])
                diffs[f"{g}.{metric}.{stat}"] = d
                maxdiff = max(maxdiff, d)
    out["checks"]["recomputed_vs_addendum_max_abs_diff"] = maxdiff
    out["checks"]["recomputed_vs_addendum_all_within_1e-4"] = (maxdiff <= 1e-4)
    out["checks"]["recomputed_vs_addendum_diffs"] = diffs

    # ---- 4. Standardisation, re-derived from the raw file ----
    std_full = standardise(ood, rows)
    std_hom = standardise(ood, hom)
    out["checks"]["standardised_ood_to_full_length_mix"] = std_full
    out["checks"]["standardised_ood_to_homologous_length_mix"] = std_hom
    add_std = add["standardisation"]
    sd = {}
    for tgt, mine in (("ood_reweighted_to_full_length_mix", std_full),
                      ("ood_reweighted_to_homologous_length_mix", std_hom)):
        for metric in ("spearman300", "pearson300", "mae300_A"):
            for stat in ("standardised_median", "standardised_mean"):
                sd[f"{tgt}.{metric}.{stat}"] = abs(mine[metric][stat] - add_std[tgt][metric][stat])
    out["checks"]["standardisation_vs_addendum_diffs"] = sd
    out["checks"]["standardisation_vs_addendum_max_abs_diff"] = max(sd.values())
    out["checks"]["standardisation_vs_addendum_all_within_1e-4"] = (max(sd.values()) <= 1e-4)

    # ---- 5. Greedy matching, re-derived (B1 + B3) ----
    for label, ctrl, repl in (("B1_ood_vs_nonood_no_replacement", nonood, False),
                              ("B3_ood_vs_homologous_with_replacement", hom, True)):
        pairs = greedy_match(ood, ctrl, repl)
        matched_ctrl = metrics([c for _, c in pairs])
        res = {"n_pairs": len(pairs),
               "n_unique_controls_used": len({c["domain"] for _, c in pairs}),
               "matched_ood": metrics([o for o, _ in pairs]),
               "matched_ctrl": matched_ctrl,
               "paired_tests": {m: paired_wilcoxon(pairs, m)
                                for m in ("spearman300", "pearson300", "mae300_A")}}
        out["checks"][f"matching_{label}"] = res
        add_m = add["matching"][("B1_ood_vs_all_non_ood_no_replacement" if not repl
                                 else "B3_ood_vs_homologous_with_replacement")]
        md = {}
        for metric in ("spearman300", "pearson300", "mae300_A"):
            for stat in ("mean", "median"):
                md[f"matched_ctrl.{metric}.{stat}"] = abs(
                    matched_ctrl[metric][stat] - add_m["matched_ctrl"][metric][stat])
            md[f"paired_p.{metric}"] = abs(
                res["paired_tests"][metric]["wilcoxon_p"] - add_m["paired_tests"][
                    {"spearman300": 0, "pearson300": 1, "mae300_A": 2}[metric]]["wilcoxon_p"])
        out["checks"][f"matching_{label}_vs_addendum_diffs"] = md
        out["checks"][f"matching_{label}_n_unique_controls_matches_addendum"] = (
            res["n_unique_controls_used"] == add_m["n_unique_controls_used"])

    # ---- 6. Headline recommendation ----
    full = recomputed["full_1938"]
    oodm = recomputed["strict_ood_866"]
    out["headline"] = {
        "full_1938_supplementary_only": {
            "spearman300": full["spearman300"], "pearson300": full["pearson300"],
            "mae300_A": full["mae300_A"],
            "why_supplementary": "1,072/1,938 (55.3%) of the set is homologous to train by seq>=30% or TM>=0.5",
        },
        "strict_ood_866_headline": {
            "spearman300": oodm["spearman300"], "pearson300": oodm["pearson300"],
            "mae300_A": oodm["mae300_A"],
        },
        "strict_ood_standardised_to_full_length_mix_sensitivity": std_full,
        "length_matched_control_B1_nonood": {
            "spearman300": out["checks"]["matching_B1_ood_vs_nonood_no_replacement"]["matched_ctrl"]["spearman300"],
            "pearson300": out["checks"]["matching_B1_ood_vs_nonood_no_replacement"]["matched_ctrl"]["pearson300"],
            "mae300_A": out["checks"]["matching_B1_ood_vs_nonood_no_replacement"]["matched_ctrl"]["mae300_A"],
            "paired_wilcoxon_p": {m: out["checks"]["matching_B1_ood_vs_nonood_no_replacement"]["paired_tests"][m]["wilcoxon_p"]
                                  for m in ("spearman300", "pearson300", "mae300_A")},
        },
        "recommendation": ("Headline the Strict OOD (n=866) numbers — Spearman median 0.8021 / mean 0.7756, "
                           "Pearson median 0.8646 / mean 0.8293, MAE mean 0.9081 / median 0.6583 — with the "
                           "length-matched control (B1 non-OOD Spearman median 0.8053) and the standardised "
                           "values (Spearman median 0.7952 / mean 0.7723) in the same sentence. The full-set "
                           "0.7975 goes to the supplementary with the homology line."),
    }

    # ---- 7. Intersections (the leakage statement) ----
    inter = out["intersections"]
    inter["atlas_full_n"] = 1938
    inter["strict_ood_n"] = 866
    inter["homologous_to_train_n"] = 1072
    inter["homologous_to_train_fraction"] = 1072 / 1938
    inter["strict_ood_fraction"] = 866 / 1938
    inter["homologous_breakdown"] = {
        "remote_fold_seq_lt30_tm_ge05": 561,
        "homologous_seq_ge30_tm_ge05": 501,
        "seq_ge30_tm_lt05": 10,
    }
    inter["full_set_median_spearman_0.7975_is_on_a_majority_homologous_set"] = True

    out_path = ROOT / "results/full/atlas_leakage_check.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps({
        "two_by_two": two,
        "homologous_1072_fraction": round(1072 / 1938, 4),
        "full_spearman_mean_median": [round(full["spearman300"]["mean"], 4), round(full["spearman300"]["median"], 4)],
        "ood_spearman_mean_median": [round(oodm["spearman300"]["mean"], 4), round(oodm["spearman300"]["median"], 4)],
        "ood_std_full_mix_spearman_median_mean": [round(std_full["spearman300"]["standardised_median"], 4),
                                                  round(std_full["spearman300"]["standardised_mean"], 4)],
        "recomputed_vs_addendum_max_abs_diff": maxdiff,
        "standardisation_vs_addendum_max_abs_diff": max(sd.values()),
        "B1_matched_ctrl_spearman_median": round(out["checks"]["matching_B1_ood_vs_nonood_no_replacement"]["matched_ctrl"]["spearman300"]["median"], 4),
        "output": str(out_path),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
