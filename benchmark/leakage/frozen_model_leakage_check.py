"""Frozen-model (Meltra) leakage check — v2, independent re-derivation.

EPOCH CONVENTION (fixed v2): epochs are 1-indexed everywhere in this file.
The frozen model is epoch 20 of 30 (stored as index 19 in val_history.jsonl
and best_val.pt). Earlier drafts wrote "best epoch 19" (the stored index);
all files now use the 1-indexed form.

Question: did the frozen model train on a clean split?
  train_ids(frozen) ∩ quarantine_17 = ?
  train_ids(frozen) ∩ test_529      = ?
  train_ids(frozen) ∩ val_533       = ?

Plus the two further mdCATH channels (v2):
  - PDB-entry overlap: domains from the same PDB entry (or chain) split
    across train/test by the superfamily rule. Counted, not assumed away.
  - Max sequence identity test-vs-train (from the Task 5 MMseqs2 work,
    re-read here from its results file, not copied from a summary).

Evidence chain (all on disk, all MD5-pinned in the output JSON):
  - configs/meltra_main.yaml: Meltra seed: 42, splits {train: 4319, val: 533,
    test: 529}, quarantined: 17. The frozen model is Meltra (best_val.pt MD5
    6cb1ca062df86fc62a9314e5576486ad; val_history best epoch 20, mean 0.6539).
  - src/idea3/data.py build_splits(domains, SF_MAP, seed): the split function
    Meltra ran under. It shuffles superfamily groups with random.Random(seed),
    so the split IS seed-dependent — that is the bug. With seed 42 it must
    reproduce the recorded fold-novelty split exactly (set equality, not sizes).
  - results/full/gate3_full/splits_clean.json: the recorded fold-novelty split
    (train 4319, val 533, test 529, quarantined 17, masks 1079).
  - benchmark_release/quarantine_17.txt: the 17 quarantined domain ids.
  - results/full/model/val_history.jsonl: Meltra's own val history (30 rows).
  - results/full/ood_identity/ood_identity_results.json: Task 5 MMseqs2.

Method: recompute build_splits(seed=42) from the actual data.py, compare it
set-for-set against the recorded raw split (rebuilt from masks), then apply
the fold-novelty quarantine removal and compute every intersection. No size-only
checks anywhere.
"""
import hashlib
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]  # meltra/
sys.path.insert(0, str(ROOT / "src"))
from idea3.data import build_splits  # noqa: E402


def md5(p):
    return hashlib.md5(pathlib.Path(p).read_bytes()).hexdigest()


def main():
    domains = [l.strip() for l in (ROOT / "data/mdcath/mdCATH_domains.txt").read_text().splitlines() if l.strip()]
    sf_map = ROOT / "data/mdcath/cath_superfamily_map.json"
    sc = json.loads((ROOT / "results/full/gate3_full/splits_clean.json").read_text())
    quarantine = [l.strip() for l in (ROOT / "benchmark_release/quarantine_17.txt").read_text().splitlines() if l.strip()]

    recorded_clean = {k: set(sc[k]) for k in ("train", "val", "test")}
    recorded_q = set(sc["quarantined"])
    masks = sc["masks"]
    recorded_raw = {
        "train": set(sc["train"]),
        "val": {d for d, v in masks.items() if v["split"] == "val"},
        "test": {d for d, v in masks.items() if v["split"] == "test"},
    }
    masks_q = {d for d, v in masks.items() if v.get("quarantined")}

    # 1. Recompute the split the frozen model trained under (seed 42).
    recomputed = {k: set(v) for k, v in build_splits(list(domains), sf_map, seed=42).items()}
    Q = set(quarantine)

    out = {"version": 2, "epoch_convention": "1-indexed; frozen model = epoch 20 of 30 (stored index 19)",
           "evidence": {}, "checks": {}, "intersections": {},
           "pdb_entry_overlap": {}, "sequence_identity": {}, "val_history": {},
           "seeds_protocol": {}}
    out["evidence"]["meltra_config_seed"] = 42
    out["evidence"]["meltra_config_splits"] = {"train": 4319, "val": 533, "test": 529}
    out["evidence"]["meltra_config_quarantined"] = 17
    out["evidence"]["md5"] = {
        "data.py": md5(ROOT / "src/idea3/data.py"),
        "mdCATH_domains.txt": md5(ROOT / "data/mdcath/mdCATH_domains.txt"),
        "cath_superfamily_map.json": md5(sf_map),
        "splits_clean.json": md5(ROOT / "results/full/gate3_full/splits_clean.json"),
        "quarantine_17.txt": md5(ROOT / "benchmark_release/quarantine_17.txt"),
        "best_val.pt (frozen model)": md5(ROOT / "results/full/model/best_val.pt"),
        "meltra_main.yaml": md5(ROOT / "configs/meltra_main.yaml"),
        "val_history.jsonl": md5(ROOT / "results/full/model/val_history.jsonl"),
        "ood_identity_results.json": md5(ROOT / "results/full/ood_identity/ood_identity_results.json"),
    }
    out["evidence"]["n_domains"] = len(domains)
    out["evidence"]["quarantine_ids"] = sorted(Q)
    out["evidence"]["splits_clean_structure"] = {
        "train": len(sc["train"]), "val": len(sc["val"]), "test": len(sc["test"]),
        "quarantined": len(sc["quarantined"]), "masks": len(masks),
    }

    # 2. Set equality: recomputed (seed 42) vs recorded raw split.
    for k in ("train", "val", "test"):
        rec, rcd = recomputed[k], recorded_raw[k]
        out["checks"][f"recomputed_seed42_{k}_==_recorded_raw_{k}"] = (rec == rcd)
        out["checks"][f"recomputed_seed42_{k}_size"] = len(rec)
        out["checks"][f"recorded_raw_{k}_size"] = len(rcd)
        out["checks"][f"recomputed_seed42_{k}_minus_recorded"] = sorted(rec - rcd)
        out["checks"][f"recorded_{k}_minus_recomputed_seed42"] = sorted(rcd - rec)
    out["checks"]["quarantine_txt_==_splits_clean_quarantined"] = (Q == recorded_q)
    out["checks"]["quarantine_txt_size"] = len(Q)
    out["checks"]["splits_clean_quarantined_size"] = len(recorded_q)
    out["checks"]["masks_quarantined_==_splits_clean_quarantined"] = (masks_q == recorded_q)
    out["checks"]["masks_quarantined_size"] = len(masks_q)

    # 3. Apply the fold-novelty quarantine removal (the step the trainer applies).
    clean = {k: recomputed[k] - Q for k in ("train", "val", "test")}
    out["checks"]["clean_sizes"] = {k: len(v) for k, v in clean.items()}
    out["checks"]["quarantined_in_raw_train"] = sorted(recomputed["train"] & Q)
    out["checks"]["quarantined_in_raw_val"] = sorted(recomputed["val"] & Q)
    out["checks"]["quarantined_in_raw_test"] = sorted(recomputed["test"] & Q)
    out["checks"]["clean_union_size"] = len(clean["train"] | clean["val"] | clean["test"])
    out["checks"]["clean_union_==_all_domains"] = (
        (clean["train"] | clean["val"] | clean["test"]) == set(domains))
    for k in ("train", "val", "test"):
        out["checks"][f"clean_{k}_==_splits_clean_{k}"] = (clean[k] == recorded_clean[k])

    # 4. The three demanded intersections (frozen model's train set).
    inter = out["intersections"]
    inter["train_frozen ∩ quarantine_17"] = sorted(clean["train"] & Q)
    inter["train_frozen ∩ test_529"] = sorted(clean["train"] & clean["test"])
    inter["train_frozen ∩ val_533"] = sorted(clean["train"] & clean["val"])
    inter["val_533 ∩ test_529"] = sorted(clean["val"] & clean["test"])
    inter["n_train_frozen∩quarantine_17"] = len(inter["train_frozen ∩ quarantine_17"])
    inter["n_train_frozen∩test_529"] = len(inter["train_frozen ∩ test_529"])
    inter["n_train_frozen∩val_533"] = len(inter["train_frozen ∩ val_533"])
    inter["n_val∩test"] = len(inter["val_533 ∩ test_529"])
    inter["all_zero"] = (
        inter["n_train_frozen∩quarantine_17"] == 0
        and inter["n_train_frozen∩test_529"] == 0
        and inter["n_train_frozen∩val_533"] == 0
        and inter["n_val∩test"] == 0
    )

    # 5. PDB-entry overlap (clean splits). Domain id = PDB(4) + chain(1) + domain(2).
    pdb = out["pdb_entry_overlap"]
    code = lambda s: {d[:4] for d in s}
    chain = lambda s: {d[:5] for d in s}
    pdb["n_pdb_codes"] = {k: len(code(v)) for k, v in clean.items()}
    pdb["n_chains"] = {k: len(chain(v)) for k, v in clean.items()}
    pdb["train_pdb_codes ∩ test_pdb_codes"] = sorted(code(clean["train"]) & code(clean["test"]))
    pdb["train_pdb_codes ∩ val_pdb_codes"] = sorted(code(clean["train"]) & code(clean["val"]))
    pdb["val_pdb_codes ∩ test_pdb_codes"] = sorted(code(clean["val"]) & code(clean["test"]))
    pdb["train_chains ∩ test_chains"] = sorted(chain(clean["train"]) & chain(clean["test"]))
    pdb["train_chains ∩ val_chains"] = sorted(chain(clean["train"]) & chain(clean["val"]))
    pdb["test_domains_sharing_pdb_code_with_train"] = sorted(
        {d for d in clean["test"] if d[:4] in code(clean["train"])})
    pdb["val_domains_sharing_pdb_code_with_train"] = sorted(
        {d for d in clean["val"] if d[:4] in code(clean["train"])})
    pdb["test_domains_sharing_chain_with_train"] = sorted(
        {d for d in clean["test"] if d[:5] in chain(clean["train"])})
    pdb["val_domains_sharing_chain_with_train"] = sorted(
        {d for d in clean["val"] if d[:5] in chain(clean["train"])})
    pdb["test_domains_sharing_pdb_code_but_not_chain_with_train"] = sorted(
        {d for d in clean["test"] if d[:4] in code(clean["train"]) and d[:5] not in chain(clean["train"])})
    pdb["counts"] = {
        "n_train_pdb_codes∩test": len(pdb["train_pdb_codes ∩ test_pdb_codes"]),
        "n_train_pdb_codes∩val": len(pdb["train_pdb_codes ∩ val_pdb_codes"]),
        "n_val_pdb_codes∩test": len(pdb["val_pdb_codes ∩ test_pdb_codes"]),
        "n_train_chains∩test": len(pdb["train_chains ∩ test_chains"]),
        "n_train_chains∩val": len(pdb["train_chains ∩ val_chains"]),
        "n_test_domains_pdb_code_with_train": len(pdb["test_domains_sharing_pdb_code_with_train"]),
        "n_val_domains_pdb_code_with_train": len(pdb["val_domains_sharing_pdb_code_with_train"]),
        "n_test_domains_chain_with_train": len(pdb["test_domains_sharing_chain_with_train"]),
        "n_val_domains_chain_with_train": len(pdb["val_domains_sharing_chain_with_train"]),
        "n_test_domains_pdb_code_not_chain_with_train": len(pdb["test_domains_sharing_pdb_code_but_not_chain_with_train"]),
        "frac_test_domains_pdb_code_with_train": len(pdb["test_domains_sharing_pdb_code_with_train"]) / len(clean["test"]),
        "frac_test_domains_chain_with_train": len(pdb["test_domains_sharing_chain_with_train"]) / len(clean["test"]),
    }

    # 6. Sequence identity test/val vs train (Task 5 MMseqs2, re-read here).
    ood = json.loads((ROOT / "results/full/ood_identity/ood_identity_results.json").read_text())
    si = out["sequence_identity"]
    si["source"] = "results/full/ood_identity/ood_identity_results.json (Task 5)"
    si["method"] = ood["method"]
    si["mmseqs_version"] = ood["mmseqs_version"]
    for run, key in (("runA_standard", "runA_min_seq_id_0.3_e0.001"),
                     ("runB_permissive", "runB_min_seq_id_0.0_e10_true_max")):
        si[run] = {}
        for split in ("test529", "val533"):
            r = ood[key][split]
            si[run][split] = {
                "n_queries": r["n_queries"], "n_with_hit": r["n_with_hit"],
                "n_no_hit": r["n_no_hit"], "max_pident": r["max_pident"],
                "max_pident_query": r["max_pident_query"],
                "max_pident_target": r["max_pident_target"],
                "max_pident_alnlen": r["max_pident_alnlen"],
                "max_pident_qcov": r["max_pident_qcov"],
                "max_pident_evalue": r["max_pident_evalue"],
                "n_ge30_any_cov": r["n_ge30_any_cov"],
                "n_ge30_cov50": r["n_ge30_cov50"],
                "n_ge30_cov80": r["n_ge30_cov80"],
            }
    si["exact_duplicate_sequences_vs_train"] = {
        "test529": ood["exact_duplicate_sequences_vs_train"]["test529"],
        "val533": ood["exact_duplicate_sequences_vs_train"]["val533"],
    }

    # 7. val_history: does the run's own artifact pin the val set?
    vh_rows = [json.loads(l) for l in (ROOT / "results/full/model/val_history.jsonl").read_text().splitlines() if l.strip()]

    def mean_sp(r):
        return sum(r["val"]["model"][t]["spearman"] for t in ("320", "348", "379", "413", "450")) / 5
    best = max(vh_rows, key=mean_sp)
    vh = out["val_history"]
    vh["n_rows"] = len(vh_rows)
    vh["epoch_range_0indexed"] = [vh_rows[0]["epoch"], vh_rows[-1]["epoch"]]
    vh["best_epoch_0indexed"] = best["epoch"]
    vh["best_epoch_1indexed"] = best["epoch"] + 1
    vh["best_mean_spearman"] = mean_sp(best)
    vh["best_per_temp_spearman"] = {t: best["val"]["model"][t]["spearman"] for t in ("320", "348", "379", "413", "450")}
    vh["has_per_domain_scores_or_ids"] = False
    vh["val_sigma_n_domains_all_rows"] = sorted({r["val"]["sigma"]["n_domains"] for r in vh_rows})
    vh["val_sigma_n_domains_best_row"] = best["val"]["sigma"]["n_domains"]
    vh["val_size_pinned_by_history"] = (vh["val_sigma_n_domains_all_rows"] == [533])

    # 8. Seeds protocol (the reviewer's own correction, verified in the cells doc).
    cells = (ROOT / "docs/colab_seeds2_3_cells.md").read_text()
    sp = out["seeds_protocol"]
    sp["meltra_protocol"] = "30 epochs, best_val selection (best epoch 20 of 30)"
    sp["seeds_cells_epochs_arg"] = cells.count('"--epochs", "30"')
    sp["seeds_cells_says_30_epochs"] = ("Same 30 epochs" in cells)
    sp["seeds_monitor_stops_at_epoch_29_0indexed"] = ('epoch 29' in cells)
    sp["seeds_match_meltra_protocol"] = (
        sp["seeds_cells_epochs_arg"] >= 1 and sp["seeds_cells_says_30_epochs"]
        and sp["seeds_monitor_stops_at_epoch_29_0indexed"])
    sp["note"] = ("The reviewer's earlier 'stop the seeds at epoch 20' advice is "
                  "withdrawn by the reviewer (their correction): Meltra trained 30 "
                  "epochs and picked best_val at epoch 20, so the seeds must run 30 "
                  "epochs with the same best_val rule. The cells doc already does this.")

    out_path = ROOT / "results/full/frozen_model_leakage_check.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps({
        "version": out["version"],
        "recomputed_seed42 == recorded_raw (train/val/test)": [
            out["checks"][f"recomputed_seed42_{k}_==_recorded_raw_{k}"] for k in ("train", "val", "test")],
        "clean_sizes": out["checks"]["clean_sizes"],
        "intersections (train∩Q, train∩test, train∩val, val∩test)": [
            inter["n_train_frozen∩quarantine_17"], inter["n_train_frozen∩test_529"],
            inter["n_train_frozen∩val_533"], inter["n_val∩test"]],
        "ALL_ZERO": inter["all_zero"],
        "pdb_overlap_counts": pdb["counts"],
        "runA_test529_n_ge30": si["runA_standard"]["test529"]["n_ge30_any_cov"],
        "runA_test529_n_with_hit": si["runA_standard"]["test529"]["n_with_hit"],
        "runB_test529_n_ge30": si["runB_permissive"]["test529"]["n_ge30_any_cov"],
        "runB_test529_max_pident": si["runB_permissive"]["test529"]["max_pident"],
        "val_history_n_domains": vh["val_sigma_n_domains_all_rows"],
        "val_history_has_per_domain": vh["has_per_domain_scores_or_ids"],
        "seeds_match_meltra_protocol": sp["seeds_match_meltra_protocol"],
        "output": str(out_path),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
