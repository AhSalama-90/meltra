#!/usr/bin/env python3
"""92 — Parent-PDB leakage check on the FULL 5,398 (fixes review F1).

Why this exists: scripts/27_peer_review_checks.py runs its parent-PDB
leakage check (check 1) on idea3_pilot100.txt (~105 domains) while checks 2+3
(persistence, replica agreement) run on ALL 5,398 extracted domains. The
single JSON idea3_peer_review_checks.json therefore mixes a pilot-scope
`parent_pdb_leak: false` with full-set persistence numbers — any reader
concludes the channel was checked on 5,398 and came back clean. It was not.
This script runs check 1 on the FULL mdCATH_domains.txt (5,398) with the
Gate 3 split (seed 42, the frozen model's split) and writes a SEPARATE file
with the scope declared in it. It does NOT touch script 27 or its JSON.

Cross-check: the independent frozen-model leakage check v2 (2026-12-06)
already computed this on the full set: 73/529 test domains share a PDB code
with train, 51 the same chain. This script must reproduce those numbers
exactly (same split, same rule) — if it does not, STOP and report.

Usage:
  ~/workspace/tools/esm-venv/bin/python scripts/92_parent_pdb_leak_full.py
Writes results/full/parent_pdb_leak_full.json
"""
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from idea3.data import build_splits  # noqa: E402

DOMAINS = ROOT / "data" / "mdcath" / "mdCATH_domains.txt"
SF_MAP = ROOT / "data" / "mdcath" / "cath_superfamily_map.json"
GATE3_SPLITS = ROOT / "results" / "full" / "gate3_full" / "splits_clean.json"
OUT = ROOT / "results" / "full" / "parent_pdb_leak_full.json"


def parent_pdb(domain):
    """Parent PDB code = first 4 chars of the CATH domain id."""
    return domain[:4]


def parent_chain(domain):
    """Parent chain = PDB code + chain letter (chars 0-4, e.g. '1ha8A')."""
    return domain[:5]


def main():
    domains = [ln.strip() for ln in DOMAINS.read_text().splitlines() if ln.strip()]
    assert len(domains) == 5398, f"expected 5398 domains, got {len(domains)}"
    splits = build_splits(domains, SF_MAP, seed=42)
    # build_splits returns the PRE-quarantine split (4319/540/539). Gate 3
    # quarantines 17 domains (never to train; excluded from val/test).
    # Apply the quarantine to get the frozen model's split (4319/533/529).
    quarantined = set(json.load(open(GATE3_SPLITS))["quarantined"])
    assert len(quarantined) == 17, f"expected 17 quarantined, got {len(quarantined)}"
    splits["val"] = [d for d in splits["val"] if d not in quarantined]
    splits["test"] = [d for d in splits["test"] if d not in quarantined]
    assert (len(splits["train"]), len(splits["val"]), len(splits["test"])) == (4319, 533, 529), (
        f"split sizes wrong: {len(splits['train'])}/{len(splits['val'])}/{len(splits['test'])}"
    )

    # Parent-PDB code spanning splits (the check-1 rule).
    pdb_splits = {}
    for split, ds in splits.items():
        for d in ds:
            pdb_splits.setdefault(parent_pdb(d), set()).add(split)
    spanning = {p: sorted(s) for p, s in pdb_splits.items() if len(s) > 1}

    # Test/val domains whose parent PDB code ALSO appears in train.
    train_pdbs = {parent_pdb(d) for d in splits["train"]}
    train_chains = {parent_chain(d) for d in splits["train"]}
    test_sharing_pdb = [d for d in splits["test"] if parent_pdb(d) in train_pdbs]
    val_sharing_pdb = [d for d in splits["val"] if parent_pdb(d) in train_pdbs]
    test_sharing_chain = [d for d in splits["test"] if parent_chain(d) in train_chains]
    val_sharing_chain = [d for d in splits["val"] if parent_chain(d) in train_chains]

    report = {
        "scope": "FULL SET — 5,398 mdCATH domains, Gate 3 split seed 42 "
                 "(train 4319 / val 533 / test 529). NOT the pilot-100. "
                 "This file replaces the pilot-scope parent-PDB numbers in "
                 "idea3_peer_review_checks.json (which ran check 1 on 105 domains).",
        "source_script": "scripts/92_parent_pdb_leak_full.py (review F1 fix)",
        "supersedes": "idea3_peer_review_checks.json parent_pdb_leak / "
                      "test_domains_sharing_parent_pdb_with_train (pilot-100 scope)",
        "n_domains": 5398,
        "split_seed": 42,
        "split_sizes": {"train": 4319, "val": 533, "test": 529},
        "n_parent_pdb_codes": len(pdb_splits),
        "parent_pdb_spanning_splits": spanning,
        "parent_pdb_leak": bool(spanning),
        "test_domains_sharing_parent_pdb_with_train": test_sharing_pdb,
        "n_test_sharing_parent_pdb": len(test_sharing_pdb),
        "val_domains_sharing_parent_pdb_with_train": val_sharing_pdb,
        "n_val_sharing_parent_pdb": len(val_sharing_pdb),
        "test_domains_sharing_parent_chain_with_train": test_sharing_chain,
        "n_test_sharing_parent_chain": len(test_sharing_chain),
        "val_domains_sharing_parent_chain_with_train": val_sharing_chain,
        "n_val_sharing_parent_chain": len(val_sharing_chain),
        "cross_check_v2_leakage": {
            "expected_test_sharing_pdb": 73,
            "expected_test_sharing_chain": 51,
            "note": "frozen-model leakage check v2 (2026-12-06), full set. "
                    "Must match exactly; a mismatch means the split or the rule differs.",
        },
    }
    OUT.write_text(json.dumps(report, indent=1))
    print(f"wrote {OUT}")
    print(f"parent_pdb_leak (full set): {report['parent_pdb_leak']}")
    print(f"n_parent_pdb_codes: {len(pdb_splits)}")
    print(f"test sharing PDB code with train: {len(test_sharing_pdb)}/529 "
          f"(v2 expected 73)")
    print(f"test sharing chain with train: {len(test_sharing_chain)}/529 "
          f"(v2 expected 51)")
    print(f"val sharing PDB code with train: {len(val_sharing_pdb)}/533")
    print(f"val sharing chain with train: {len(val_sharing_chain)}/533")
    assert len(test_sharing_pdb) == 73, (
        f"CROSS-CHECK FAILED: test sharing PDB = {len(test_sharing_pdb)}, expected 73")
    assert len(test_sharing_chain) == 51, (
        f"CROSS-CHECK FAILED: test sharing chain = {len(test_sharing_chain)}, expected 51")
    print("CROSS-CHECK PASSED: matches leakage v2 exactly (73 PDB code, 51 chain).")


if __name__ == "__main__":
    main()
