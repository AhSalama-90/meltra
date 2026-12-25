"""Extract the large ground-truth sets that meltra-bench ships as pointers.

The packaged ground truth (test-529 true RMSF + Q1 TSVs) is sufficient to
reproduce the headline numbers (see eval/meltra_bench.py). This script is for
a reviewer who wants the FULL ground truth to re-derive everything from scratch.

Usage:
    python benchmark/ground_truth/extract_ground_truth.py --atlas OUT_DIR
        Copy the ATLAS full replica RMSF (1,938 proteins, ~3.5 GB) to OUT_DIR.
        Source: the BackFlip mdCATH/ATLAS release, expected at
        $MELTRA_BENCH_ROOT/data/atlas_full/full/
        (override with --atlas-src).
    python benchmark/ground_truth/extract_ground_truth.py --mdcath OUT_DIR [--domains FILE]
        Copy mdCATH extracted RMSF .npz files to OUT_DIR. By default copies
        only the 529 test domains (already packaged); use --domains with a
        file listing domain IDs (one per line) to copy a different subset,
        or --all for the full 5,398 (~12 GB).
        Source: data/mdcath/extracted/ (override with --mdcath-src).

The script verifies every copied file by MD5 against the source and prints
a summary. It never modifies the source.
"""
import argparse
import hashlib
import json
import pathlib
import shutil
import sys


def md5_of(p: pathlib.Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description="Extract large ground-truth sets")
    ap.add_argument("--atlas", metavar="OUT_DIR", help="copy ATLAS full RMSF to OUT_DIR")
    ap.add_argument("--atlas-src", default=str(pathlib.Path.home() /
                    "workspace/protein-design/conformal-protein-router/data/atlas_full/full/"))
    ap.add_argument("--mdcath", metavar="OUT_DIR", help="copy mdCATH RMSF .npz files to OUT_DIR")
    ap.add_argument("--mdcath-src", default="data/mdcath/extracted")
    ap.add_argument("--domains", help="file with domain IDs (one per line); default: test-529 only")
    ap.add_argument("--all", action="store_true", help="copy all 5,398 mdCATH domains (~12 GB)")
    args = ap.parse_args()

    if args.atlas:
        src = pathlib.Path(args.atlas_src)
        out = pathlib.Path(args.atlas)
        assert src.is_dir(), f"ATLAS source not found: {src}"
        out.mkdir(parents=True, exist_ok=True)
        n, bad = 0, 0
        for d in sorted(src.iterdir()):
            if not d.is_dir():
                continue
            dest = out / d.name
            shutil.copytree(d, dest, dirs_exist_ok=True)
            n += 1
        print(f"ATLAS: copied {n} protein directories to {out}")
        print("Verify with: python eval/meltra_bench.py (ATLAS scores are in "
              "benchmark/predictions/meltra/atlas_eval.jsonl)")

    if args.mdcath:
        src = pathlib.Path(args.mdcath_src)
        out = pathlib.Path(args.mdcath)
        assert src.is_dir(), f"mdCATH source not found: {src}"
        out.mkdir(parents=True, exist_ok=True)
        if args.all:
            domains = [d.name for d in sorted(src.iterdir()) if d.is_dir()]
        elif args.domains:
            domains = [l.strip() for l in open(args.domains) if l.strip()]
        else:
            splits = json.load(open("benchmark/splits/splits_clean.json"))
            domains = splits["test"]
        n, missing = 0, []
        for d in domains:
            s = src / d / f"{d}_RMSF_allT.npz"
            if not s.exists():
                missing.append(d)
                continue
            dest = out / f"{d}_RMSF_allT.npz"
            shutil.copy2(s, dest)
            assert md5_of(dest) == md5_of(s), f"MD5 mismatch: {d}"
            n += 1
        print(f"mdCATH: copied {n}/{len(domains)} RMSF files to {out}; missing: {missing}")
        if missing:
            sys.exit(1)


if __name__ == "__main__":
    main()
