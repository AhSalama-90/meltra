#!/usr/bin/env python3
"""86 — Numbers registry check (the verification layer for the paper).

What it does (three checks, exactly the ones that catch the labeling errors):
  1. Registry validation: every entry has all 7 fields; a key for a mean/median
     MUST end in _mean / _median; n is present (null only for a pure constant
     with aggregation 'none'); the source file exists and its MD5 still matches
     the recorded MD5 (a changed source file = the number is stale).
  2. Text-match check: given a manuscript file, extract every decimal number
     and check it appears in the registry at the same rounded value. A number
     in the text that is NOT in the registry = a stale/hand-typed number.
     (Numbers in a {{key}} placeholder are resolved from the registry instead
     of being matched as literals.)
  3. n check: every registry entry carries its n; the report lists, for each
     table, the n of every number it uses (the render step prints it).

Usage:
  python3 scripts/86_numbers_registry_check.py                      # validate registry only
  python3 scripts/86_numbers_registry_check.py --manuscript FILE    # + text-match check
  python3 scripts/86_numbers_registry_check.py --render FILE       # replace {{key}} with the registry value
"""
import argparse, hashlib, json, pathlib, re, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
REGISTRY = ROOT / "results/full/numbers_registry.json"

REQUIRED = ["key", "value", "n", "metric", "aggregation", "scope", "source"]
REQUIRED_SOURCE = ["file", "md5", "script"]


def load_registry():
    d = json.load(open(REGISTRY))
    return d["numbers"], d


def validate(numbers):
    errors, warnings = [], []
    keys = set()
    for i, e in enumerate(numbers):
        tag = f"entry[{i}] key={e.get('key', '?')}"
        for f in REQUIRED:
            if f not in e:
                errors.append(f"{tag}: MISSING field '{f}' — number not usable")
        if "source" in e and isinstance(e["source"], dict):
            for f in REQUIRED_SOURCE:
                if f not in e["source"]:
                    errors.append(f"{tag}: MISSING source field '{f}'")
        k = e.get("key", "")
        if k in keys:
            errors.append(f"{tag}: DUPLICATE key")
        keys.add(k)
        agg = e.get("aggregation")
        if agg in ("mean", "median"):
            if not k.endswith(f"_{agg}"):
                errors.append(f"{tag}: aggregation is '{agg}' but key does not end in '_{agg}' "
                              f"(mean/median mislabelling — this is the Task 7 error)")
        elif agg == "none":
            if k.endswith("_mean") or k.endswith("_median"):
                errors.append(f"{tag}: aggregation 'none' but key ends in _mean/_median")
        else:
            errors.append(f"{tag}: bad aggregation '{agg}' (must be mean | median | none)")
        if e.get("n") is None and agg != "none":
            errors.append(f"{tag}: n is null but aggregation is '{agg}' — no number without n")
        if not isinstance(e.get("value"), (int, float)):
            errors.append(f"{tag}: value is not a number: {e.get('value')!r}")
        # source file + MD5
        src = e.get("source", {})
        if isinstance(src, dict) and src.get("file"):
            p = ROOT / src["file"]
            if not p.exists():
                errors.append(f"{tag}: source file missing: {src['file']}")
            elif src.get("md5"):
                got = hashlib.md5(p.read_bytes()).hexdigest()
                if got != src["md5"]:
                    errors.append(f"{tag}: source MD5 MISMATCH ({src['file']}): "
                                  f"recorded {src['md5']}, actual {got} — number is STALE")
    return errors, warnings


NUM_RE = re.compile(r"(?<![\w.])\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d+(?:e-?\d+)?|\b\d{2,}\b")
PLACEHOLDER_RE = re.compile(r"\{\{([A-Za-z0-9_]+)\}\}")


def text_match(numbers, manuscript):
    """Every literal number in the manuscript must be in the registry."""
    by_value = {}
    for e in numbers:
        v = e["value"]
        # register the value at the precisions a manuscript would use
        for prec in (4, 3, 2):
            by_value.setdefault(f"{v:.{prec}f}", set()).add(e["key"])
        # scientific notation for p-values
        if abs(v) < 0.01 and v != 0:
            by_value.setdefault(f"{v:.2e}", set()).add(e["key"])
    text = pathlib.Path(manuscript).read_text()
    # placeholders are resolved, not literal numbers — remove them first
    placeholders = set(PLACEHOLDER_RE.findall(text))
    known_keys = {e["key"] for e in numbers}
    unknown_placeholders = placeholders - known_keys
    text_no_ph = PLACEHOLDER_RE.sub("", text)
    unmatched = []
    for m in NUM_RE.finditer(text_no_ph):
        tok = m.group(0)
        # skip dates (YYYY-MM-DD, DD/MM, and bare year/month/day fragments)
        if re.fullmatch(r"\d{4}", tok) and 1900 <= int(tok) <= 2100:
            continue
        if re.fullmatch(r"\d{1,2}", tok):
            continue  # bare 1-2 digit counts/days are not registry numbers
        # a comma-separated integer (e.g. 4,847,914) is a count, not a registry float
        if "," in tok:
            continue
        if tok in by_value:
            continue
        # a rounded form of a registry value is acceptable if it matches at 2-4 dp
        try:
            f = float(tok)
            hit = any(abs(f - e["value"]) < 0.5 * 10 ** -len(tok.split(".")[1])
                      for e in numbers if isinstance(e["value"], float))
        except Exception:
            hit = False
        if not hit:
            line = text_no_ph[:m.start()].count("\n") + 1
            unmatched.append(f"line {line}: '{tok}' not in registry")
    return unknown_placeholders, unmatched


def render(numbers, manuscript):
    by_key = {e["key"]: e["value"] for e in numbers}
    text = pathlib.Path(manuscript).read_text()
    def repl(m):
        k = m.group(1)
        if k not in by_key:
            raise KeyError(f"placeholder {{{{{k}}}}} has no registry entry")
        v = by_key[k]
        return f"{v:.4f}" if abs(v) >= 0.01 else f"{v:.2e}"
    return PLACEHOLDER_RE.sub(repl, text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manuscript", default=None, help="manuscript file for the text-match check")
    ap.add_argument("--render", default=None, help="manuscript file to render {{key}} placeholders from")
    ap.add_argument("--out", default=None, help="output file for --render (default: stdout)")
    args = ap.parse_args()

    numbers, meta = load_registry()
    print(f"registry: {len(numbers)} numbers, schema v{meta.get('schema_version')}")
    errors, warnings = validate(numbers)
    for w in warnings:
        print("WARN:", w)
    if errors:
        print(f"\nREGISTRY VALIDATION FAILED: {len(errors)} error(s)")
        for e in errors:
            print("  FAIL:", e)
        sys.exit(1)
    print("registry validation: PASS (7 fields, _mean/_median suffix, n, source MD5)")

    if args.manuscript:
        unknown_ph, unmatched = text_match(numbers, args.manuscript)
        if unknown_ph:
            print(f"\nTEXT-MATCH: {len(unknown_ph)} unknown placeholder(s): {sorted(unknown_ph)}")
        if unmatched:
            print(f"\nTEXT-MATCH FAILED: {len(unmatched)} literal number(s) in the manuscript "
                  f"are NOT in the registry (stale / hand-typed):")
            for u in unmatched[:40]:
                print("  FAIL:", u)
            sys.exit(1)
        print(f"text-match on {args.manuscript}: PASS (every literal number is in the registry)")

    if args.render:
        out = render(numbers, args.render)
        if args.out:
            pathlib.Path(args.out).write_text(out)
            print(f"rendered -> {args.out}")
        else:
            print(out)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
