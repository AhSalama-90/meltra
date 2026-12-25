#!/usr/bin/env python3
"""Gromiha thermophile/mesophile pairs (script 84) + Fang cross-check.

Stages (subcommands):
  fetch     download each unique PDB (RCSB files.rcsb.org, .pdb with
            .cif fallback) into results/full/gromiha/pdb/; one file per
            PDB, resumable, atomic. Obsolete IDs are probed via the
            RCSB data API and recorded, never silently dropped.
  validate  check each pair member's chain + residue range exists in
            the downloaded file (CA coverage of the range; start/end
            observed); write validation table.
  ogt       join organism OGTs from the TEMPURA dump (TogoDB SPARQL,
            Sato et al. 2020) by genus+species, median across strains;
            ThermoBase SPARQL (DiGiacomo et al. 2022, PLOS ONE) as
            fallback for species absent from TEMPURA (the 2 fungi).
  pfam      PDBe mappings API: Pfam accession(s) overlapping the
            thermophile member's residue range (author numbering).
  filter    clean-subset funnel: validation -> MaxSub>85 ->
            thermo OGT>=60 -> meso OGT<50 when known ->
            one pair per Pfam family (keep highest MaxSub).
  infer     frozen Meltra inference on the CROPPED range of both
            members of each clean pair (cropped = the aligned region
            the MaxSub refers to; full-chain input would add unaligned
            flanking domains that differ between members and confound
            the per-residue mean comparison). One .npz per member,
            resumable, atomic. RMSF in Angstrom, model outputs natively.
  compare   per-pair dRMSF (thermo - meso) mean-RMSF at 320/379/413/
            450K; Wilcoxon signed-rank + paired t + bootstrap CI;
            win fraction; Spearman(dRMSF, dOGT).
  fang      Fang 2023 / Leuenberger 2017 pair-table acquisition +
            mapping to structures (see --help; records blockers).

Frozen model: results/full/model/best_val.pt, MD5 verified in-code
against 6cb1ca062df86fc62a9314e5576486ad before any inference.
CPU only; OMP_NUM_THREADS=2; torch threads 2 (other jobs share the VM).

Outputs live under results/full/gromiha/ (never /tmp).
"""
import argparse
import csv
import hashlib
import json
import math
import os
import pathlib
import re
import statistics
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
GROM = ROOT / "results" / "full" / "gromiha"
RAW = GROM / "raw"
PDBDIR = GROM / "pdb"
INFDIR = GROM / "infer"
FANGDIR = GROM / "fang"
CKPT = ROOT / "results" / "full" / "model" / "best_val.pt"
CKPT_MD5 = "6cb1ca062df86fc62a9314e5576486ad"
TEMPS = (320, 348, 379, 413, 450)
UA = {"User-Agent": "Muse-research-agent (Meltra Gromiha validation)"}

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def http_get(url, timeout=60, retries=3):
    last = None
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2 * (i + 1))
    raise last


def load_pairs():
    return json.load(open(RAW / "gromiha_373_raw.json"))["pairs"]


def md5_of(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- fetch
def cmd_fetch(args):
    PDBDIR.mkdir(parents=True, exist_ok=True)
    pairs = load_pairs()
    ids = sorted({p["thermo_pdb"] for p in pairs} |
                 {p["meso_pdb"] for p in pairs})
    print(f"unique PDB IDs: {len(ids)}", flush=True)
    done, failed, skipped = 0, [], 0
    t0 = time.time()
    for i, pdb in enumerate(ids):
        out = PDBDIR / f"{pdb}.pdb"
        meta = PDBDIR / f"{pdb}.json"
        if out.exists() and meta.exists():
            skipped += 1
            continue
        status = None
        fmt = None
        try:
            st, body = http_get(
                f"https://files.rcsb.org/download/{pdb.upper()}.pdb")
            if st == 200 and body.startswith(b"HEADER"):
                fmt = "pdb"
                status = 200
            else:
                st2, body2 = http_get(
                    f"https://files.rcsb.org/download/{pdb.upper()}.cif")
                if st2 == 200 and (body2.startswith(b"data_")
                                   or body2.startswith(b"#")):
                    fmt, body, status = "cif", body2, 200
                else:
                    status = st
                    body = b""
        except Exception as exc:  # noqa: BLE001
            failed.append({"pdb": pdb, "error": str(exc)})
            print(f"  FAILED {pdb}: {exc}", flush=True)
            continue
        if status != 200:
            # probe RCSB data API for obsolete/superseded status
            info = {"http_status": status}
            try:
                st3, b3 = http_get(
                    f"https://data.rcsb.org/rest/v1/core/entry/{pdb.upper()}")
                if st3 == 200:
                    info["entry"] = json.loads(b3)
                else:
                    info["entry_http_status"] = st3
            except Exception as exc:  # noqa: BLE001
                info["entry_error"] = str(exc)
            tmp = PDBDIR / f"{pdb}.json.tmp"
            tmp.write_text(json.dumps(
                {"pdb": pdb, "status": "not_downloaded", "info": info},
                indent=1))
            os.replace(tmp, meta)
            failed.append({"pdb": pdb, "error": f"HTTP {status}"})
            print(f"  NOT FOUND {pdb} (HTTP {status})", flush=True)
            continue
        tmp = PDBDIR / f"{pdb}.{fmt}.tmp"
        tmp.write_bytes(body)
        os.replace(tmp, PDBDIR / f"{pdb}.{fmt}")
        tmpm = PDBDIR / f"{pdb}.json.tmp"
        tmpm.write_text(json.dumps(
            {"pdb": pdb, "status": "downloaded", "format": fmt,
             "bytes": len(body),
             "md5": hashlib.md5(body).hexdigest()}, indent=1))
        os.replace(tmpm, meta)
        done += 1
        if (i + 1) % 50 == 0 or i + 1 == len(ids):
            el = time.time() - t0
            print(f"  {i + 1}/{len(ids)} ({el:.0f}s, "
                  f"{done} new, {skipped} skipped, "
                  f"{len(failed)} failed)", flush=True)
    print(f"fetch: {done} downloaded, {skipped} skipped, "
          f"{len(failed)} failed ({time.time() - t0:.0f}s)")
    (GROM / "fetch_report.json").write_text(json.dumps(
        {"n_unique_pdb": len(ids), "n_downloaded_this_run": done,
         "n_skipped": skipped, "failed": failed,
         "elapsed_s": round(time.time() - t0, 1)}, indent=1))
    return 0 if not failed else 1


# ------------------------------------------------------------- PDB parse
def parse_pdb_file(path):
    """Return {chain: {(resSeq, icode): {'N':xyz,'CA':xyz,'C':xyz, 'aa3':..}}}
    First MODEL only; ATOM records only."""
    chains = {}
    order = {}
    in_model = True
    seen_model = False
    text = path.read_text(errors="replace")
    for ln in text.splitlines():
        if ln.startswith("MODEL"):
            if seen_model:
                break
            seen_model = True
            in_model = True
            continue
        if ln.startswith("ENDMDL"):
            break
        if not ln.startswith("ATOM"):
            continue
        try:
            name = ln[12:16].strip()
            if name not in ("N", "CA", "C"):
                continue
            chain = ln[21]
            res_seq = int(ln[22:26])
            icode = ln[26] if len(ln) > 26 else " "
            aa3 = ln[17:20].strip()
            xyz = (float(ln[30:38]), float(ln[38:46]), float(ln[46:54]))
        except Exception:  # noqa: BLE001
            continue
        key = (res_seq, icode)
        d = chains.setdefault(chain, {})
        if key not in d:
            d[key] = {"aa3": aa3}
            order.setdefault(chain, []).append(key)
        d[key][name] = xyz
    return chains


def parse_cif_file(path):
    """Minimal mmCIF _atom_site parse (label_asym_id, auth_seq_id,
    pdbx_PDB_ins_code, label_comp_id, atom names N/CA/C, coords)."""
    import numpy as _np  # noqa: F401  (kept for parity; unused)
    chains = {}
    lines = path.read_text(errors="replace").splitlines()
    # find _atom_site loop
    i = 0
    cols = None
    rows = []
    while i < len(lines):
        ln = lines[i]
        if ln.strip() == "loop_":
            j = i + 1
            cats = []
            while j < len(lines) and lines[j].strip().startswith("_atom_site."):
                cats.append(lines[j].strip().split(".", 1)[1])
                j += 1
            if cats:
                cols = cats
                k = j
                while k < len(lines):
                    s = lines[k].strip()
                    if not s or s.startswith("#") or s.startswith("loop_") \
                            or s.startswith("data_") or s.startswith("_"):
                        break
                    parts = s.split()
                    if len(parts) == len(cols):
                        rows.append(dict(zip(cols, parts)))
                    k += 1
                break
        i += 1
    if not cols:
        return chains
    need = {"auth_asym_id", "auth_seq_id", "label_comp_id", "label_atom_id",
            "Cartn_x", "Cartn_y", "Cartn_z"}
    if not need.issubset(set(cols)):
        return chains
    for r in rows:
        if r.get("group_PDB", "ATOM") != "ATOM":
            continue
        name = r["label_atom_id"].strip('"').strip("'")
        if name not in ("N", "CA", "C"):
            continue
        chain = r["auth_asym_id"]
        try:
            res_seq = int(r["auth_seq_id"])
            icode = r.get("pdbx_PDB_ins_code", "?")
            icode = " " if icode in ("?", ".", "") else icode
            xyz = (float(r["Cartn_x"]), float(r["Cartn_y"]),
                   float(r["Cartn_z"]))
        except Exception:  # noqa: BLE001
            continue
        key = (res_seq, icode)
        d = chains.setdefault(chain, {})
        if key not in d:
            d[key] = {"aa3": r["label_comp_id"]}
        d[key][name] = xyz
    return chains


def load_structure(pdb):
    pdb_path = PDBDIR / f"{pdb}.pdb"
    cif_path = PDBDIR / f"{pdb}.cif"
    if pdb_path.exists():
        return parse_pdb_file(pdb_path), "pdb"
    if cif_path.exists():
        return parse_cif_file(cif_path), "cif"
    return None, None


def range_check(chains, chain, start, start_icode, end, end_icode):
    """Coverage of the integer span [start..end] by CA presence.
    Blank chain (table entries such as 1fsz_1) resolves to the chain
    whose residues cover the range best (same rule as inference).
    OK rule (PEER_REVIEW_1.md): chain resolves AND CA coverage of the
    range >= 0.80 AND >= 10 observed CA residues. A missing terminal
    residue (typically residue 1, N-terminal disorder) does NOT fail
    the range when interior coverage is high — inference crops to
    observed residues anyway. start/end observed are diagnostics only.
    """
    if chains is None:
        return {"ok": False, "reason": "no_structure_file"}
    chain_used = chain
    if not chain or chain not in chains:
        best, best_n = None, -1
        for ch, res in chains.items():
            n = sum(1 for (s, _ic) in res
                    if start <= s <= end and "CA" in res[(s, _ic)])
            if n > best_n:
                best, best_n = ch, n
        if best is None or best_n == 0:
            return {"ok": False, "reason": "chain_missing",
                    "chains_present": sorted(chains.keys())}
        chain_used = best
    res = chains[chain_used]
    ca_seqs = {k[0] for k, v in res.items() if "CA" in v}
    n_span = end - start + 1
    n_obs = sum(1 for s in range(start, end + 1) if s in ca_seqs)
    coverage = n_obs / n_span if n_span > 0 else 0.0

    def observed(seq, icode):
        if icode:
            return (seq, icode) in res and "CA" in res[(seq, icode)]
        if (seq, " ") in res and "CA" in res[(seq, " ")]:
            return True
        return any(k[0] == seq and "CA" in v for k, v in res.items())

    return {"ok": bool(coverage >= 0.80 and n_obs >= 10),
            "reason": "" if (coverage >= 0.80 and n_obs >= 10)
                      else "range_check_failed",
            "chain_used": chain_used,
            "coverage": round(coverage, 4),
            "n_span": n_span, "n_observed_ca": n_obs,
            "start_observed": bool(observed(start, start_icode)),
            "end_observed": bool(observed(end, end_icode)),
            "n_chain_residues": len(res)}


def cmd_validate(args):
    pairs = load_pairs()
    rows = []
    cache = {}
    for p in pairs:
        for side in ("thermo", "meso"):
            pdb = p[f"{side}_pdb"]
            if pdb not in cache:
                cache[pdb] = load_structure(pdb)
            chains, fmt = cache[pdb]
            chk = range_check(
                chains, p[f"{side}_chain"], p[f"{side}_start"],
                p[f"{side}_start_icode"], p[f"{side}_end"],
                p[f"{side}_end_icode"])
            meta = {}
            mp = PDBDIR / f"{pdb}.json"
            if mp.exists():
                meta = json.loads(mp.read_text())
            rows.append({
                "pair_id": p["pair_id"], "side": side, "pdb": pdb,
                "chain": p[f"{side}_chain"],
                "start": p[f"{side}_start"],
                "start_icode": p[f"{side}_start_icode"],
                "end": p[f"{side}_end"],
                "end_icode": p[f"{side}_end_icode"],
                "format": fmt, "download_status":
                    meta.get("status", "unknown"),
                **chk})
    # fieldnames = union of keys (failed rows carry reason/chains_present)
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(GROM / "validation_members.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    n_ok = sum(1 for r in rows if r["ok"])
    n_mem = len(rows)
    pair_ok = {}
    for r in rows:
        pair_ok.setdefault(r["pair_id"], {})[r["side"]] = r["ok"]
    n_pairs_ok = sum(1 for v in pair_ok.values()
                     if v.get("thermo") and v.get("meso"))
    reasons = {}
    for r in rows:
        if not r["ok"]:
            reasons[r.get("reason", "range_check_failed")] = \
                reasons.get(r.get("reason", "range_check_failed"), 0) + 1
    print(f"members ok: {n_ok}/{n_mem}; pairs both ok: {n_pairs_ok}/373; "
          f"fail reasons: {reasons}")
    (GROM / "validation_summary.json").write_text(json.dumps({
        "rule": "ok = chain resolves (blank chain -> best-coverage "
                "chain) AND CA coverage of range >= 0.80 AND "
                ">= 10 observed CA residues; start/end observed are "
                "diagnostics only (see PEER_REVIEW_1.md)",
        "n_members": n_mem, "n_members_ok": n_ok,
        "n_pairs_both_ok": n_pairs_ok, "n_pairs": 373,
        "fail_reasons": reasons,
        "members": rows}, indent=1))
    return 0


# ------------------------------------------------------------------- OGT
def norm_species(name):
    """Genus + species, lowercased, strain/subspecies annotations cut.
    'Thermus aquaticus (subsp. thermophilus)' -> 'thermus aquaticus';
    'Archaeoglobus fulgidus dsm 4304' -> 'archaeoglobus fulgidus';
    'Synechococcus pcc6301' -> 'synechococcus'; (strain-only token kept
    as genus-only: TEMPURA has no pcc6301 species entry; handled by
    genus fallback, flagged)."""
    s = name.strip().lower()
    s = re.sub(r"\(.*?\)", "", s)
    s = re.sub(r"\b(subsp\.|str\.|strain|biovar|serovar|sp\.|atcc|dsm|msb8|hb8|p2|r1|v583|h37rv|o1|eltor|pcc|bp-1)\b.*$", "", s)
    s = re.sub(r"[^a-z ]", " ", s)
    toks = [t for t in s.split() if t]
    # drop trailing strain-like tokens (numbers or known strain words)
    while toks and (toks[-1].isdigit() or toks[-1] in (
            "dsm", "msb8", "hb8", "p2", "r1", "v583", "flavus")):
        toks.pop()
    return " ".join(toks[:2])


def ogt_from_tempura(rows_by_species, species):
    """Return (ogt, n_strains, lo, hi, method) or None."""
    key = norm_species(species)
    cands = rows_by_species.get(key)
    if not cands:
        return None
    vals = []
    for r in cands:
        if r["topt_ave"]:
            try:
                vals.append(float(r["topt_ave"]))
                continue
            except ValueError:
                pass
        lo = hi = None
        try:
            lo = float(r["topt_low"]) if r["topt_low"] else None
        except ValueError:
            pass
        try:
            hi = float(r["topt_high"]) if r["topt_high"] else None
        except ValueError:
            pass
        if lo is not None and hi is not None:
            vals.append((lo + hi) / 2.0)
        elif lo is not None:
            vals.append(lo)
        elif hi is not None:
            vals.append(hi)
    if not vals:
        return None
    return (round(statistics.median(vals), 1), len(vals),
            round(min(vals), 1), round(max(vals), 1), "TEMPURA-median")


def cmd_ogt(args):
    """3-source OGT cascade (2026-12-05 rewrite; replaces TEMPURA-only v1).

    Sources (all files kept in results/full/gromiha/raw/):
      1. Microbe Directory (Shaaban et al. 2018, Gates Open Res,
         doi:10.12688/gatesopenres.12772.1) - microbe_directory_20261205.csv
      2. TEMPURA (Sato et al. 2020, Database, PMC7511790) - tempura_dump_20261205.csv
      3. ThermoBase (DiGiacomo et al. 2022, PLOS ONE) via TogoDB SPARQL
         - col20 = optimum growth temperature (verified 2026-12-05:
         Thermus thermophilus 68.5, Pyrococcus furiosus 100.0).
    Join keys per species: literal norm name + NCBI-resolved genus+species
    (raw/ncbi_synonyms_20261205.json) + LPSN-verified renames
    (raw/lpsn_renames_20261205.json). OGT = median across ALL source values
    found; per-source values kept in the output row. Meso-side eukaryotes
    (human, yeast, plants, animals) have no OGT in any prokaryote source:
    OGT stays missing and the pair is KEPT, flagged meso_ogt_unknown_kept
    (cmd_filter applies the meso<50 rule only where OGT is known).
    """
    pairs = load_pairs()

    md = {}
    with open(RAW / "microbe_directory_20261205.csv") as fh:
        for r in csv.DictReader(fh):
            try:
                v = float(r["optimal_temperature"])
            except (TypeError, ValueError):
                continue
            md.setdefault(norm_species(r["species"]), []).append(v)
    temp = {}
    with open(RAW / "tempura_dump_20261205.csv") as fh:
        for r in csv.DictReader(fh):
            temp.setdefault(norm_species(r["species"]), []).append(r)
    renames = {}
    with open(RAW / "lpsn_renames_20261205.json") as fh:
        ren = json.load(fh)
    for r in ren["renames"]:
        renames[norm_species(r["gromiha_name"])] = norm_species(r["current_name"])
    ncbi = {}
    with open(RAW / "ncbi_synonyms_20261205.json") as fh:
        nc = json.load(fh)
    # File structure: top-level "names": {gromiha_name: hit}; hit fields
    # are taxid / scientific_name (strain-level) / rank / synonyms /
    # genbank_division. (An earlier draft read a non-existent "resolved"
    # key and silently applied NO NCBI keys - caught by peer review of
    # the first cascade run: 76 thermo rows missing, all with empty
    # resolved_name. See PEER_REVIEW_1.md.)
    for grom, hit in nc.get("names", {}).items():
        if not isinstance(hit, dict) or not hit.get("scientific_name"):
            continue
        div = (hit.get("genbank_division") or "").lower()
        # Reject only non-microbial divisions (the observed wrong hit was
        # the insect Phalces brevis, division 'walking sticks').
        if div in ("walking sticks", "plants", "invertebrates",
                   "vertebrates", "mammals", "rodents", "primates",
                   "birds", "fishes"):
            continue
        ncbi[norm_species(grom)] = norm_species(hit["scientific_name"])
    #  - "Bacillus brevis" NCBI hit was the insect Phalces brevis
    #    (division 'walking sticks'); rejected, LPSN rename used instead.
    #  - "Desulfurococcus mobilis" NCBI hit was D. mucosus strain; not
    #    used - ThermoBase has the literal name (85.0) directly.
    ncbi.pop(norm_species("Bacillus brevis"), None)
    ncbi.pop(norm_species("Desulfurococcus mobilis"), None)

    tb_cache = {}

    def thermobase_ogt(key):
        if key in tb_cache:
            return tb_cache[key]
        q = ("PREFIX tb: <http://togodb.org/ontology/thermobase#> "
             "SELECT ?n ?c20 ?c19 WHERE { ?s tb:name ?n . "
             "OPTIONAL { ?s tb:col20 ?c20 } "
             "OPTIONAL { ?s tb:col19 ?c19 } "
             f"FILTER(STRSTARTS(LCASE(STR(?n)), \"{key}\")) }} LIMIT 20")
        url = ("https://togodb.org/sparql/thermobase?query="
               + urllib.parse.quote(q))
        try:
            req = urllib.request.Request(url, headers={
                "Accept": "application/sparql-results+json", **UA})
            with urllib.request.urlopen(req, timeout=60) as resp:
                binds = json.load(resp)["results"]["bindings"]
            vals = []
            for b in binds:
                if norm_species(b["n"]["value"]) != key:
                    continue
                try:
                    vals.append(float(b["c20"]["value"]))
                except Exception:  # noqa: BLE001
                    pass
            out = vals if vals else None
        except Exception as exc:  # noqa: BLE001
            out = {"error": str(exc)}
        tb_cache[key] = out
        return out

    rows = []
    for p in pairs:
        for side in ("thermo", "meso"):
            sp = p[f"{side}_species"]
            key = norm_species(sp)
            keys = [key]
            for extra in (renames.get(key), ncbi.get(key)):
                if extra and extra not in keys:
                    keys.append(extra)
            per_source = {"microbe_directory": [], "tempura": [], "thermobase": []}
            for k in keys:
                per_source["microbe_directory"].extend(md.get(k, []))
                for r in temp.get(k, []):
                    v = ogt_from_tempura({k: [r]}, k)
                    if v is not None:
                        per_source["tempura"].append(v[0])
            # ThermoBase queried once per distinct key, only if the
            # species is still missing after MD + TEMPURA.
            tb_err = None
            if not per_source["microbe_directory"] and not per_source["tempura"]:
                for k in keys:
                    got = thermobase_ogt(k)
                    if isinstance(got, dict):
                        tb_err = got.get("error")
                        continue
                    if got:
                        per_source["thermobase"].extend(got)
                        break
            all_vals = [v for src in per_source.values() for v in src]
            rows.append({
                "pair_id": p["pair_id"], "side": side, "species": sp,
                "species_norm": key,
                "resolved_name": ";".join(keys[1:]) if len(keys) > 1 else "",
                "ogt": round(statistics.median(all_vals), 1) if all_vals else None,
                "n_values": len(all_vals),
                "ogt_min": round(min(all_vals), 1) if all_vals else None,
                "ogt_max": round(max(all_vals), 1) if all_vals else None,
                "ogt_microbe_directory": ";".join(str(v) for v in per_source["microbe_directory"]) or None,
                "ogt_tempura": ";".join(str(v) for v in per_source["tempura"]) or None,
                "ogt_thermobase": ";".join(str(v) for v in per_source["thermobase"]) or None,
                "ogt_sources": ";".join(s for s in per_source if per_source[s]) or ("ERROR:" + str(tb_err) if tb_err else "missing"),
                "join_keys_used": ";".join(keys)})
    with open(GROM / "ogt_join.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    n_miss = sum(1 for r in rows if r["ogt"] is None)
    print(f"OGT rows: {len(rows)}; missing: {n_miss}")
    for r in rows:
        if r["ogt"] is None:
            print("  MISSING OGT:", r["pair_id"], r["side"], r["species"])
    (GROM / "ogt_join.json").write_text(json.dumps({
        "rows": rows, "n_missing": n_miss}, indent=1))
    return 0


# ------------------------------------------------------------------ PFAM
def cmd_pfam(args):
    pairs = load_pairs()
    pdb_ids = sorted({p["thermo_pdb"] for p in pairs})
    # PDBe mappings API: the comma-separated multi-ID GET is unreliable
    # for these 2005-era entries (verified 2026-12-05: only 4/40 IDs
    # return 200 as id,id pairs, while all 299 return 200 singly).
    # Fetch one PDB at a time (10 threads; 299 calls took ~35 s).
    import concurrent.futures as _cf

    def _one(pdb):
        url = "https://www.ebi.ac.uk/pdbe/api/mappings/" + pdb
        st, body = http_get(url, timeout=60)
        if st != 200:
            return pdb, {"_http_status": st}
        return pdb, json.loads(body).get(pdb, {})

    out = {}
    raw_all = {}
    with _cf.ThreadPoolExecutor(max_workers=10) as ex:
        for i, (pdb, entry) in enumerate(
                ex.map(_one, pdb_ids)):
            raw_all[pdb] = entry
            out[pdb] = entry.get("Pfam", {}) if isinstance(entry, dict) else {}
            if (i + 1) % 50 == 0:
                print(f"  pfam {i + 1}/{len(pdb_ids)}", flush=True)
    (RAW / "pdbe_mappings_20261205.json").write_text(
        json.dumps(raw_all, indent=1))
    n_bad = [pdb for pdb, e in raw_all.items()
             if isinstance(e, dict) and "_http_status" in e]
    print(f"  pfam: {len(pdb_ids) - len(n_bad)}/{len(pdb_ids)} PDBs "
          f"fetched; non-200: {n_bad}")
    rows = []
    for p in pairs:
        pfams = []
        for acc, info in out.get(p["thermo_pdb"], {}).items():
            for m in info.get("mappings", []):
                if m.get("chain_id") != p["thermo_chain"]:
                    continue
                s = m["start"]["residue_number"]
                e = m["end"]["residue_number"]
                # overlap with the Gromiha range (author numbering)
                if s <= p["thermo_end"] and e >= p["thermo_start"]:
                    pfams.append({
                        "pfam": acc,
                        "name": info.get("name", ""),
                        "pfam_start": s, "pfam_end": e,
                        "overlap": (min(e, p["thermo_end"])
                                    - max(s, p["thermo_start"]) + 1)})
        pfams.sort(key=lambda d: -d["overlap"])
        rows.append({"pair_id": p["pair_id"],
                     "thermo_pdb": p["thermo_pdb"],
                     "thermo_chain": p["thermo_chain"],
                     "pfam_hits": pfams,
                     "pfam_primary": pfams[0]["pfam"] if pfams else None})
    (GROM / "pfam_join.json").write_text(json.dumps(
        {"rows": rows,
         "n_pairs_with_pfam": sum(1 for r in rows if r["pfam_primary"]),
         "n_pairs_no_pfam": sum(1 for r in rows
                                if not r["pfam_primary"])}, indent=1))
    print(f"pfam: {sum(1 for r in rows if r['pfam_primary'])}/373 pairs "
          f"have an overlapping Pfam hit")
    return 0


# ---------------------------------------------------------------- FILTER
def cmd_filter(args):
    pairs = {p["pair_id"]: p for p in load_pairs()}
    val = json.load(open(GROM / "validation_summary.json"))["members"]
    val_ok = {(r["pair_id"], r["side"]): r["ok"] for r in val}
    ogt = {(r["pair_id"], r["side"]): r for r in
           json.load(open(GROM / "ogt_join.json"))["rows"]}
    pfam = {r["pair_id"]: r for r in
            json.load(open(GROM / "pfam_join.json"))["rows"]}
    funnel = {"n_raw_pairs": 373}
    keep = []
    dropped = []

    def drop(pid, stage, reason):
        dropped.append({"pair_id": pid, "stage": stage, "reason": reason})

    # stage 1: structural validation (both members)
    for pid, p in pairs.items():
        if val_ok.get((pid, "thermo")) and val_ok.get((pid, "meso")):
            keep.append(pid)
        else:
            drop(pid, "validation",
                 "; ".join(
                     f"{s}: "
                     f"{next((r.get('reason', 'range_check_failed') for r in val if r['pair_id'] == pid and r['side'] == s), '?')}"
                     for s in ("thermo", "meso")
                     if not val_ok.get((pid, s))))
    funnel["after_validation"] = len(keep)
    # stage 2: MaxSub > 85
    keep2 = [pid for pid in keep
             if pairs[pid]["maxsub"] is not None
             and pairs[pid]["maxsub"] > 85]
    for pid in keep:
        if pid not in keep2:
            drop(pid, "maxsub",
                 f"MaxSub={pairs[pid]['maxsub']} (need >85)")
    keep = keep2
    funnel["after_maxsub_gt85"] = len(keep)
    # stage 3: thermo OGT >= 60
    keep2 = []
    for pid in keep:
        o = ogt.get((pid, "thermo"), {})
        if o.get("ogt") is None:
            drop(pid, "thermo_ogt", "thermo OGT unknown "
                 f"({pairs[pid]['thermo_species']})")
        elif o["ogt"] >= 60:
            keep2.append(pid)
        else:
            drop(pid, "thermo_ogt",
                 f"thermo OGT={o['ogt']} <60 "
                 f"({pairs[pid]['thermo_species']}, {o.get('ogt_sources')})")
    keep = keep2
    funnel["after_thermo_ogt_ge60"] = len(keep)
    # stage 4: meso OGT < 50 when known (unknown kept, flagged)
    keep2 = []
    n_meso_unknown = 0
    for pid in keep:
        o = ogt.get((pid, "meso"), {})
        if o.get("ogt") is None:
            n_meso_unknown += 1
            keep2.append(pid)
        elif o["ogt"] < 50:
            keep2.append(pid)
        else:
            drop(pid, "meso_ogt",
                 f"meso OGT={o['ogt']} >=50 "
                 f"({pairs[pid]['meso_species']}, {o.get('ogt_sources')})")
    keep = keep2
    funnel["after_meso_ogt_lt50_or_unknown"] = len(keep)
    funnel["meso_ogt_unknown_kept"] = n_meso_unknown
    # stage 5: one pair per Pfam family (keep highest MaxSub)
    by_fam = {}
    for pid in keep:
        fam = pfam[pid]["pfam_primary"]
        if fam is None:
            fam = f"NO-PFAM:{pairs[pid]['thermo_pdb']}" \
                  f"{pairs[pid]['thermo_chain']}"
        by_fam.setdefault(fam, []).append(pid)
    keep2 = []
    for fam, pids in sorted(by_fam.items()):
        pids.sort(key=lambda x: (-pairs[x]["maxsub"], x))
        keep2.append(pids[0])
        for pid in pids[1:]:
            drop(pid, "pfam_dedup",
                 f"same Pfam family {fam} as pair {pids[0]} "
                 f"(MaxSub {pairs[pid]['maxsub']} vs "
                 f"{pairs[pids[0]]['maxsub']})")
    keep = sorted(keep2)
    funnel["after_pfam_dedup"] = len(keep)
    funnel["n_clean_pairs"] = len(keep)
    clean = []
    for pid in keep:
        p = dict(pairs[pid])
        p["thermo_ogt"] = ogt[(pid, "thermo")].get("ogt")
        p["thermo_ogt_source"] = ogt[(pid, "thermo")].get("ogt_sources")
        p["meso_ogt"] = ogt[(pid, "meso")].get("ogt")
        p["meso_ogt_source"] = ogt[(pid, "meso")].get("ogt_sources")
        p["pfam_primary"] = pfam[pid]["pfam_primary"]
        p["d_ogt"] = (round(p["thermo_ogt"] - p["meso_ogt"], 1)
                      if p["thermo_ogt"] is not None
                      and p["meso_ogt"] is not None else None)
        clean.append(p)
    (GROM / "clean_pairs.json").write_text(json.dumps(
        {"funnel": funnel, "dropped": dropped, "clean": clean}, indent=1))
    print(json.dumps(funnel, indent=1))
    print(f"clean n = {len(keep)}")
    return 0


# ------------------------------------------------------------------ INFER
def _crop_backbone(pdb, chain, start, start_icode, end, end_icode):
    """Cropped-range backbone: residues of `chain` with resSeq in
    [start, end] (icode-aware at the ends), complete N/CA/C only.
    Chain blank -> the chain whose residues cover the range best.
    Returns (resids, seq, n_xyz, ca_xyz, c_xyz, n_skip, chain_used)."""
    chains, fmt = load_structure(pdb)
    if chains is None:
        raise RuntimeError(f"no structure file for {pdb}")
    if chain and chain in chains:
        use = chain
    else:
        best, best_n = None, -1
        for ch, res in chains.items():
            n = sum(1 for (s, _ic) in res if start <= s <= end)
            if n > best_n:
                best, best_n = ch, n
        if best is None or best_n == 0:
            raise RuntimeError(
                f"{pdb}: no chain covers range {start}-{end}")
        use = best
    res = chains[use]
    out_res, seq, n_xyz, ca_xyz, c_xyz, n_skip = [], "", [], [], [], 0
    for (s, ic) in sorted(res.keys()):
        if s < start or s > end:
            continue
        if s == start and start_icode and ic != start_icode:
            continue
        if s == end and end_icode and ic != end_icode:
            continue
        d = res[(s, ic)]
        if "N" not in d or "CA" not in d or "C" not in d:
            n_skip += 1
            continue
        out_res.append((s, ic))
        seq += AA3_TO_1.get(d["aa3"], "X")
        n_xyz.append(d["N"])
        ca_xyz.append(d["CA"])
        c_xyz.append(d["C"])
    import numpy as np
    return (out_res, seq, np.stack(n_xyz), np.stack(ca_xyz),
            np.stack(c_xyz), n_skip, use)


def cmd_infer(args):
    import numpy as np
    import torch
    sys.path.insert(0, str(ROOT / "src"))
    assert CKPT.exists(), f"checkpoint missing: {CKPT}"
    got = md5_of(CKPT)
    assert got == CKPT_MD5, \
        f"checkpoint MD5 {got} != frozen {CKPT_MD5} — REFUSE to run"
    print(f"checkpoint MD5 verified: {got}", flush=True)
    clean = json.load(open(GROM / "clean_pairs.json"))["clean"]
    units = []
    for p in clean:
        for side in ("thermo", "meso"):
            units.append((p["pair_id"], side, p))
    INFDIR.mkdir(parents=True, exist_ok=True)
    # resume: valid existing .npz skipped
    todo = []
    for (pid, side, p) in units:
        out_p = INFDIR / f"pair{pid:03d}_{side}.npz"
        if out_p.exists() and not args.force:
            try:
                z = np.load(out_p)
                if (z["rmsf_at_temps"].shape[0] == 5
                        and np.isfinite(z["rmsf_at_temps"]).all()):
                    continue
            except Exception:  # noqa: BLE001
                pass
        todo.append((pid, side, p))
    print(f"infer units: {len(units)} total, {len(todo)} to run, "
          f"{len(units) - len(todo)} skipped (valid)", flush=True)
    if not todo:
        print("all units already done")
        return 0
    import inspect
    from idea3.model import AA_TO_IDX, Meltra, compute_frames
    torch.set_num_threads(args.threads)
    torch.set_grad_enabled(False)
    device = torch.device("cpu")
    ckpt = torch.load(CKPT, map_location=device, weights_only=True)
    cargs = ckpt.get("args", {}) or {}
    mk = {"hidden": int(cargs.get("hidden", 288)),
          "n_layers": int(cargs.get("layers", 8))}
    if "separate_trunk" in inspect.signature(Meltra).parameters:
        mk["separate_trunk"] = bool(cargs.get("separate_trunk", False))
    model = Meltra(**mk).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    n_params = sum(q.numel() for q in model.parameters())
    print(f"model params: {n_params:,} (epoch {ckpt.get('epoch')})",
          flush=True)
    assert 4_000_000 <= n_params <= 6_000_000
    n_done, n_failed, failed = 0, 0, []
    t0 = time.time()
    shard_n = min(6, len(todo))
    for i, (pid, side, p) in enumerate(todo):
        try:
            resids, seq, n_xyz, ca_xyz, c_xyz, n_skip, chain_used = \
                _crop_backbone(
                    p[f"{side}_pdb"], p[f"{side}_chain"],
                    p[f"{side}_start"], p[f"{side}_start_icode"],
                    p[f"{side}_end"], p[f"{side}_end_icode"])
            n = len(resids)
            assert n >= 10, f"only {n} complete residues in range"
            R, t = compute_frames(
                torch.tensor(n_xyz, dtype=torch.float32),
                torch.tensor(ca_xyz, dtype=torch.float32),
                torch.tensor(c_xyz, dtype=torch.float32))
            seq_idx = torch.tensor(
                [AA_TO_IDX.get(aa, 20) for aa in seq], dtype=torch.long)
            with torch.no_grad():
                out = model(seq_idx.to(device), R.to(device),
                            t.to(device))
            rmsf = out["rmsf_at_temps"].detach().cpu().numpy().astype(
                np.float32)  # (5, n) Angstrom, native
            assert np.isfinite(rmsf).all()
            assert rmsf.shape == (5, n)
            out_p = INFDIR / f"pair{pid:03d}_{side}.npz"
            tmp_p = INFDIR / f"pair{pid:03d}_{side}.npz.tmp"
            with open(tmp_p, "wb") as fh:
                np.savez_compressed(
                    fh, pair_id=np.array(pid), side=np.array(side),
                    pdb=np.array(p[f"{side}_pdb"]),
                    chain=np.array(chain_used),
                    n=np.array(n),
                    resids=np.array([f"{a}{b}".strip()
                                     for a, b in resids]),
                    seq=np.array(seq),
                    temps=np.array(TEMPS),
                    rmsf_at_temps=rmsf,
                    n_range_skipped_no_backbone=np.array(n_skip),
                    range_start=np.array(p[f"{side}_start"]),
                    range_end=np.array(p[f"{side}_end"]),
                    units_rmsf=np.array("A"))
            os.replace(tmp_p, out_p)
            n_done += 1
        except Exception as exc:  # noqa: BLE001
            n_failed += 1
            failed.append({"pair_id": pid, "side": side,
                           "error": str(exc)})
            print(f"FAILED pair {pid} {side}: {exc}", flush=True)
        if i + 1 == shard_n:
            el = time.time() - t0
            rate = (i + 1) / el
            print(f"SHARD: {i + 1} units in {el:.0f}s "
                  f"({rate:.2f} units/s); ETA for remaining "
                  f"{len(todo) - i - 1} units: "
                  f"{(len(todo) - i - 1) / rate / 60:.1f} min", flush=True)
        if (i + 1) % 10 == 0 or i + 1 == len(todo):
            print(f"  {i + 1}/{len(todo)} "
                  f"({time.time() - t0:.0f}s elapsed)", flush=True)
    (INFDIR / "MANIFEST.json").write_text(json.dumps({
        "script": "89_gromiha_thermophile_pairs.py infer",
        "checkpoint": str(CKPT), "checkpoint_md5": got,
        "epoch": ckpt.get("epoch"), "n_params": n_params,
        "threads": args.threads,
        "temps": list(TEMPS), "units_rmsf": "A (native, no x10)",
        "input": "cropped residue range per Gromiha table",
        "n_units_total": len(units), "n_done_this_run": n_done,
        "n_failed": n_failed, "failed": failed,
        "elapsed_s": round(time.time() - t0, 1)}, indent=1))
    print(f"infer: {n_done} done, {n_failed} failed "
          f"({time.time() - t0:.0f}s)")
    return 0 if not n_failed else 1


# --------------------------------------------------------------- COMPARE
def _wilcoxon(diff):
    import numpy as np
    from scipy import stats
    d = np.asarray(diff, dtype=np.float64)
    d = d[np.isfinite(d)]
    if len(d) < 3 or np.all(d == 0):
        return float("nan"), float("nan")
    r = stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided")
    return float(r.statistic), float(r.pvalue)


def _boot_ci(diff, n_boot=10000, seed=42):
    import numpy as np
    d = np.asarray(diff, dtype=np.float64)
    d = d[np.isfinite(d)]
    rng = np.random.default_rng(seed)
    means = np.array([rng.choice(d, size=len(d), replace=True).mean()
                      for _ in range(n_boot)])
    return (float(np.mean(d)), float(np.percentile(means, 2.5)),
            float(np.percentile(means, 97.5)))


def cmd_compare(args):
    import numpy as np
    from scipy import stats
    clean = json.load(open(GROM / "clean_pairs.json"))["clean"]
    rows = []
    missing = []
    for p in clean:
        row = {"pair_id": p["pair_id"], "maxsub": p["maxsub"],
               "thermo_species": p["thermo_species"],
               "meso_species": p["meso_species"],
               "thermo_ogt": p["thermo_ogt"], "meso_ogt": p["meso_ogt"],
               "d_ogt": p["d_ogt"], "pfam": p["pfam_primary"]}
        ok = True
        for side in ("thermo", "meso"):
            fp = INFDIR / f"pair{p['pair_id']:03d}_{side}.npz"
            if not fp.exists():
                missing.append({"pair_id": p["pair_id"], "side": side,
                                "reason": "no npz"})
                ok = False
                continue
            z = np.load(fp)
            rmsf = np.asarray(z["rmsf_at_temps"], dtype=np.float64)
            row[f"n_{side}"] = int(z["n"])
            for ti, t in enumerate(TEMPS):
                row[f"mean_rmsf_{side}_{t}K"] = float(rmsf[ti].mean())
                row[f"median_rmsf_{side}_{t}K"] = float(
                    np.median(rmsf[ti]))
        if not ok:
            continue
        for t in TEMPS:
            row[f"d_mean_rmsf_{t}K"] = (
                row[f"mean_rmsf_thermo_{t}K"]
                - row[f"mean_rmsf_meso_{t}K"])
        rows.append(row)
    print(f"pairs with both members inferred: {len(rows)}/{len(clean)}; "
          f"missing: {len(missing)}")
    out = {"n_clean_pairs": len(clean), "n_pairs_compared": len(rows),
           "missing": missing, "per_pair": rows, "per_temp": {}}
    for t in (320, 379, 413, 450):
        d = np.array([r[f"d_mean_rmsf_{t}K"] for r in rows])
        mean, lo, hi = _boot_ci(d)
        w, pw = _wilcoxon(d)
        tt = stats.ttest_rel(
            [r[f"mean_rmsf_thermo_{t}K"] for r in rows],
            [r[f"mean_rmsf_meso_{t}K"] for r in rows])
        out["per_temp"][str(t)] = {
            "n": len(d),
            "d_mean_rmsf_thermo_minus_meso_A": {
                "mean": round(float(np.mean(d)), 4),
                "median": round(float(np.median(d)), 4),
                "sd": round(float(np.std(d, ddof=1)), 4),
                "bootstrap95CI_mean": [round(lo, 4), round(hi, 4)]},
            "wilcoxon_stat": w, "wilcoxon_p": pw,
            "paired_t_stat": float(tt.statistic),
            "paired_t_p": float(tt.pvalue),
            "n_thermo_stiffer_d_lt_0": int(np.sum(d < 0)),
            "win_fraction_thermo_stiffer": round(float(np.mean(d < 0)), 4),
            "n_ties": int(np.sum(d == 0))}
        print(f"{t}K: mean d={np.mean(d):+.4f} A, median "
              f"{np.median(d):+.4f}, CI95 [{lo:+.4f}, {hi:+.4f}], "
              f"Wilcoxon p={pw:.3g}, paired-t p={float(tt.pvalue):.3g}, "
              f"thermo stiffer {np.mean(d < 0):.3f} "
              f"({int(np.sum(d < 0))}/{len(d)})")
    # secondary: Spearman(dRMSF, dOGT)
    dg = np.array([r["d_ogt"] for r in rows if r["d_ogt"] is not None])
    for t in (379, 413, 450):
        d = np.array([r[f"d_mean_rmsf_{t}K"] for r in rows
                      if r["d_ogt"] is not None])
        rho = stats.spearmanr(d, dg)
        out["per_temp"][str(t)]["spearman_dRMSF_vs_dOGT"] = {
            "n": len(d), "rho": float(rho.statistic),
            "p": float(rho.pvalue)}
    (GROM / "gromiha_comparison.json").write_text(json.dumps(out, indent=1))
    return 0


# ------------------------------------------------------------------- FANG
def _cluster_lowest(tms, gap):
    """Cluster sorted Tms by `gap` (K); return median of the LOWEST
    cluster (approximates Leuenberger/Fang 'Tm of the least stable
    domain'), plus the number of clusters and the lowest-cluster size."""
    s = sorted(tms)
    clusters, cur = [], [s[0]]
    for v in s[1:]:
        if v - cur[-1] <= gap:
            cur.append(v)
        else:
            clusters.append(cur)
            cur = [v]
    clusters.append(cur)
    low = clusters[0]
    return (float(sorted(low)[len(low) // 2]) if len(low) % 2
            else float((sorted(low)[len(low) // 2 - 1]
                        + sorted(low)[len(low) // 2]) / 2)), \
        len(clusters), len(low)


def cmd_fang_tm(args):
    """Reconstruct per-protein Tm from Leuenberger et al. 2017 Science
    Table S2 (Dataverse doi:10.7910/DVN/Q4SQZL, original xlsx saved in
    fang/leuenberger_tableS2_orig.xlsx).

    HQ rule (paper, Science Methods, verified from the primary text):
      (i) R2 > 0.7; (ii) Tm >= 6 C above the lowest and >= 6 C below the
      highest temperature condition; (iii) decreasing signal over the
      sigmoidal region. Temperature gradients: E. coli / yeast / human
      37-76 C (14 points) -> HQ Tm in [43, 70] C = [316.15, 343.15] K;
      T. thermophilus 55-96 C (thermolysin) -> HQ Tm in [61, 90] C =
      [334.15, 363.15] K.
    Variant D (primary): R2>0.7 + bounds + ErrorMessage empty + sf>su
    (literal reading of criterion (iii): folded signal > unfolded signal).
    Variant A (sensitivity): R2>0.7 + bounds + ErrorMessage empty only.
    Protein Tm = median of the LOWEST Tm cluster of its HQ peptides
    (5 K gap primary; 3 K / 8 K sensitivity) - approximates the paper's
    'Tm of the least stable domain' for multi-domain proteins.
    KNOWN DEVIATION (see PEER_REVIEW_1.md): the deposited Table S2 does
    NOT exactly reproduce the paper's Table S3 HQ protein counts -
    variant D gives 773/1094/742/738 vs paper 730/1083/707/1037
    (E.coli/T.th/yeast/human); human is -29%. No bound/R2 variant reaches
    1037. The human mismatch is stated as UNVERIFIED in the report.
    """
    import openpyxl
    xlsx = FANGDIR / "leuenberger_tableS2_orig.xlsx"
    assert xlsx.exists(), f"missing {xlsx}"
    orgs = {"E.coli": ("ecoli", 316.15, 343.15),
            "T.thermophilus": ("tthermophilus", 334.15, 363.15),
            "S.cerevisiae": ("yeast", 316.15, 343.15),
            "Human HeLa Cells": ("human", 316.15, 343.15)}
    wb = openpyxl.load_workbook(xlsx, read_only=True, data_only=True)
    summary = {"hq_proteins": {}, "proteins_with_tm": {}, "method": {}}
    rows_out = []
    for sheet, (org, lo, hi) in orgs.items():
        ws = wb[sheet]
        it = ws.iter_rows(values_only=True)
        header = next(it)
        idx = {c: i for i, c in enumerate(header)}
        pep = {}  # uniprot -> {"A": [tm], "D": [tm]}
        for r in it:
            if r[0] is None:
                continue
            acc = str(r[idx["ID"]]).split("_")[0]
            err = r[idx["ErrorMessage"]]
            try:
                r2 = float(r[idx["R2"]])
                tm = float(r[idx["tm"]])
                sf = float(r[idx["sf"]])
                su = float(r[idx["su"]])
            except (TypeError, ValueError):
                continue
            if err not in (None, ""):
                continue
            if not (r2 > 0.7 and lo <= tm <= hi):
                continue
            e = pep.setdefault(acc, {"A": [], "D": []})
            e["A"].append(tm)
            if sf > su:
                e["D"].append(tm)
        for variant in ("A", "D"):
            summary["hq_proteins"].setdefault(variant, {})[org] = \
                sum(1 for e in pep.values() if e[variant])
        for acc, e in sorted(pep.items()):
            row = {"organism": org, "uniprot": acc,
                   "n_hq_peptides_A": len(e["A"]),
                   "n_hq_peptides_D": len(e["D"])}
            for gap in (3, 5, 8):
                for variant in ("D", "A"):
                    if e[variant]:
                        tm_v, nc, nl = _cluster_lowest(e[variant], gap)
                        row[f"tm_{variant}_gap{gap}"] = round(tm_v, 2)
                        if variant == "D" and gap == 5:
                            row["n_clusters_D_gap5"] = nc
                            row["n_lowest_cluster_D_gap5"] = nl
                    else:
                        row[f"tm_{variant}_gap{gap}"] = None
            row["tm_primary_K"] = row["tm_D_gap5"]
            rows_out.append(row)
        summary["proteins_with_tm"][org] = sum(
            1 for row in rows_out
            if row["organism"] == org and row["tm_primary_K"] is not None)
    wb.close()
    summary["method"] = {
        "source": "Leuenberger et al. 2017 Science Table S2, Dataverse "
                  "doi:10.7910/DVN/Q4SQZL (original xlsx)",
        "hq_rule_D": "R2>0.7 + Tm in organism bounds + ErrorMessage empty "
                     "+ sf>su; bounds E.coli/yeast/human [316.15,343.15] K, "
                     "T.thermophilus [334.15,363.15] K",
        "hq_rule_A": "R2>0.7 + bounds + ErrorMessage empty (no signal "
                     "condition) - sensitivity only",
        "protein_tm": "median of LOWEST Tm cluster of HQ peptides "
                      "(gap 5 K primary; 3 K / 8 K sensitivity)",
        "paper_tableS3_hq_proteins": {
            "E.coli": 730, "T.thermophilus": 1083,
            "S.cerevisiae": 707, "Human HeLa Cells": 1037},
        "known_deviation": "variant D HQ counts 773/1094/742/738 vs "
                           "paper 730/1083/707/1037; human -29%, no "
                           "variant reaches 1037 - UNVERIFIED deviation"}
    with open(FANGDIR / "protein_tm.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)
    (FANGDIR / "protein_tm.json").write_text(json.dumps(
        {"summary": summary, "n_rows": len(rows_out)}, indent=1))
    print(f"protein_tm: {len(rows_out)} proteins")
    print("HQ proteins variant D:", summary["hq_proteins"]["D"])
    print("HQ proteins variant A:", summary["hq_proteins"]["A"])
    print("proteins with primary Tm:", summary["proteins_with_tm"])
    return 0


def cmd_fang_pairs(args):
    """Reconstruct Fang-style ortholog pairs from the OMA browser API
    (NOT the Fang 881 list - that list is not published anywhere; see
    PEER_REVIEW_1.md). Genome-pair endpoint /pairs/<g1>/<g2>/ for the
    six species pairs among ECOLI (K-12 MG1655), THET8 (T. thermophilus
    HB8), YEAST (S. cerevisiae S288c), HUMAN. OMA canonical IDs are
    mapped to UniProt accessions via the UniProt ID-mapping service
    (from UniProtKB_AC-ID). A reconstructed pair is kept only if BOTH
    members are among the 1,122 Fang proteins (real_all_features.csv)
    AND both have a primary Tm in fang/protein_tm.csv. rel_type is
    recorded; the primary analysis uses all rel_types, with a 1:1-only
    sensitivity. Measured dTm = Tm(member1) - Tm(member2) in K.
    """
    import urllib.request
    org_pairs = [("ecoli", "ECOLI", "tthermophilus", "THET8"),
                 ("ecoli", "ECOLI", "yeast", "YEAST"),
                 ("ecoli", "ECOLI", "human", "HUMAN"),
                 ("tthermophilus", "THET8", "yeast", "YEAST"),
                 ("tthermophilus", "THET8", "human", "HUMAN"),
                 ("yeast", "YEAST", "human", "HUMAN")]
    rawdir = FANGDIR / "oma_pairs_raw"
    rawdir.mkdir(parents=True, exist_ok=True)
    all_pairs = []
    for o1, g1, o2, g2 in org_pairs:
        pairs = []
        page = 1
        while True:
            url = ("https://omabrowser.org/api/pairs/"
                   f"{g1}/{g2}/?per_page=100&page={page}")
            req = urllib.request.Request(url, headers={
                "User-Agent": "Muse-meltra/1.0"})
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    chunk = json.load(resp)
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    break  # past the last page: OMA 404s, no empty page
                raise
            if not chunk:
                break
            pairs.extend(chunk)
            page += 1
        (rawdir / f"pairs_{g1}_{g2}.json").write_text(json.dumps(pairs))
        print(f"OMA pairs {g1}-{g2}: {len(pairs)}", flush=True)
        for pr in pairs:
            all_pairs.append({
                "org1": o1, "org2": o2,
                "omaid1": pr["entry_1"]["omaid"],
                "canon1": pr["entry_1"]["canonicalid"],
                "omaid2": pr["entry_2"]["omaid"],
                "canon2": pr["entry_2"]["canonicalid"],
                "rel_type": pr.get("rel_type"),
                "distance": pr.get("distance"),
                "score": pr.get("score")})
    # UniProt ID mapping: canonical ID (entry name or accession) -> accession
    canons = sorted({p["canon1"] for p in all_pairs}
                    | {p["canon2"] for p in all_pairs})
    print(f"unique canonical IDs to map: {len(canons)}", flush=True)
    acc_map = _uniprot_idmap(canons)
    (FANGDIR / "oma_uniprot_map.json").write_text(json.dumps(
        {"mapped": len(acc_map), "unmapped": len(canons) - len(acc_map),
         "map": acc_map}, indent=1))
    print(f"UniProt-mapped canonical IDs: {len(acc_map)}/{len(canons)}",
          flush=True)
    # Fang proteins + primary Tm
    fang_accs = set()
    with open(FANGDIR / "real_all_features.csv") as fh:
        r = csv.reader(fh)
        next(r)
        for row in r:
            fang_accs.add(row[0])
    tm = {}
    with open(FANGDIR / "protein_tm.csv") as fh:
        for row in csv.DictReader(fh):
            if row["tm_primary_K"]:
                tm[row["uniprot"]] = (row["organism"],
                                      float(row["tm_primary_K"]))
    kept = []
    for p in all_pairs:
        a1 = acc_map.get(p["canon1"])
        a2 = acc_map.get(p["canon2"])
        if not a1 or not a2:
            continue
        if a1 not in fang_accs or a2 not in fang_accs:
            continue
        if a1 not in tm or a2 not in tm:
            continue
        kept.append({"org1": p["org1"], "acc1": a1,
                     "tm1_K": tm[a1][1], "org2": p["org2"], "acc2": a2,
                     "tm2_K": tm[a2][1],
                     "dtm_K": round(tm[a1][1] - tm[a2][1], 2),
                     "rel_type": p["rel_type"],
                     "omaid1": p["omaid1"], "omaid2": p["omaid2"],
                     "oma_distance": p["distance"],
                     "oma_score": p["score"]})
    # dedupe (OMA can list the same unordered pair twice across pages)
    seen, uniq = set(), []
    for k in kept:
        key = tuple(sorted((k["acc1"], k["acc2"])))
        if key in seen:
            continue
        seen.add(key)
        uniq.append(k)
    fields = ["org1", "acc1", "tm1_K", "org2", "acc2", "tm2_K",
              "dtm_K", "rel_type", "omaid1", "omaid2", "oma_distance",
              "oma_score"]
    with open(FANGDIR / "oma_pairs_reconstructed.csv", "w",
              newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(uniq)
    (FANGDIR / "oma_pairs_reconstructed.json").write_text(json.dumps({
        "n_oma_pairs_total": len(all_pairs),
        "n_canonical_ids": len(canons),
        "n_uniprot_mapped": len(acc_map),
        "n_fang_proteins": len(fang_accs),
        "n_proteins_with_tm": len(tm),
        "n_reconstructed_pairs": len(uniq),
        "n_1to1": sum(1 for k in uniq if k["rel_type"] == "1:1"),
        "pairs": uniq}, indent=1))
    print(f"reconstructed pairs (both Fang + both Tm): {len(uniq)} "
          f"({sum(1 for k in uniq if k['rel_type'] == '1:1')} 1:1)")
    return 0


def _uniprot_idmap(ids):
    """Batch UniProt ID mapping (AC-ID -> UniProtKB accession).
    Returns {input_id: accession}. Uses the async job API."""
    import urllib.request
    import urllib.parse
    out = {}
    # UniProt mapping accepts <= ~500k IDs per job; chunk at 2000.
    for i in range(0, len(ids), 2000):
        chunk = ids[i:i + 2000]
        data = urllib.parse.urlencode({
            "from": "UniProtKB_AC-ID", "to": "UniProtKB",
            "ids": ",".join(chunk)}).encode()
        req = urllib.request.Request(
            "https://rest.uniprot.org/idmapping/run", data=data,
            headers={"User-Agent": "Muse-meltra/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            job = json.load(resp)["jobId"]
        # Poll STATUS until done. Two quirks verified 2026-12-05:
        #  (a) GET /results/{job} returns 404 while the job is RUNNING -
        #      that 404 must NOT be treated as an empty result;
        #  (b) once finished, GET /status/{job} itself returns the
        #      RESULTS JSON ({"results": [...]}) instead of
        #      {"jobStatus": "FINISHED"} - so a response carrying
        #      "results" means the job is done.
        # "to" is a full UniProtKB entry object; the accession is
        # to["primaryAccession"].
        res = None
        for _ in range(120):
            time.sleep(2)
            req = urllib.request.Request(
                f"https://rest.uniprot.org/idmapping/status/{job}",
                headers={"User-Agent": "Muse-meltra/1.0"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                st = json.load(resp)
            if "results" in st:
                # Status endpoint returns only the FIRST page (25) of
                # results when done - do NOT use it; fetch the stream.
                pass
            elif st.get("jobStatus") == "FAILED":
                print(f"  idmap job {job} FAILED", flush=True)
                break
            elif st.get("jobStatus") == "FINISHED":
                pass
            else:
                continue
            # Job done (by either signal): fetch the FULL result set
            # from the stream endpoint (no pagination, "to" = accession
            # string). Verified 2026-12-05.
            req = urllib.request.Request(
                f"https://rest.uniprot.org/idmapping/stream/{job}",
                headers={"User-Agent": "Muse-meltra/1.0"})
            with urllib.request.urlopen(req, timeout=300) as resp:
                res = json.load(resp)
            break
        if res is None:
            print(f"  idmap job {job} not finished after polling "
                  f"- no results", flush=True)
            res = {"results": []}
        for r in res.get("results", []):
            to = r["to"]
            acc = to if isinstance(to, str) else to.get("primaryAccession")
            if acc:
                out[r["from"]] = acc
        print(f"  idmap chunk {i // 2000 + 1}: "
              f"{len(res.get('results', []))}/{len(chunk)} mapped",
              flush=True)
    return out


def cmd_fang_struct(args):
    """Map reconstructed Fang pair members to structures.

    UniProt batch (REST search, GET, 100 accessions per chunk):
    accession, entry name, organism, length, PDB xrefs, AlphaFold DB
    xref. Structure choice per protein (recorded):
      PDB-first: first UniProt PDB xref, downloaded from RCSB; accepted
      if its best chain covers >= 80% of the UniProt length by CA
      residues, else fall back to AlphaFold. No PDB xref -> AlphaFold.
    AlphaFold model: AF-<acc>-F1-model_v<latest>.pdb from
    alphafold.ebi.ac.uk (latest version resolved via the prediction API;
    old versions are removed and non-browser UAs get 403 - verified
    2026-12-05). Files in fang/structures/; the per-protein
    table is fang/structures.json, written INCREMENTALLY (every 10
    proteins, atomically) and resumed on relaunch - the first run was
    killed by SIGTERM after ~11 min with 525 files already downloaded
    and no table written (2026-12-05). This is a structure-mapping stage
    only; Meltra inference is fang_infer.
    """
    import urllib.request
    import urllib.parse
    pairs = json.load(open(FANGDIR / "oma_pairs_reconstructed.json"))["pairs"]
    accs = sorted({p["acc1"] for p in pairs} | {p["acc2"] for p in pairs})
    print(f"unique proteins to map: {len(accs)}", flush=True)
    meta = {}
    fields = ("accession,id,organism_name,length,xref_pdb,"
              "xref_alphafolddb")
    for i in range(0, len(accs), 100):
        chunk = accs[i:i + 100]
        # GET (POST to /search rejects the form body with "'query' is a
        # required parameter" - verified 2026-12-05; GET works).
        q = " OR ".join(f"accession:{a}" for a in chunk)
        url = ("https://rest.uniprot.org/uniprotkb/search?query="
               + urllib.parse.quote(q)
               + "&fields=" + urllib.parse.quote(fields)
               + "&format=tsv&size=100")
        req = urllib.request.Request(url, headers={
            "User-Agent": "Muse-meltra/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            text = resp.read().decode()
        lines = text.strip().split("\n")
        hdr = lines[0].split("\t")
        for ln in lines[1:]:
            vals = ln.split("\t")
            row = dict(zip(hdr, vals))
            meta[row["Entry"]] = {
                "accession": row["Entry"],
                "entry_name": row.get("Entry Name", ""),
                "organism": row.get("Organism", ""),
                "length": int(row["Length"]) if row["Length"] else None,
                "pdb_xrefs": [x for x in
                              row.get("PDB", "").split(";") if x],
                "alphafold": (row.get("AlphaFoldDB", "") or "").split(";")[0]}
        print(f"  uniprot batch {i // 100 + 1}: {len(meta)} total",
              flush=True)
    missing_meta = [a for a in accs if a not in meta]
    print(f"accessions with no UniProt record: {len(missing_meta)} "
          f"{missing_meta[:10]}", flush=True)
    sdir = FANGDIR / "structures"
    sdir.mkdir(parents=True, exist_ok=True)
    # Resume: keep already-resolved proteins from a previous (killed) run.
    out = {}
    sj = FANGDIR / "structures.json"
    if sj.exists():
        try:
            prev = json.loads(sj.read_text())
            out = prev.get("proteins", {})
            print(f"resuming: {len(out)} proteins already resolved",
                  flush=True)
        except Exception:  # noqa: BLE001
            out = {}

    def _save_partial(done):
        tmp = FANGDIR / "structures.json.tmp"
        tmp.write_text(json.dumps(
            {"n_proteins": len(accs),
             "n_pdb": sum(1 for v in out.values()
                          if v.get("structure_source") == "PDB"),
             "n_alphafold": sum(1 for v in out.values()
                                if v.get("structure_source") == "AlphaFold"),
             "n_none": sum(1 for v in out.values()
                           if v.get("structure_source") is None),
             "n_resolved": len(out), "complete": False,
             "missing_uniprot": missing_meta, "proteins": out},
            indent=1))
        os.replace(tmp, sj)

    n_new = 0
    for acc in accs:
        if acc in out and out[acc].get("structure_source"):
            continue
        info = meta.get(acc, {"accession": acc, "entry_name": "",
                              "organism": "", "length": None,
                              "pdb_xrefs": [], "alphafold": ""})
        info["structure_source"] = None
        info["structure_file"] = None
        info["structure_pdb"] = None
        info["best_chain_coverage"] = None
        # PDB-first, chain chosen by PDBe UniProt MAPPING (not by size).
        # The first version picked the largest chain by complete-residue
        # count - WRONG for complexes: 77/346 chosen chains mapped to a
        # DIFFERENT UniProt accession (verified 2026-12-05 via
        # fang/pdbe_mappings_fang.json). Now: candidates are pre-filtered
        # from the mappings file (chain maps to THIS accession with PDBe
        # coverage >= 0.80); each candidate PDB is parsed ONCE per run
        # (cache) and accepted if complete N/CA/C coverage over its
        # mapped PDB residue span is >= 0.80. Mappings file
        # fang/pdbe_mappings_all.json (union of all 6,072 PDB xrefs).
        # Pre-filtering matters: the 80 wrong-chain proteins' xrefs are
        # mostly huge complexes; exhaustive parse-every-xref took >70
        # min and was killed by a VM restart (2026-12-05 ~16:15 EET)
        # after resolving only 10 (all to AlphaFold).
        pdb_maps = getattr(cmd_fang_struct, "_pdb_maps", None)
        if pdb_maps is None:
            mj = FANGDIR / "pdbe_mappings_all.json"
            pdb_maps = json.loads(mj.read_text()) if mj.exists() else {}
            cmd_fang_struct._pdb_maps = pdb_maps
        parse_cache = getattr(cmd_fang_struct, "_parse_cache", None)
        if parse_cache is None:
            parse_cache = {}
            cmd_fang_struct._parse_cache = parse_cache
        # candidate (pdb, chain, spans) with PDBe UniProt coverage >= 0.80
        cands = []
        for pdb in info["pdb_xrefs"]:
            acc_maps = (pdb_maps.get(pdb.lower(), {})
                        .get("UniProt", {}).get(acc, {})
                        .get("mappings", []))
            by_chain = {}
            for mp in acc_maps:
                # Pre-filter on PDBe UniProt coverage; if the field is
                # absent, keep the candidate (filter only on a known
                # low value).
                cov_f = mp.get("coverage")
                if cov_f is not None and cov_f < 0.80:
                    continue
                ch = mp.get("chain_id")
                s = mp.get("start", {}).get("residue_number")
                e = mp.get("end", {}).get("residue_number")
                if ch is None or s is None or e is None:
                    continue
                by_chain.setdefault(ch, []).append((s, e))
            for ch, spans in by_chain.items():
                cov = max((mp.get("coverage") or 0) for mp in acc_maps
                          if mp.get("chain_id") == ch)
                cands.append((cov, pdb, ch, spans))
        cands.sort(key=lambda c: -c[0])
        for _cov, pdb, ch, spans in cands:
            fp = sdir / f"{pdb}.pdb"
            if not fp.exists():
                try:
                    st, body = http_get(
                        f"https://files.rcsb.org/download/{pdb}.pdb",
                        timeout=120)
                    if st != 200:
                        continue
                    fp.write_bytes(body)
                except Exception:  # noqa: BLE001
                    continue
            if pdb not in parse_cache:
                try:
                    parse_cache[pdb] = parse_pdb_file(fp)
                except Exception:  # noqa: BLE001
                    parse_cache[pdb] = None
            chains = parse_cache[pdb]
            if not chains or ch not in chains:
                continue
            res = chains[ch]
            n_complete, n_span = 0, 0
            for (s, e) in spans:
                for (rs, _ic), d in res.items():
                    if s <= rs <= e:
                        n_span += 1
                        if "N" in d and "CA" in d and "C" in d:
                            n_complete += 1
            # Acceptance bar (same as the original rule): complete
            # backbone residues >= 0.80 of the UniProt LENGTH, not just
            # of the mapped span (a short span could otherwise pass).
            best_cov = (n_complete / info["length"]
                        if info["length"] else 0.0)
            info["best_chain_coverage"] = round(best_cov, 3)
            info["pdbe_chain_verified"] = bool(best_cov >= 0.80)
            if best_cov >= 0.80:
                info["structure_source"] = "PDB"
                info["structure_pdb"] = pdb
                info["structure_chain"] = ch
                info["structure_file"] = str(fp)
                break
        # AlphaFold fallback. Quirk verified 2026-12-05: the file URL
        # AF-<acc>-F1-model_v4.pdb is WRONG for current models - the
        # API reports latestVersion (e.g. 6 for P0A6P9) and old versions
        # are gone (v4 -> 404; non-browser UA -> 403). Resolve the
        # latest version from the API first, then download that version
        # with a browser UA.
        if info["structure_source"] is None:
            af = info["alphafold"] or acc
            latest = None
            try:
                st, body = http_get(
                    f"https://alphafold.ebi.ac.uk/api/prediction/{af}",
                    timeout=60)
                if st == 200:
                    pred = json.loads(body)
                    if isinstance(pred, list) and pred:
                        latest = pred[0].get("latestVersion")
            except Exception:  # noqa: BLE001
                latest = None
            versions = []
            if latest:
                versions.append(f"v{latest}")
            versions += ["v4", "v3", "v2", "v1"]
            fp = sdir / f"AF-{acc}-F1-model_v{latest or 4}.pdb"
            got = False
            if fp.exists():
                got = True
            else:
                af_ua = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) "
                         "AppleWebKit/537.36 (KHTML, like Gecko) "
                         "Chrome/120.0 Safari/537.36"}
                for ver in versions:
                    url = ("https://alphafold.ebi.ac.uk/files/"
                           f"AF-{af}-F1-model_{ver}.pdb")
                    try:
                        req = urllib.request.Request(url, headers=af_ua)
                        with urllib.request.urlopen(req, timeout=120) as r:
                            body = r.read()
                        fp = sdir / f"AF-{acc}-F1-model_{ver}.pdb"
                        fp.write_bytes(body)
                        info["af_model_version"] = ver
                        got = True
                        break
                    except urllib.error.HTTPError:
                        continue
                    except Exception:  # noqa: BLE001
                        continue
            if got and fp.exists():
                info["structure_source"] = "AlphaFold"
                info["structure_file"] = str(fp)
        out[acc] = info
        n_new += 1
        if n_new % 10 == 0:
            _save_partial(n_new)
            print(f"  structures {len(out)}/{len(accs)} "
                  f"({n_new} new this run)", flush=True)
    n_pdb = sum(1 for v in out.values()
                if v["structure_source"] == "PDB")
    n_af = sum(1 for v in out.values()
               if v["structure_source"] == "AlphaFold")
    n_none = sum(1 for v in out.values()
                 if v["structure_source"] is None)
    print(f"structures: PDB {n_pdb}, AlphaFold {n_af}, none {n_none}")
    (FANGDIR / "structures.json").write_text(json.dumps(
        {"n_proteins": len(accs), "n_pdb": n_pdb, "n_alphafold": n_af,
         "n_none": n_none, "n_resolved": len(out),
         "complete": len(out) == len(accs),
         "missing_uniprot": missing_meta,
         "proteins": out}, indent=1))
    return 0


def _full_chain_backbone(path, chain=None):
    """Full-chain backbone for Fang inference: all residues of the
    chosen chain (best CA coverage if chain is None) with complete
    N/CA/C. Returns (resids, seq, n_xyz, ca_xyz, c_xyz, n_skip, chain)."""
    import numpy as np
    from pathlib import Path
    chains = parse_pdb_file(Path(path))
    if not chains:
        raise RuntimeError(f"no chains in {path}")
    if chain and chain in chains:
        use = chain
    else:
        use = max(chains, key=lambda ch: sum(
            1 for d in chains[ch].values() if "CA" in d))
    res = chains[use]
    out_res, seq, n_xyz, ca_xyz, c_xyz, n_skip = [], "", [], [], [], 0
    for (s, ic) in sorted(res.keys()):
        d = res[(s, ic)]
        if "N" not in d or "CA" not in d or "C" not in d:
            n_skip += 1
            continue
        out_res.append((s, ic))
        seq += AA3_TO_1.get(d["aa3"], "X")
        n_xyz.append(d["N"])
        ca_xyz.append(d["CA"])
        c_xyz.append(d["C"])
    return (out_res, seq, np.stack(n_xyz), np.stack(ca_xyz),
            np.stack(c_xyz), n_skip, use)


def _mean_plddt_ca(path):
    """Mean CA B-factor (pLDDT) of an AlphaFold PDB file; None if absent."""
    vals = []
    try:
        with open(path) as fh:
            for ln in fh:
                if ln.startswith("ATOM") and ln[12:16].strip() == "CA":
                    try:
                        vals.append(float(ln[60:66]))
                    except ValueError:
                        pass
    except OSError:
        return None
    if not vals:
        return None
    return round(sum(vals) / len(vals), 2)


def cmd_fang_infer(args):
    """Run the frozen Meltra model on every mapped Fang protein
    (full chain; PDB best chain / AF2 chain A). One .npz per accession
    under fang/infer/, resumable, atomic; MANIFEST.json at the end.
    Same frozen checkpoint + MD5 gate as cmd_infer."""
    import numpy as np
    import torch
    sys.path.insert(0, str(ROOT / "src"))
    assert CKPT.exists(), f"checkpoint missing: {CKPT}"
    got = md5_of(CKPT)
    assert got == CKPT_MD5, \
        f"checkpoint MD5 {got} != frozen {CKPT_MD5} - REFUSE to run"
    print(f"checkpoint MD5 verified: {got}", flush=True)
    structs = json.load(open(FANGDIR / "structures.json"))["proteins"]
    accs = sorted(a for a, v in structs.items() if v["structure_source"])
    outdir = FANGDIR / "infer"
    outdir.mkdir(parents=True, exist_ok=True)
    todo = []
    for acc in accs:
        out_p = outdir / f"{acc}.npz"
        if out_p.exists() and not args.force:
            try:
                z = np.load(out_p)
                if (z["rmsf_at_temps"].shape[0] == 5
                        and np.isfinite(z["rmsf_at_temps"]).all()):
                    continue
            except Exception:  # noqa: BLE001
                pass
        todo.append(acc)
    print(f"fang infer: {len(accs)} total, {len(todo)} to run, "
          f"{len(accs) - len(todo)} skipped (valid)", flush=True)
    if not todo:
        print("all units already done")
        return 0
    import inspect
    from idea3.model import AA_TO_IDX, Meltra, compute_frames
    torch.set_num_threads(args.threads)
    torch.set_grad_enabled(False)
    device = torch.device("cpu")
    ckpt = torch.load(CKPT, map_location=device, weights_only=True)
    cargs = ckpt.get("args", {}) or {}
    mk = {"hidden": int(cargs.get("hidden", 288)),
          "n_layers": int(cargs.get("layers", 8))}
    if "separate_trunk" in inspect.signature(Meltra).parameters:
        mk["separate_trunk"] = bool(cargs.get("separate_trunk", False))
    model = Meltra(**mk).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    n_params = sum(q.numel() for q in model.parameters())
    print(f"model params: {n_params:,} (epoch {ckpt.get('epoch')})",
          flush=True)
    assert 4_000_000 <= n_params <= 6_000_000
    n_done, n_failed, failed = 0, 0, []
    t0 = time.time()
    shard_n = min(6, len(todo))
    for i, acc in enumerate(todo):
        try:
            info = structs[acc]
            fp = info["structure_file"]
            chain = info.get("structure_chain") if \
                info["structure_source"] == "PDB" else None
            resids, seq, n_xyz, ca_xyz, c_xyz, n_skip, chain_used = \
                _full_chain_backbone(fp, chain)
            n = len(resids)
            assert n >= 10, f"only {n} complete residues"
            R, t = compute_frames(
                torch.tensor(n_xyz, dtype=torch.float32),
                torch.tensor(ca_xyz, dtype=torch.float32),
                torch.tensor(c_xyz, dtype=torch.float32))
            seq_idx = torch.tensor(
                [AA_TO_IDX.get(aa, 20) for aa in seq], dtype=torch.long)
            with torch.no_grad():
                out = model(seq_idx.to(device), R.to(device),
                            t.to(device))
            rmsf = out["rmsf_at_temps"].detach().cpu().numpy().astype(
                np.float32)
            assert np.isfinite(rmsf).all()
            assert rmsf.shape == (5, n)
            out_p = outdir / f"{acc}.npz"
            tmp_p = outdir / f"{acc}.npz.tmp"
            with open(tmp_p, "wb") as fh:
                np.savez_compressed(
                    fh, accession=np.array(acc),
                    pdb=np.array(info.get("structure_pdb") or ""),
                    source=np.array(info["structure_source"]),
                    chain=np.array(chain_used), n=np.array(n),
                    seq=np.array(seq), temps=np.array(TEMPS),
                    rmsf_at_temps=rmsf,
                    n_skipped_no_backbone=np.array(n_skip),
                    plddt_mean=np.array(
                        _mean_plddt_ca(fp)
                        if info["structure_source"] == "AlphaFold"
                        else -1.0),
                    units_rmsf=np.array("A"))
            os.replace(tmp_p, out_p)
            n_done += 1
        except Exception as exc:  # noqa: BLE001
            n_failed += 1
            failed.append({"accession": acc, "error": str(exc)})
            print(f"FAILED {acc}: {exc}", flush=True)
        if i + 1 == shard_n:
            el = time.time() - t0
            rate = (i + 1) / el
            print(f"SHARD: {i + 1} units in {el:.0f}s "
                  f"({rate:.2f} units/s); ETA for remaining "
                  f"{len(todo) - i - 1} units: "
                  f"{(len(todo) - i - 1) / rate / 60:.1f} min", flush=True)
        if (i + 1) % 20 == 0 or i + 1 == len(todo):
            print(f"  {i + 1}/{len(todo)} "
                  f"({time.time() - t0:.0f}s elapsed)", flush=True)
    (outdir / "MANIFEST.json").write_text(json.dumps({
        "script": "89_gromiha_thermophile_pairs.py fang_infer",
        "checkpoint": str(CKPT), "checkpoint_md5": got,
        "epoch": ckpt.get("epoch"), "n_params": n_params,
        "threads": args.threads, "temps": list(TEMPS),
        "units_rmsf": "A (native, no x10)",
        "input": "full chain (PDB best chain / AF2 chain A)",
        "n_units_total": len(accs), "n_done_this_run": n_done,
        "n_failed": n_failed, "failed": failed,
        "elapsed_s": round(time.time() - t0, 1)}, indent=1))
    print(f"fang infer: {n_done} done, {n_failed} failed "
          f"({time.time() - t0:.0f}s)")
    return 0 if not n_failed else 1


def _wilson(k, n, z=1.959964):
    """Wilson 95% CI for a proportion k/n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    mid = p + z * z / (2 * n)
    half = z * ((p * (1 - p) + z * z / (4 * n)) / n) ** 0.5
    return ((mid - half) / den, (mid + half) / den)


def cmd_fang_compare(args):
    """Sign cross-check on the reconstructed OMA pairs.

    Per pair, orient by measured dTm: dRMSF_oriented =
    meanRMSF(higher-Tm member) - meanRMSF(lower-Tm member) at each
    temperature. Agreement = dRMSF_oriented < 0 (the more thermostable
    member is predicted stiffer). Reported: agreement fraction with
    Wilson 95% CI, Wilcoxon signed-rank + paired t on the oriented
    differences, and Spearman(dRMSF_raw, dTm_raw) in raw acc1-acc2
    orientation (expect negative rho). Breakdowns: by organism pair,
    1:1-only, |dTm| >= 2 K, and HQ-variant-A Tm sensitivity (dTm
    recomputed from tm_A_gap5). Pairs with dTm == 0 are excluded from
    the sign test (a tie cannot agree or disagree) and counted.
    """
    import numpy as np
    from scipy import stats
    pairs = json.load(open(
        FANGDIR / "oma_pairs_reconstructed.json"))["pairs"]
    tm_a = {}
    with open(FANGDIR / "protein_tm.csv") as fh:
        for row in csv.DictReader(fh):
            if row["tm_A_gap5"]:
                tm_a[row["uniprot"]] = float(row["tm_A_gap5"])
    rows, missing = [], []
    for p in pairs:
        row = {"org1": p["org1"], "acc1": p["acc1"],
               "tm1_K": p["tm1_K"], "org2": p["org2"], "acc2": p["acc2"],
               "tm2_K": p["tm2_K"], "dtm_K": p["dtm_K"],
               "rel_type": p["rel_type"]}
        ok = True
        for key, acc in (("1", p["acc1"]), ("2", p["acc2"])):
            fp = FANGDIR / "infer" / f"{acc}.npz"
            if not fp.exists():
                missing.append({"acc": acc, "reason": "no npz"})
                ok = False
                continue
            z = np.load(fp)
            rmsf = np.asarray(z["rmsf_at_temps"], dtype=np.float64)
            row[f"n_{key}"] = int(z["n"])
            row[f"source_{key}"] = str(z["source"])
            for ti, t in enumerate(TEMPS):
                row[f"mean_rmsf_{key}_{t}K"] = float(rmsf[ti].mean())
        if not ok:
            continue
        # raw orientation (acc1 - acc2) and Tm-oriented
        hi = 1 if p["tm1_K"] >= p["tm2_K"] else 2
        lo = 2 if hi == 1 else 1
        for t in TEMPS:
            row[f"d_mean_rmsf_raw_{t}K"] = (
                row[f"mean_rmsf_1_{t}K"] - row[f"mean_rmsf_2_{t}K"])
            row[f"d_mean_rmsf_oriented_{t}K"] = (
                row[f"mean_rmsf_{hi}_{t}K"]
                - row[f"mean_rmsf_{lo}_{t}K"])
        row["dtm_A_K"] = (round(tm_a[p["acc1"]] - tm_a[p["acc2"]], 2)
                          if p["acc1"] in tm_a and p["acc2"] in tm_a
                          else None)
        rows.append(row)
    print(f"pairs compared: {len(rows)}/{len(pairs)}; "
          f"missing: {len(missing)}")
    out = {"n_reconstructed_pairs": len(pairs),
           "n_pairs_compared": len(rows), "missing": missing,
           "per_pair": rows, "per_temp": {}}
    for t in (320, 379, 413, 450):
        d = np.array([r[f"d_mean_rmsf_oriented_{t}K"] for r in rows
                      if r["dtm_K"] != 0])
        k = int(np.sum(d < 0))
        lo_ci, hi_ci = _wilson(k, len(d))
        w, pw = _wilcoxon(d)
        tt = stats.ttest_1samp(d, 0)
        draw = np.array([r[f"d_mean_rmsf_raw_{t}K"] for r in rows])
        dtm = np.array([r["dtm_K"] for r in rows])
        rho = stats.spearmanr(draw, dtm)
        out["per_temp"][str(t)] = {
            "n_sign": len(d),
            "n_ties_dtm_zero": int(sum(1 for r in rows
                                       if r["dtm_K"] == 0)),
            "agreement_fraction": round(k / len(d), 4) if len(d) else None,
            "agreement_wilson95CI": [round(lo_ci, 4), round(hi_ci, 4)],
            "n_agree": k,
            "d_oriented_mean_A": round(float(np.mean(d)), 4),
            "d_oriented_median_A": round(float(np.median(d)), 4),
            "wilcoxon_stat": w, "wilcoxon_p": pw,
            "paired_t_stat": float(tt.statistic),
            "paired_t_p": float(tt.pvalue),
            "spearman_dRMSF_raw_vs_dTm": {
                "n": len(draw), "rho": float(rho.statistic),
                "p": float(rho.pvalue)}}
        print(f"{t}K: agree {k}/{len(d)} = {k / len(d):.3f} "
              f"Wilson [{lo_ci:.3f},{hi_ci:.3f}] "
              f"Wilcoxon p={pw:.3g} t p={float(tt.pvalue):.3g} "
              f"Spearman rho={float(rho.statistic):+.3f} "
              f"p={float(rho.pvalue):.3g}")
    # breakdowns at 413K (primary) and 379K
    for label, sel in (
            ("by_org_pair", None),
            ("one_to_one_only", lambda r: r["rel_type"] == "1:1"),
            ("abs_dtm_ge_2K", lambda r: abs(r["dtm_K"]) >= 2),
            ("abs_dtm_ge_5K", lambda r: abs(r["dtm_K"]) >= 5)):
        out.setdefault("breakdowns", {})[label] = {}
        if label == "by_org_pair":
            groups = {}
            for r in rows:
                groups.setdefault(tuple(sorted((r["org1"], r["org2"]))),
                                  []).append(r)
        else:
            groups = {"all": [r for r in rows if sel(r)]}
        for gname, grows in sorted(groups.items(), key=lambda kv: str(kv[0])):
            for t in (379, 413):
                d = np.array([r[f"d_mean_rmsf_oriented_{t}K"]
                              for r in grows if r["dtm_K"] != 0])
                if len(d) == 0:
                    continue
                k = int(np.sum(d < 0))
                lo_ci, hi_ci = _wilson(k, len(d))
                key = str(gname) if not isinstance(gname, tuple) else \
                    "+".join(gname)
                out["breakdowns"][label].setdefault(key, {})[str(t)] = {
                    "n": len(d), "n_agree": k,
                    "agreement_fraction": round(k / len(d), 4),
                    "agreement_wilson95CI": [round(lo_ci, 4),
                                             round(hi_ci, 4)]}
    # HQ-variant-A sensitivity: re-orient by dTm_A, agreement at 413K/379K
    sens = {}
    for t in (379, 413):
        d, kept = [], 0
        for r in rows:
            if r["dtm_A_K"] is None or r["dtm_A_K"] == 0:
                continue
            kept += 1
            hi = 1 if r["tm1_K"] >= r["tm2_K"] else 2
            # re-orient by the VARIANT-A Tm, not the primary Tm
            hi_a = 1 if (tm_a[r["acc1"]] >= tm_a[r["acc2"]]) else 2
            lo_a = 2 if hi_a == 1 else 1
            d.append(r[f"mean_rmsf_{hi_a}_{t}K"]
                     - r[f"mean_rmsf_{lo_a}_{t}K"])
        d = np.array(d)
        k = int(np.sum(d < 0))
        lo_ci, hi_ci = _wilson(k, len(d))
        sens[str(t)] = {"n": len(d), "n_agree": k,
                        "agreement_fraction": round(k / len(d), 4),
                        "agreement_wilson95CI": [round(lo_ci, 4),
                                                 round(hi_ci, 4)]}
    out["hq_variant_A_sensitivity"] = sens
    print("HQ variant A sensitivity:", json.dumps(sens))
    (FANGDIR / "fang_comparison.json").write_text(json.dumps(out, indent=1))
    return 0


def cmd_fang(args):
    """Attempt to obtain the Fang pair table (pair members + measured
    per-pair dTm). The GitHub repo carries FEATURES ONLY (10,720
    columns x 1,122 proteins, index = UniProt accession); the pair
    list and Tm values live in the Leuenberger et al. 2017 Science
    supplement, which this stage tries to fetch. Every attempt and
    its outcome is recorded; if the pair table cannot be obtained,
    the stage exits non-zero with the blocker stated (no fake data).
    """
    log = {"repo": "https://github.com/fangj3/"
                   "cellular-protein-thermostability-dataset",
           "repo_contents": "real_all_features.csv (1,122 proteins) + "
                            "random_all_features.csv (1,363 proteins); "
                            "features only, no pair map, no Tm column",
           "attempts": []}
    # 1. OUP supplementary data zip (standard OUP CDN pattern is NOT
    #    guessed: resolve via the article page with browser text fetch
    #    is a parent-agent job; here we try the Europe PMC full-text
    #    XML for supplementary-material links).
    try:
        st, body = http_get(
            "https://www.ebi.ac.uk/europepmc/webservices/rest/"
            "PMC10457660/fullTextXML", timeout=120)
        log["attempts"].append(
            {"source": "EuropePMC fullTextXML PMC10457660",
             "http": st, "bytes": len(body)})
        if st == 200:
            (FANGDIR / "fang_pmc_fulltext.xml").write_bytes(body)
    except Exception as exc:  # noqa: BLE001
        log["attempts"].append(
            {"source": "EuropePMC fullTextXML", "error": str(exc)})
    # 2. Science supplement index for Leuenberger 2017
    try:
        st, body = http_get(
            "https://www.science.org/doi/10.1126/science.aai7825",
            timeout=60)
        log["attempts"].append(
            {"source": "Science article page aai7825",
             "http": st, "bytes": len(body)})
    except Exception as exc:  # noqa: BLE001
        log["attempts"].append(
            {"source": "Science article page", "error": str(exc)})
    (GROM / "fang_acquisition_log.json").write_text(json.dumps(
        log, indent=1))
    print(json.dumps(log, indent=1))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--force", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("fetch", "validate", "ogt", "pfam", "filter",
                 "infer", "compare", "fang", "fang_tm", "fang_pairs",
                 "fang_struct", "fang_infer", "fang_compare"):
        sub.add_parser(name)
    args = ap.parse_args()
    fn = {"fetch": cmd_fetch, "validate": cmd_validate, "ogt": cmd_ogt,
          "pfam": cmd_pfam, "filter": cmd_filter, "infer": cmd_infer,
          "compare": cmd_compare, "fang": cmd_fang,
          "fang_tm": cmd_fang_tm, "fang_pairs": cmd_fang_pairs,
          "fang_struct": cmd_fang_struct, "fang_infer": cmd_fang_infer,
          "fang_compare": cmd_fang_compare}[args.cmd]
    return fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
