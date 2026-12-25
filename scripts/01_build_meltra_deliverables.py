#!/usr/bin/env python3
"""Build meltra_bench_all_datasets.xlsx and meltra-bench-organized.zip.

100% grounded in the real datasets from meltra-bench (no demo, no fake/stub data).
"""
import csv
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import tempfile
import zipfile

import numpy as np
import openpyxl
from openpyxl.chart import BarChart, Reference
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.utils.cell import range_boundaries
import pandas as pd
import pypdfium2 as pdfium
from scipy.stats import spearmanr

ROOT = pathlib.Path("/working_dir/c_86b44ca101da4262")
SRC = ROOT / "artifacts/file_generation/ttl=63d/intermediate/meltra_extracted"
INTERMEDIATE = ROOT / "artifacts/file_generation/ttl=63d/intermediate"
OUT_DIR = ROOT / "artifacts/file_generation/ttl=63d/output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

XLSX_PATH = OUT_DIR / "meltra_bench_all_datasets.xlsx"
ZIP_PATH = OUT_DIR / "meltra-bench-organized.zip"

# ── Visual Design Tokens (Scientific Navy & Slate Palette) ──
PRIMARY = "1B365D"      # Deep Navy
ACCENT = "2B6CB0"       # Steel Blue
SUBHEADER = "E8EEF5"    # Pale Blue-Gray
ALT_ROW = "F7FAFC"      # Very Light Slate
TOTAL_BG = "EDF2F7"     # Soft Summary Gray-Blue
BORDER_COL = "CBD5E0"   # Muted Slate Border
TEXT_DARK = "1A202C"
TEXT_MUTED = "4A5568"

FONT_TITLE = Font(name="Calibri", size=15, bold=True, color="FFFFFF")
FONT_SUBTITLE = Font(name="Calibri", size=10, italic=True, color="E2E8F0")
FONT_SEC = Font(name="Calibri", size=11, bold=True, color=PRIMARY)
FONT_HDR = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
FONT_DATA = Font(name="Calibri", size=10, color=TEXT_DARK)
FONT_BOLD = Font(name="Calibri", size=10, bold=True, color=TEXT_DARK)
FONT_KPI_H = Font(name="Calibri", size=9, bold=True, color="FFFFFF")
FONT_KPI_V = Font(name="Calibri", size=14, bold=True, color=PRIMARY)
FONT_KPI_S = Font(name="Calibri", size=9, color=TEXT_MUTED)

FILL_PRIMARY = PatternFill("solid", fgColor=PRIMARY)
FILL_ACCENT = PatternFill("solid", fgColor=ACCENT)
FILL_SUB = PatternFill("solid", fgColor=SUBHEADER)
FILL_ALT = PatternFill("solid", fgColor=ALT_ROW)
FILL_TOTAL = PatternFill("solid", fgColor=TOTAL_BG)
FILL_KPI_BG = PatternFill("solid", fgColor="F8FAFC")

THIN_SIDE = Side(style="thin", color=BORDER_COL)
NAVY_SIDE = Side(style="thin", color=PRIMARY)
DOUBLE_NAVY = Side(style="double", color=PRIMARY)

BORDER_DATA = Border(left=THIN_SIDE, right=THIN_SIDE, top=THIN_SIDE, bottom=THIN_SIDE)
BORDER_TOTAL = Border(left=THIN_SIDE, right=THIN_SIDE, top=NAVY_SIDE, bottom=DOUBLE_NAVY)
BORDER_KPI = Border(left=THIN_SIDE, right=THIN_SIDE, top=THIN_SIDE, bottom=THIN_SIDE)

ALIGN_L = Alignment(horizontal="left", vertical="center")
ALIGN_R = Alignment(horizontal="right", vertical="center")
ALIGN_C = Alignment(horizontal="center", vertical="center")
ALIGN_WRAP = Alignment(horizontal="left", vertical="center", wrap_text=True)


def style_merged(ws, cell_range, font=None, fill=None, alignment=None, border=None):
    min_c, min_r, max_c, max_r = range_boundaries(cell_range)
    for row in ws.iter_rows(min_row=min_r, max_row=max_r, min_col=min_c, max_col=max_c):
        for cell in row:
            if font:
                cell.font = font
            if fill:
                cell.fill = fill
            if alignment:
                cell.alignment = alignment
            if border:
                cell.border = border


def add_banner(ws, title, subtitle, max_col):
    ws.views.sheetView[0].showGridLines = True
    ws.page_setup.orientation = "landscape"
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    end_col = get_column_letter(max_col)
    ws.merge_cells(f"A1:{end_col}1")
    ws["A1"] = title
    style_merged(ws, f"A1:{end_col}1", font=FONT_TITLE, fill=FILL_PRIMARY, alignment=ALIGN_L)
    ws.row_dimensions[1].height = 28

    ws.merge_cells(f"A2:{end_col}2")
    ws["A2"] = subtitle
    style_merged(ws, f"A2:{end_col}2", font=FONT_SUBTITLE, fill=FILL_ACCENT, alignment=ALIGN_L)
    ws.row_dimensions[2].height = 19


def add_section_header(ws, row_idx, text, max_col):
    end_col = get_column_letter(max_col)
    ws.merge_cells(f"A{row_idx}:{end_col}{row_idx}")
    ws[f"A{row_idx}"] = text
    style_merged(ws, f"A{row_idx}:{end_col}{row_idx}", font=FONT_SEC, fill=FILL_SUB, alignment=ALIGN_L)
    ws.row_dimensions[row_idx].height = 21


def write_table(ws, start_row, headers, rows, col_formats=None, center_cols=None, zebra=True, summary_rows=None):
    """Write header + data rows + optional summary rows. Returns last written row."""
    col_formats = col_formats or {}
    center_cols = set(center_cols or [])
    n_cols = len(headers)

    for c_idx, h in enumerate(headers, start=1):
        cell = ws.cell(row=start_row, column=c_idx, value=h)
        cell.font = FONT_HDR
        cell.fill = FILL_PRIMARY
        cell.border = BORDER_DATA
        if c_idx in center_cols:
            cell.alignment = ALIGN_C
        else:
            cell.alignment = ALIGN_L
    ws.row_dimensions[start_row].height = 22

    r_idx = start_row + 1
    for i, row_vals in enumerate(rows):
        for c_idx in range(1, n_cols + 1):
            val = row_vals[c_idx - 1] if c_idx - 1 < len(row_vals) else None
            if isinstance(val, float) and (np.isnan(val) or np.isinf(val)):
                val = None
            cell = ws.cell(row=r_idx, column=c_idx, value=val)
            cell.font = FONT_DATA
            cell.border = BORDER_DATA
            if zebra and (i % 2 == 1):
                cell.fill = FILL_ALT
            if c_idx in center_cols:
                cell.alignment = ALIGN_C
            elif c_idx in col_formats or isinstance(val, (int, float)) or (isinstance(val, str) and val.startswith("=")):
                cell.alignment = ALIGN_R
            else:
                cell.alignment = ALIGN_L
            if c_idx in col_formats and val is not None:
                cell.number_format = col_formats[c_idx]
        r_idx += 1

    if summary_rows:
        for s_vals in summary_rows:
            for c_idx in range(1, n_cols + 1):
                val = s_vals[c_idx - 1] if c_idx - 1 < len(s_vals) else None
                cell = ws.cell(row=r_idx, column=c_idx, value=val)
                cell.font = FONT_BOLD
                cell.fill = FILL_TOTAL
                cell.border = BORDER_TOTAL
                if c_idx in center_cols:
                    cell.alignment = ALIGN_C
                elif isinstance(val, (int, float)) or (isinstance(val, str) and val.startswith("=")):
                    cell.alignment = ALIGN_R
                else:
                    cell.alignment = ALIGN_L
                if c_idx in col_formats and val is not None:
                    cell.number_format = col_formats[c_idx]
            ws.row_dimensions[r_idx].height = 20
            r_idx += 1

    return r_idx - 1


def autofit_columns(ws, min_w=11, max_w=38, skip_rows=(1, 2)):
    merged_multi = {
        cell.coordinate
        for rng in ws.merged_cells.ranges
        if rng.min_col != rng.max_col
        for row in ws[rng.coord]
        for cell in row
    }
    for col in ws.columns:
        max_len = 0
        col_idx = col[0].column
        for cell in col:
            if cell.row in skip_rows or cell.coordinate in merged_multi:
                continue
            v = cell.value
            if v is None:
                continue
            s = str(v)
            if s.startswith("="):
                max_len = max(max_len, 10)
            else:
                if isinstance(v, float):
                    s = f"{v:.4f}"
                max_len = max(max_len, len(s))
        ws.column_dimensions[get_column_letter(col_idx)].width = min(max(max_len + 4, min_w), max_w)


def clean_str(val):
    if val is None:
        return None
    s = str(val).strip()
    return s if s else None


def build_workbook():
    print("Building meltra_bench_all_datasets.xlsx ...")
    wb = openpyxl.Workbook()

    # Load core metadata
    splits = json.load(open(SRC / "splits/splits_clean.json"))
    gate3 = json.load(open(SRC / "splits/gate3_exclusions.json"))
    parent_leak = json.load(open(SRC / "leakage/parent_pdb_leak_full.json"))
    flex139_ids = set(x.strip() for x in open(SRC / "splits/ids_flexpert139.txt") if x.strip())
    dyna82_ids = set(x.strip() for x in open(SRC / "splits/ids_dynamode82.txt") if x.strip())
    parent_overlap_set = set(parent_leak.get("test_domains_sharing_parent_pdb_with_train", []))

    # ------------------------------------------------------------------
    # SHEET 1: Executive_Summary (populated after detail sheets so refs are exact)
    # ------------------------------------------------------------------
    ws_exec = wb.active
    ws_exec.title = "Executive_Summary"

    # ------------------------------------------------------------------
    # SHEET 2: Test529_mdCATH (529 real domains recomputed from .npz)
    # ------------------------------------------------------------------
    ws_t529 = wb.create_sheet("Test529_mdCATH")
    t529_headers = [
        "Domain", "Stratum", "Max_TM_vs_Train", "TM_Best_Target",
        "Parent_PDB_Overlap", "N_Residues",
        "Spearman_320K", "Spearman_348K", "Spearman_379K", "Spearman_413K", "Spearman_450K",
        "Overall_Spearman",
        "MAE_320K_A", "MAE_348K_A", "MAE_379K_A", "MAE_413K_A", "MAE_450K_A",
    ]
    add_banner(
        ws_t529,
        "mdCATH Test-529 Per-Domain Benchmark Results (Meltra Seed 42 Frozen Checkpoint)",
        "Recomputed from real predictions/meltra/test529_pred_dump/*.npz vs ground_truth/test529_rmsf/*.npz; stratified by fold-novelty TM-score (<0.5 strict unseen vs >=0.5 seen fold).",
        len(t529_headers),
    )

    t529_rows = []
    masks = splits["masks"]
    for idx, d in enumerate(sorted(splits["test"])):
        r_excel = 5 + idx
        m = masks[d]
        pred = np.load(SRC / f"predictions/meltra/test529_pred_dump/{d}.npz")["rmsf_at_temps"]
        true = np.load(SRC / f"ground_truth/test529_rmsf/{d}_RMSF_allT.npz")["rmsf"].mean(axis=1)
        n_res = int(pred.shape[1])
        sps = [float(spearmanr(pred[ti], true[ti])[0]) for ti in range(5)]
        maes = [float(np.mean(np.abs(pred[ti] - true[ti]))) for ti in range(5)]
        t529_rows.append([
            d,
            m["stratum"],
            float(m["max_tm"]) if m.get("max_tm") is not None else None,
            clean_str(m.get("tm_best_target")),
            "YES" if d in parent_overlap_set else "NO",
            n_res,
            sps[0], sps[1], sps[2], sps[3], sps[4],
            f"=AVERAGE(G{r_excel}:K{r_excel})",
            maes[0], maes[1], maes[2], maes[3], maes[4],
        ])

    last_t529 = 4 + len(t529_rows)  # row 533
    t529_summary = [
        [
            "Mean — All Test-529", "ALL", f"=AVERAGE(C5:C{last_t529})", None, None,
            f"=AVERAGE(F5:F{last_t529})",
            f"=AVERAGE(G5:G{last_t529})", f"=AVERAGE(H5:H{last_t529})",
            f"=AVERAGE(I5:I{last_t529})", f"=AVERAGE(J5:J{last_t529})",
            f"=AVERAGE(K5:K{last_t529})", f"=AVERAGE(L5:L{last_t529})",
            f"=AVERAGE(M5:M{last_t529})", f"=AVERAGE(N5:N{last_t529})",
            f"=AVERAGE(O5:O{last_t529})", f"=AVERAGE(P5:P{last_t529})",
            f"=AVERAGE(Q5:Q{last_t529})",
        ],
        [
            "Mean — Strict Unseen Fold (TM < 0.5)", "strict_unseen_fold",
            f'=AVERAGEIF($B$5:$B${last_t529},"strict_unseen_fold",C5:C{last_t529})', None, None,
            f'=AVERAGEIF($B$5:$B${last_t529},"strict_unseen_fold",F5:F{last_t529})',
            f'=AVERAGEIF($B$5:$B${last_t529},"strict_unseen_fold",G5:G{last_t529})',
            f'=AVERAGEIF($B$5:$B${last_t529},"strict_unseen_fold",H5:H{last_t529})',
            f'=AVERAGEIF($B$5:$B${last_t529},"strict_unseen_fold",I5:I{last_t529})',
            f'=AVERAGEIF($B$5:$B${last_t529},"strict_unseen_fold",J5:J{last_t529})',
            f'=AVERAGEIF($B$5:$B${last_t529},"strict_unseen_fold",K5:K{last_t529})',
            f'=AVERAGEIF($B$5:$B${last_t529},"strict_unseen_fold",L5:L{last_t529})',
            f'=AVERAGEIF($B$5:$B${last_t529},"strict_unseen_fold",M5:M{last_t529})',
            f'=AVERAGEIF($B$5:$B${last_t529},"strict_unseen_fold",N5:N{last_t529})',
            f'=AVERAGEIF($B$5:$B${last_t529},"strict_unseen_fold",O5:O{last_t529})',
            f'=AVERAGEIF($B$5:$B${last_t529},"strict_unseen_fold",P5:P{last_t529})',
            f'=AVERAGEIF($B$5:$B${last_t529},"strict_unseen_fold",Q5:Q{last_t529})',
        ],
        [
            "Mean — Seen Fold (TM >= 0.5)", "seen_fold",
            f'=AVERAGEIF($B$5:$B${last_t529},"seen_fold",C5:C{last_t529})', None, None,
            f'=AVERAGEIF($B$5:$B${last_t529},"seen_fold",F5:F{last_t529})',
            f'=AVERAGEIF($B$5:$B${last_t529},"seen_fold",G5:G{last_t529})',
            f'=AVERAGEIF($B$5:$B${last_t529},"seen_fold",H5:H{last_t529})',
            f'=AVERAGEIF($B$5:$B${last_t529},"seen_fold",I5:I{last_t529})',
            f'=AVERAGEIF($B$5:$B${last_t529},"seen_fold",J5:J{last_t529})',
            f'=AVERAGEIF($B$5:$B${last_t529},"seen_fold",K5:K{last_t529})',
            f'=AVERAGEIF($B$5:$B${last_t529},"seen_fold",L5:L{last_t529})',
            f'=AVERAGEIF($B$5:$B${last_t529},"seen_fold",M5:M{last_t529})',
            f'=AVERAGEIF($B$5:$B${last_t529},"seen_fold",N5:N{last_t529})',
            f'=AVERAGEIF($B$5:$B${last_t529},"seen_fold",O5:O{last_t529})',
            f'=AVERAGEIF($B$5:$B${last_t529},"seen_fold",P5:P{last_t529})',
            f'=AVERAGEIF($B$5:$B${last_t529},"seen_fold",Q5:Q{last_t529})',
        ],
        [
            "Mean — Clean Parent-PDB (n=456)", "NO_OVERLAP",
            f'=AVERAGEIF($E$5:$E${last_t529},"NO",C5:C{last_t529})', None, "NO",
            f'=AVERAGEIF($E$5:$E${last_t529},"NO",F5:F{last_t529})',
            f'=AVERAGEIF($E$5:$E${last_t529},"NO",G5:G{last_t529})',
            f'=AVERAGEIF($E$5:$E${last_t529},"NO",H5:H{last_t529})',
            f'=AVERAGEIF($E$5:$E${last_t529},"NO",I5:I{last_t529})',
            f'=AVERAGEIF($E$5:$E${last_t529},"NO",J5:J{last_t529})',
            f'=AVERAGEIF($E$5:$E${last_t529},"NO",K5:K{last_t529})',
            f'=AVERAGEIF($E$5:$E${last_t529},"NO",L5:L{last_t529})',
            f'=AVERAGEIF($E$5:$E${last_t529},"NO",M5:M{last_t529})',
            f'=AVERAGEIF($E$5:$E${last_t529},"NO",N5:N{last_t529})',
            f'=AVERAGEIF($E$5:$E${last_t529},"NO",O5:O{last_t529})',
            f'=AVERAGEIF($E$5:$E${last_t529},"NO",P5:P{last_t529})',
            f'=AVERAGEIF($E$5:$E${last_t529},"NO",Q5:Q{last_t529})',
        ],
    ]
    t529_fmts = {3: "0.0000", 6: "#,##0"}
    for ci in range(7, 18):
        t529_fmts[ci] = "0.0000"
    write_table(ws_t529, 4, t529_headers, t529_rows, col_formats=t529_fmts, center_cols=[5], summary_rows=t529_summary)
    ws_t529.freeze_panes = "A5"
    autofit_columns(ws_t529)

    t529_all_row = last_t529 + 1
    t529_unseen_row = last_t529 + 2
    t529_seen_row = last_t529 + 3
    t529_clean_row = last_t529 + 4

    # ------------------------------------------------------------------
    # SHEET 3: ATLAS_300K (1,938 real ATLAS chains)
    # ------------------------------------------------------------------
    ws_atlas = wb.create_sheet("ATLAS_300K")
    atlas_headers = [
        "Domain", "N_Residues", "Strict_OOD", "In_FlexPert139", "In_DynaMode82",
        "Spearman_300K", "Pearson_300K", "MAE_300K_A",
        "Spearman_320K", "Pearson_320K", "MAE_320K_A",
        "Pred300_Median_A", "True_Median_A",
    ]
    add_banner(
        ws_atlas,
        "ATLAS 300 K Benchmark — All 1,938 Proteins (Meltra Zero-Shot Extrapolation)",
        "Source: predictions/meltra/atlas_eval.jsonl. Note: 300 K is below Meltra's 320 K training floor (extrapolation). Strict OOD n=866.",
        len(atlas_headers),
    )
    atlas_by_dom = {}
    atlas_rows = []
    with open(SRC / "predictions/meltra/atlas_eval.jsonl") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            d = r["domain"]
            atlas_by_dom[d] = r
            atlas_rows.append([
                d, int(r["n"]),
                "YES" if r.get("strict_ood") else "NO",
                "YES" if d in flex139_ids else "NO",
                "YES" if d in dyna82_ids else "NO",
                r["spearman300"], r["pearson300"], r["mae300_A"],
                r["spearman320"], r["pearson320"], r["mae320_A"],
                r["pred300_median_A"], r["true_median_A"],
            ])
    last_atlas = 4 + len(atlas_rows)
    atlas_summary = [
        ["Mean — Full ATLAS (n=1,938)", f"=AVERAGE(B5:B{last_atlas})", "ALL", None, None]
        + [f"=AVERAGE({get_column_letter(c)}5:{get_column_letter(c)}{last_atlas})" for c in range(6, 14)],
        ["Mean — Strict OOD (n=866)", f'=AVERAGEIF($C$5:$C${last_atlas},"YES",B5:B{last_atlas})', "YES", None, None]
        + [f'=AVERAGEIF($C$5:$C${last_atlas},"YES",{get_column_letter(c)}5:{get_column_letter(c)}{last_atlas})' for c in range(6, 14)],
        ["Mean — FlexPert-139", f'=AVERAGEIF($D$5:$D${last_atlas},"YES",B5:B{last_atlas})', None, "YES", None]
        + [f'=AVERAGEIF($D$5:$D${last_atlas},"YES",{get_column_letter(c)}5:{get_column_letter(c)}{last_atlas})' for c in range(6, 14)],
        ["Mean — DynaMode-82", f'=AVERAGEIF($E$5:$E${last_atlas},"YES",B5:B{last_atlas})', None, None, "YES"]
        + [f'=AVERAGEIF($E$5:$E${last_atlas},"YES",{get_column_letter(c)}5:{get_column_letter(c)}{last_atlas})' for c in range(6, 14)],
    ]
    atlas_fmts = {2: "#,##0"}
    for ci in range(6, 14):
        atlas_fmts[ci] = "0.0000"
    write_table(ws_atlas, 4, atlas_headers, atlas_rows, col_formats=atlas_fmts, center_cols=[3, 4, 5], summary_rows=atlas_summary)
    ws_atlas.freeze_panes = "A5"
    autofit_columns(ws_atlas)

    atlas_all_row = last_atlas + 1
    atlas_ood_row = last_atlas + 2
    atlas_f139_row = last_atlas + 3
    atlas_d82_row = last_atlas + 4

    # ------------------------------------------------------------------
    # SHEET 4: Q1_Competitors_197 (Unified Q1 split: Meltra, BackFlip-2, DynaProt, FlexPert-3D)
    # ------------------------------------------------------------------
    ws_q1 = wb.create_sheet("Q1_Competitors_197")
    q1_headers = [
        "Domain", "N_Residues", "Strict_OOD", "In_FlexPert139", "In_DynaMode82",
        "Meltra_Spearman", "Meltra_Pearson", "Meltra_MAE_A",
        "BackFlip2_Spearman", "BackFlip2_Pearson", "BackFlip2_MAE_A",
        "DynaProt_Spearman", "DynaProt_Pearson", "DynaProt_MAE_A",
        "FlexPert3D_Spearman", "FlexPert3D_Pearson", "FlexPert3D_MAE_A",
    ]
    add_banner(
        ws_q1,
        "Q1 Unified Benchmark (Union 197 Proteins = FlexPert-139 U DynaMode-82, 300 K)",
        "Sources: backflip_rows_union197.csv, dynaprot_rows_union197.csv, flexpert3d_rows_union196.csv, atlas_eval.jsonl. Blank cells = not scored (1 protein in FlexPert-3D).",
        len(q1_headers),
    )
    bf_df = pd.read_csv(SRC / "predictions/backflip/backflip_rows_union197.csv").set_index("domain")
    dp_df = pd.read_csv(SRC / "predictions/dynaprot/dynaprot_rows_union197.csv").set_index("domain")
    fp_df = pd.read_csv(SRC / "predictions/flexpert/flexpert3d_rows_union196.csv").set_index("domain")
    union_doms = sorted(set(bf_df.index) | set(dp_df.index) | set(fp_df.index))

    q1_rows = []
    for d in union_doms:
        m = atlas_by_dom.get(d, {})
        bf = bf_df.loc[d] if d in bf_df.index else None
        dp = dp_df.loc[d] if d in dp_df.index else None
        fp = fp_df.loc[d] if d in fp_df.index else None
        n_res = int(bf["n_residues"]) if bf is not None else int(m.get("n", 0))
        strict_ood = "YES" if (bf is not None and bool(bf["strict_ood"])) else "NO"
        q1_rows.append([
            d, n_res, strict_ood,
            "YES" if d in flex139_ids else "NO",
            "YES" if d in dyna82_ids else "NO",
            m.get("spearman300"), m.get("pearson300"), m.get("mae300_A"),
            float(bf["spearman300"]) if bf is not None else None,
            float(bf["pearson300"]) if bf is not None else None,
            float(bf["mae300_A"]) if bf is not None else None,
            float(dp["spearman300"]) if dp is not None else None,
            float(dp["pearson300"]) if dp is not None else None,
            float(dp["mae300_A"]) if dp is not None else None,
            float(fp["spearman300"]) if fp is not None else None,
            float(fp["pearson300"]) if fp is not None else None,
            float(fp["mae300_A"]) if fp is not None else None,
        ])
    last_q1 = 4 + len(q1_rows)
    q1_summary = [
        ["Mean — Union 197 (196 FlexPert)", f"=AVERAGE(B5:B{last_q1})", "ALL", None, None]
        + [f"=AVERAGE({get_column_letter(c)}5:{get_column_letter(c)}{last_q1})" for c in range(6, 18)],
        ["Mean — DynaMode-82 (Clean 82)", f'=AVERAGEIF($E$5:$E${last_q1},"YES",B5:B{last_q1})', None, None, "YES"]
        + [f'=AVERAGEIF($E$5:$E${last_q1},"YES",{get_column_letter(c)}5:{get_column_letter(c)}{last_q1})' for c in range(6, 18)],
        ["Mean — FlexPert-139", f'=AVERAGEIF($D$5:$D${last_q1},"YES",B5:B{last_q1})', None, "YES", None]
        + [f'=AVERAGEIF($D$5:$D${last_q1},"YES",{get_column_letter(c)}5:{get_column_letter(c)}{last_q1})' for c in range(6, 18)],
    ]
    q1_fmts = {2: "#,##0"}
    for ci in range(6, 18):
        q1_fmts[ci] = "0.0000"
    write_table(ws_q1, 4, q1_headers, q1_rows, col_formats=q1_fmts, center_cols=[3, 4, 5], summary_rows=q1_summary)
    ws_q1.freeze_panes = "A5"
    autofit_columns(ws_q1)
    q1_d82_row = last_q1 + 2

    # ------------------------------------------------------------------
    # SHEET 5: aSAMt_300K_and_MultiT (n=49 300K + n=25 Multi-Temp 320K/450K)
    # ------------------------------------------------------------------
    ws_asamt = wb.create_sheet("aSAMt_300K_and_MultiT")
    max_asamt_col = 12
    add_banner(
        ws_asamt,
        "aSAMt vs Meltra — 300 K Comparison (n=49) & Multi-Temperature Headroom Capture (n=25)",
        "Sources: predictions/asamt/compare49_rows.jsonl (300 K) and predictions/asamt/asamt_multitemp_headroom_capture.json (320 K / 450 K).",
        max_asamt_col,
    )

    add_section_header(ws_asamt, 4, "Table A — aSAMt vs Meltra at 300 K (ATLAS Strict OOD, n=49)", max_asamt_col)
    asamt49_headers = [
        "Domain", "N_Residues",
        "Meltra_Spearman", "Meltra_Pearson", "Meltra_MAE_A", "Meltra_Median_A",
        "aSAMt_Spearman", "aSAMt_Pearson", "aSAMt_MAE_A", "aSAMt_Median_A",
        "Diff_Spearman_aSAMt_vs_Meltra", "Diff_MAE_Meltra_vs_aSAMt",
    ]
    asamt49_rows = []
    with open(SRC / "predictions/asamt/compare49_rows.jsonl") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            r = json.loads(line)
            rr = 6 + idx
            asamt49_rows.append([
                r["domain"], int(r["n"]),
                r["meltra_spearman300"], r["meltra_pearson300"], r["meltra_mae300_A"], r["meltra_pred_median_A"],
                r["asamt_spearman300"], r["asamt_pearson300"], r["asamt_mae300_A"], r["asamt_pred_median_A"],
                f"=G{rr}-C{rr}", f"=E{rr}-I{rr}",
            ])
    last_a49 = 5 + len(asamt49_rows)
    a49_summary = [
        ["Mean (n=49)", f"=AVERAGE(B6:B{last_a49})"]
        + [f"=AVERAGE({get_column_letter(c)}6:{get_column_letter(c)}{last_a49})" for c in range(3, 13)],
    ]
    a49_fmts = {2: "#,##0"}
    for ci in range(3, 13):
        a49_fmts[ci] = "0.0000"
    end_a49 = write_table(ws_asamt, 5, asamt49_headers, asamt49_rows, col_formats=a49_fmts, summary_rows=a49_summary)

    # Table B: Multi-temp n=25 (2 blank rows clearance)
    mt_sec_row = end_a49 + 3
    add_section_header(ws_asamt, mt_sec_row, "Table B — aSAMt vs Meltra Multi-Temperature 320 K / 450 K (mdCATH Stratified Slice, n=25)", max_asamt_col)
    mt_data = json.load(open(SRC / "predictions/asamt/asamt_multitemp_headroom_capture.json"))
    mt_headers = [
        "Domain", "N_Residues", "Oracle_450", "Ceiling_450", "Headroom_450",
        "aSAMt_320K_Sp", "aSAMt_450K_Sp", "aSAMt_Static320_at_450", "aSAMt_MAE_450K_A",
        "Meltra_320K_Sp", "Meltra_450K_Sp", "Meltra_MAE_450K_A",
    ]
    mt_rows = []
    for r in mt_data["per_domain"]:
        mt_rows.append([
            r["domain"], int(r["n_res"]), r["oracle_450"], r["ceil_450"], r["headroom_450"],
            r["asamt_acc_320"], r["asamt_acc_450"], r["asamt_static320_at_450"], r["asamt_mae_450"],
            r["meltra_acc_320"], r["meltra_acc_450"], r["meltra_mae_450"],
        ])
    mt_start = mt_sec_row + 1
    last_mt = mt_start + len(mt_rows)
    mt_summary = [
        ["Mean (n=25)", f"=AVERAGE(B{mt_start+1}:B{last_mt})"]
        + [f"=AVERAGE({get_column_letter(c)}{mt_start+1}:{get_column_letter(c)}{last_mt})" for c in range(3, 13)],
    ]
    mt_fmts = {2: "#,##0"}
    for ci in range(3, 13):
        mt_fmts[ci] = "0.0000"
    write_table(ws_asamt, mt_start, mt_headers, mt_rows, col_formats=mt_fmts, summary_rows=mt_summary)
    ws_asamt.freeze_panes = "A6"
    autofit_columns(ws_asamt)

    # ------------------------------------------------------------------
    # SHEET 6: BFactors_300 (300 experimental X-ray B-factor proteins)
    # ------------------------------------------------------------------
    ws_bf = wb.create_sheet("BFactors_300")
    bf_json = json.load(open(SRC / "predictions/q2/bfactor_expansion_300.json"))
    fp_q2_df = pd.read_csv(SRC / "predictions/flexpert/flexpert3d_q2_rows.csv")
    fp_q2_map = {str(r["pdb"]).lower(): r for _, r in fp_q2_df.iterrows()}

    bf_headers = [
        "PDB", "Chain", "N_Residues", "Mean_Bfactor_RMSF_A", "Mean_Meltra320_A",
        "Meltra_300K_Spearman", "Meltra_300K_Pearson",
        "Meltra_320K_Spearman", "Meltra_320K_Pearson",
        "WCN_Spearman", "WCN_Pearson",
        "FlexPert3D_Spearman", "FlexPert3D_Pearson",
    ]
    add_banner(
        ws_bf,
        "Experimental X-Ray B-Factors Benchmark (n=300 Proteins)",
        "Sources: predictions/q2/bfactor_expansion_300.json joined with predictions/flexpert/flexpert3d_q2_rows.csv.",
        len(bf_headers),
    )
    bf_rows = []
    for r in bf_json["rows"]:
        pdb_l = str(r["pdb"]).lower()
        fp_r = fp_q2_map.get(pdb_l)
        bf_rows.append([
            r["pdb"], r["chain"], int(r["n"]),
            r.get("mean_bfactor_rmsf_A"), r.get("mean_meltra_rmsf_320_A"),
            r.get("spearman_meltra_300"), r.get("pearson_meltra_300"),
            r.get("spearman_meltra_320"), r.get("pearson_meltra_320"),
            r.get("spearman_negwcn"), r.get("pearson_negwcn"),
            float(fp_r["spearman"]) if fp_r is not None else None,
            float(fp_r["pearson"]) if fp_r is not None else None,
        ])
    last_bf = 4 + len(bf_rows)
    bf_summary = [
        ["Mean (n=300)", None, f"=AVERAGE(C5:C{last_bf})"]
        + [f"=AVERAGE({get_column_letter(c)}5:{get_column_letter(c)}{last_bf})" for c in range(4, 14)],
    ]
    bf_fmts = {3: "#,##0"}
    for ci in range(4, 14):
        bf_fmts[ci] = "0.0000"
    write_table(ws_bf, 4, bf_headers, bf_rows, col_formats=bf_fmts, center_cols=[2], summary_rows=bf_summary)
    ws_bf.freeze_panes = "A5"
    autofit_columns(ws_bf)
    bf_mean_row = last_bf + 1

    # ------------------------------------------------------------------
    # SHEET 7: NMR_S2_72 (72 BMRB NMR order parameter proteins)
    # ------------------------------------------------------------------
    ws_nmr = wb.create_sheet("NMR_S2_72")
    nmr_json = json.load(open(SRC / "predictions/q2/bmrb_s2_comparison.json"))
    nmr_headers = [
        "BMRB_ID", "Entity_Name", "PDB_ID", "Chain", "Temp_K",
        "N_Model_Res", "N_S2_Shared",
        "Meltra_300K_Sp", "Meltra_320K_Sp", "WCN_Sp", "ANM_Sp",
    ]
    add_banner(
        ws_nmr,
        "Experimental NMR S² Order Parameter Benchmark (n=72 Proteins, Spearman(-RMSF, S²))",
        "Source: predictions/q2/bmrb_s2_comparison.json (per_protein).",
        len(nmr_headers),
    )
    nmr_rows = []
    for r in nmr_json["per_protein"]:
        nmr_rows.append([
            int(r["bmrb_id"]) if str(r.get("bmrb_id", "")).isdigit() else clean_str(r.get("bmrb_id")), clean_str(r.get("entity_name")),
            clean_str(r.get("pdb_id")), clean_str(r.get("chain")),
            r.get("temperature_K"), int(r["n_model_residues"]), int(r["n_s2_shared"]),
            r.get("meltra300_headline"), r.get("meltra320_headline"),
            r.get("wcn_headline"), r.get("anm_headline"),
        ])
    last_nmr = 4 + len(nmr_rows)
    nmr_summary = [
        ["Mean (n=72)", None, None, None, f"=AVERAGE(E5:E{last_nmr})",
         f"=AVERAGE(F5:F{last_nmr})", f"=AVERAGE(G5:G{last_nmr})",
         f"=AVERAGE(H5:H{last_nmr})", f"=AVERAGE(I5:I{last_nmr})",
         f"=AVERAGE(J5:J{last_nmr})", f"=AVERAGE(K5:K{last_nmr})"],
    ]
    nmr_fmts = {1: "0", 5: "0.0", 6: "#,##0", 7: "#,##0", 8: "0.0000", 9: "0.0000", 10: "0.0000", 11: "0.0000"}
    write_table(ws_nmr, 4, nmr_headers, nmr_rows, col_formats=nmr_fmts, center_cols=[3, 4], summary_rows=nmr_summary)
    ws_nmr.freeze_panes = "A5"
    autofit_columns(ws_nmr)
    nmr_mean_row = last_nmr + 1

    # ------------------------------------------------------------------
    # SHEET 8: Gromiha_173_Pairs
    # ------------------------------------------------------------------
    ws_grom = wb.create_sheet("Gromiha_173_Pairs")
    grom_json = json.load(open(SRC / "predictions/q2/gromiha_comparison.json"))
    grom_headers = [
        "Pair_ID", "Pfam", "Thermo_Species", "Meso_Species",
        "Thermo_OGT_C", "Meso_OGT_C", "Delta_OGT_C",
        "Thermo_RMSF_320K", "Meso_RMSF_320K", "Diff_320K_Thermo_Minus_Meso",
        "Thermo_RMSF_450K", "Meso_RMSF_450K", "Diff_450K_Thermo_Minus_Meso",
    ]
    add_banner(
        ws_grom,
        "Gromiha Thermophile vs Mesophile Ortholog Pairs (n=173 Pairs, Meltra)",
        "Source: predictions/q2/gromiha_comparison.json. Negative Diff indicates thermophile predicted stiffer than mesophile.",
        len(grom_headers),
    )
    grom_rows = []
    for idx, r in enumerate(grom_json["per_pair"]):
        rr = 5 + idx
        grom_rows.append([
            int(r["pair_id"]), clean_str(r.get("pfam")),
            clean_str(r.get("thermo_species")), clean_str(r.get("meso_species")),
            r.get("thermo_ogt"), r.get("meso_ogt"), r.get("d_ogt"),
            r.get("mean_rmsf_thermo_320K"), r.get("mean_rmsf_meso_320K"), f"=H{rr}-I{rr}",
            r.get("mean_rmsf_thermo_450K"), r.get("mean_rmsf_meso_450K"), f"=K{rr}-L{rr}",
        ])
    last_grom = 4 + len(grom_rows)
    grom_summary = [
        ["Mean (n=173)", None, None, None,
         f"=AVERAGE(E5:E{last_grom})", f"=AVERAGE(F5:F{last_grom})", f"=AVERAGE(G5:G{last_grom})",
         f"=AVERAGE(H5:H{last_grom})", f"=AVERAGE(I5:I{last_grom})", f"=AVERAGE(J5:J{last_grom})",
         f"=AVERAGE(K5:K{last_grom})", f"=AVERAGE(L5:L{last_grom})", f"=AVERAGE(M5:M{last_grom})"],
    ]
    grom_fmts = {1: "#,##0", 5: "0.0", 6: "0.0", 7: "0.0"}
    for ci in range(8, 14):
        grom_fmts[ci] = "0.0000"
    write_table(ws_grom, 4, grom_headers, grom_rows, col_formats=grom_fmts, center_cols=[2], summary_rows=grom_summary)
    ws_grom.freeze_panes = "A5"
    autofit_columns(ws_grom)

    # ------------------------------------------------------------------
    # SHEET 9: PocketMiner_45
    # ------------------------------------------------------------------
    ws_pm = wb.create_sheet("PocketMiner_45")
    pm_json = json.load(open(SRC / "predictions/q2/pocketminer_enrichment.json"))
    pm_headers = [
        "PDB", "Chain", "Split", "N_Residues", "N_Pocket_Res",
        "dRMSF_Median_Pct", "dRMSF_Mean_Pct", "dRMSF_TopDecile_Frac",
        "Aniso320_Median_Pct", "Aniso320_TopDecile_Frac",
    ]
    add_banner(
        ws_pm,
        "PocketMiner Cryptic-Pocket Enrichment (n=45 Pocket Proteins)",
        "Source: predictions/q2/pocketminer_enrichment.json. Within-protein percentile ranks (>0.5 = enriched; <0.5 = anti-enriched).",
        len(pm_headers),
    )
    pm_rows = []
    for r in pm_json["per_pocket"]:
        pm_rows.append([
            clean_str(r.get("pdb")), clean_str(r.get("chain")), clean_str(r.get("split")),
            int(r["n"]), int(r["n_pocket"]),
            r.get("dRMSF", {}).get("median_pct"), r.get("dRMSF", {}).get("mean_pct"),
            r.get("dRMSF", {}).get("frac_top_decile"),
            r.get("aniso320", {}).get("median_pct"), r.get("aniso320", {}).get("frac_top_decile"),
        ])
    last_pm = 4 + len(pm_rows)
    pm_summary = [
        ["Mean (n=45)", None, None, f"=AVERAGE(D5:D{last_pm})", f"=AVERAGE(E5:E{last_pm})",
         f"=AVERAGE(F5:F{last_pm})", f"=AVERAGE(G5:G{last_pm})",
         f"=AVERAGE(H5:H{last_pm})", f"=AVERAGE(I5:I{last_pm})", f"=AVERAGE(J5:J{last_pm})"],
    ]
    pm_fmts = {4: "#,##0", 5: "#,##0", 6: "0.0000", 7: "0.0000", 8: "0.0000", 9: "0.0000", 10: "0.0000"}
    write_table(ws_pm, 4, pm_headers, pm_rows, col_formats=pm_fmts, center_cols=[2, 3], summary_rows=pm_summary)
    ws_pm.freeze_panes = "A5"
    autofit_columns(ws_pm)

    # ------------------------------------------------------------------
    # SHEET 10: TEST_H_DeltaRank_LOTO
    # ------------------------------------------------------------------
    ws_tdl = wb.create_sheet("TEST_H_DeltaRank_LOTO")
    max_tdl_col = 9
    add_banner(
        ws_tdl,
        "TEST H Rotamer Redistribution, Delta-Rank Head Ablations, and LOTO / ESM2 Ablations",
        "Sources: test_h_consolidated_verdict.json, deltarank_head_*.json, loto_*_posttrain_eval.json, esm2_ablation_test_eval.json.",
        max_tdl_col,
    )

    # Section A: TEST H
    add_section_header(ws_tdl, 4, "Section A — TEST H Multiconformer Rotamer Redistribution (4 Systems, Powered Analyses)", max_tdl_col)
    th_json = json.load(open(SRC / "predictions/test_h/test_h_consolidated_verdict.json"))
    th_headers = [
        "System", "Analysis_Block", "Window_K", "N_Res", "N_Pos",
        "P1_Meltra_AUROC", "B1_RSA_AUROC", "B2_WCN_AUROC", "P1_Perm_p",
    ]
    th_rows = []
    for s in th_json["per_system_powered"]:
        w = s["window_K"]
        th_rows.append([
            s["system"], s["analysis_block"], f"{w[0]}-{w[1]} K",
            int(s["n"]), int(s["n_positive"]),
            s["P1_-abs_dRMSF"]["auroc"], s["B1_-RSA"]["auroc"], s["B2_WCN"]["auroc"],
            s["P1_-abs_dRMSF"]["permutation_p"],
        ])
    pooled = th_json["pooled_auroc_logit_fixed_effect"]
    th_rows.append([
        "Pooled (Fixed-Effect Logit)", "4 systems (descriptive)", "Heterogeneous",
        "=SUM(D6:D9)", "=SUM(E6:E9)",
        pooled["P1_-abs_dRMSF"]["pooled_auroc"], pooled["B1_-RSA"]["pooled_auroc"],
        pooled["B2_WCN"]["pooled_auroc"], pooled["P1_-abs_dRMSF"]["p"],
    ])
    th_rows.append([
        "Static Control (-Meltra RMSF 320K)", "4 systems (Protocol 08)", "Static 320 K",
        721, 142, 0.6091, None, None, None,
    ])
    th_fmts = {4: "#,##0", 5: "#,##0", 6: "0.0000", 7: "0.0000", 8: "0.0000", 9: "0.00E+00"}
    end_th = write_table(ws_tdl, 5, th_headers, th_rows, col_formats=th_fmts, center_cols=[3], zebra=False)

    # Section B: Delta-rank head & ablations
    dr_sec = end_th + 3
    add_section_header(ws_tdl, dr_sec, "Section B — Delta-Rank Correction Head & Ablations at 450 K (Test-529, n=529)", max_tdl_col)
    dr_headers = [
        "Variant", "N_Features", "Corrected_Median_Sp", "Corrected_Mean_Sp",
        "Paired_Gain_vs_Pred320", "Headroom_Capture", "InnerVal_R2", "Key_Finding", "Source_File",
    ]
    dr_rows = [
        ["Production Head (Realistic)", 67, 0.6747, 0.6408, 0.1362, 0.2933, 0.3036, "Trained on train-4319; probe designed on test-529", "deltarank_head_20261207.json"],
        ["PROD-MINUS (No Temp-Response Feats)", 60, 0.6641, 0.6327, 0.1302, 0.2661, 0.2920, "Retains 95.6% of gain; thermal channel NOT carrier", "deltarank_head_ablations_20261209_prodminus.json"],
        ["Ablation B (Full 71 w/ True-320K)", 71, 0.5626, 0.5292, 0.0446, 0.0059, 0.4708, "Shortcut crowding on true-320K hurts OOD transfer", "deltarank_head_ablations_20261209.json"],
        ["Ablation B-minus (True-320K, No Temp)", 64, 0.5530, 0.5203, 0.0282, -0.0187, 0.4605, "Confirms thermal features add minimal signal", "deltarank_head_ablations_20261209_Bminus.json"],
        ["Ablation A (Rank-Only Prior)", 2, 0.4856, 0.4222, 0.0000, -0.1915, 0.0863, "Monotone rank prior rejected (p=0.163)", "deltarank_head_ablations_20261209.json"],
        ["Meltra Base pred450", None, 0.4850, 0.4537, -0.0001, -0.1930, None, "Below true-320K oracle (-19.3% capture)", "deltarank_head_20261207.json"],
        ["Oracle (True 320K MD Profile)", None, 0.5603, 0.4979, None, 0.0000, None, "0% capture baseline by definition", "headroom_noise_ceiling_20261206.json"],
    ]
    dr_fmts = {2: "#,##0", 3: "0.0000", 4: "0.0000", 5: "+0.0000;-0.0000;0.0000", 6: "0.0%", 7: "0.0000"}
    end_dr = write_table(ws_tdl, dr_sec + 1, dr_headers, dr_rows, col_formats=dr_fmts, zebra=False)

    # Section C: LOTO & ESM2 Ablations
    loto_sec = end_dr + 3
    add_section_header(ws_tdl, loto_sec, "Section C — Leave-One-Temperature-Out (LOTO) & ESM2 Ablation (Test-529 Mean Spearman)", max_tdl_col)
    l379 = json.load(open(SRC / "predictions/loto/loto_379_posttrain_eval.json"))["test"]["model"]
    l450 = json.load(open(SRC / "predictions/loto/loto_450_posttrain_eval.json"))["test"]["model"]
    esm2 = json.load(open(SRC / "predictions/ablation/esm2_ablation_test_eval.json"))["test"]["model"]
    loto_headers = [
        "Run", "Holdout_or_Change", "Sp_320K", "Sp_348K", "Sp_379K", "Sp_413K", "Sp_450K", "Mean_5T", "MAE_450K_A",
    ]
    r_l0 = loto_sec + 2
    loto_rows = [
        ["Meltra Frozen (Seed 42)", "All 5 temps", f"=Test529_mdCATH!G{t529_all_row}", f"=Test529_mdCATH!H{t529_all_row}", f"=Test529_mdCATH!I{t529_all_row}", f"=Test529_mdCATH!J{t529_all_row}", f"=Test529_mdCATH!K{t529_all_row}", f"=AVERAGE(C{r_l0}:G{r_l0})", f"=Test529_mdCATH!Q{t529_all_row}"],
        ["LOTO-379 (Interpolation)", "379 K held out", l379["320"]["spearman"], l379["348"]["spearman"], l379["379"]["spearman"], l379["413"]["spearman"], l379["450"]["spearman"], f"=AVERAGE(C{r_l0+1}:G{r_l0+1})", l379["450"]["mae_A"]],
        ["LOTO-450 (Extrapolation)", "450 K held out", l450["320"]["spearman"], l450["348"]["spearman"], l450["379"]["spearman"], l450["413"]["spearman"], l450["450"]["spearman"], f"=AVERAGE(C{r_l0+2}:G{r_l0+2})", l450["450"]["mae_A"]],
        ["ESM2 Ablation", "ESM2 features added", esm2["320"]["spearman"], esm2["348"]["spearman"], esm2["379"]["spearman"], esm2["413"]["spearman"], esm2["450"]["spearman"], f"=AVERAGE(C{r_l0+3}:G{r_l0+3})", esm2["450"]["mae_A"]],
    ]
    loto_fmts = {ci: "0.0000" for ci in range(3, 10)}
    write_table(ws_tdl, loto_sec + 1, loto_headers, loto_rows, col_formats=loto_fmts, zebra=False)
    ws_tdl.freeze_panes = "A5"
    autofit_columns(ws_tdl)

    # ------------------------------------------------------------------
    # SHEET 11: Splits_and_Leakage
    # ------------------------------------------------------------------
    ws_sp = wb.create_sheet("Splits_and_Leakage")
    max_sp_col = 7
    add_banner(
        ws_sp,
        "fold-novelty Split Summary, Quarantined Domains (n=17), and Parent-PDB Overlap (n=73 Test)",
        "Sources: splits/splits_clean.json, splits/gate3_exclusions.json, leakage/parent_pdb_leak_full.json.",
        max_sp_col,
    )
    add_section_header(ws_sp, 4, "Section A — mdCATH & ATLAS Split Counts", max_sp_col)
    sp_headers = ["Dataset", "Partition", "Count", "Share_of_Total", "Criteria / Notes", "Source_File", "Verified_Disjoint"]
    sp_rows = [
        ["mdCATH", "Train", len(splits["train"]), "=C6/SUM($C$6:$C$9)", "CATH-superfamily split, seed 42", "splits_clean.json", "YES"],
        ["mdCATH", "Validation (clean)", len(splits["val"]), "=C7/SUM($C$6:$C$9)", "333 strict unseen fold + 200 seen fold", "splits_clean.json", "YES"],
        ["mdCATH", "Test (clean)", len(splits["test"]), "=C8/SUM($C$6:$C$9)", "339 strict unseen fold (TM<0.5) + 190 seen fold (TM>=0.5)", "splits_clean.json", "YES"],
        ["mdCATH", "Quarantined (excluded)", len(splits["quarantined"]), "=C9/SUM($C$6:$C$9)", "Excluded from val/test and NOT moved to train", "gate3_exclusions.json", "YES"],
        ["ATLAS", "Full Evaluated", 1938, 1.0, "Zero-shot 300 K evaluation", "atlas_eval.jsonl", "YES"],
        ["ATLAS", "Strict OOD (seq<30% & TM<0.5)", 866, "=C11/C10", "Double-filtered OOD subset", "gate3_exclusions.json", "YES"],
    ]
    end_spA = write_table(ws_sp, 5, sp_headers, sp_rows, col_formats={3: "#,##0", 4: "0.0%"}, center_cols=[7], zebra=False)

    q_sec = end_spA + 3
    add_section_header(ws_sp, q_sec, "Section B — Quarantined Domains (n=17, Excluded by fold-novelty)", max_sp_col)
    q_headers = ["Query_Domain", "Original_Split", "Seq_Target", "Seq_Identity", "Seq_Coverage", "Max_TM", "TM_Target"]
    q_rows = [
        [q["query"], q["split"], q.get("seq_target"), q.get("seq_pident"), q.get("seq_qcov"), q.get("max_tm"), q.get("tm_target")]
        for q in gate3["quarantined_17"]
    ]
    end_spB = write_table(ws_sp, q_sec + 1, q_headers, q_rows, col_formats={4: "0.0000", 5: "0.0000", 6: "0.0000"}, center_cols=[2], zebra=True)

    p_sec = end_spB + 3
    add_section_header(ws_sp, p_sec, "Section C — Test-529 Domains Sharing Parent 4-Char PDB Code with Train (n=73)", max_sp_col)
    p_headers = ["Test_Domain", "Parent_PDB", "Stratum", "Max_TM", "Note", "Clean_456_Mean_Sp", "Overlap_73_Mean_Sp"]
    p_rows = []
    for d in sorted(parent_overlap_set):
        m = masks[d]
        p_rows.append([d, d[:4].lower(), m["stratum"], m.get("max_tm"), "Different CATH domain from same PDB entry", None, None])
    # Add sensitivity summary row at bottom
    p_summary = [[
        "Parent-PDB Sensitivity (Test-529)", "ALL", "Sensitivity", None,
        "Verified against parent_pdb_leak_full.json",
        f"=Test529_mdCATH!L{t529_clean_row}",
        f'=AVERAGEIF(Test529_mdCATH!$E$5:$E${last_t529},"YES",Test529_mdCATH!L5:L{last_t529})',
    ]]
    write_table(ws_sp, p_sec + 1, p_headers, p_rows, col_formats={4: "0.0000", 6: "0.0000", 7: "0.0000"}, center_cols=[2], summary_rows=p_summary)
    ws_sp.freeze_panes = "A5"
    autofit_columns(ws_sp)

    # ------------------------------------------------------------------
    # SHEET 12: Numbers_Registry (all 241 verified entries)
    # ------------------------------------------------------------------
    ws_reg = wb.create_sheet("Numbers_Registry")
    reg_json = json.load(open(SRC / "eval/numbers_registry.json"))
    reg_headers = ["Key", "Value", "Metric", "Aggregation", "N", "Scope", "Source_File", "Source_Script"]
    add_banner(
        ws_reg,
        "Meltra-Bench Numbers Registry (241 Canonical Entries)",
        "Source: eval/numbers_registry.json. Exact numeric values and provenance preserved verbatim.",
        len(reg_headers),
    )
    reg_rows = []
    for item in reg_json["numbers"]:
        src_obj = item.get("source") or {}
        val = item.get("value")
        # Keep numeric values numeric, non-numeric as clean string
        if isinstance(val, (list, dict)):
            val = json.dumps(val)
        n_val = item.get("n")
        if isinstance(n_val, (list, dict)):
            n_val = None
        reg_rows.append([
            clean_str(item.get("key")),
            val if isinstance(val, (int, float)) else clean_str(val),
            clean_str(item.get("metric")),
            clean_str(item.get("aggregation")),
            int(n_val) if isinstance(n_val, (int, float)) else None,
            clean_str(item.get("scope")),
            clean_str(src_obj.get("file")) if isinstance(src_obj, dict) else None,
            clean_str(src_obj.get("script")) if isinstance(src_obj, dict) else None,
        ])
    write_table(ws_reg, 4, reg_headers, reg_rows, col_formats={5: "#,##0"}, zebra=True)
    ws_reg.freeze_panes = "A5"
    autofit_columns(ws_reg, max_w=42)

    # ------------------------------------------------------------------
    # POPULATE SHEET 1: Executive_Summary (Master Dashboard + Chart)
    # ------------------------------------------------------------------
    exec_cols = 8
    add_banner(
        ws_exec,
        "meltra-bench — Consolidated Real Datasets & Benchmark Summary",
        "100% grounded real benchmark data (no demo or stub files). Summary metrics linked via live formulas to detail tabs.",
        exec_cols,
    )

    # 4 Symmetric KPI Cards across A:B, C:D, E:F, G:H (Rows 4-6)
    kpis = [
        ("A4:B4", "Test-529 Strict Unseen (n=339)", "A5:B5", f"=Test529_mdCATH!L{t529_unseen_row}", "0.0000", "A6:B6", "TM < 0.5 mean Spearman (all 5T)"),
        ("C4:D4", "Test-529 Headline (n=529)", "C5:D5", f"=Test529_mdCATH!L{t529_all_row}", "0.0000", "C6:D6", "339 unseen + 190 seen fold"),
        ("E4:F4", "ATLAS Strict OOD (n=866)", "E5:F5", f"=ATLAS_300K!F{atlas_ood_row}", "0.0000", "E6:F6", "300 K zero-shot extrapolation"),
        ("G4:H4", "Total Real Records Tabulated", "G5:H5", f"=COUNTA(Test529_mdCATH!A5:A{last_t529})+COUNTA(ATLAS_300K!A5:A{last_atlas})+COUNTA(BFactors_300!A5:A{last_bf})+COUNTA(NMR_S2_72!A5:A{last_nmr})+COUNTA(Gromiha_173_Pairs!A5:A{last_grom})+COUNTA(PocketMiner_45!A5:A{last_pm})", "#,##0", "G6:H6", "Across 11 dataset detail sheets"),
    ]
    ws_exec.row_dimensions[4].height = 19
    ws_exec.row_dimensions[5].height = 28
    ws_exec.row_dimensions[6].height = 17
    for hr, ht, vr, vf, vfmt, sr, st in kpis:
        ws_exec.merge_cells(hr)
        ws_exec[hr.split(":")[0]] = ht
        style_merged(ws_exec, hr, font=FONT_KPI_H, fill=FILL_PRIMARY, alignment=ALIGN_C, border=BORDER_KPI)

        ws_exec.merge_cells(vr)
        vcell = ws_exec[vr.split(":")[0]]
        vcell.value = vf
        vcell.number_format = vfmt
        style_merged(ws_exec, vr, font=FONT_KPI_V, fill=FILL_KPI_BG, alignment=ALIGN_C, border=BORDER_KPI)

        ws_exec.merge_cells(sr)
        ws_exec[sr.split(":")[0]] = st
        style_merged(ws_exec, sr, font=FONT_KPI_S, fill=FILL_KPI_BG, alignment=ALIGN_C, border=BORDER_KPI)

    # Master Benchmark Table (starting row 9, 2 blank rows after KPIs)
    add_section_header(ws_exec, 9, "Master Benchmark Overview (Live Cross-Sheet Formulas)", exec_cols)
    exec_headers = [
        "Benchmark / Dataset", "Sheet_Tab", "N_Items", "Metric",
        "Meltra_Score", "Top_Baseline_or_Competitor", "Baseline_Score", "Key_Verdict",
    ]
    exec_rows = [
        ["mdCATH Test-529 (Strict Unseen Fold)", "Test529_mdCATH", 339, "Mean Spearman (5T)", f"=Test529_mdCATH!L{t529_unseen_row}", "Seen Fold (n=190)", f"=Test529_mdCATH!L{t529_seen_row}", "Seen fold +0.0550 higher (p=5.9e-4)"],
        ["mdCATH Test-529 (All Domains)", "Test529_mdCATH", 529, "Mean Spearman (5T)", f"=Test529_mdCATH!L{t529_all_row}", "Clean Parent-PDB (456)", f"=Test529_mdCATH!L{t529_clean_row}", "Parent-PDB overlap does not inflate"],
        ["ATLAS 300 K (Strict OOD)", "ATLAS_300K", 866, "Mean Spearman (300K)", f"=ATLAS_300K!F{atlas_ood_row}", "Full ATLAS (n=1,938)", f"=ATLAS_300K!F{atlas_all_row}", "Extrapolation below 320 K floor"],
        ["Q1 Clean-82 (DynaMode/AlphaFlow)", "Q1_Competitors_197", 82, "Mean Pearson (300K)", f"=Q1_Competitors_197!G{q1_d82_row}", "BackFlip-2 (Q1 Clean 82)", f"=Q1_Competitors_197!J{q1_d82_row}", "BackFlip-2 leads on 300 K ATLAS"],
        ["aSAMt vs Meltra (300 K)", "aSAMt_300K_and_MultiT", 49, "Mean Spearman (300K)", f"=aSAMt_300K_and_MultiT!C{last_a49+1}", "aSAMt (300 K)", f"=aSAMt_300K_and_MultiT!G{last_a49+1}", "aSAMt wins ranking; Meltra wins 300K MAE"],
        ["aSAMt vs Meltra (450 K Multi-T)", "aSAMt_300K_and_MultiT", 25, "Mean Spearman (450K)", f"=aSAMt_300K_and_MultiT!K{last_mt+1}", "aSAMt (450 K)", f"=aSAMt_300K_and_MultiT!G{last_mt+1}", "Both capture ~0% 450 K headroom"],
        ["Experimental B-Factors", "BFactors_300", 300, "Mean Spearman", f"=BFactors_300!F{bf_mean_row}", "WCN (0-param)", f"=BFactors_300!J{bf_mean_row}", "WCN & GDV beat all ML models"],
        ["Experimental NMR S²", "NMR_S2_72", 72, "Mean Spearman", f"=NMR_S2_72!H{nmr_mean_row}", "WCN (0-param)", f"=NMR_S2_72!J{nmr_mean_row}", "WCN best; ML below WCN"],
        ["TEST H Rotamer Redistribution", "TEST_H_DeltaRank_LOTO", 721, "Pooled AUROC", "=TEST_H_DeltaRank_LOTO!F10", "Static -RMSF(320K)", "=TEST_H_DeltaRank_LOTO!F11", "Weak static signal; thermal adds ~0"],
        ["Delta-Rank Head (450 K)", "TEST_H_DeltaRank_LOTO", 529, "Median Spearman", f"=TEST_H_DeltaRank_LOTO!C{dr_sec+2}", "PROD-MINUS (No Temp)", f"=TEST_H_DeltaRank_LOTO!C{dr_sec+3}", "95.6% retained without thermal feats"],
    ]
    end_exec_tbl = write_table(
        ws_exec, 10, exec_headers, exec_rows,
        col_formats={3: "#,##0", 5: "0.0000", 7: "0.0000"},
        zebra=True,
    )

    # Compact chart data table (stacked below with 2 blank rows clearance)
    chart_tbl_sec = end_exec_tbl + 3
    add_section_header(ws_exec, chart_tbl_sec, "Test-529 Temperature Decay by Fold Novelty (Chart Source Table)", 4)
    ct_headers = ["Temperature", "Strict_Unseen_Fold", "Seen_Fold", "All_Test529"]
    ct_rows = [
        ["320 K", f"=Test529_mdCATH!G{t529_unseen_row}", f"=Test529_mdCATH!G{t529_seen_row}", f"=Test529_mdCATH!G{t529_all_row}"],
        ["348 K", f"=Test529_mdCATH!H{t529_unseen_row}", f"=Test529_mdCATH!H{t529_seen_row}", f"=Test529_mdCATH!H{t529_all_row}"],
        ["379 K", f"=Test529_mdCATH!I{t529_unseen_row}", f"=Test529_mdCATH!I{t529_seen_row}", f"=Test529_mdCATH!I{t529_all_row}"],
        ["413 K", f"=Test529_mdCATH!J{t529_unseen_row}", f"=Test529_mdCATH!J{t529_seen_row}", f"=Test529_mdCATH!J{t529_all_row}"],
        ["450 K", f"=Test529_mdCATH!K{t529_unseen_row}", f"=Test529_mdCATH!K{t529_seen_row}", f"=Test529_mdCATH!K{t529_all_row}"],
    ]
    ct_hdr_row = chart_tbl_sec + 1
    end_ct = write_table(ws_exec, ct_hdr_row, ct_headers, ct_rows, col_formats={2: "0.0000", 3: "0.0000", 4: "0.0000"}, center_cols=[1], zebra=False)

    # Embedded native BarChart anchored cleanly at F{chart_tbl_sec} (spacer column E empty!)
    chart = BarChart()
    chart.type = "col"
    chart.style = 10
    chart.title = "Test-529 Mean Spearman by Fold Novelty (320-450 K)"
    chart.y_axis.title = "Mean Spearman"
    chart.x_axis.title = "Temperature"
    chart.width = 16
    chart.height = 9.5
    data_ref = Reference(ws_exec, min_col=2, min_row=ct_hdr_row, max_col=3, max_row=end_ct)
    cats_ref = Reference(ws_exec, min_col=1, min_row=ct_hdr_row + 1, max_row=end_ct)
    chart.add_data(data_ref, titles_from_data=True)
    chart.set_categories(cats_ref)
    chart.legend.position = "b"
    ws_exec.add_chart(chart, f"F{chart_tbl_sec}")

    ws_exec.freeze_panes = "A11"
    autofit_columns(ws_exec, skip_rows=(1, 2, 4, 5, 6))

    wb.save(str(XLSX_PATH))
    print(f"Saved raw workbook: {XLSX_PATH}")


def recalc_validate_preview():
    # 1. LibreOffice recalculation
    recalc_dir = INTERMEDIATE / "recalc_tmp"
    recalc_dir.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="lo_profile_") as lo_profile:
        subprocess.run(
            [
                "libreoffice",
                f"-env:UserInstallation=file://{lo_profile}",
                "--headless", "--nologo", "--nolockcheck", "--norestore",
                "--calc", "--convert-to", "xlsx",
                "--outdir", str(recalc_dir), str(XLSX_PATH),
            ],
            env={**os.environ, "HOME": "/tmp", "TMPDIR": "/tmp"},
            timeout=45,
            check=True,
        )
    shutil.move(str(recalc_dir / XLSX_PATH.name), str(XLSX_PATH))
    shutil.rmtree(recalc_dir, ignore_errors=True)
    print("Recalculated formulas via LibreOffice.")

    # 2. Run validate_excel.py
    val_script = ROOT / "skills/excel-processing/scripts/validate_excel.py"
    subprocess.run(["python3", str(val_script), str(XLSX_PATH)], check=True)

    # 3. Render PDF + contact sheet for first 6 pages (summary + key data tabs)
    with tempfile.TemporaryDirectory(prefix="lo_profile_") as lo_profile:
        subprocess.run(
            [
                "libreoffice",
                f"-env:UserInstallation=file://{lo_profile}",
                "--headless", "--nologo", "--nolockcheck", "--norestore",
                "--calc", "--convert-to", "pdf",
                "--outdir", str(INTERMEDIATE), str(XLSX_PATH),
            ],
            env={**os.environ, "HOME": "/tmp", "TMPDIR": "/tmp"},
            timeout=45,
            check=True,
        )
    from PIL import Image
    pdf_path = INTERMEDIATE / f"{XLSX_PATH.stem}.pdf"
    doc = pdfium.PdfDocument(str(pdf_path))
    tiles = []
    try:
        # Render page 1 (Executive Summary) + up to 5 more representative pages
        n_pages = min(len(doc), 6)
        cols = 3
        tw = 720
        for i in range(n_pages):
            im = doc[i].render(scale=1.6).to_pil().convert("RGB")
            p_png = (INTERMEDIATE / f"{XLSX_PATH.stem}_page_{i + 1}.png").resolve()
            im.save(str(p_png))
            tiles.append(im.resize((tw, max(1, int(round(im.height * tw / max(1, im.width)))))))
            print(f"Rendered preview: {p_png}")
    finally:
        doc.close()
    if len(tiles) >= 2:
        th = max(t.height for t in tiles)
        rows = (len(tiles) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * (tw + 10) + 10, rows * (th + 10) + 10), (64, 64, 64))
        for idx, t in enumerate(tiles):
            sheet.paste(t, (10 + (idx % cols) * (tw + 10), 10 + (idx // cols) * (th + 10)))
        cs_path = (INTERMEDIATE / f"{XLSX_PATH.stem}_contact_sheet.png").resolve()
        sheet.save(str(cs_path))
        print(f"Contact sheet: {cs_path} ({len(tiles)} pages)")


def scrub_text_content(text):
    text = re.sub(r"/home/[A-Za-z0-9_.-]+/workspace/protein-design/conformal-protein-router", "<PROJECT_ROOT>", text)
    text = re.sub(r"/home/[A-Za-z0-9_.-]+/workspace/protein-design/meltra", "<PROJECT_ROOT>", text)
    text = re.sub(r"/home/[A-Za-z0-9_.-]+/workspace", "<WORKSPACE>", text)
    text = re.sub(r"/home/[A-Za-z0-9_.-]+", "<USER_HOME>", text)
    text = re.sub(r"~/workspace/protein-design/conformal-protein-router", "<PROJECT_ROOT>", text)
    text = re.sub(r"~/workspace/protein-design/meltra", "<PROJECT_ROOT>", text)
    return text


def copy_clean_file(src_path, dst_path):
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if src_path.suffix.lower() in {".py", ".md", ".json", ".jsonl", ".txt", ".yml", ".yaml", ".cff", ".csv"}:
        try:
            raw = src_path.read_text(encoding="utf-8")
            cleaned = scrub_text_content(raw)
            dst_path.write_text(cleaned, encoding="utf-8")
            return
        except UnicodeDecodeError:
            pass
    shutil.copy2(src_path, dst_path)


def build_organized_package():
    print("Building organized clean package (no demo, no fake/stub data) ...")
    stage = INTERMEDIATE / "meltra-bench-organized"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)

    # 1. Top-level metadata files (excluding demo/, PUBLISH.md, _assemble.py)
    for fn in ["CITATION.cff", "LICENSE", "VERIFY.md", "requirements.txt", "environment.yml"]:
        copy_clean_file(SRC / fn, stage / fn)

    # 2. Organized scripts/
    training_scripts = {"24_train_idea3.py", "93_dump_train_predictions.py"}
    leakage_scripts = {"92_parent_pdb_leak_full.py"}

    for p in sorted((SRC / "eval").iterdir()):
        if not p.is_file():
            continue
        name = p.name
        if name == "numbers_registry.json":
            copy_clean_file(p, stage / "data/registry/numbers_registry.json")
        elif name == "door1_design.md":
            copy_clean_file(p, stage / "protocols/door1_design.md")
        elif name in training_scripts:
            copy_clean_file(p, stage / "scripts/training" / name)
        elif name in leakage_scripts:
            copy_clean_file(p, stage / "scripts/leakage" / name)
        elif name.startswith("deltarank_") or name.startswith("thermal_reranking_"):
            copy_clean_file(p, stage / "scripts/deltarank" / name)
        elif name.startswith("test_h_"):
            copy_clean_file(p, stage / "scripts/test_h" / name)
        else:
            copy_clean_file(p, stage / "scripts/evaluation" / name)

    # Leakage scripts & data
    for p in sorted((SRC / "leakage").iterdir()):
        if p.suffix == ".py":
            copy_clean_file(p, stage / "scripts/leakage" / p.name)
        else:
            copy_clean_file(p, stage / "data/leakage" / p.name)

    # Split scripts & data
    for p in sorted((SRC / "splits").iterdir()):
        if p.suffix == ".py":
            copy_clean_file(p, stage / "scripts/leakage" / p.name)
        else:
            copy_clean_file(p, stage / "data/splits" / p.name)

    # Ground truth (real data only)
    for root_dir, _, files in os.walk(SRC / "ground_truth"):
        for fn in files:
            src_f = pathlib.Path(root_dir) / fn
            rel = src_f.relative_to(SRC / "ground_truth")
            if src_f.suffix == ".py":
                copy_clean_file(src_f, stage / "scripts/evaluation" / src_f.name)
            else:
                copy_clean_file(src_f, stage / "data/ground_truth" / rel)

    # Predictions (real data only — explicitly exclude flexpert_q1_bundle.zip with 197 empty/stub PDBs)
    for root_dir, _, files in os.walk(SRC / "predictions"):
        for fn in files:
            if fn == "flexpert_q1_bundle.zip":
                continue  # Skip 197 empty/80-byte stub PDBs
            src_f = pathlib.Path(root_dir) / fn
            rel = src_f.relative_to(SRC / "predictions")
            copy_clean_file(src_f, stage / "data/predictions" / rel)

    # Protocols & Weights
    for folder in ["protocols", "weights"]:
        for root_dir, _, files in os.walk(SRC / folder):
            for fn in files:
                src_f = pathlib.Path(root_dir) / fn
                rel = src_f.relative_to(SRC / folder)
                copy_clean_file(src_f, stage / folder / rel)

    # Include the consolidated Excel workbook at package root
    shutil.copy2(XLSX_PATH, stage / XLSX_PATH.name)

    # Write clean README.md
    clean_readme = """# meltra-bench (Organized Clean Release)

Clean, organized benchmark package for **temperature-dependent protein flexibility prediction**
with all real datasets, ground truth, predictions, splits, leakage checks, scripts, protocols,
and the frozen Meltra checkpoint.

**Removed from this clean package:**
- `demo/` directory (removed as requested)
- `predictions/flexpert/flexpert_q1_bundle.zip` (197 empty/80-byte stub PDBs with zero ATOM records)
- Internal workflow notes (`PUBLISH.md`, `_assemble.py`) and local user-home paths (`/home/...`)

## Directory Layout

- `meltra_bench_all_datasets.xlsx` — Consolidated Excel workbook containing all 11 real datasets + executive summary + numbers registry
- `scripts/training/` — Model training (`24_train_idea3.py`) and train-set prediction dump
- `scripts/evaluation/` — Benchmark CLI (`meltra_bench.py`) and all per-test evaluation scripts
- `scripts/deltarank/` — Delta-rank correction head training, ablations (`A`, `B`, `B-minus`, `PROD-MINUS`), and probes
- `scripts/test_h/` — TEST H multiconformer rotamer redistribution scripts
- `scripts/leakage/` — Split verification, ATLAS leakage, frozen-model leakage, and parent-PDB overlap checks
- `data/splits/` — fold-novelty clean splits (`train 4,319 / val 533 / test 529 + 17 quarantined`), ATLAS masks, Q1 ID lists
- `data/ground_truth/` — Real test-529 mdCATH RMSF `.npz` (529 domains) and FlexPert Q1 RMSF TSVs (197 proteins)
- `data/predictions/` — Real model predictions (`meltra`, `asamt`, `backflip`, `dynaprot`, `flexpert`, `deltarank`, `headroom`, `loto`, `ablation`, `q2`, `test_h`)
- `data/leakage/` — Leakage check reports and JSON outputs
- `data/registry/` — Canonical `numbers_registry.json` (241 entries)
- `protocols/` — 8 documented benchmark protocols + Door 1 design doc
- `weights/` — Frozen Meltra checkpoint (`best_val.pt`, seed 42) and `meltra_main.yaml`
"""
    (stage / "README.md").write_text(clean_readme, encoding="utf-8")

    # Generate fresh MANIFEST_CLEAN.json
    manifest = []
    for root_dir, _, files in os.walk(stage):
        for fn in sorted(files):
            fp = pathlib.Path(root_dir) / fn
            rel = str(fp.relative_to(stage))
            if rel == "MANIFEST_CLEAN.json":
                continue
            md5 = hashlib.md5(fp.read_bytes()).hexdigest()
            manifest.append({"path": rel, "size_bytes": fp.stat().st_size, "md5": md5})
    manifest.sort(key=lambda x: x["path"])
    (stage / "MANIFEST_CLEAN.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Zip cleanly
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for root_dir, _, files in os.walk(stage):
            for fn in sorted(files):
                fp = pathlib.Path(root_dir) / fn
                arcname = f"meltra-bench/{fp.relative_to(stage)}"
                zf.write(fp, arcname)

    size_mb = ZIP_PATH.stat().st_size / (1024 * 1024)
    print(f"Created clean organized archive: {ZIP_PATH} ({size_mb:.2f} MB, {len(manifest)+1} files)")


if __name__ == "__main__":
    build_workbook()
    recalc_validate_preview()
    build_organized_package()
    print("ALL DELIVERABLES BUILT SUCCESSFULLY.")
