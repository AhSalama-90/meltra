#!/usr/bin/env python3
"""Add a dedicated Statistical_Tests tab to meltra_bench_all_datasets.xlsx, recalculate, validate, render previews, and update meltra-bench-organized.zip."""

import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import tempfile
import zipfile

import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import pandas as pd
from PIL import Image
import pypdfium2 as pdfium
from scipy import stats

OUT_DIR = pathlib.Path("artifacts/file_generation/ttl=63d/output")
MID_DIR = pathlib.Path("artifacts/file_generation/ttl=63d/intermediate")
EXT_DIR = MID_DIR / "meltra_extracted"
ORG_DIR = MID_DIR / "meltra-bench-organized"
XLSX_PATH = OUT_DIR / "meltra_bench_all_datasets.xlsx"
ZIP_PATH = OUT_DIR / "meltra-bench-organized.zip"

RNG = np.random.default_rng(20261224)

PRIMARY = "1B365D"
ACCENT = "2B5B84"
ALT_ROW = "F4F7FA"
BORDER_CLR = "CBD5E1"
SIG_FILL = "DCFCE7"
NS_FILL = "F1F5F9"


def boot_diff_ci(a, b, stat=np.mean, n_boot=2000, alpha=0.05):
    a = np.asarray(a, dtype=float); a = a[~np.isnan(a)]
    b = np.asarray(b, dtype=float); b = b[~np.isnan(b)]
    ia = RNG.integers(0, len(a), size=(n_boot, len(a)))
    ib = RNG.integers(0, len(b), size=(n_boot, len(b)))
    diffs = np.apply_along_axis(stat, 1, a[ia]) - np.apply_along_axis(stat, 1, b[ib])
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def cliffs_delta(x, y):
    x = np.asarray(x, dtype=float); x = x[~np.isnan(x)]
    y = np.asarray(y, dtype=float); y = y[~np.isnan(y)]
    diff = x[:, None] - y[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / (len(x) * len(y)))


def holm(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        val = max(val, prev)
        adj[idx] = val
        prev = val
    return adj


def read_sheet_df(wb_val, sheet_name, header_row=4):
    ws = wb_val[sheet_name]
    headers = [ws.cell(header_row, c).value for c in range(1, ws.max_column + 1)]
    while headers and headers[-1] is None:
        headers.pop()
    rows = []
    for r in range(header_row + 1, ws.max_row + 1):
        vals = [ws.cell(r, c).value for c in range(1, len(headers) + 1)]
        if all(v is None for v in vals):
            break
        if isinstance(vals[0], str) and any(
            vals[0].startswith(p)
            for p in ("Summary", "Mean", "Median", "Total", "Overall", "Table ", "Section ")
        ):
            break
        rows.append(vals)
    return pd.DataFrame(rows, columns=headers)


def verdict_label(p):
    if p is None:
        return "Descriptive"
    if p < 0.001:
        return "Significant (p < 0.001)"
    if p < 0.01:
        return "Significant (p < 0.01)"
    if p < 0.05:
        return "Significant (p < 0.05)"
    return "Not Significant"


def compute_all_rows():
    wb_val = openpyxl.load_workbook(str(XLSX_PATH), data_only=True)
    rows = []

    # 1. Test-529
    t529 = read_sheet_df(wb_val, "Test529_mdCATH", 4)
    sp_cols = ["Spearman_320K", "Spearman_348K", "Spearman_379K", "Spearman_413K", "Spearman_450K"]
    mat5 = t529[sp_cols].apply(pd.to_numeric)
    chi2, p_fr = stats.friedmanchisquare(*[mat5[c] for c in sp_cols])
    W_k = chi2 / (len(mat5) * 4)
    rows.append(("mdCATH Test-529", "Temperature decay across 320–450 K (5 temps)", "Friedman omnibus", len(mat5), "320 K: 0.7704", "450 K: 0.4537", f"χ² = {chi2:.2f}, Kendall W = {W_k:.4f}", float(p_fr), float(p_fr), verdict_label(p_fr)))

    w_s, p_w = stats.wilcoxon(mat5["Spearman_320K"], mat5["Spearman_450K"])
    diff_320_450 = mat5["Spearman_320K"] - mat5["Spearman_450K"]
    lo, hi = boot_diff_ci(mat5["Spearman_320K"], mat5["Spearman_450K"])
    rows.append(("mdCATH Test-529", "Paired drop: 320 K vs 450 K Spearman", "Wilcoxon signed-rank", len(mat5), f"{mat5['Spearman_320K'].mean():.4f} (med {mat5['Spearman_320K'].median():.4f})", f"{mat5['Spearman_450K'].mean():.4f} (med {mat5['Spearman_450K'].median():.4f})", f"Δ = {diff_320_450.mean():+.4f} [{lo:+.4f}, {hi:+.4f}], W = {w_s:.0f}", float(p_w), float(p_w), verdict_label(p_w)))

    seen = t529[t529["Stratum"] == "seen_fold"]
    unseen = t529[t529["Stratum"] == "strict_unseen_fold"]
    for col, lbl in [
        ("Overall_Spearman", "Fold novelty: Seen vs Strict Unseen (Overall 5T)"),
        ("Spearman_320K", "Fold novelty: Seen vs Strict Unseen (320 K Sp)"),
        ("Spearman_348K", "Fold novelty: Seen vs Strict Unseen (348 K Sp)"),
        ("Spearman_379K", "Fold novelty: Seen vs Strict Unseen (379 K Sp)"),
        ("Spearman_413K", "Fold novelty: Seen vs Strict Unseen (413 K Sp)"),
        ("Spearman_450K", "Fold novelty: Seen vs Strict Unseen (450 K Sp)"),
        ("MAE_320K_A", "Fold novelty: Seen vs Strict Unseen (320 K MAE Å)"),
        ("MAE_450K_A", "Fold novelty: Seen vs Strict Unseen (450 K MAE Å)"),
    ]:
        a = pd.to_numeric(seen[col]); b = pd.to_numeric(unseen[col])
        _, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        d = cliffs_delta(a, b); lo, hi = boot_diff_ci(a, b)
        rows.append(("mdCATH Test-529", lbl, "Mann–Whitney U", len(a) + len(b), f"Seen (190): {a.mean():.4f}", f"Unseen (339): {b.mean():.4f}", f"Δ = {a.mean()-b.mean():+.4f} [{lo:+.4f}, {hi:+.4f}], δ = {d:+.3f}", float(p), float(p), verdict_label(p)))

    c_pdb = pd.to_numeric(t529[t529["Parent_PDB_Overlap"] == "NO"]["Overall_Spearman"])
    o_pdb = pd.to_numeric(t529[t529["Parent_PDB_Overlap"] == "YES"]["Overall_Spearman"])
    _, pp = stats.mannwhitneyu(c_pdb, o_pdb, alternative="two-sided")
    d_pdb = cliffs_delta(c_pdb, o_pdb); lo, hi = boot_diff_ci(c_pdb, o_pdb)
    rows.append(("mdCATH Test-529", "Parent-PDB overlap sensitivity: Clean vs Overlap", "Mann–Whitney U", len(c_pdb) + len(o_pdb), f"Clean (456): {c_pdb.mean():.4f}", f"Overlap (73): {o_pdb.mean():.4f}", f"Δ = {c_pdb.mean()-o_pdb.mean():+.4f} [{lo:+.4f}, {hi:+.4f}], δ = {d_pdb:+.3f}", float(pp), float(pp), verdict_label(pp)))

    for cov, cov_lbl in [("N_Residues", "Domain length (N_Residues)"), ("Max_TM_vs_Train", "Max TM-score vs Train")]:
        sub = t529[[cov, "Overall_Spearman", "Spearman_320K", "Spearman_450K"]].apply(pd.to_numeric, errors="coerce").dropna()
        for tgt, tgt_lbl in [("Overall_Spearman", "Overall 5T Sp"), ("Spearman_320K", "320 K Sp"), ("Spearman_450K", "450 K Sp")]:
            r, p = stats.spearmanr(sub[cov], sub[tgt])
            rows.append(("mdCATH Covariates", f"{cov_lbl} vs {tgt_lbl}", "Spearman rank corr.", len(sub), cov_lbl, tgt_lbl, f"ρ = {r:+.4f}", float(p), float(p), verdict_label(p)))

    # 2. ATLAS 300 K
    atlas = read_sheet_df(wb_val, "ATLAS_300K", 4)
    for col, lbl in [("Spearman_300K", "ATLAS 300 K Spearman: Strict OOD vs Non-OOD"), ("Pearson_300K", "ATLAS 300 K Pearson: Strict OOD vs Non-OOD"), ("MAE_300K_A", "ATLAS 300 K MAE (Å): Strict OOD vs Non-OOD")]:
        ood = pd.to_numeric(atlas[atlas["Strict_OOD"] == "YES"][col])
        non = pd.to_numeric(atlas[atlas["Strict_OOD"] == "NO"][col])
        _, p = stats.mannwhitneyu(ood, non, alternative="two-sided")
        d = cliffs_delta(ood, non); lo, hi = boot_diff_ci(ood, non)
        rows.append(("ATLAS 300 K", lbl, "Mann–Whitney U", len(ood) + len(non), f"OOD (866): {ood.mean():.4f}", f"Non-OOD (1072): {non.mean():.4f}", f"Δ = {ood.mean()-non.mean():+.4f} [{lo:+.4f}, {hi:+.4f}], δ = {d:+.3f}", float(p), float(p), verdict_label(p)))

    # 3. Q1 DynaMode-82
    q1 = read_sheet_df(wb_val, "Q1_Competitors_197", 4)
    q82 = q1[q1["In_DynaMode82"] == "YES"]
    for metric, suf, lower_better in [("Spearman", "Spearman", False), ("Pearson", "Pearson", False), ("MAE (Å)", "MAE_A", True)]:
        cols = [f"{m}_{suf}" for m in ("BackFlip2", "DynaProt", "FlexPert3D", "Meltra")]
        sub = q82[cols].apply(pd.to_numeric).dropna()
        chi2, p_fr = stats.friedmanchisquare(*[sub[c] for c in cols])
        W_k = chi2 / (len(sub) * 3)
        rows.append(("Q1 DynaMode-82", f"4-model omnibus ({metric})", "Friedman omnibus", len(sub), "BackFlip-2 / DynaProt / FlexPert-3D", "Meltra (Zero-shot)", f"χ² = {chi2:.2f}, Kendall W = {W_k:.4f}", float(p_fr), float(p_fr), verdict_label(p_fr)))
        p_raw, tmp = [], []
        for m in ("BackFlip2", "DynaProt", "FlexPert3D"):
            a, b = sub[f"{m}_{suf}"], sub[f"Meltra_{suf}"]
            _, p = stats.wilcoxon(a, b)
            wr = np.mean(a < b) if lower_better else np.mean(a > b)
            lo, hi = boot_diff_ci(a, b)
            p_raw.append(p)
            tmp.append((m, a.mean(), b.mean(), a.mean() - b.mean(), lo, hi, wr, p))
        for (m, am, bm, diff, lo, hi, wr, pr), pa in zip(tmp, holm(p_raw)):
            rows.append(("Q1 DynaMode-82", f"{m} vs Meltra ({metric})", "Wilcoxon + Holm", len(sub), f"{m}: {am:.4f}", f"Meltra: {bm:.4f}", f"Δ = {diff:+.4f} [{lo:+.4f}, {hi:+.4f}], wins {wr*100:.1f}%", float(pr), float(pa), verdict_label(pa)))

    # 4. aSAMt 300K & Multi-T
    asamt300 = read_sheet_df(wb_val, "aSAMt_300K_and_MultiT", 5)
    for lbl, ac, mc, lb in [("aSAMt vs Meltra 300 K Spearman", "aSAMt_Spearman", "Meltra_Spearman", False), ("aSAMt vs Meltra 300 K Pearson", "aSAMt_Pearson", "Meltra_Pearson", False), ("aSAMt vs Meltra 300 K MAE (Å)", "aSAMt_MAE_A", "Meltra_MAE_A", True)]:
        a, b = pd.to_numeric(asamt300[ac]), pd.to_numeric(asamt300[mc])
        _, p = stats.wilcoxon(a, b)
        wr = np.mean(a < b) if lb else np.mean(a > b)
        lo, hi = boot_diff_ci(a, b)
        rows.append(("aSAMt 300 K", lbl, "Wilcoxon signed-rank", len(a), f"aSAMt: {a.mean():.4f}", f"Meltra: {b.mean():.4f}", f"Δ = {a.mean()-b.mean():+.4f} [{lo:+.4f}, {hi:+.4f}], aSAMt wins {wr*100:.1f}%", float(p), float(p), verdict_label(p)))

    with open(EXT_DIR / "predictions/asamt/asamt_multitemp_headroom_capture.json") as f:
        amt = json.load(f)
    rows.append(("aSAMt Multi-Temp", "aSAMt vs Meltra at 320 K (Spearman)", "Wilcoxon signed-rank", 25, f"aSAMt med: {amt['asamt']['acc_320']['median']:.4f}", f"Meltra med: {amt['meltra_same25']['acc_320']['median']:.4f}", f"Paired med Δ = {amt['paired_asamt_vs_meltra_acc320']['median_paired_diff']:+.4f} (88% wins)", float(amt['paired_asamt_vs_meltra_acc320']['p']), float(amt['paired_asamt_vs_meltra_acc320']['p']), verdict_label(amt['paired_asamt_vs_meltra_acc320']['p'])))
    rows.append(("aSAMt Multi-Temp", "aSAMt vs Meltra at 450 K (Spearman)", "Wilcoxon signed-rank", 25, f"aSAMt med: {amt['asamt']['acc_450']['median']:.4f}", f"Meltra med: {amt['meltra_same25']['acc_450']['median']:.4f}", f"Paired med Δ = {amt['paired_asamt_vs_meltra_acc450']['median_paired_diff']:+.4f} (68% wins)", float(amt['paired_asamt_vs_meltra_acc450']['p']), float(amt['paired_asamt_vs_meltra_acc450']['p']), verdict_label(amt['paired_asamt_vs_meltra_acc450']['p'])))
    rows.append(("aSAMt Multi-Temp", "aSAMt vs Meltra at 450 K (MAE Å)", "Wilcoxon signed-rank", 25, f"aSAMt med: {amt['asamt']['mae_450']['median']:.4f}", f"Meltra med: {amt['meltra_same25']['mae_450']['median']:.4f}", f"Paired med Δ = {amt['paired_asamt_vs_meltra_mae450']['median_paired_diff']:+.4f} Å", float(amt['paired_asamt_vs_meltra_mae450']['p']), float(amt['paired_asamt_vs_meltra_mae450']['p']), verdict_label(amt['paired_asamt_vs_meltra_mae450']['p'])))
    rows.append(("aSAMt Multi-Temp", "aSAMt 450 K vs own static 320 K (self-control)", "Wilcoxon signed-rank", 25, f"450 K med: {amt['asamt']['acc_450']['median']:.4f}", f"Static 320 K: {amt['asamt']['static320_at_450']['median']:.4f}", f"Paired med Δ = {amt['asamt']['paired_gain_median']:+.4f} (capture +1.39%)", float(amt['asamt']['testB_wilcoxon_p']), float(amt['asamt']['testB_wilcoxon_p']), verdict_label(amt['asamt']['testB_wilcoxon_p'])))

    # 5. Experimental Q2
    bf = read_sheet_df(wb_val, "BFactors_300", 4)
    sub_bf = bf[["WCN_Spearman", "Meltra_300K_Spearman", "FlexPert3D_Spearman"]].apply(pd.to_numeric).dropna()
    chi2, p_fr = stats.friedmanchisquare(sub_bf["WCN_Spearman"], sub_bf["Meltra_300K_Spearman"], sub_bf["FlexPert3D_Spearman"])
    rows.append(("Q2 X-Ray B-Factors", "3-model omnibus (−WCN, Meltra, FlexPert-3D)", "Friedman omnibus", len(sub_bf), "−WCN: 0.6483", "Meltra 0.5725 / FlexPert 0.5223", f"χ² = {chi2:.2f}, Kendall W = {chi2/(len(sub_bf)*2):.4f}", float(p_fr), float(p_fr), verdict_label(p_fr)))
    bf_pairs = [
        ("−WCN vs Meltra@300K", "WCN_Spearman", "Meltra_300K_Spearman"),
        ("−WCN vs FlexPert-3D", "WCN_Spearman", "FlexPert3D_Spearman"),
        ("Meltra@300K vs FlexPert-3D", "Meltra_300K_Spearman", "FlexPert3D_Spearman"),
    ]
    bf_p = [stats.wilcoxon(sub_bf[a], sub_bf[b]).pvalue for _, a, b in bf_pairs]
    for (lbl, a, b), pr, pa in zip(bf_pairs, bf_p, holm(bf_p)):
        wr = np.mean(sub_bf[a] > sub_bf[b])
        lo, hi = boot_diff_ci(sub_bf[a], sub_bf[b])
        rows.append(("Q2 X-Ray B-Factors", lbl, "Wilcoxon + Holm", len(sub_bf), f"{sub_bf[a].mean():.4f} (med {sub_bf[a].median():.4f})", f"{sub_bf[b].mean():.4f} (med {sub_bf[b].median():.4f})", f"Δ = {sub_bf[a].mean()-sub_bf[b].mean():+.4f} [{lo:+.4f}, {hi:+.4f}], wins {wr*100:.1f}%", float(pr), float(pa), verdict_label(pa)))

    nmr = read_sheet_df(wb_val, "NMR_S2_72", 4)
    sub_nmr = nmr[["WCN_Sp", "ANM_Sp", "Meltra_300K_Sp"]].apply(pd.to_numeric).dropna()
    chi2, p_fr = stats.friedmanchisquare(sub_nmr["WCN_Sp"], sub_nmr["ANM_Sp"], sub_nmr["Meltra_300K_Sp"])
    rows.append(("Q2 NMR S²", "3-model omnibus (WCN, ANM, Meltra@300K)", "Friedman omnibus", len(sub_nmr), "WCN: 0.3408", "ANM 0.3028 / Meltra 0.2836", f"χ² = {chi2:.2f}, Kendall W = {chi2/(len(sub_nmr)*2):.4f}", float(p_fr), float(p_fr), verdict_label(p_fr)))
    nmr_pairs = [
        ("WCN vs ANM", "WCN_Sp", "ANM_Sp"),
        ("WCN vs Meltra@300K", "WCN_Sp", "Meltra_300K_Sp"),
        ("ANM vs Meltra@300K", "ANM_Sp", "Meltra_300K_Sp"),
    ]
    nmr_p = [stats.wilcoxon(sub_nmr[a], sub_nmr[b]).pvalue for _, a, b in nmr_pairs]
    for (lbl, a, b), pr, pa in zip(nmr_pairs, nmr_p, holm(nmr_p)):
        wr = np.mean(sub_nmr[a] > sub_nmr[b])
        lo, hi = boot_diff_ci(sub_nmr[a], sub_nmr[b])
        rows.append(("Q2 NMR S²", lbl, "Wilcoxon + Holm", len(sub_nmr), f"{sub_nmr[a].mean():.4f} (med {sub_nmr[a].median():.4f})", f"{sub_nmr[b].mean():.4f} (med {sub_nmr[b].median():.4f})", f"Δ = {sub_nmr[a].mean()-sub_nmr[b].mean():+.4f} [{lo:+.4f}, {hi:+.4f}], wins {wr*100:.1f}%", float(pr), float(pa), verdict_label(pa)))

    grom = read_sheet_df(wb_val, "Gromiha_173_Pairs", 4)
    for col, t_lbl in [("Diff_320K_Thermo_Minus_Meso", "320 K"), ("Diff_450K_Thermo_Minus_Meso", "450 K")]:
        s = pd.to_numeric(grom[col]).dropna()
        n_neg = int((s < 0).sum())
        bp = stats.binomtest(n_neg, len(s), 0.5).pvalue
        wp = stats.wilcoxon(s).pvalue
        rows.append(("Q2 Gromiha Pairs", f"Thermophile stiffer than mesophile ({t_lbl})", "Exact binomial / Wilcoxon", len(s), f"{n_neg}/{len(s)} ({n_neg/len(s)*100:.1f}%)", "Null: 50.0%", f"Wilcoxon p = {wp:.4f}", float(bp), float(bp), verdict_label(bp)))
    sub_g = grom[["Delta_OGT_C", "Diff_320K_Thermo_Minus_Meso"]].apply(pd.to_numeric, errors="coerce").dropna()
    rg, pg = stats.spearmanr(sub_g["Delta_OGT_C"], sub_g["Diff_320K_Thermo_Minus_Meso"])
    rows.append(("Q2 Gromiha Pairs", "ΔOGT (°C) vs ΔRMSF_320K (Thermo − Meso)", "Spearman rank corr.", len(sub_g), "ΔOGT (°C)", "ΔRMSF_320K (Å)", f"ρ = {rg:+.4f}", float(pg), float(pg), verdict_label(pg)))

    pm = read_sheet_df(wb_val, "PocketMiner_45", 4)
    for col, lbl in [("dRMSF_Median_Pct", "PocketMiner dRMSF enrichment vs 0.50 null"), ("Aniso320_Median_Pct", "PocketMiner aniso320 enrichment vs 0.50 null")]:
        s = pd.to_numeric(pm[col]).dropna()
        _, p = stats.wilcoxon(s - 0.5)
        rows.append(("Q2 PocketMiner", lbl, "1-sample Wilcoxon vs 0.50", len(s), f"Mean {s.mean():.4f} (med {s.median():.4f})", "Null: 0.5000", f"{(s < 0.5).mean()*100:.1f}% below 0.50", float(p), float(p), verdict_label(p)))

    wb_val.close()
    return rows


def add_tab_and_rebuild():
    stat_rows = compute_all_rows()
    wb = openpyxl.load_workbook(str(XLSX_PATH), data_only=False)
    if "Statistical_Tests" in wb.sheetnames:
        del wb["Statistical_Tests"]
    ws = wb.create_sheet(title="Statistical_Tests", index=1)
    ws.views.sheetView[0].showGridLines = True

    # Title banner (A1:J1, A2:J2)
    ws.merge_cells("A1:J1")
    ws["A1"] = "meltra-bench — Comprehensive Statistical Tests, Effect Sizes & 95% Bootstrap CIs"
    ws["A1"].font = Font(name="Calibri", size=15, bold=True, color="FFFFFF")
    ws["A1"].fill = PatternFill("solid", fgColor=PRIMARY)
    ws["A1"].alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws.row_dimensions[1].height = 30

    ws.merge_cells("A2:J2")
    ws["A2"] = "Computed directly from real benchmark tabs (scipy.stats; 2,000-resample percentile bootstrap, seed 20261224; Holm–Bonferroni multiplicity adjustment; zero demo/stub data)."
    ws["A2"].font = Font(name="Calibri", size=10, italic=True, color="334155")
    ws["A2"].fill = PatternFill("solid", fgColor="E2E8F0")
    ws["A2"].alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws.row_dimensions[2].height = 20

    # Live KPI summary row (Row 4)
    start_data_row = 7
    end_data_row = start_data_row + len(stat_rows) - 1
    kpi_labels = [
        ("A4:B4", "Total Hypothesis Tests", "C4", f"=COUNTA(B{start_data_row}:B{end_data_row})", "#,##0"),
        ("D4:E4", "Significant (Adjusted p < 0.05)", "F4", f'=COUNTIF(I{start_data_row}:I{end_data_row},"<0.05")', "#,##0"),
        ("G4:H4", "Not Significant (Adjusted p >= 0.05)", "I4", f'=COUNTIF(I{start_data_row}:I{end_data_row},">=0.05")', "#,##0"),
    ]
    thin = Border(
        left=Side(style="thin", color=BORDER_CLR),
        right=Side(style="thin", color=BORDER_CLR),
        top=Side(style="thin", color=BORDER_CLR),
        bottom=Side(style="thin", color=BORDER_CLR),
    )
    ws.row_dimensions[4].height = 22
    for rng_str, lbl, val_cell, formula, num_fmt in kpi_labels:
        ws.merge_cells(rng_str)
        top_left = rng_str.split(":")[0]
        ws[top_left] = lbl
        ws[top_left].font = Font(name="Calibri", size=10, bold=True, color=PRIMARY)
        ws[top_left].fill = PatternFill("solid", fgColor="EEF2F7")
        ws[top_left].alignment = Alignment(horizontal="left", vertical="center", indent=1)
        ws[top_left].border = thin
        ws[val_cell] = formula
        ws[val_cell].font = Font(name="Calibri", size=11, bold=True, color="111827")
        ws[val_cell].fill = PatternFill("solid", fgColor="FFFFFF")
        ws[val_cell].alignment = Alignment(horizontal="right", vertical="center")
        ws[val_cell].number_format = num_fmt
        ws[val_cell].border = thin

    # Headers on Row 6
    headers = [
        "Dataset / Block",
        "Hypothesis / Comparison",
        "Statistical Test",
        "n",
        "Group A / Metric A",
        "Group B / Metric B",
        "Effect Size / Diff [95% CI]",
        "Raw p-value",
        "Adjusted p-value",
        "Statistical Verdict",
    ]
    ws.row_dimensions[6].height = 24
    for col_idx, h in enumerate(headers, start=1):
        c = ws.cell(row=6, column=col_idx, value=h)
        c.font = Font(name="Calibri", size=10.5, bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor=ACCENT)
        c.alignment = Alignment(
            horizontal="right" if col_idx in (4, 8, 9) else ("center" if col_idx == 10 else "left"),
            vertical="center",
        )
        c.border = thin

    alt_fill = PatternFill("solid", fgColor=ALT_ROW)
    sig_fill = PatternFill("solid", fgColor=SIG_FILL)
    ns_fill = PatternFill("solid", fgColor=NS_FILL)

    for idx, row_vals in enumerate(stat_rows, start=start_data_row):
        ws.row_dimensions[idx].height = 20
        for col_idx, val in enumerate(row_vals, start=1):
            c = ws.cell(row=idx, column=col_idx, value=val)
            c.font = Font(name="Calibri", size=10, color="111827")
            c.border = thin
            if idx % 2 == 1:
                c.fill = alt_fill
            if col_idx == 4:
                c.number_format = "#,##0"
                c.alignment = Alignment(horizontal="right", vertical="center")
            elif col_idx in (8, 9):
                c.number_format = "0.00E+00" if (isinstance(val, float) and val < 0.001) else "0.0000"
                c.alignment = Alignment(horizontal="right", vertical="center")
            elif col_idx == 10:
                c.alignment = Alignment(horizontal="center", vertical="center")
                c.font = Font(name="Calibri", size=10, bold=True, color="166534" if str(val).startswith("Significant") else "475569")
                c.fill = sig_fill if str(val).startswith("Significant") else ns_fill
            else:
                c.alignment = Alignment(horizontal="left", vertical="center")

    # Set clean column widths
    col_widths = [20, 44, 24, 9, 25, 25, 42, 13, 14, 22]
    for col_idx, w in enumerate(col_widths, start=1):
        ws.column_dimensions[get_column_letter(col_idx)].width = w

    ws.freeze_panes = "A7"
    ws.page_setup.orientation = "landscape"
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0

    wb.save(str(XLSX_PATH))
    print(f"Saved updated workbook with {len(stat_rows)} statistical tests: {XLSX_PATH}")

    # Recalculate via headless LibreOffice
    recalc_dir = MID_DIR / "recalc_tmp"
    recalc_dir.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="lo_profile_") as lo_profile:
        subprocess.run(
            [
                "libreoffice",
                f"-env:UserInstallation=file://{lo_profile}",
                "--headless",
                "--nologo",
                "--nolockcheck",
                "--norestore",
                "--calc",
                "--convert-to",
                "xlsx",
                "--outdir",
                str(recalc_dir),
                str(XLSX_PATH),
            ],
            env={**os.environ, "HOME": "/tmp", "TMPDIR": "/tmp"},
            timeout=45,
            check=True,
        )
    shutil.move(str(recalc_dir / XLSX_PATH.name), str(XLSX_PATH))
    shutil.rmtree(recalc_dir, ignore_errors=True)

    # Validate with bundled validator
    subprocess.run(
        ["python3", "skills/excel-processing/scripts/validate_excel.py", str(XLSX_PATH)],
        check=True,
    )

    # Render PDF & PNG preview of the new Statistical_Tests tab (pages 2-3 of workbook PDF)
    with tempfile.TemporaryDirectory(prefix="lo_profile_") as lo_profile:
        subprocess.run(
            [
                "libreoffice",
                f"-env:UserInstallation=file://{lo_profile}",
                "--headless",
                "--nologo",
                "--nolockcheck",
                "--norestore",
                "--calc",
                "--convert-to",
                "pdf",
                "--outdir",
                str(MID_DIR),
                str(XLSX_PATH),
            ],
            env={**os.environ, "HOME": "/tmp", "TMPDIR": "/tmp"},
            timeout=45,
            check=True,
        )
    pdf_path = MID_DIR / f"{XLSX_PATH.stem}.pdf"
    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        for i in range(min(3, len(doc))):
            im = doc[i].render(scale=2.0).to_pil().convert("RGB")
            img_path = (MID_DIR / f"stat_tab_preview_page_{i + 1}.png").resolve()
            im.save(str(img_path))
            print(f"Rendered preview: {img_path}")
    finally:
        doc.close()

    # Sync updated xlsx into meltra-bench-organized, update MANIFEST_CLEAN.json, and rebuild zip
    shutil.copy2(XLSX_PATH, ORG_DIR / XLSX_PATH.name)
    manifest_path = ORG_DIR / "MANIFEST_CLEAN.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        md5 = hashlib.md5((ORG_DIR / XLSX_PATH.name).read_bytes()).hexdigest()
        size = (ORG_DIR / XLSX_PATH.name).stat().st_size
        if isinstance(manifest, dict) and "files" in manifest and isinstance(manifest["files"], list):
            updated = False
            for entry in manifest["files"]:
                if entry.get("path") == XLSX_PATH.name:
                    entry["md5"] = md5
                    entry["size_bytes"] = size
                    updated = True
                    break
            if not updated:
                manifest["files"].append({"path": XLSX_PATH.name, "md5": md5, "size_bytes": size})
        elif isinstance(manifest, dict):
            manifest[XLSX_PATH.name] = md5
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in sorted(ORG_DIR.rglob("*")):
            if fp.is_file():
                zf.write(fp, arcname=str(fp.relative_to(ORG_DIR)))
    print(f"Updated archive: {ZIP_PATH} ({ZIP_PATH.stat().st_size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    add_tab_and_rebuild()
