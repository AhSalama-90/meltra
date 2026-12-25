#!/usr/bin/env python3
"""Generate 4 publication-ready Extended Data Plotly figures (Arial/Helvetica) from real meltra-bench data."""

import json
import pathlib
import numpy as np
import openpyxl
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

XLSX_PATH = pathlib.Path("artifacts/file_generation/ttl=63d/output/meltra_bench_all_datasets.xlsx")
EXT_DIR = pathlib.Path("artifacts/file_generation/ttl=63d/intermediate/meltra_extracted")
OUT_DIR = pathlib.Path("artifacts/file_generation/ttl=63d/output")
OUT_DIR.mkdir(parents=True, exist_ok=True)

FONT_FAMILY = "Arial, Helvetica, Nimbus Sans, sans-serif"
RNG = np.random.default_rng(20261224)

NAVY = "#1B365D"
BLUE = "#0072B2"
ORANGE = "#D55E00"
TEAL = "#009E73"
PURPLE = "#CC79A7"
GOLD = "#E69F00"
SLATE = "#5C6B7A"
RED = "#B91C1C"


def boot_ci(x, stat=np.mean, n_boot=2000, alpha=0.05):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    idx = RNG.integers(0, len(x), size=(n_boot, len(x)))
    vals = np.apply_along_axis(stat, 1, x[idx])
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def read_sheet_df(wb, sheet_name, header_row=4):
    ws = wb[sheet_name]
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


def apply_nature_layout(fig, title, width=1340, height=540, legend_y=1.08):
    fig.update_layout(
        title=dict(
            text=f"<b>{title}</b>",
            x=0.02,
            xanchor="left",
            y=0.97,
            font=dict(family=FONT_FAMILY, size=16.5, color="#111111"),
        ),
        font=dict(family=FONT_FAMILY, size=13, color="#111111"),
        paper_bgcolor="white",
        plot_bgcolor="white",
        width=width,
        height=height,
        margin=dict(l=72, r=36, t=108, b=68),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=legend_y,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(255,255,255,0)",
            font=dict(family=FONT_FAMILY, size=12, color="#111111"),
        ),
    )
    fig.update_xaxes(
        showline=True,
        linewidth=1.2,
        linecolor="#222222",
        mirror=False,
        ticks="outside",
        tickwidth=1.1,
        tickcolor="#222222",
        showgrid=False,
        title_font=dict(family=FONT_FAMILY, size=13, color="#111111"),
        tickfont=dict(family=FONT_FAMILY, size=12, color="#111111"),
    )
    fig.update_yaxes(
        showline=True,
        linewidth=1.2,
        linecolor="#222222",
        mirror=False,
        ticks="outside",
        tickwidth=1.1,
        tickcolor="#222222",
        showgrid=True,
        gridcolor="#ECEFF3",
        gridwidth=1,
        zeroline=False,
        title_font=dict(family=FONT_FAMILY, size=13, color="#111111"),
        tickfont=dict(family=FONT_FAMILY, size=12, color="#111111"),
    )
    for ann in fig.layout.annotations:
        ann.font = dict(family=FONT_FAMILY, size=14, color="#111111")
    return fig


def main():
    wb = openpyxl.load_workbook(XLSX_PATH, data_only=True)

    # =========================================================================
    # EXTENDED DATA FIG 1: MAE Escalation + Parent-PDB & ATLAS OOD Sensitivity
    # =========================================================================
    t529 = read_sheet_df(wb, "Test529_mdCATH", 4)
    atlas = read_sheet_df(wb, "ATLAS_300K", 4)
    temps = [320, 348, 379, 413, 450]
    mae_cols = [f"MAE_{t}K_A" for t in temps]
    for c in mae_cols + ["Overall_Spearman"]:
        t529[c] = pd.to_numeric(t529[c], errors="coerce")
    atlas["Spearman_300K"] = pd.to_numeric(atlas["Spearman_300K"], errors="coerce")

    seen = t529[t529["Stratum"] == "seen_fold"]
    unseen = t529[t529["Stratum"] == "strict_unseen_fold"]

    fig1 = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "<b>a</b>   MAE Escalation Across Temperature & Fold Strata",
            "<b>b</b>   Leakage Sensitivity: Parent-PDB & ATLAS Strict OOD",
        ),
        horizontal_spacing=0.12,
    )

    for label, df_sub, color, dash, sym in [
        ("Strict Unseen (TM < 0.5, n = 339)", unseen, BLUE, "solid", "square"),
        ("All Test-529 (n = 529)", t529, NAVY, "dash", "diamond"),
        ("Seen Fold (TM ≥ 0.5, n = 190)", seen, ORANGE, "solid", "circle"),
    ]:
        means, ehi, elo = [], [], []
        for col in mae_cols:
            vals = df_sub[col].dropna()
            m = float(vals.mean())
            lo, hi = boot_ci(vals)
            means.append(m)
            ehi.append(hi - m)
            elo.append(m - lo)
        fig1.add_trace(
            go.Scatter(
                x=temps,
                y=means,
                mode="lines+markers",
                name=label,
                line=dict(color=color, width=2.5, dash=dash),
                marker=dict(size=8, symbol=sym, color=color, line=dict(width=1, color="white")),
                error_y=dict(type="data", symmetric=False, array=ehi, arrayminus=elo, color=color, thickness=1.4, width=5),
            ),
            row=1,
            col=1,
        )

    fig1.add_annotation(
        x=324,
        y=2.92,
        xanchor="left",
        text=(
            "320 K → 450 K MAE triples: 0.917 → 2.838 Å<br>"
            "320 K Seen vs. Unseen: p = 0.0167 (*)<br>"
            "450 K Seen vs. Unseen: p = 0.898 (n.s.)"
        ),
        showarrow=False,
        align="left",
        bgcolor="rgba(248,250,252,0.92)",
        bordercolor="#CBD5E1",
        borderwidth=1,
        borderpad=6,
        font=dict(family=FONT_FAMILY, size=11, color="#111111"),
        row=1,
        col=1,
    )

    # Panel B: 4 sensitivity groups
    pdb_clean = t529[t529["Parent_PDB_Overlap"] == "NO"]["Overall_Spearman"].dropna()
    pdb_ov = t529[t529["Parent_PDB_Overlap"] == "YES"]["Overall_Spearman"].dropna()
    atlas_ood = atlas[atlas["Strict_OOD"] == "YES"]["Spearman_300K"].dropna()
    atlas_non = atlas[atlas["Strict_OOD"] == "NO"]["Spearman_300K"].dropna()

    for lbl, vals, col in [
        ("mdCATH Clean<br>(n = 456)", pdb_clean, BLUE),
        ("mdCATH PDB<br>Overlap (n = 73)", pdb_ov, ORANGE),
        ("ATLAS Strict<br>OOD (n = 866)", atlas_ood, TEAL),
        ("ATLAS Non-OOD<br>(n = 1,072)", atlas_non, SLATE),
    ]:
        fig1.add_trace(
            go.Box(
                y=vals,
                name=lbl,
                boxpoints="outliers",
                marker=dict(size=4, opacity=0.45, color=col),
                line=dict(color=col, width=1.8),
                fillcolor="rgba(255,255,255,0.65)",
                boxmean=True,
                showlegend=False,
            ),
            row=1,
            col=2,
        )

    fig1.add_annotation(
        x=0.5,
        y=0.06,
        xref="x2 domain",
        yref="y2",
        xanchor="center",
        text=(
            "Parent-PDB: 0.6578 vs. 0.6318 (p = 0.188, δ = +0.096, no inflation)<br>"
            "ATLAS 300 K: Strict OOD 0.7756 vs. Non-OOD 0.7634 (p = 4.41×10⁻³)"
        ),
        showarrow=False,
        bgcolor="rgba(248,250,252,0.92)",
        bordercolor="#CBD5E1",
        borderwidth=1,
        borderpad=6,
        font=dict(family=FONT_FAMILY, size=10.8, color="#111111"),
        row=1,
        col=2,
    )

    apply_nature_layout(fig1, "Extended Data Fig. 1 | Temperature-Dependent MAE Escalation and Leakage Sensitivity Audits", width=1340, height=550, legend_y=1.08)
    fig1.update_xaxes(title_text="Simulation Temperature (K)", tickvals=temps, range=[312, 458], row=1, col=1)
    fig1.update_yaxes(title_text="Per-Domain RMSF MAE (Å, Mean ± 95% CI)", range=[0.5, 3.35], row=1, col=1)
    fig1.update_yaxes(title_text="Per-Protein / Domain Spearman ρ", range=[-0.05, 1.02], row=1, col=2)
    fig1.write_image(str(OUT_DIR / "ExtendedData_Fig1_MAE_and_Leakage_Sensitivity.png"), scale=2.5)
    print("Saved Extended Data Fig 1")

    # =========================================================================
    # EXTENDED DATA FIG 2: LOTO / ESM-2 Ablations + Separability & Variance Decomp
    # =========================================================================
    fig2 = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "<b>a</b>   LOTO Interpolation/Extrapolation & ESM-2 Ablations",
            "<b>b</b>   Predicted Profile Self-Similarity vs. True MD (320 K → T)",
        ),
        horizontal_spacing=0.12,
    )

    ablation_series = [
        ("Meltra Frozen (All 5T)", [0.7704, 0.7487, 0.6925, 0.6060, 0.4537], NAVY, "solid", "circle"),
        ("LOTO-379 (379 K Held Out)", [0.7657, 0.7437, 0.6854, 0.6043, 0.4876], TEAL, "dash", "square"),
        ("ESM-2 Features Added", [0.7405, 0.7154, 0.6528, 0.5576, 0.3936], PURPLE, "dot", "triangle-up"),
        ("LOTO-450 (450 K Held Out)", [0.7246, 0.7025, 0.6386, 0.5422, 0.3703], ORANGE, "dashdot", "diamond"),
    ]
    for lbl, vals, col, dash, sym in ablation_series:
        fig2.add_trace(
            go.Scatter(
                x=temps,
                y=vals,
                mode="lines+markers",
                name=lbl,
                line=dict(color=col, width=2.6, dash=dash),
                marker=dict(size=8.5, symbol=sym, color=col, line=dict(width=1, color="white")),
            ),
            row=1,
            col=1,
        )

    fig2.add_annotation(
        x=322,
        y=0.415,
        xanchor="left",
        text=(
            "Interior interpolation holds (LOTO-379 at 379 K: 0.685 vs. 0.693)<br>"
            "450 K extrapolation collapses (LOTO-450: 0.370, MAE 4.14 Å)<br>"
            "ESM-2 lowers Spearman at all 5 temperatures (450 K: 0.394)"
        ),
        showarrow=False,
        align="left",
        bgcolor="rgba(248,250,252,0.92)",
        bordercolor="#CBD5E1",
        borderwidth=1,
        borderpad=6,
        font=dict(family=FONT_FAMILY, size=10.8, color="#111111"),
        row=1,
        col=1,
    )

    # Panel B: Self-similarity ρ(pred_320, pred_T) vs True MD 320->450 (0.5603)
    t_self = [348, 379, 413, 450]
    meltra_self = [0.9957, 0.9788, 0.9402, 0.8446]
    fig2.add_trace(
        go.Bar(
            x=[f"{t} K" for t in t_self],
            y=meltra_self,
            name="Meltra ρ(pred₃₂₀, pred_T)",
            marker=dict(color=[BLUE, BLUE, BLUE, ORANGE], line=dict(width=0.9, color="#222222")),
            text=[f"<b>{v:.4f}</b>" for v in meltra_self],
            textposition="outside",
            textfont=dict(family=FONT_FAMILY, size=11.5, color="#111111"),
            showlegend=False,
        ),
        row=1,
        col=2,
    )
    fig2.add_hline(
        y=0.5603,
        line_dash="dash",
        line_color=NAVY,
        line_width=2.0,
        annotation_text="<b>True MD ρ(320 K, 450 K) = 0.5603</b>",
        annotation_position="bottom left",
        annotation_font=dict(family=FONT_FAMILY, size=11.5, color=NAVY),
        row=1,
        col=2,
    )
    fig2.add_annotation(
        x=0.5,
        y=0.22,
        xref="x2 domain",
        yref="y2",
        xanchor="center",
        text=(
            "<b>450 K Orthogonal Variance Decomposition (True MD):</b><br>"
            "76.55% Global Amplitude Scaling | 23.45% Shape Re-Ranking (median)<br>"
            "Meltra curve head skips FiLM (temp_norm = None) → near-separable sigmoids"
        ),
        showarrow=False,
        bgcolor="rgba(248,250,252,0.92)",
        bordercolor="#CBD5E1",
        borderwidth=1,
        borderpad=6,
        font=dict(family=FONT_FAMILY, size=10.8, color="#111111"),
        row=1,
        col=2,
    )

    apply_nature_layout(fig2, "Extended Data Fig. 2 | LOTO / ESM-2 Ablations and the Architectural Separability Mechanism", width=1340, height=550, legend_y=1.08)
    fig2.update_xaxes(title_text="Simulation Temperature (K)", tickvals=temps, range=[312, 458], row=1, col=1)
    fig2.update_yaxes(title_text="Test-529 Mean Spearman ρ", range=[0.32, 0.83], row=1, col=1)
    fig2.update_xaxes(title_text="Target Temperature (Compared to 320 K Profile)", row=1, col=2)
    fig2.update_yaxes(title_text="Profile Rank Self-Correlation ρ", range=[0.0, 1.12], row=1, col=2)
    fig2.write_image(str(OUT_DIR / "ExtendedData_Fig2_LOTO_ESM2_and_Separability.png"), scale=2.5)
    print("Saved Extended Data Fig 2")

    # =========================================================================
    # EXTENDED DATA FIG 3: aSAMt vs Meltra at 300 K (n = 49) Ranking vs MAE Trade-off
    # =========================================================================
    asamt300 = read_sheet_df(wb, "aSAMt_300K_and_MultiT", 5)
    for c in ["Meltra_Spearman", "aSAMt_Spearman", "Meltra_MAE_A", "aSAMt_MAE_A"]:
        asamt300[c] = pd.to_numeric(asamt300[c], errors="coerce")

    fig3 = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "<b>a</b>   300 K Ranking: aSAMt Wins 81.6% (n = 49)",
            "<b>b</b>   300 K Magnitude MAE: Meltra Wins 69.4% (n = 49)",
        ),
        horizontal_spacing=0.12,
    )

    sp_win = asamt300["aSAMt_Spearman"] > asamt300["Meltra_Spearman"]
    fig3.add_trace(
        go.Scatter(
            x=asamt300.loc[sp_win, "Meltra_Spearman"],
            y=asamt300.loc[sp_win, "aSAMt_Spearman"],
            mode="markers",
            name="aSAMt Better",
            marker=dict(size=8, color=TEAL, opacity=0.82, line=dict(width=0.7, color="white")),
        ),
        row=1,
        col=1,
    )
    fig3.add_trace(
        go.Scatter(
            x=asamt300.loc[~sp_win, "Meltra_Spearman"],
            y=asamt300.loc[~sp_win, "aSAMt_Spearman"],
            mode="markers",
            name="Meltra Better",
            marker=dict(size=8, color=ORANGE, opacity=0.85, symbol="diamond", line=dict(width=0.7, color="white")),
        ),
        row=1,
        col=1,
    )
    fig3.add_trace(
        go.Scatter(x=[0.4, 1.0], y=[0.4, 1.0], mode="lines", line=dict(color="#444444", dash="dash", width=1.4), showlegend=False),
        row=1,
        col=1,
    )
    fig3.add_annotation(
        x=0.43,
        y=0.96,
        xanchor="left",
        text=(
            "aSAMt mean 0.8788 (med 0.8871)<br>"
            "Meltra mean 0.7895 (med 0.7986)<br>"
            "<b>Wilcoxon p = 2.96×10⁻⁸</b>"
        ),
        showarrow=False,
        align="left",
        bgcolor="rgba(248,250,252,0.92)",
        bordercolor="#CBD5E1",
        borderwidth=1,
        borderpad=6,
        font=dict(family=FONT_FAMILY, size=11, color="#111111"),
        row=1,
        col=1,
    )

    mae_mel_win = asamt300["Meltra_MAE_A"] < asamt300["aSAMt_MAE_A"]
    fig3.add_trace(
        go.Scatter(
            x=asamt300.loc[~mae_mel_win, "Meltra_MAE_A"],
            y=asamt300.loc[~mae_mel_win, "aSAMt_MAE_A"],
            mode="markers",
            showlegend=False,
            marker=dict(size=8, color=TEAL, opacity=0.82, line=dict(width=0.7, color="white")),
        ),
        row=1,
        col=2,
    )
    fig3.add_trace(
        go.Scatter(
            x=asamt300.loc[mae_mel_win, "Meltra_MAE_A"],
            y=asamt300.loc[mae_mel_win, "aSAMt_MAE_A"],
            mode="markers",
            showlegend=False,
            marker=dict(size=8, color=ORANGE, opacity=0.85, symbol="diamond", line=dict(width=0.7, color="white")),
        ),
        row=1,
        col=2,
    )
    max_mae = float(max(asamt300["Meltra_MAE_A"].max(), asamt300["aSAMt_MAE_A"].max()))
    lim_mae = min(5.5, max_mae * 1.05)
    fig3.add_trace(
        go.Scatter(x=[0, lim_mae], y=[0, lim_mae], mode="lines", line=dict(color="#444444", dash="dash", width=1.4), showlegend=False),
        row=1,
        col=2,
    )
    fig3.add_annotation(
        x=0.18,
        y=lim_mae * 0.90,
        xanchor="left",
        text=(
            "Meltra mean 0.7412 Å (med 0.6364 Å)<br>"
            "aSAMt mean 1.5222 Å (med 0.9961 Å)<br>"
            "<b>Wilcoxon p = 2.21×10⁻⁵</b>"
        ),
        showarrow=False,
        align="left",
        bgcolor="rgba(248,250,252,0.92)",
        bordercolor="#CBD5E1",
        borderwidth=1,
        borderpad=6,
        font=dict(family=FONT_FAMILY, size=11, color="#111111"),
        row=1,
        col=2,
    )

    apply_nature_layout(fig3, "Extended Data Fig. 3 | Paired aSAMt vs. Meltra Trade-Off on ATLAS 300 K Strict OOD (n = 49)", width=1340, height=550, legend_y=1.08)
    fig3.update_xaxes(title_text="Meltra Per-Protein Spearman ρ", range=[0.40, 1.01], row=1, col=1)
    fig3.update_yaxes(title_text="aSAMt Per-Protein Spearman ρ", range=[0.40, 1.01], row=1, col=1)
    fig3.update_xaxes(title_text="Meltra RMSF MAE (Å, lower is better)", range=[0.0, lim_mae], row=1, col=2)
    fig3.update_yaxes(title_text="aSAMt RMSF MAE (Å, lower is better)", range=[0.0, lim_mae], row=1, col=2)
    fig3.write_image(str(OUT_DIR / "ExtendedData_Fig3_aSAMt_vs_Meltra_300K.png"), scale=2.5)
    print("Saved Extended Data Fig 3")

    # =========================================================================
    # EXTENDED DATA FIG 4: Gromiha Thermo-Meso Pairs + TEST H Per-System Breakdown
    # =========================================================================
    grom = read_sheet_df(wb, "Gromiha_173_Pairs", 4)
    grom["Delta_OGT_C"] = pd.to_numeric(grom["Delta_OGT_C"], errors="coerce")
    grom["Diff_320K_Thermo_Minus_Meso"] = pd.to_numeric(grom["Diff_320K_Thermo_Minus_Meso"], errors="coerce")
    gsub = grom[["Delta_OGT_C", "Diff_320K_Thermo_Minus_Meso"]].dropna()

    fig4 = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "<b>a</b>   Gromiha Ortholog Pairs: ΔOGT vs. ΔRMSF (n = 109)",
            "<b>b</b>   TEST H Per-System AUROC vs. Static 320 K Control",
        ),
        horizontal_spacing=0.12,
    )

    stiffer = gsub["Diff_320K_Thermo_Minus_Meso"] < 0
    fig4.add_trace(
        go.Scatter(
            x=gsub.loc[stiffer, "Delta_OGT_C"],
            y=gsub.loc[stiffer, "Diff_320K_Thermo_Minus_Meso"],
            mode="markers",
            name="Thermophile Stiffer (Δ < 0)",
            marker=dict(size=7.5, color=BLUE, opacity=0.78, line=dict(width=0.6, color="white")),
        ),
        row=1,
        col=1,
    )
    fig4.add_trace(
        go.Scatter(
            x=gsub.loc[~stiffer, "Delta_OGT_C"],
            y=gsub.loc[~stiffer, "Diff_320K_Thermo_Minus_Meso"],
            mode="markers",
            name="Mesophile Stiffer (Δ ≥ 0)",
            marker=dict(size=7.5, color=ORANGE, opacity=0.78, symbol="triangle-up", line=dict(width=0.6, color="white")),
        ),
        row=1,
        col=1,
    )
    fig4.add_hline(y=0.0, line_dash="dash", line_color="#333333", line_width=1.4, row=1, col=1)
    fig4.add_annotation(
        x=0.04,
        y=0.95,
        xref="x domain",
        yref="y domain",
        xanchor="left",
        yanchor="top",
        text=(
            "All 173 pairs at 320 K: 91/173 (52.6%) thermo stiffer (binom p = 0.543)<br>"
            "All 173 pairs at 450 K: 94/173 (54.3%) thermo stiffer (binom p = 0.287)<br>"
            "ΔOGT vs. ΔRMSF₃₂₀ (n = 109): <b>ρ = −0.0656 (p = 0.498, null)</b>"
        ),
        showarrow=False,
        align="left",
        bgcolor="rgba(248,250,252,0.92)",
        bordercolor="#CBD5E1",
        borderwidth=1,
        borderpad=6,
        font=dict(family=FONT_FAMILY, size=10.8, color="#111111"),
        row=1,
        col=1,
    )

    # Panel B: TEST H Per-System AUROC
    sys_names = ["CypA<br>(n=122)", "Proteinase K<br>(n=279)", "PTP1B<br>(n=267)", "DHFR<br>(n=53)", "Pooled<br>(n=721)"]
    p1_auroc = [0.6374, 0.6041, 0.6199, 0.6286, 0.6224]
    rsa_auroc = [0.5498, 0.4985, 0.4404, 0.5071, 0.5033]

    fig4.add_trace(
        go.Bar(
            x=sys_names,
            y=p1_auroc,
            name="Meltra P1 AUROC",
            marker=dict(color=ORANGE, line=dict(width=0.8, color="#222222")),
            text=[f"<b>{v:.3f}</b>" for v in p1_auroc],
            textposition="outside",
            textfont=dict(family=FONT_FAMILY, size=11, color="#111111"),
        ),
        row=1,
        col=2,
    )
    fig4.add_trace(
        go.Bar(
            x=sys_names,
            y=rsa_auroc,
            name="RSA Baseline AUROC",
            marker=dict(color=SLATE, line=dict(width=0.8, color="#222222")),
            text=[f"{v:.3f}" for v in rsa_auroc],
            textposition="outside",
            textfont=dict(family=FONT_FAMILY, size=11, color="#111111"),
        ),
        row=1,
        col=2,
    )
    fig4.add_hline(y=0.6091, line_dash="dash", line_color=NAVY, line_width=1.8, row=1, col=2)
    fig4.add_annotation(
        x=0.5,
        y=0.725,
        xref="x2 domain",
        yref="y2",
        xanchor="center",
        text="<b>Dashed navy line: Static Control −RMSF(320 K) = 0.6091</b>  |  Dotted line: Chance (0.50)",
        showarrow=False,
        bgcolor="rgba(248,250,252,0.95)",
        bordercolor="#CBD5E1",
        borderwidth=1,
        borderpad=5,
        font=dict(family=FONT_FAMILY, size=10.8, color=NAVY),
        row=1,
        col=2,
    )
    fig4.add_hline(y=0.50, line_dash="dot", line_color="#666666", line_width=1.3, row=1, col=2)

    apply_nature_layout(fig4, "Extended Data Fig. 4 | Gromiha Thermophile–Mesophile Null Result and TEST H Per-System Breakdown", width=1340, height=550, legend_y=1.08)
    fig4.update_layout(barmode="group")
    fig4.update_xaxes(title_text="Optimal Growth Temperature Difference ΔOGT (°C)", row=1, col=1)
    fig4.update_yaxes(title_text="Predicted ΔRMSF₃₂₀ (Thermo − Meso, Å)", row=1, col=1)
    fig4.update_yaxes(title_text="Rotamer Redistribution AUROC", range=[0.35, 0.76], row=1, col=2)
    fig4.write_image(str(OUT_DIR / "ExtendedData_Fig4_Gromiha_and_TEST_H_Systems.png"), scale=2.5)
    print("Saved Extended Data Fig 4")


if __name__ == "__main__":
    main()
