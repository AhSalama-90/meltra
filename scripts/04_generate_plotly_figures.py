#!/usr/bin/env python3
"""Generate publication-ready Plotly figures (Arial/Helvetica) from real meltra-bench data."""

import json
import pathlib
import numpy as np
import openpyxl
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats

XLSX_PATH = pathlib.Path("artifacts/file_generation/ttl=63d/output/meltra_bench_all_datasets.xlsx")
EXT_DIR = pathlib.Path("artifacts/file_generation/ttl=63d/intermediate/meltra_extracted")
OUT_DIR = pathlib.Path("artifacts/file_generation/ttl=63d/output")
OUT_DIR.mkdir(parents=True, exist_ok=True)

FONT_FAMILY = "Arial, Helvetica, Nimbus Sans, sans-serif"
RNG = np.random.default_rng(20261224)

# Nature / Okabe-Ito colorblind-safe palette
NAVY = "#1B365D"
BLUE = "#0072B2"
ORANGE = "#D55E00"
TEAL = "#009E73"
PURPLE = "#CC79A7"
GOLD = "#E69F00"
SLATE = "#5C6B7A"
LIGHT_GRAY = "#E5E7EB"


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


def apply_nature_layout(fig, title, width=1300, height=540, legend_y=1.13):
    fig.update_layout(
        title=dict(
            text=f"<b>{title}</b>",
            x=0.02,
            xanchor="left",
            y=0.97,
            font=dict(family=FONT_FAMILY, size=17, color="#111111"),
        ),
        font=dict(family=FONT_FAMILY, size=13, color="#111111"),
        paper_bgcolor="white",
        plot_bgcolor="white",
        width=width,
        height=height,
        margin=dict(l=72, r=36, t=105, b=68),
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
    # Style subplot titles
    for ann in fig.layout.annotations:
        ann.font = dict(family=FONT_FAMILY, size=14, color="#111111")
    return fig


def main():
    wb = openpyxl.load_workbook(XLSX_PATH, data_only=True)

    # =========================================================================
    # FIGURE 1: Test-529 Temperature Decay (Stratified) + Domain-Length Confounder
    # =========================================================================
    t529 = read_sheet_df(wb, "Test529_mdCATH", 4)
    temps = [320, 348, 379, 413, 450]
    sp_cols = [f"Spearman_{t}K" for t in temps]
    for c in sp_cols + ["Overall_Spearman", "N_Residues", "Max_TM_vs_Train"]:
        t529[c] = pd.to_numeric(t529[c], errors="coerce")

    seen = t529[t529["Stratum"] == "seen_fold"]
    unseen = t529[t529["Stratum"] == "strict_unseen_fold"]

    fig1 = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "<b>a</b>   Temperature Decay & Fold-Novelty Inflation (Test-529)",
            "<b>b</b>   Domain-Length Confounding (N_Residues vs. Spearman)",
        ),
        horizontal_spacing=0.11,
    )

    series_cfg = [
        ("Seen Fold (TM ≥ 0.5, n = 190)", seen, ORANGE, "solid", "circle"),
        ("All Test-529 (Pooled, n = 529)", t529, NAVY, "dash", "diamond"),
        ("Strict Unseen Fold (TM < 0.5, n = 339)", unseen, BLUE, "solid", "square"),
    ]
    for label, df_sub, color, dash, sym in series_cfg:
        means, err_hi, err_lo = [], [], []
        for col in sp_cols:
            vals = df_sub[col].dropna()
            m = float(vals.mean())
            lo, hi = boot_ci(vals)
            means.append(m)
            err_hi.append(hi - m)
            err_lo.append(m - lo)
        fig1.add_trace(
            go.Scatter(
                x=temps,
                y=means,
                mode="lines+markers",
                name=label,
                line=dict(color=color, width=2.6, dash=dash),
                marker=dict(size=8, symbol=sym, color=color, line=dict(width=1, color="white")),
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=err_hi,
                    arrayminus=err_lo,
                    color=color,
                    thickness=1.4,
                    width=5,
                ),
            ),
            row=1,
            col=1,
        )

    # Per-temp significance labels (Seen vs Unseen MWU)
    stars = ["**", "**", "***", "**", "n.s."]
    y_star = [0.835, 0.822, 0.778, 0.695, 0.535]
    for t_val, st, ys in zip(temps, stars, y_star):
        fig1.add_annotation(
            x=t_val,
            y=ys,
            text=f"<b>{st}</b>",
            showarrow=False,
            font=dict(family=FONT_FAMILY, size=12, color=ORANGE if st != "n.s." else SLATE),
            row=1,
            col=1,
        )

    fig1.add_annotation(
        x=324,
        y=0.39,
        xanchor="left",
        text=(
            "Friedman χ² = 914.91, p = 9.81×10⁻¹⁹⁷, W = 0.432<br>"
            "Overall Seen vs. Unseen: Δ = +0.055 (p = 5.94×10⁻⁴, δ = +0.180)"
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

    # Panel B: Scatter N_Residues vs Overall_Spearman
    for label, df_sub, color, sym in [
        ("Strict Unseen (n = 339)", unseen, BLUE, "circle"),
        ("Seen Fold (n = 190)", seen, ORANGE, "triangle-up"),
    ]:
        fig1.add_trace(
            go.Scatter(
                x=df_sub["N_Residues"],
                y=df_sub["Overall_Spearman"],
                mode="markers",
                name=label,
                showlegend=False,
                marker=dict(size=6, color=color, opacity=0.58, symbol=sym, line=dict(width=0.4, color="white")),
            ),
            row=1,
            col=2,
        )

    # Smooth log-linear trendline for N_Residues
    x_len = t529["N_Residues"].values
    y_ov = t529["Overall_Spearman"].values
    mask = np.isfinite(x_len) & np.isfinite(y_ov)
    coef = np.polyfit(np.log10(x_len[mask]), y_ov[mask], 1)
    xs = np.linspace(x_len[mask].min(), x_len[mask].max(), 200)
    ys = coef[0] * np.log10(xs) + coef[1]
    fig1.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            mode="lines",
            name="Log-length trend",
            showlegend=False,
            line=dict(color=NAVY, width=2.4),
        ),
        row=1,
        col=2,
    )
    fig1.add_annotation(
        x=240,
        y=0.22,
        xanchor="left",
        text=(
            "N_Residues vs. Overall Sp:<br>"
            "<b>ρ = +0.5184</b> (p = 1.00×10⁻³⁷, n = 529)<br>"
            "Max TM vs. Train (n = 513):<br>"
            "<b>ρ = +0.2164</b> (p = 7.48×10⁻⁷)"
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

    apply_nature_layout(fig1, "Figure 1 | mdCATH Test-529 Temperature Decay, Fold-Novelty Stratification, and Length Confounding", width=1320, height=550, legend_y=1.08)
    fig1.update_xaxes(title_text="Simulation Temperature (K)", tickvals=temps, range=[312, 458], row=1, col=1)
    fig1.update_yaxes(title_text="Per-Domain Spearman ρ (Mean ± 95% CI)", range=[0.32, 0.88], row=1, col=1)
    fig1.update_xaxes(title_text="Domain Length (Number of Residues)", range=[35, 515], row=1, col=2)
    fig1.update_yaxes(title_text="Overall 5-Temperature Mean Spearman ρ", range=[0.10, 0.96], row=1, col=2)
    fig1.write_image(str(OUT_DIR / "Figure1_Test529_TempDecay_and_FoldStrata.png"), scale=2.5)
    print("Saved Figure 1")

    # =========================================================================
    # FIGURE 2: Q1 DynaMode-82 Paired Competitor Benchmark (Spearman & MAE)
    # =========================================================================
    q1 = read_sheet_df(wb, "Q1_Competitors_197", 4)
    q82 = q1[q1["In_DynaMode82"] == "YES"].copy()
    models_q1 = [
        ("BackFlip-2", "BackFlip2", TEAL),
        ("DynaProt", "DynaProt", BLUE),
        ("FlexPert-3D", "FlexPert3D", GOLD),
        ("Meltra (Zero-shot)", "Meltra", ORANGE),
    ]

    fig2 = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "<b>a</b>   Q1 DynaMode-82 Ranking Accuracy (300 K, n = 82)",
            "<b>b</b>   Q1 DynaMode-82 Magnitude Error (300 K, n = 82)",
        ),
        horizontal_spacing=0.11,
    )

    for label, pref, color in models_q1:
        sp_vals = pd.to_numeric(q82[f"{pref}_Spearman"], errors="coerce").dropna()
        mae_vals = pd.to_numeric(q82[f"{pref}_MAE_A"], errors="coerce").dropna()
        fig2.add_trace(
            go.Box(
                y=sp_vals,
                name=label,
                boxpoints="all",
                jitter=0.35,
                pointpos=0,
                marker=dict(size=4.5, opacity=0.55, color=color),
                line=dict(color=color, width=1.8),
                fillcolor="rgba(255,255,255,0.65)",
                boxmean=True,
                showlegend=False,
            ),
            row=1,
            col=1,
        )
        fig2.add_trace(
            go.Box(
                y=mae_vals,
                name=label,
                boxpoints="all",
                jitter=0.35,
                pointpos=0,
                marker=dict(size=4.5, opacity=0.55, color=color),
                line=dict(color=color, width=1.8),
                fillcolor="rgba(255,255,255,0.65)",
                boxmean=True,
                showlegend=False,
            ),
            row=1,
            col=2,
        )

    # Mean annotations below/above boxes
    fig2.add_annotation(
        x=0.02,
        y=0.17,
        xref="x domain",
        yref="y",
        xanchor="left",
        text=(
            "Friedman χ² = 67.76, p = 1.29×10⁻¹⁴, W = 0.275<br>"
            "vs. Meltra (Holm): BackFlip-2 p = 2.68×10⁻⁹ (80.5% wins)<br>"
            "DynaProt p = 7.06×10⁻⁸ (76.8%) | FlexPert-3D p = 0.603 (n.s.)"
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
    fig2.add_annotation(
        x=0.02,
        y=3.15,
        xref="x2 domain",
        yref="y2",
        xanchor="left",
        text=(
            "Friedman χ² = 56.39, p = 3.48×10⁻¹², W = 0.229<br>"
            "vs. Meltra (Holm): BackFlip-2 p = 2.60×10⁻⁹ (82.9% wins)<br>"
            "FlexPert-3D p = 1.54×10⁻⁷ (76.8%) | DynaProt p = 1.54×10⁻⁷ (75.6%)"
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

    apply_nature_layout(fig2, "Figure 2 | Paired Q1 Competitor Benchmark on Identically Defined DynaMode-82 (300 K, n = 82)", width=1320, height=540)
    fig2.update_yaxes(title_text="Per-Protein Spearman ρ (300 K)", range=[0.05, 1.02], row=1, col=1)
    fig2.update_yaxes(title_text="Per-Protein RMSF MAE (Å, lower is better)", range=[0.0, 3.65], row=1, col=2)
    fig2.write_image(str(OUT_DIR / "Figure2_Q1_Competitors_DynaMode82.png"), scale=2.5)
    print("Saved Figure 2")

    # =========================================================================
    # FIGURE 3: The Thermal Re-Ranking Gap (Δrank Head Ablations + aSAMt Multi-T)
    # =========================================================================
    with open(EXT_DIR / "predictions/asamt/asamt_multitemp_headroom_capture.json") as f:
        amt = json.load(f)

    fig3 = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "<b>a</b>   450 K Δrank Head & Feature Ablations (Test-529, n = 529)",
            "<b>b</b>   Multi-Temperature Self-Control: aSAMt vs. Meltra (n = 25)",
        ),
        horizontal_spacing=0.14,
        column_widths=[0.54, 0.46],
    )

    variants = [
        "Meltra Base (pred450)",
        "Ablation A (2 Rank Feats)",
        "Ablation B-minus (No Temp)",
        "Static Oracle (True 320 K)",
        "Ablation B (Full True-320K)",
        "PROD-MINUS (No Temp, 60f)",
        "Production Δrank Head (67f)",
    ]
    med_sp = [0.4850, 0.4856, 0.5530, 0.5603, 0.5626, 0.6641, 0.6747]
    bar_colors = [ORANGE, SLATE, SLATE, NAVY, "#64748B", TEAL, BLUE]
    bar_texts = [
        "0.4850 (−19.3%)",
        "0.4856 (−19.2%)",
        "0.5530 (−1.9%)",
        "0.5603 (0% Oracle)",
        "0.5626 (+0.6%)",
        "0.6641 (+26.6% | 95.6% ret.)",
        "0.6747 (+29.3%)",
    ]

    fig3.add_trace(
        go.Bar(
            y=variants,
            x=med_sp,
            orientation="h",
            marker=dict(color=bar_colors, line=dict(width=0.8, color="#222222")),
            text=bar_texts,
            textposition="outside",
            textfont=dict(family=FONT_FAMILY, size=11, color="#111111"),
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig3.add_vline(x=0.5603, line_dash="dash", line_color=NAVY, line_width=1.6, row=1, col=1)

    # Panel B: aSAMt vs Meltra Multi-Temp (n=25) medians with 95% CI from JSON
    cats = ["320 K Acc", "Static 320 K → 450 K", "450 K Acc"]
    asamt_s = amt["asamt"]
    meltra_s = amt["meltra_same25"]
    a_meds = [asamt_s["acc_320"]["median"], asamt_s["static320_at_450"]["median"], asamt_s["acc_450"]["median"]]
    a_hi = [asamt_s["acc_320"]["median_ci95"][1] - a_meds[0], asamt_s["static320_at_450"]["median_ci95"][1] - a_meds[1], asamt_s["acc_450"]["median_ci95"][1] - a_meds[2]]
    a_lo = [a_meds[0] - asamt_s["acc_320"]["median_ci95"][0], a_meds[1] - asamt_s["static320_at_450"]["median_ci95"][0], a_meds[2] - asamt_s["acc_450"]["median_ci95"][0]]

    m_meds = [meltra_s["acc_320"]["median"], meltra_s["static320_at_450"]["median"], meltra_s["acc_450"]["median"]]
    m_hi = [meltra_s["acc_320"]["median_ci95"][1] - m_meds[0], meltra_s["static320_at_450"]["median_ci95"][1] - m_meds[1], meltra_s["acc_450"]["median_ci95"][1] - m_meds[2]]
    m_lo = [m_meds[0] - meltra_s["acc_320"]["median_ci95"][0], m_meds[1] - meltra_s["static320_at_450"]["median_ci95"][0], m_meds[2] - meltra_s["acc_450"]["median_ci95"][0]]

    fig3.add_trace(
        go.Bar(
            x=cats,
            y=a_meds,
            name="aSAMt (Temp-Conditioned)",
            marker=dict(color=TEAL, line=dict(width=0.8, color="#222222")),
            error_y=dict(type="data", symmetric=False, array=a_hi, arrayminus=a_lo, color="#222222", thickness=1.4, width=5),
            text=[f"<b>{v:.3f}</b>" for v in a_meds],
            textposition="inside",
            insidetextanchor="start",
            textfont=dict(family=FONT_FAMILY, size=11.5, color="white"),
        ),
        row=1,
        col=2,
    )
    fig3.add_trace(
        go.Bar(
            x=cats,
            y=m_meds,
            name="Meltra (Frozen Seed 42)",
            marker=dict(color=ORANGE, line=dict(width=0.8, color="#222222")),
            error_y=dict(type="data", symmetric=False, array=m_hi, arrayminus=m_lo, color="#222222", thickness=1.4, width=5),
            text=[f"<b>{v:.3f}</b>" for v in m_meds],
            textposition="inside",
            insidetextanchor="start",
            textfont=dict(family=FONT_FAMILY, size=11.5, color="white"),
        ),
        row=1,
        col=2,
    )
    fig3.add_annotation(
        x=0.5,
        y=1.12,
        xref="x2 domain",
        yref="y2",
        xanchor="center",
        text=(
            "Neither model beats its own static 320 K profile at 450 K:<br>"
            "aSAMt paired Δ = −0.0026 (p = 0.895, capture +1.39%)<br>"
            "Meltra paired Δ = −0.0068 | 450 K aSAMt vs. Meltra p = 0.0588"
        ),
        showarrow=False,
        align="center",
        bgcolor="rgba(248,250,252,0.92)",
        bordercolor="#CBD5E1",
        borderwidth=1,
        borderpad=6,
        font=dict(family=FONT_FAMILY, size=11, color="#111111"),
        row=1,
        col=2,
    )

    apply_nature_layout(fig3, "Figure 3 | The Temperature-Dependent Re-Ranking Gap: Δrank Ablations and aSAMt Multi-Temperature Headroom", width=1380, height=540, legend_y=1.08)
    fig3.update_layout(barmode="group", margin=dict(l=195, r=36, t=105, b=68))
    fig3.update_xaxes(title_text="450 K Median Spearman ρ", range=[0.0, 1.04], row=1, col=1)
    fig3.update_yaxes(showgrid=False, row=1, col=1)
    fig3.update_yaxes(title_text="Median Spearman ρ (95% Bootstrap CI)", range=[0.0, 1.24], row=1, col=2)
    fig3.write_image(str(OUT_DIR / "Figure3_Thermal_Reranking_Gap_and_aSAMt.png"), scale=2.5)
    print("Saved Figure 3")

    # =========================================================================
    # FIGURE 4: Experimental Transferability Walls (B-Factors, NMR S2, TEST H / PocketMiner)
    # =========================================================================
    bf = read_sheet_df(wb, "BFactors_300", 4)
    nmr = read_sheet_df(wb, "NMR_S2_72", 4)

    fig4 = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=(
            "<b>a</b>   X-Ray B-Factors (n = 300)",
            "<b>b</b>   NMR S² Order Params (n = 72)",
            "<b>c</b>   TEST H Rotamers & PocketMiner",
        ),
        horizontal_spacing=0.135,
        column_widths=[0.31, 0.31, 0.38],
    )

    for lbl, col_name, color in [
        ("−WCN", "WCN_Spearman", NAVY),
        ("Meltra@300K", "Meltra_300K_Spearman", ORANGE),
        ("FlexPert-3D", "FlexPert3D_Spearman", GOLD),
    ]:
        vals = pd.to_numeric(bf[col_name], errors="coerce").dropna()
        fig4.add_trace(
            go.Box(
                y=vals,
                name=lbl,
                boxpoints="outliers",
                marker=dict(size=4, opacity=0.5, color=color),
                line=dict(color=color, width=1.8),
                fillcolor="rgba(255,255,255,0.65)",
                boxmean=True,
                showlegend=False,
            ),
            row=1,
            col=1,
        )
    fig4.add_annotation(
        x=0.5,
        y=-0.02,
        xref="x domain",
        yref="y",
        xanchor="center",
        text="Friedman χ² = 176.96, p = 3.75×10⁻³⁹<br>−WCN > Meltra: 74.3% wins (p = 1.76×10⁻²²)",
        showarrow=False,
        bgcolor="rgba(248,250,252,0.92)",
        bordercolor="#CBD5E1",
        borderwidth=1,
        borderpad=5,
        font=dict(family=FONT_FAMILY, size=10.5, color="#111111"),
        row=1,
        col=1,
    )

    for lbl, col_name, color in [
        ("WCN", "WCN_Sp", NAVY),
        ("ANM", "ANM_Sp", BLUE),
        ("Meltra@300K", "Meltra_300K_Sp", ORANGE),
    ]:
        vals = pd.to_numeric(nmr[col_name], errors="coerce").dropna()
        fig4.add_trace(
            go.Box(
                y=vals,
                name=lbl,
                boxpoints="all",
                jitter=0.35,
                pointpos=0,
                marker=dict(size=4, opacity=0.5, color=color),
                line=dict(color=color, width=1.8),
                fillcolor="rgba(255,255,255,0.65)",
                boxmean=True,
                showlegend=False,
            ),
            row=1,
            col=2,
        )
    fig4.add_annotation(
        x=0.5,
        y=-0.38,
        xref="x2 domain",
        yref="y2",
        xanchor="center",
        text="Friedman χ² = 20.36, p = 3.79×10⁻⁵<br>WCN > Meltra (p = 7.15×10⁻⁵) | ANM vs. Meltra n.s.",
        showarrow=False,
        bgcolor="rgba(248,250,252,0.92)",
        bordercolor="#CBD5E1",
        borderwidth=1,
        borderpad=5,
        font=dict(family=FONT_FAMILY, size=10.5, color="#111111"),
        row=1,
        col=2,
    )

    # Panel C: TEST H AUROC & PocketMiner median percentile vs 0.50 null
    c_labels = [
        "PocketMiner dRMSF",
        "PocketMiner aniso320",
        "TEST H: RSA",
        "TEST H: WCN",
        "TEST H: Static 320K",
        "TEST H: Meltra P1",
    ]
    c_vals = [0.3864, 0.5164, 0.5033, 0.5186, 0.6091, 0.6224]
    c_cols = ["#B91C1C", SLATE, SLATE, NAVY, BLUE, ORANGE]
    c_txt = [
        "0.386 (anti-enr., p=1.7×10⁻⁴)",
        "0.516 (null, p=0.98)",
        "0.503",
        "0.519",
        "0.609 (static ctrl)",
        "0.622 (+0.013 vs static)",
    ]
    fig4.add_trace(
        go.Bar(
            y=c_labels,
            x=c_vals,
            orientation="h",
            marker=dict(color=c_cols, line=dict(width=0.8, color="#222222")),
            text=c_txt,
            textposition="outside",
            textfont=dict(family=FONT_FAMILY, size=10.5, color="#111111"),
            showlegend=False,
        ),
        row=1,
        col=3,
    )
    fig4.add_vline(x=0.50, line_dash="dash", line_color="#444444", line_width=1.4, row=1, col=3)

    apply_nature_layout(fig4, "Figure 4 | Experimental Transferability Walls Across B-Factors, NMR S², Cryptic Pockets, and Rotamers", width=1620, height=540)
    fig4.update_layout(margin=dict(l=68, r=36, t=98, b=64))
    fig4.update_yaxes(title_text="Per-Protein Spearman ρ", range=[-0.18, 1.02], row=1, col=1)
    fig4.update_yaxes(title_text="Spearman(−RMSF, S²)", range=[-0.55, 0.95], row=1, col=2)
    fig4.update_xaxes(title_text="AUROC (TEST H) / Median Percentile (PocketMiner)", range=[0.0, 0.98], row=1, col=3)
    fig4.update_yaxes(showgrid=False, row=1, col=3)
    fig4.write_image(str(OUT_DIR / "Figure4_Experimental_Walls_Q2_and_TEST_H.png"), scale=2.5)
    print("Saved Figure 4")


if __name__ == "__main__":
    main()
