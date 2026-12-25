import os, json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ORG = "artifacts/file_generation/ttl=63d/intermediate/meltra-bench-organized"
XLSX = "artifacts/file_generation/ttl=63d/output/meltra_bench_all_datasets.xlsx"
ENRICHED = "artifacts/file_generation/ttl=63d/intermediate/test529_physics_enriched.csv"
RES_JSON = "artifacts/file_generation/ttl=63d/intermediate/expanded_analysis_results.json"
OUT_DIR = "artifacts/file_generation/ttl=63d/output"

with open(RES_JSON) as f:
    res = json.load(f)
df = pd.read_csv(ENRICHED)

FONT_FAMILY = "Arial, Helvetica, Nimbus Sans, sans-serif"
C_BLUE = "#2B6CB0"
C_TEAL = "#0D9488"
C_ORANGE = "#D97706"
C_RED = "#C53030"
C_PURPLE = "#6B46C1"
C_GRAY = "#64748B"

def apply_base_layout(fig, title, subtitle, width=1420, height=1040):
    fig.update_layout(
        title=dict(
            text=f"<b>{title}</b><br><span style='font-size:13px;color:#475569'>{subtitle}</span>",
            x=0.02, xanchor="left", y=0.985, yanchor="top",
            font=dict(family=FONT_FAMILY, size=18, color="#0F172A"),
        ),
        font=dict(family=FONT_FAMILY, size=12, color="#1E293B"),
        plot_bgcolor="white",
        paper_bgcolor="white",
        width=width,
        height=height,
        margin=dict(l=76, r=46, t=104, b=68),
    )
    fig.update_xaxes(showline=True, linewidth=1.2, linecolor="#334155", mirror=False,
                     gridcolor="#F1F5F9", zeroline=False, ticks="outside", tickcolor="#334155")
    fig.update_yaxes(showline=True, linewidth=1.2, linecolor="#334155", mirror=False,
                     gridcolor="#F1F5F9", zeroline=False, ticks="outside", tickcolor="#334155")

def style_subplot_titles(fig):
    for ann in fig.layout.annotations:
        if ann.text and ann.text.startswith("<b>"):
            ann.font = dict(family=FONT_FAMILY, size=13.5, color="#0F172A")
            ann.xanchor = "center"

# ==============================================================================
# FIGURE 1: Thermal Re-Ranking Mechanism & Multivariate Failure Regression
# ==============================================================================
fig1 = make_subplots(
    rows=2, cols=2,
    subplot_titles=(
        "<b>a</b>  True thermal re-ranking drives 450 K collapse (n = 529)",
        "<b>b</b>  320 K vs 450 K Spearman across R_true quartiles",
        "<b>c</b>  Curve-head lock-in: within-domain ρ(b, T_m50)",
        "<b>d</b>  Multivariate OLS predicting 450 K Spearman (n = 513, R² = 0.526)",
    ),
    horizontal_spacing=0.12, vertical_spacing=0.17,
)

# Panel a
for strat, label, col, sym in [
    ("strict_unseen_fold", "Strict unseen fold (n=339)", C_BLUE, "circle"),
    ("seen_fold", "Seen fold (n=190)", C_ORANGE, "diamond"),
]:
    g = df[df["Stratum"] == strat]
    fig1.add_trace(go.Scatter(
        x=g["R_true"], y=g["sp_450"], mode="markers", name=label,
        marker=dict(color=col, size=5.5, opacity=0.62, symbol=sym, line=dict(width=0.4, color="white")),
    ), row=1, col=1)

z = np.polyfit(df["R_true"], df["sp_450"], 1)
xs = np.linspace(df["R_true"].min(), df["R_true"].max(), 100)
fig1.add_trace(go.Scatter(
    x=xs, y=np.polyval(z, xs), mode="lines", line=dict(color=C_RED, width=2.5), showlegend=False,
), row=1, col=1)
fig1.add_annotation(
    x=0.98, y=0.96, xref="x domain", yref="y domain", xanchor="right", yanchor="top",
    text="Spearman ρ = −0.689<br>p = 9.30 × 10<sup>−76</sup>",
    showarrow=False, bgcolor="rgba(255,255,255,0.92)", bordercolor="#CBD5E1", borderwidth=1,
    font=dict(size=11.5, color="#0F172A"),
)
fig1.update_xaxes(title_text="True thermal re-ranking index  R_true = 1 − ρ(true_320, true_450)", row=1, col=1)
fig1.update_yaxes(title_text="Meltra 450 K Spearman ρ", row=1, col=1)

# Panel b: place numeric values cleanly inside bars near top so they never collide with error bars
df["R_true_Q"] = pd.qcut(df["R_true"], 4, labels=["Q1 Lowest", "Q2 Moderate", "Q3 High", "Q4 Extreme"])
q_labels = ["Q1 Lowest", "Q2 Moderate", "Q3 High", "Q4 Extreme"]
sp320_m, sp320_se, sp450_m, sp450_se = [], [], [], []
for ql in q_labels:
    g = df[df["R_true_Q"] == ql]
    sp320_m.append(g["sp_320"].mean())
    sp320_se.append(1.96 * g["sp_320"].std() / np.sqrt(len(g)))
    sp450_m.append(g["sp_450"].mean())
    sp450_se.append(1.96 * g["sp_450"].std() / np.sqrt(len(g)))

fig1.add_trace(go.Bar(
    x=q_labels, y=sp320_m, name="320 K Spearman", marker_color=C_TEAL,
    error_y=dict(type="data", array=sp320_se, thickness=1.5, width=4, color="#0F172A"),
    text=[f"{v:.3f}" for v in sp320_m], textposition="inside", insidetextanchor="middle",
    textfont=dict(size=11, color="white", family=FONT_FAMILY),
), row=1, col=2)
fig1.add_trace(go.Bar(
    x=q_labels, y=sp450_m, name="450 K Spearman", marker_color=C_RED,
    error_y=dict(type="data", array=sp450_se, thickness=1.5, width=4, color="#0F172A"),
    text=[f"{v:.3f}" for v in sp450_m], textposition="inside", insidetextanchor="middle",
    textfont=dict(size=11, color="white", family=FONT_FAMILY),
), row=1, col=2)
fig1.update_xaxes(title_text="True thermal re-ranking quartile (n ≈ 132/bin)", row=1, col=2)
fig1.update_yaxes(title_text="Mean Spearman ρ (± 95% CI)", range=[0, 0.92], row=1, col=2)

# Panel c: move callout box to upper-right empty space
fig1.add_trace(go.Histogram(
    x=df["rho_b_tm50"], nbinsx=35, marker_color=C_PURPLE, opacity=0.80,
    marker_line=dict(color="white", width=0.6), showlegend=False,
), row=2, col=1)
med_btm = df["rho_b_tm50"].median()
fig1.add_vline(x=med_btm, line_dash="dash", line_color=C_RED, line_width=2.2, row=2, col=1)
fig1.add_vline(x=0, line_dash="dot", line_color="#475569", line_width=1.4, row=2, col=1)
fig1.add_annotation(
    x=0.97, y=0.95, xref="x3 domain", yref="y3 domain", xanchor="right", yanchor="top",
    text=f"Median ρ(b, T_m50) = {med_btm:.3f}<br>Within-domain T_m50 SD = 11.7 K<br>R_pred = 0.198 vs R_true = 0.502<br>(2.5× under-predicted re-ranking)",
    showarrow=False, bgcolor="rgba(255,255,255,0.94)", bordercolor="#CBD5E1", borderwidth=1,
    font=dict(size=11, color="#0F172A"), align="left",
)
fig1.update_xaxes(title_text="Within-domain Spearman ρ(baseline b, midpoint T_m50)", range=[-1.05, 0.98], row=2, col=1)
fig1.update_yaxes(title_text="Number of Test-529 domains", row=2, col=1)

# Panel d: OLS forest plot with generous clearance past CI caps
ols = res["ols_sp450"]["coefs"]
feat_map = [
    ("R_true", "True re-ranking (R_true)"),
    ("log10_N", "Domain length (log₁₀ N)"),
    ("Max_TM_vs_Train", "Max TM-score vs Train"),
    ("true_mean_320", "Baseline 320 K RMSF"),
    ("Parent_PDB_Overlap", "Parent-PDB overlap"),
][::-1]
y_names = [lbl for _, lbl in feat_map]
betas = [ols[k]["beta"] for k, _ in feat_map]
ci95 = [1.96 * ols[k]["se"] for k, _ in feat_map]
bar_cols = [C_RED if ols[k]["beta"] < 0 and ols[k]["p"] < 0.05 else (C_BLUE if ols[k]["p"] < 0.05 else C_GRAY) for k, _ in feat_map]

fig1.add_trace(go.Scatter(
    x=betas, y=y_names, mode="markers",
    error_x=dict(type="data", array=ci95, thickness=2.2, width=5, color="#334155"),
    marker=dict(size=11, color=bar_cols, line=dict(width=1, color="white")),
    showlegend=False,
), row=2, col=2)
fig1.add_vline(x=0, line_dash="dash", line_color="#475569", line_width=1.4, row=2, col=2)
for k, lbl in feat_map:
    b = ols[k]["beta"]
    ci = 1.96 * ols[k]["se"]
    sr = ols[k]["semi_partial_R2"] * 100
    p = ols[k]["p"]
    p_str = "p = 4.0e-64" if p < 1e-10 else (f"p = {p:.3f}" if p >= 0.001 else f"p = {p:.1e}")
    if k == "Parent_PDB_Overlap":
        x_pos, x_anc = b - ci - 0.03, "right"
    else:
        x_pos, x_anc = b + ci + 0.03, "left"
    fig1.add_annotation(
        x=x_pos, y=lbl, xref="x4", yref="y4", xanchor=x_anc, yanchor="middle",
        text=f"β = {b:+.3f} (sr² = {sr:.1f}%, {p_str})",
        showarrow=False, font=dict(size=10.5, color="#1E293B"),
    )
fig1.update_xaxes(title_text="Standardized OLS coefficient β (± 95% CI)", range=[-0.86, 0.72], row=2, col=2)

apply_base_layout(
    fig1,
    "Deep Analysis Figure 1 | Mechanistic Decomposition of the Thermal Re-Ranking Collapse",
    "Per-residue audit across all 529 mdCATH test domains (62,149 residues): true physical re-ranking explains 36.0% unique variance in 450 K failure.",
)
fig1.update_layout(
    barmode="group",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0, font=dict(size=11)),
)
style_subplot_titles(fig1)
fig1.write_image(os.path.join(OUT_DIR, "DeepAnalysis_Fig1_Thermal_Reranking_Mechanism.png"), scale=3)

# ==============================================================================
# FIGURE 2: Residue-Level Case Studies, Positional Physics & Uncertainty Audit
# ==============================================================================
pred_dir = os.path.join(ORG, "data/predictions/meltra/test529_pred_dump")
gt_dir = os.path.join(ORG, "data/ground_truth/test529_rmsf")

def load_dom(dom):
    P = np.load(os.path.join(pred_dir, f"{dom}.npz"))["rmsf_at_temps"].astype(float)
    G = np.nanmean(np.load(os.path.join(gt_dir, f"{dom}_RMSF_allT.npz"))["rmsf"].astype(float), axis=1)
    L = min(P.shape[1], G.shape[1])
    return P[:, :L], G[:, :L]

P_good, G_good = load_dom("2zxrA04")
P_fail, G_fail = load_dom("1vq8B03")

fig2 = make_subplots(
    rows=2, cols=2,
    subplot_titles=(
        "<b>a</b>  Rigid-profile success: 2zxrA04 (strict unseen, 123 res)",
        "<b>b</b>  Thermal re-ranking collapse: 1vq8B03 (strict unseen, 111 res)",
        "<b>c</b>  Normalized sequence-position profile (62,149 residues)",
        "<b>d</b>  5-replica uncertainty (spread) overestimation & rank decay",
    ),
    horizontal_spacing=0.11, vertical_spacing=0.17,
)

res_g = np.arange(1, G_good.shape[1] + 1)
fig2.add_trace(go.Scatter(x=res_g, y=G_good[0], mode="lines", name="True MD 320 K", line=dict(color=C_TEAL, width=2.0)), row=1, col=1)
fig2.add_trace(go.Scatter(x=res_g, y=P_good[0], mode="lines", name="Meltra 320 K", line=dict(color=C_TEAL, width=2.0, dash="dash")), row=1, col=1)
fig2.add_trace(go.Scatter(x=res_g, y=G_good[4], mode="lines", name="True MD 450 K", line=dict(color=C_RED, width=2.2)), row=1, col=1)
fig2.add_trace(go.Scatter(x=res_g, y=P_good[4], mode="lines", name="Meltra 450 K", line=dict(color=C_ORANGE, width=2.2, dash="dash")), row=1, col=1)
fig2.add_annotation(
    x=0.98, y=0.95, xref="x domain", yref="y domain", xanchor="right", yanchor="top",
    text="ρ_320 = 0.943 | ρ_450 = 0.846<br>R_true = 0.039 (profile preserved)",
    showarrow=False, bgcolor="rgba(255,255,255,0.94)", bordercolor="#CBD5E1", borderwidth=1, font=dict(size=11),
)
fig2.update_xaxes(title_text="Residue index", row=1, col=1)
fig2.update_yaxes(title_text="RMSF (Å)", row=1, col=1)

res_f = np.arange(1, G_fail.shape[1] + 1)
fig2.add_trace(go.Scatter(x=res_f, y=G_fail[0], mode="lines", line=dict(color=C_TEAL, width=2.0), showlegend=False), row=1, col=2)
fig2.add_trace(go.Scatter(x=res_f, y=P_fail[0], mode="lines", line=dict(color=C_TEAL, width=2.0, dash="dash"), showlegend=False), row=1, col=2)
fig2.add_trace(go.Scatter(x=res_f, y=G_fail[4], mode="lines", line=dict(color=C_RED, width=2.2), showlegend=False), row=1, col=2)
fig2.add_trace(go.Scatter(x=res_f, y=P_fail[4], mode="lines", line=dict(color=C_ORANGE, width=2.2, dash="dash"), showlegend=False), row=1, col=2)
fig2.add_annotation(
    x=0.50, y=0.95, xref="x2 domain", yref="y2 domain", xanchor="center", yanchor="top",
    text="ρ_320 = 0.904 → ρ_450 = −0.208<br>R_true = 1.138 vs R_pred = 0.089",
    showarrow=False, bgcolor="rgba(255,255,255,0.94)", bordercolor="#CBD5E1", borderwidth=1, font=dict(size=11),
)
fig2.update_xaxes(title_text="Residue index", row=1, col=2)
fig2.update_yaxes(title_text="RMSF (Å)", row=1, col=2)

pos = pd.DataFrame(res["positional_profile"])
fig2.add_trace(go.Scatter(x=pos["pos_mid"], y=pos["true_320"], mode="lines+markers", marker=dict(size=5), line=dict(color=C_TEAL, width=2.2), showlegend=False), row=2, col=1)
fig2.add_trace(go.Scatter(x=pos["pos_mid"], y=pos["pred_320"], mode="lines+markers", marker=dict(size=5, symbol="square"), line=dict(color=C_TEAL, width=2.0, dash="dash"), showlegend=False), row=2, col=1)
fig2.add_trace(go.Scatter(x=pos["pos_mid"], y=pos["true_450"], mode="lines+markers", marker=dict(size=5), line=dict(color=C_RED, width=2.4), showlegend=False), row=2, col=1)
fig2.add_trace(go.Scatter(x=pos["pos_mid"], y=pos["pred_450"], mode="lines+markers", marker=dict(size=5, symbol="square"), line=dict(color=C_ORANGE, width=2.2, dash="dash"), showlegend=False), row=2, col=1)
fig2.add_annotation(
    x=0.50, y=0.40, xref="x3 domain", yref="y3 domain", xanchor="center", yanchor="middle",
    text="450 K / 320 K median gain:<br>True: Core 4.80× vs Termini 3.44×<br>Pred: Core 5.54× vs Termini 3.77×",
    showarrow=False, bgcolor="rgba(255,255,255,0.94)", bordercolor="#CBD5E1", borderwidth=1, font=dict(size=11),
)
fig2.update_xaxes(title_text="Normalized sequence position (0 = N-term, 1 = C-term)", row=2, col=1)
fig2.update_yaxes(title_text="Mean RMSF across 529 domains (Å)", row=2, col=1)

ch = res["curve_head"]
d_x = ["True 5-rep SD (Å)", "Meltra spread (Å)", "ρ(spread, rep SD)", "ρ(spread, |error|)"]
d_320 = [ch["rep_std_mean_320"], ch["spread_mean_320"], ch["spread_corr_320_med"], ch["spread_err_corr_320_med"]]
d_450 = [ch["rep_std_mean_450"], ch["spread_mean_450"], ch["spread_corr_450_med"], ch["spread_err_corr_450_med"]]
fig2.add_trace(go.Bar(
    x=d_x, y=d_320, name="320 K (Uncertainty)", marker_color=C_BLUE,
    text=[f"{v:.2f}" for v in d_320], textposition="outside", textfont=dict(size=11),
), row=2, col=2)
fig2.add_trace(go.Bar(
    x=d_x, y=d_450, name="450 K (Uncertainty)", marker_color=C_PURPLE,
    text=[f"{v:.2f}" for v in d_450], textposition="outside", textfont=dict(size=11),
), row=2, col=2)
fig2.add_annotation(
    x=0.98, y=0.95, xref="x4 domain", yref="y4 domain", xanchor="right", yanchor="top",
    text="Meltra spread overestimates<br>true 5-rep MD SD by ~2.2×;<br>error-ranking ρ halves at 450 K",
    showarrow=False, bgcolor="rgba(255,255,255,0.94)", bordercolor="#CBD5E1", borderwidth=1, font=dict(size=10.8),
)
fig2.update_yaxes(title_text="Magnitude (Å) or Median Spearman ρ", range=[0, 4.6], row=2, col=2)

apply_base_layout(
    fig2,
    "Deep Analysis Figure 2 | Residue-Level Profiles, Positional Thermal Gain & 5-Replica Uncertainty",
    "Direct comparison of strict-unseen case studies, sequence-position thermal amplification (62,149 residues), and uncertainty calibration.",
)
fig2.update_layout(
    barmode="group",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0, font=dict(size=11)),
)
style_subplot_titles(fig2)
fig2.write_image(os.path.join(OUT_DIR, "DeepAnalysis_Fig2_Residue_Profiles_and_Positional_Physics.png"), scale=3)

# ==============================================================================
# FIGURE 3: Cross-Benchmark Concordance, Extrapolation & Length Scaling
# ==============================================================================
df_q1 = pd.read_excel(XLSX, sheet_name="Q1_Competitors_197", header=3)
df_q1 = df_q1[df_q1["Domain"].notna() & (~df_q1["Domain"].astype(str).str.startswith(("Mean", "Median", "Total", "Summary")))]
sp_cols = [c for c in df_q1.columns if "Spearman" in c]
for c in sp_cols + ["N_Residues"]:
    df_q1[c] = pd.to_numeric(df_q1[c], errors="coerce")
df_q1_c = df_q1.dropna(subset=sp_cols)
corr_mat = df_q1_c[sp_cols].corr(method="spearman")
clean_names = [c.replace("_Spearman", "").replace("BackFlip2", "BackFlip-2").replace("FlexPert3D", "FlexPert-3D") for c in sp_cols]

df_atlas = pd.read_excel(XLSX, sheet_name="ATLAS_300K", header=3)
df_atlas = df_atlas[df_atlas["Domain"].notna() & (~df_atlas["Domain"].astype(str).str.startswith(("Mean", "Median", "Total", "Summary")))]
for c in ["MAE_300K_A", "MAE_320K_A"]:
    df_atlas[c] = pd.to_numeric(df_atlas[c], errors="coerce")
df_atlas = df_atlas.dropna(subset=["MAE_300K_A", "MAE_320K_A"])

df_bf = pd.read_excel(XLSX, sheet_name="BFactors_300", header=3)
df_bf = df_bf[df_bf["PDB"].notna() & (~df_bf["PDB"].astype(str).str.startswith(("Mean", "Median", "Total", "Summary")))]
for c in ["N_Residues", "Meltra_300K_Spearman", "WCN_Spearman"]:
    df_bf[c] = pd.to_numeric(df_bf[c], errors="coerce")
df_bf["gap"] = df_bf["WCN_Spearman"] - df_bf["Meltra_300K_Spearman"]

fig3 = make_subplots(
    rows=2, cols=2,
    subplot_titles=(
        "<b>a</b>  Q1 Union-196 inter-model Spearman concordance (n = 196)",
        "<b>b</b>  Q1 BackFlip-2 − Meltra gap by protein length (n = 197)",
        "<b>c</b>  ATLAS 300 K vs 320 K extrapolation MAE (n = 1,938)",
        "<b>d</b>  X-ray B-factors: −WCN − Meltra gap by length (n = 300)",
    ),
    horizontal_spacing=0.13, vertical_spacing=0.17,
)

z_vals = corr_mat.values
fig3.add_trace(go.Heatmap(
    z=z_vals, x=clean_names, y=clean_names,
    colorscale="Blues", zmin=0.2, zmax=1.0,
    text=[[f"{v:.3f}" for v in row] for row in z_vals],
    texttemplate="%{text}", textfont=dict(size=12, family=FONT_FAMILY),
    showscale=False,
), row=1, col=1)
fig3.update_yaxes(autorange="reversed", row=1, col=1)

bf_sp = [c for c in sp_cols if "BackFlip" in c][0]
me_sp = [c for c in sp_cols if "Meltra" in c][0]
df_q1["gap_sp"] = df_q1[bf_sp] - df_q1[me_sp]
df_q1["len_q"] = pd.qcut(df_q1["N_Residues"], 4)
b_labels, b_means, b_ci = [], [], []
for iv, g in df_q1.groupby("len_q", observed=False):
    b_labels.append(f"{int(iv.left)}–{int(iv.right)} res<br>(n={len(g)})")
    b_means.append(g["gap_sp"].mean())
    b_ci.append(1.96 * g["gap_sp"].std() / np.sqrt(len(g)))

fig3.add_trace(go.Bar(
    x=b_labels, y=b_means, marker_color=C_BLUE,
    error_y=dict(type="data", array=b_ci, thickness=1.5, width=5, color="#0F172A"),
    text=[f"+{v:.3f}" for v in b_means], textposition="inside", insidetextanchor="middle",
    textfont=dict(size=11.5, color="white", family=FONT_FAMILY),
    showlegend=False,
), row=1, col=2)
fig3.add_hline(y=0, line_dash="dash", line_color="#475569", line_width=1.2, row=1, col=2)
fig3.add_annotation(
    x=0.04, y=0.95, xref="x2 domain", yref="y2 domain", xanchor="left", yanchor="top",
    text="Length vs gap: ρ = +0.227<br>p = 1.37 × 10<sup>−3</sup>",
    showarrow=False, bgcolor="rgba(255,255,255,0.94)", bordercolor="#CBD5E1", borderwidth=1, font=dict(size=11),
)
fig3.update_xaxes(title_text="Protein length quartile (Union-197)", row=1, col=2)
fig3.update_yaxes(title_text="Mean ΔSpearman (BackFlip-2 − Meltra)", range=[0, 0.24], row=1, col=2)

clip_m = (df_atlas["MAE_300K_A"] <= 4.0) & (df_atlas["MAE_320K_A"] <= 4.0)
sub_a = df_atlas[clip_m]
fig3.add_trace(go.Scatter(
    x=sub_a["MAE_320K_A"], y=sub_a["MAE_300K_A"], mode="markers",
    marker=dict(color=C_TEAL, size=3.8, opacity=0.38), showlegend=False,
), row=2, col=1)
fig3.add_trace(go.Scatter(
    x=[0, 4], y=[0, 4], mode="lines", line=dict(color=C_RED, width=1.8, dash="dash"), showlegend=False,
), row=2, col=1)
pct_better = (df_atlas["MAE_300K_A"] < df_atlas["MAE_320K_A"]).mean() * 100
fig3.add_annotation(
    x=0.04, y=0.95, xref="x3 domain", yref="y3 domain", xanchor="left", yanchor="top",
    text=f"300 K mean: 0.867 Å vs 320 K: 0.964 Å<br>Δ = −0.097 Å ({pct_better:.1f}% improved)<br>Wilcoxon p = 7.01 × 10<sup>−193</sup>",
    showarrow=False, bgcolor="rgba(255,255,255,0.94)", bordercolor="#CBD5E1", borderwidth=1, font=dict(size=11),
)
fig3.update_xaxes(title_text="Meltra queried at 320 K (training floor) MAE (Å)", range=[0, 4.0], row=2, col=1)
fig3.update_yaxes(title_text="Meltra queried at 300 K (extrapolated) MAE (Å)", range=[0, 4.0], row=2, col=1)

df_bf["len_q"] = pd.qcut(df_bf["N_Residues"], 4)
bf_labels, bf_means, bf_ci = [], [], []
for iv, g in df_bf.groupby("len_q", observed=False):
    bf_labels.append(f"{int(iv.left)}–{int(iv.right)} res<br>(n={len(g)})")
    bf_means.append(g["gap"].mean())
    bf_ci.append(1.96 * g["gap"].std() / np.sqrt(len(g)))

fig3.add_trace(go.Bar(
    x=bf_labels, y=bf_means, marker_color=C_ORANGE,
    error_y=dict(type="data", array=bf_ci, thickness=1.5, width=5, color="#0F172A"),
    text=[f"+{v:.3f}" for v in bf_means], textposition="inside", insidetextanchor="middle",
    textfont=dict(size=11.5, color="white", family=FONT_FAMILY),
    showlegend=False,
), row=2, col=2)
fig3.add_hline(y=0, line_dash="dash", line_color="#475569", line_width=1.2, row=2, col=2)
fig3.add_annotation(
    x=0.04, y=0.95, xref="x4 domain", yref="y4 domain", xanchor="left", yanchor="top",
    text="Length vs (−WCN − Meltra):<br>ρ = +0.165, p = 4.13 × 10<sup>−3</sup>",
    showarrow=False, bgcolor="rgba(255,255,255,0.94)", bordercolor="#CBD5E1", borderwidth=1, font=dict(size=11),
)
fig3.update_xaxes(title_text="Protein length quartile (X-ray B-factors, n = 300)", row=2, col=2)
fig3.update_yaxes(title_text="Mean ΔSpearman (−WCN − Meltra)", range=[0, 0.145], row=2, col=2)

apply_base_layout(
    fig3,
    "Deep Analysis Figure 3 | Cross-Model Concordance, Downward Extrapolation & Length Scaling",
    "Competitor agreement on Q1 Union-196, downward 300 K sigmoid extrapolation on ATLAS-1,938, and size-dependent performance gaps.",
)
style_subplot_titles(fig3)
fig3.write_image(os.path.join(OUT_DIR, "DeepAnalysis_Fig3_CrossBenchmark_Concordance_and_Scaling.png"), scale=3)
print("Regenerated all 3 polished deep-analysis figures.")
