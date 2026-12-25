import os
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

OUT_DIR = "artifacts/file_generation/ttl=63d/output"
FONT_FAMILY = "Arial, Helvetica, Nimbus Sans, sans-serif"
C_NAVY = "#1B365D"
C_BLUE = "#2B6CB0"
C_TEAL = "#0D9488"
C_ORANGE = "#D97706"
C_RED = "#C53030"
C_GRAY = "#64748B"

fig = make_subplots(
    rows=1, cols=2,
    subplot_titles=(
        "<b>a</b>  Simulation-to-experiment temperature mapping (T_sim → T_exp)",
        "<b>b</b>  Experimental transferability walls at 300 K (B-factors & NMR S²)",
    ),
    horizontal_spacing=0.14,
)

# Panel a: T_sim -> T_exp slopes (exact values from Section 7 of uploaded manuscript)
systems = ["Proteinase K", "CypA", "Trypsin", "GlnBP (bound)", "GlnBP (free, null)"]
slopes = [0.776, 1.302, 1.521, 2.696, 1.361]  # midpoint of [0.156, 2.566] for visual bar; annotate CI explicitly
ci_lo = [0.776 - 0.737, 1.302 - 1.233, 1.521 - 1.457, 2.696 - 2.122, 1.361 - 0.156]
ci_hi = [0.814 - 0.776, 1.377 - 1.302, 1.585 - 1.521, 3.270 - 2.696, 2.566 - 1.361]
colors = [C_BLUE, C_TEAL, C_ORANGE, C_RED, C_GRAY]
labels = [
    "0.776 [0.737, 0.814]",
    "1.302 [1.233, 1.377]",
    "1.521 [1.457, 1.585]",
    "2.696 [2.122, 3.270]",
    "Null: CI [0.156, 2.566]",
]

fig.add_trace(go.Scatter(
    x=slopes, y=systems, mode="markers",
    error_x=dict(type="data", symmetric=False, array=ci_hi, arrayminus=ci_lo, thickness=2.2, width=6, color="#334155"),
    marker=dict(size=12, color=colors, line=dict(width=1.2, color="white")),
    showlegend=False,
), row=1, col=1)
fig.add_vline(x=1.0, line_dash="dash", line_color=C_RED, line_width=1.8, row=1, col=1)
fig.add_annotation(
    x=1.02, y=4.45, xref="x", yref="y", xanchor="left", yanchor="top",
    text="Identity (slope = 1.0)", showarrow=False, font=dict(size=10.5, color=C_RED),
)
for sys_name, sl, hi, lbl in zip(systems, slopes, ci_hi, labels):
    fig.add_annotation(
        x=sl + hi + 0.08, y=sys_name, xref="x", yref="y", xanchor="left", yanchor="middle",
        text=lbl, showarrow=False, font=dict(size=10.5, color="#1E293B"),
    )
fig.update_xaxes(title_text="Fitted slope b = dT_sim / dT_exp (95% bootstrap CI)", range=[0, 4.4], row=1, col=1)
fig.update_yaxes(autorange="reversed", row=1, col=1)

# Panel b: B-factors (n=300, mean Spearman) vs NMR S2 (n=72, mean Spearman) across models
models = ["GDV", "WCN", "DynaProt", "BackFlip-2", "Meltra@300K", "FlexPert-3D"]
bf_vals = [0.6532, 0.6483, 0.6061, 0.5888, 0.5725, 0.5223]
nmr_vals = [None, 0.3408, 0.3166, 0.3209, 0.2836, None]

fig.add_trace(go.Bar(
    x=models, y=bf_vals, name="X-ray B-factors (n = 300, mean ρ)", marker_color=C_NAVY,
    text=[f"{v:.3f}" for v in bf_vals], textposition="outside", textfont=dict(size=10.5),
), row=1, col=2)
fig.add_trace(go.Bar(
    x=models, y=[v if v is not None else 0 for v in nmr_vals],
    name="NMR S² order params (n = 72, mean ρ)", marker_color=C_TEAL,
    text=[f"{v:.3f}" if v is not None else "n/a" for v in nmr_vals],
    textposition="outside", textfont=dict(size=10.5),
), row=1, col=2)
fig.update_xaxes(title_text="Predictor (classical baselines vs. ML models)", row=1, col=2)
fig.update_yaxes(title_text="Mean per-protein Spearman ρ", range=[0, 0.78], row=1, col=2)

fig.update_layout(
    title=dict(
        text="<b>Figure 5 | Simulation-to-Experiment Temperature Offset Diagnostic and Experimental Transferability Walls</b><br><span style='font-size:12.5px;color:#475569'>No universal T_sim → T_exp mapping exists across systems (left); zero-parameter WCN and GDV beat or tie all ML models on 300 K observables (right).</span>",
        x=0.02, xanchor="left", y=0.97, yanchor="top",
        font=dict(family=FONT_FAMILY, size=16.5, color="#0F172A"),
    ),
    font=dict(family=FONT_FAMILY, size=12, color="#1E293B"),
    plot_bgcolor="white", paper_bgcolor="white",
    width=1400, height=580,
    margin=dict(l=125, r=36, t=105, b=66),
    barmode="group",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0, font=dict(size=11)),
)
fig.update_xaxes(showline=True, linewidth=1.2, linecolor="#334155", gridcolor="#F1F5F9", ticks="outside")
fig.update_yaxes(showline=True, linewidth=1.2, linecolor="#334155", gridcolor="#F1F5F9", ticks="outside")
for ann in fig.layout.annotations:
    if ann.text and ann.text.startswith("<b>"):
        ann.font = dict(family=FONT_FAMILY, size=13, color="#0F172A")
        ann.xanchor = "center"

out_png = os.path.join(OUT_DIR, "Fig5_Calibration_Diagnostic_and_Experimental_Walls.png")
fig.write_image(out_png, scale=3)
print("Wrote", out_png)
