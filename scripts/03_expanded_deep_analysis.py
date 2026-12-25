import os, glob, json
import numpy as np
import pandas as pd
from scipy import stats

ORG = "artifacts/file_generation/ttl=63d/intermediate/meltra-bench-organized"
XLSX = "artifacts/file_generation/ttl=63d/output/meltra_bench_all_datasets.xlsx"
OUT_JSON = "artifacts/file_generation/ttl=63d/intermediate/expanded_analysis_results.json"

pred_dir = os.path.join(ORG, "data/predictions/meltra/test529_pred_dump")
gt_dir = os.path.join(ORG, "data/ground_truth/test529_rmsf")

df_t529 = pd.read_excel(XLSX, sheet_name="Test529_mdCATH", header=3)
df_t529 = df_t529[df_t529["Domain"].notna() & (~df_t529["Domain"].astype(str).str.startswith(("Mean", "Median", "Total", "Summary")))]

TEMPS = [320, 348, 379, 413, 450]

domain_rows = []
N_BINS = 20
pos_true_320 = [[] for _ in range(N_BINS)]
pos_pred_320 = [[] for _ in range(N_BINS)]
pos_true_450 = [[] for _ in range(N_BINS)]
pos_pred_450 = [[] for _ in range(N_BINS)]
pos_true_ratio = [[] for _ in range(N_BINS)]
pos_pred_ratio = [[] for _ in range(N_BINS)]
total_residues = 0

for _, row in df_t529.iterrows():
    dom = str(row["Domain"]).strip()
    pp = os.path.join(pred_dir, f"{dom}.npz")
    gp = os.path.join(gt_dir, f"{dom}_RMSF_allT.npz")
    if not (os.path.exists(pp) and os.path.exists(gp)):
        continue
    dp = np.load(pp)
    dg = np.load(gp)
    P = dp["rmsf_at_temps"].astype(float)          # (5, L)
    G_reps = dg["rmsf"].astype(float)              # (5, 5, L): (temps, replicas, L)
    G = np.nanmean(G_reps, axis=1)                 # (5, L)
    G_rep_std = np.nanstd(G_reps, axis=1)          # (5, L)
    spread = dp["spread"].astype(float)            # (5, L)
    b_par = dp["b"].astype(float)
    A_par = dp["A"].astype(float)
    tm50_par = dp["tm50"].astype(float)
    w_par = dp["w"].astype(float)

    L = min(P.shape[1], G.shape[1])
    P, G, G_rep_std, spread = P[:, :L], G[:, :L], G_rep_std[:, :L], spread[:, :L]
    b_par, A_par, tm50_par, w_par = b_par[:L], A_par[:L], tm50_par[:L], w_par[:L]
    total_residues += L

    rec = {
        "Domain": dom,
        "Stratum": row["Stratum"],
        "Max_TM_vs_Train": pd.to_numeric(row["Max_TM_vs_Train"], errors="coerce"),
        "Parent_PDB_Overlap": 1 if str(row["Parent_PDB_Overlap"]).strip().upper() == "YES" else 0,
        "N_Residues": L,
        # Curve parameter diagnostics
        "tm50_mean": float(np.mean(tm50_par)),
        "tm50_std_within": float(np.std(tm50_par)),
        "tm50_iqr_within": float(np.percentile(tm50_par, 75) - np.percentile(tm50_par, 25)),
        "w_mean": float(np.mean(w_par)),
        "w_std_within": float(np.std(w_par)),
        "rho_b_A": float(stats.spearmanr(b_par, A_par).statistic),
        "rho_b_tm50": float(stats.spearmanr(b_par, tm50_par).statistic),
        # Replica uncertainty calibration
        "spread_corr_320": float(stats.spearmanr(spread[0], G_rep_std[0]).statistic),
        "spread_corr_450": float(stats.spearmanr(spread[4], G_rep_std[4]).statistic),
        "spread_err_corr_320": float(stats.spearmanr(spread[0], np.abs(P[0] - G[0])).statistic),
        "spread_err_corr_450": float(stats.spearmanr(spread[4], np.abs(P[4] - G[4])).statistic),
        "rep_std_mean_320": float(np.mean(G_rep_std[0])),
        "rep_std_mean_450": float(np.mean(G_rep_std[4])),
        "spread_mean_320": float(np.mean(spread[0])),
        "spread_mean_450": float(np.mean(spread[4])),
    }
    for i, T in enumerate(TEMPS):
        rec[f"sp_{T}"] = float(stats.spearmanr(P[i], G[i]).statistic)
        rec[f"mae_{T}"] = float(np.mean(np.abs(P[i] - G[i])))
        rec[f"bias_{T}"] = float(np.mean(P[i] - G[i]))
        rec[f"true_mean_{T}"] = float(np.mean(G[i]))
        rec[f"pred_mean_{T}"] = float(np.mean(P[i]))
        rec[f"true_std_{T}"] = float(np.std(G[i]))
        rec[f"pred_std_{T}"] = float(np.std(P[i]))
        rec[f"std_ratio_{T}"] = float(np.std(P[i]) / (np.std(G[i]) + 1e-12))
        rec[f"true_p90_{T}"] = float(np.percentile(G[i], 90))
        rec[f"pred_p90_{T}"] = float(np.percentile(P[i], 90))

    rec["sp_all5"] = float(np.mean([rec[f"sp_{T}"] for T in TEMPS]))
    rec["delta_sp_320_450"] = rec["sp_320"] - rec["sp_450"]
    rec["rho_true_320_450"] = float(stats.spearmanr(G[0], G[4]).statistic)
    rec["rho_pred_320_450"] = float(stats.spearmanr(P[0], P[4]).statistic)
    rec["R_true"] = 1.0 - rec["rho_true_320_450"]
    rec["R_pred"] = 1.0 - rec["rho_pred_320_450"]
    rec["unfolding_ratio"] = float(np.mean(G[4]) / (np.mean(G[0]) + 1e-12))
    rec["pred_unfolding_ratio"] = float(np.mean(P[4]) / (np.mean(P[0]) + 1e-12))
    domain_rows.append(rec)

    idx = np.linspace(0, 1, L)
    bins = np.minimum((idx * N_BINS).astype(int), N_BINS - 1)
    for b_i in range(N_BINS):
        m = bins == b_i
        if np.any(m):
            pos_true_320[b_i].append(float(np.mean(G[0, m])))
            pos_pred_320[b_i].append(float(np.mean(P[0, m])))
            pos_true_450[b_i].append(float(np.mean(G[4, m])))
            pos_pred_450[b_i].append(float(np.mean(P[4, m])))
            pos_true_ratio[b_i].append(float(np.mean(G[4, m]) / (np.mean(G[0, m]) + 1e-8)))
            pos_pred_ratio[b_i].append(float(np.mean(P[4, m]) / (np.mean(P[0, m]) + 1e-8)))

df = pd.DataFrame(domain_rows)
print(f"Computed per-residue physics for {len(df)} domains, {total_residues:,} residues.")
print(f"Sanity check sp_320 mean={df['sp_320'].mean():.4f} (expected 0.7704), sp_450 mean={df['sp_450'].mean():.4f} (expected 0.4537)")

# 1. Thermal Re-Ranking Index Analysis
r_true_vs_sp450 = stats.spearmanr(df["R_true"], df["sp_450"])
r_true_vs_drop = stats.spearmanr(df["R_true"], df["delta_sp_320_450"])
r_true_vs_rpred = stats.spearmanr(df["R_true"], df["R_pred"])
w_r = stats.wilcoxon(df["R_true"], df["R_pred"])
print(f"\nR_true mean={df['R_true'].mean():.4f} (med={df['R_true'].median():.4f}) vs R_pred mean={df['R_pred'].mean():.4f} (med={df['R_pred'].median():.4f}), Wilcoxon p={w_r.pvalue:.3e}")
print(f"Spearman(R_true, sp_450) = {r_true_vs_sp450.statistic:.4f} (p={r_true_vs_sp450.pvalue:.3e})")
print(f"Spearman(R_true, delta_sp_320_450) = {r_true_vs_drop.statistic:.4f} (p={r_true_vs_drop.pvalue:.3e})")
print(f"Spearman(R_true, R_pred) = {r_true_vs_rpred.statistic:.4f} (p={r_true_vs_rpred.pvalue:.3e})")

# Parametric curve head audit (b, A, tm50, w) + Uncertainty (spread)
print(f"\nCurve-Head Parameter Audit (n=529):")
print(f"  tm50 mean={df['tm50_mean'].mean():.2f} K, within-domain std median={df['tm50_std_within'].median():.2f} K (mean={df['tm50_std_within'].mean():.2f} K), IQR med={df['tm50_iqr_within'].median():.2f} K")
print(f"  w mean={df['w_mean'].mean():.2f} K, within-domain std median={df['w_std_within'].median():.2f} K")
print(f"  Within-domain Spearman(b, A): mean={df['rho_b_A'].mean():.4f}, median={df['rho_b_A'].median():.4f}")
print(f"  Within-domain Spearman(b, tm50): mean={df['rho_b_tm50'].mean():.4f}, median={df['rho_b_tm50'].median():.4f}")
print(f"Uncertainty (spread) Calibration:")
print(f"  320 K: mean pred spread={df['spread_mean_320'].mean():.3f} Å vs true replica std={df['rep_std_mean_320'].mean():.3f} Å | corr(spread, rep_std) med={df['spread_corr_320'].median():.4f} | corr(spread, |err|) med={df['spread_err_corr_320'].median():.4f}")
print(f"  450 K: mean pred spread={df['spread_mean_450'].mean():.3f} Å vs true replica std={df['rep_std_mean_450'].mean():.3f} Å | corr(spread, rep_std) med={df['spread_corr_450'].median():.4f} | corr(spread, |err|) med={df['spread_err_corr_450'].median():.4f}")

# Quartiles of R_true
df["R_true_Q"] = pd.qcut(df["R_true"], 4, labels=["Q1 (Lowest)", "Q2 (Moderate)", "Q3 (High)", "Q4 (Extreme)"])
print("\nPerformance by True Thermal Re-Ranking Quartile:")
q_summary = {}
for q, g in df.groupby("R_true_Q", observed=False):
    print(f"  {str(q):15s} (n={len(g)}): R_true med={g['R_true'].median():.3f}, sp320={g['sp_320'].mean():.4f}, sp450={g['sp_450'].mean():.4f}, drop={g['delta_sp_320_450'].mean():.4f}, MAE450={g['mae_450'].mean():.3f}")
    q_summary[str(q)] = {
        "n": int(len(g)), "R_true_med": float(g["R_true"].median()),
        "sp320_mean": float(g["sp_320"].mean()), "sp450_mean": float(g["sp_450"].mean()),
        "drop_mean": float(g["delta_sp_320_450"].mean()), "mae450_mean": float(g["mae_450"].mean()),
    }

# 2. Calibration across 5 temperatures
print("\nAmplitude & Dispersion Calibration across 320-450 K:")
calib = {}
for T in TEMPS:
    tm = df[f"true_mean_{T}"].mean()
    pm = df[f"pred_mean_{T}"].mean()
    bias = df[f"bias_{T}"].mean()
    sr = df[f"std_ratio_{T}"].median()
    tp90 = df[f"true_p90_{T}"].mean()
    pp90 = df[f"pred_p90_{T}"].mean()
    p_bias = stats.wilcoxon(df[f"pred_mean_{T}"], df[f"true_mean_{T}"]).pvalue
    print(f"  {T}K: true_mean={tm:.3f}, pred_mean={pm:.3f}, bias={bias:+.3f} (p={p_bias:.2e}), med std_ratio={sr:.3f}, true_p90={tp90:.3f}, pred_p90={pp90:.3f}")
    calib[str(T)] = {
        "true_mean": float(tm), "pred_mean": float(pm), "bias_mean": float(bias),
        "bias_p": float(p_bias), "std_ratio_med": float(sr),
        "true_p90_mean": float(tp90), "pred_p90_mean": float(pp90),
    }

# 3. Positional Profile
pos_df = pd.DataFrame({
    "bin": np.arange(N_BINS),
    "pos_mid": (np.arange(N_BINS) + 0.5) / N_BINS,
    "true_320": [np.mean(x) for x in pos_true_320],
    "pred_320": [np.mean(x) for x in pos_pred_320],
    "true_450": [np.mean(x) for x in pos_true_450],
    "pred_450": [np.mean(x) for x in pos_pred_450],
    "true_gain": [np.median(x) for x in pos_true_ratio],
    "pred_gain": [np.median(x) for x in pos_pred_ratio],
})
term_true_gain = float(np.mean([pos_df.loc[0, "true_gain"], pos_df.loc[19, "true_gain"]]))
core_true_gain = float(pos_df.loc[4:15, "true_gain"].mean())
term_pred_gain = float(np.mean([pos_df.loc[0, "pred_gain"], pos_df.loc[19, "pred_gain"]]))
core_pred_gain = float(pos_df.loc[4:15, "pred_gain"].mean())
print(f"\nPositional Thermal Gain (450K/320K median): True Termini={term_true_gain:.2f}x vs Core={core_true_gain:.2f}x | Pred Termini={term_pred_gain:.2f}x vs Core={core_pred_gain:.2f}x")

# 4. Multivariate OLS Regression (n=513 with TM-score)
sub = df.dropna(subset=["Max_TM_vs_Train"]).copy()
sub["log10_N"] = np.log10(sub["N_Residues"])
features = ["R_true", "log10_N", "Max_TM_vs_Train", "true_mean_320", "Parent_PDB_Overlap"]

def run_std_ols(data, target, feats):
    X = data[feats].values.astype(float)
    y = data[target].values.astype(float)
    Xz = (X - X.mean(axis=0)) / X.std(axis=0, ddof=1)
    yz = (y - y.mean()) / y.std(ddof=1)
    Xd = np.column_stack([np.ones(len(yz)), Xz])
    beta, _, _, _ = np.linalg.lstsq(Xd, yz, rcond=None)
    yhat = Xd @ beta
    resid = yz - yhat
    n, k = len(yz), len(feats)
    r2 = 1.0 - np.sum(resid**2) / np.sum((yz - yz.mean())**2)
    adj_r2 = 1.0 - (1 - r2) * (n - 1) / (n - k - 1)
    s2 = np.sum(resid**2) / (n - k - 1)
    cov = s2 * np.linalg.inv(Xd.T @ Xd)
    se = np.sqrt(np.diag(cov))
    tvals = beta / se
    pvals = 2 * stats.t.sf(np.abs(tvals), df=n - k - 1)
    out = {"n": int(n), "R2": float(r2), "Adj_R2": float(adj_r2), "coefs": {}}
    for idx_f, fn in enumerate(feats):
        keep = [j for j in range(len(feats)) if j != idx_f]
        Xr = np.column_stack([np.ones(n), Xz[:, keep]])
        br, _, _, _ = np.linalg.lstsq(Xr, yz, rcond=None)
        r2_red = 1.0 - np.sum((yz - Xr @ br)**2) / np.sum((yz - yz.mean())**2)
        sr2 = r2 - r2_red
        out["coefs"][fn] = {
            "beta": float(beta[idx_f + 1]), "se": float(se[idx_f + 1]),
            "t": float(tvals[idx_f + 1]), "p": float(pvals[idx_f + 1]),
            "semi_partial_R2": float(sr2),
        }
    return out

ols_450 = run_std_ols(sub, "sp_450", features)
ols_drop = run_std_ols(sub, "delta_sp_320_450", features)
print(f"\nMultivariate Standardized OLS for sp_450 (n={ols_450['n']}, R2={ols_450['R2']:.4f}, Adj R2={ols_450['Adj_R2']:.4f}):")
for fn, d in ols_450["coefs"].items():
    print(f"  {fn:20s}: beta={d['beta']:+.4f}, t={d['t']:+.2f}, p={d['p']:.2e}, sr2={d['semi_partial_R2']:.4f}")
print(f"\nMultivariate Standardized OLS for delta_sp_320_450 (n={ols_drop['n']}, R2={ols_drop['R2']:.4f}, Adj R2={ols_drop['Adj_R2']:.4f}):")
for fn, d in ols_drop["coefs"].items():
    print(f"  {fn:20s}: beta={d['beta']:+.4f}, t={d['t']:+.2f}, p={d['p']:.2e}, sr2={d['semi_partial_R2']:.4f}")

# 5. Case Studies
cand_good = df[(df["N_Residues"].between(100, 180)) & (df["sp_320"] > 0.85) & (df["sp_450"] > 0.80) & (df["R_true"] < 0.15)].sort_values("sp_450", ascending=False)
cand_fail = df[(df["N_Residues"].between(100, 180)) & (df["sp_320"] > 0.82) & (df["sp_450"] < 0.10) & (df["R_true"] > 0.70)].sort_values("delta_sp_320_450", ascending=False)
print("\nTop Rigid-Profile Success:")
print(cand_good[["Domain", "Stratum", "N_Residues", "sp_320", "sp_450", "R_true", "R_pred"]].head(3).to_string(index=False))
print("\nTop Thermal Re-Ranking Collapse:")
print(cand_fail[["Domain", "Stratum", "N_Residues", "sp_320", "sp_450", "R_true", "R_pred"]].head(3).to_string(index=False))

# 6. ATLAS 300 K vs 320 K Extrapolation Check (n=1,938)
df_atlas = pd.read_excel(XLSX, sheet_name="ATLAS_300K", header=3)
df_atlas = df_atlas[df_atlas["Domain"].notna() & (~df_atlas["Domain"].astype(str).str.startswith(("Mean", "Median", "Total", "Summary")))]
for col in ["Spearman_300K", "Pearson_300K", "MAE_300K_A", "Spearman_320K", "Pearson_320K", "MAE_320K_A", "N_Residues"]:
    if col in df_atlas.columns:
        df_atlas[col] = pd.to_numeric(df_atlas[col], errors="coerce")
print(f"\nATLAS 300K vs 320K Paired Extrapolation Check (n={len(df_atlas)}):")
atlas_extrap = {}
for m_base, c300, c320 in [("Spearman", "Spearman_300K", "Spearman_320K"), ("Pearson", "Pearson_300K", "Pearson_320K"), ("MAE_A", "MAE_300K_A", "MAE_320K_A")]:
    if c300 in df_atlas.columns and c320 in df_atlas.columns:
        v = df_atlas[[c300, c320]].dropna()
        diff = v[c300] - v[c320]
        w = stats.wilcoxon(v[c300], v[c320])
        print(f"  {m_base:10s}: 300K={v[c300].mean():.5f} vs 320K={v[c320].mean():.5f} (diff={diff.mean():+.5f}, Wilcoxon p={w.pvalue:.3e})")
        atlas_extrap[m_base] = {"n": int(len(v)), "mean_300K": float(v[c300].mean()), "mean_320K": float(v[c320].mean()), "diff_mean": float(diff.mean()), "p": float(w.pvalue)}

# 7. Q1 Union-197 Inter-Model Concordance & Length Scaling
df_q1 = pd.read_excel(XLSX, sheet_name="Q1_Competitors_197", header=3)
df_q1 = df_q1[df_q1["Domain"].notna() & (~df_q1["Domain"].astype(str).str.startswith(("Mean", "Median", "Total", "Summary")))]
sp_cols = [c for c in df_q1.columns if "Spearman" in c]
mae_cols = [c for c in df_q1.columns if "MAE" in c]
for c in sp_cols + mae_cols + ["N_Residues"]:
    df_q1[c] = pd.to_numeric(df_q1[c], errors="coerce")
df_q1_complete = df_q1.dropna(subset=sp_cols)
corr_mat = df_q1_complete[sp_cols].corr(method="spearman")
print(f"\nQ1 Union-196 Inter-Model Concordance (n={len(df_q1_complete)}):")
print(corr_mat.round(4))

bf_sp = [c for c in sp_cols if "BackFlip" in c][0]
me_sp = [c for c in sp_cols if "Meltra" in c][0]
df_q1["gap_sp"] = df_q1[bf_sp] - df_q1[me_sp]
r_gap_len = stats.spearmanr(df_q1["N_Residues"], df_q1["gap_sp"], nan_policy="omit")
print(f"BackFlip2 - Meltra Sp gap vs N_Residues: rho={r_gap_len.statistic:+.4f}, p={r_gap_len.pvalue:.3e}")

# 8. B-Factors & NMR S2 Covariate Scaling
df_bf = pd.read_excel(XLSX, sheet_name="BFactors_300", header=3)
df_bf = df_bf[df_bf["PDB"].notna() & (~df_bf["PDB"].astype(str).str.startswith(("Mean", "Median", "Total", "Summary")))]
for c in ["N_Residues", "Mean_Bfactor_RMSF_A", "Meltra_300K_Spearman", "WCN_Spearman"]:
    df_bf[c] = pd.to_numeric(df_bf[c], errors="coerce")
df_bf["wcn_minus_meltra"] = df_bf["WCN_Spearman"] - df_bf["Meltra_300K_Spearman"]
r_bf_len = stats.spearmanr(df_bf["N_Residues"], df_bf["wcn_minus_meltra"], nan_policy="omit")
r_bf_flex = stats.spearmanr(df_bf["Mean_Bfactor_RMSF_A"], df_bf["wcn_minus_meltra"], nan_policy="omit")
print(f"\nB-Factors (n={len(df_bf)}): (WCN - Meltra) vs N_Residues rho={r_bf_len.statistic:+.4f} (p={r_bf_len.pvalue:.3e}); vs Mean_Bfactor rho={r_bf_flex.statistic:+.4f} (p={r_bf_flex.pvalue:.3e})")

df_nmr = pd.read_excel(XLSX, sheet_name="NMR_S2_72", header=3)
df_nmr = df_nmr[df_nmr["BMRB_ID"].notna() & (~df_nmr["BMRB_ID"].astype(str).str.startswith(("Mean", "Median", "Total", "Summary")))]
for c in ["Temp_K", "N_Model_Res", "Meltra_300K_Sp", "WCN_Sp"]:
    df_nmr[c] = pd.to_numeric(df_nmr[c], errors="coerce")
df_nmr["wcn_minus_meltra"] = df_nmr["WCN_Sp"] - df_nmr["Meltra_300K_Sp"]
r_nmr_t = stats.spearmanr(df_nmr["Temp_K"], df_nmr["wcn_minus_meltra"], nan_policy="omit")
r_nmr_len = stats.spearmanr(df_nmr["N_Model_Res"], df_nmr["wcn_minus_meltra"], nan_policy="omit")
print(f"NMR S2 (n={len(df_nmr)}): (WCN - Meltra) vs Temp_K rho={r_nmr_t.statistic:+.4f} (p={r_nmr_t.pvalue:.3e}); vs N_Model_Res rho={r_nmr_len.statistic:+.4f} (p={r_nmr_len.pvalue:.3e})")

out = {
    "total_residues_test529": int(total_residues),
    "n_domains_test529": int(len(df)),
    "R_true_mean": float(df["R_true"].mean()), "R_true_med": float(df["R_true"].median()),
    "R_pred_mean": float(df["R_pred"].mean()), "R_pred_med": float(df["R_pred"].median()),
    "R_true_vs_R_pred_p": float(w_r.pvalue),
    "rho_R_true_sp450": float(r_true_vs_sp450.statistic), "p_R_true_sp450": float(r_true_vs_sp450.pvalue),
    "rho_R_true_drop": float(r_true_vs_drop.statistic), "p_R_true_drop": float(r_true_vs_drop.pvalue),
    "rho_R_true_R_pred": float(r_true_vs_rpred.statistic), "p_R_true_R_pred": float(r_true_vs_rpred.pvalue),
    "curve_head": {
        "tm50_mean": float(df["tm50_mean"].mean()),
        "tm50_std_within_med": float(df["tm50_std_within"].median()),
        "tm50_iqr_within_med": float(df["tm50_iqr_within"].median()),
        "w_mean": float(df["w_mean"].mean()),
        "w_std_within_med": float(df["w_std_within"].median()),
        "rho_b_A_med": float(df["rho_b_A"].median()),
        "rho_b_tm50_med": float(df["rho_b_tm50"].median()),
        "spread_corr_320_med": float(df["spread_corr_320"].median()),
        "spread_corr_450_med": float(df["spread_corr_450"].median()),
        "spread_err_corr_320_med": float(df["spread_err_corr_320"].median()),
        "spread_err_corr_450_med": float(df["spread_err_corr_450"].median()),
        "rep_std_mean_320": float(df["rep_std_mean_320"].mean()),
        "rep_std_mean_450": float(df["rep_std_mean_450"].mean()),
        "spread_mean_320": float(df["spread_mean_320"].mean()),
        "spread_mean_450": float(df["spread_mean_450"].mean()),
    },
    "R_true_quartiles": q_summary,
    "calibration_5T": calib,
    "positional_profile": pos_df.to_dict(orient="records"),
    "positional_gain_summary": {
        "term_true_gain": term_true_gain, "core_true_gain": core_true_gain,
        "term_pred_gain": term_pred_gain, "core_pred_gain": core_pred_gain,
    },
    "ols_sp450": ols_450,
    "ols_drop": ols_drop,
    "case_good": cand_good.iloc[0]["Domain"] if len(cand_good) else None,
    "case_fail": cand_fail.iloc[0]["Domain"] if len(cand_fail) else None,
    "atlas_extrap": atlas_extrap,
    "q1_concordance": corr_mat.to_dict(),
    "q1_gap_vs_len": {"rho": float(r_gap_len.statistic), "p": float(r_gap_len.pvalue)},
    "bfactor_covariates": {
        "rho_len": float(r_bf_len.statistic), "p_len": float(r_bf_len.pvalue),
        "rho_flex": float(r_bf_flex.statistic), "p_flex": float(r_bf_flex.pvalue),
    },
    "nmr_covariates": {
        "rho_temp": float(r_nmr_t.statistic), "p_temp": float(r_nmr_t.pvalue),
        "rho_len": float(r_nmr_len.statistic), "p_len": float(r_nmr_len.pvalue),
    },
}
with open(OUT_JSON, "w") as f:
    json.dump(out, f, indent=2)
df.to_csv("artifacts/file_generation/ttl=63d/intermediate/test529_physics_enriched.csv", index=False)
print("\nSaved expanded analysis JSON and enriched Test-529 CSV.")
