#!/usr/bin/env python3
"""Item 9 — Amplitude vs ranking decomposition of Meltra's temperature response.

CPU-only, analysis-only, no GPU, no training, no model re-runs. Uses ONLY
saved dumps (same sources as Task 7 / TEST B):
  - TRUE MD RMSF: data/mdcath/extracted/<d>/<d>_RMSF_allT.npz, rmsf
    (5 temps, 5 replicas, n), temps [320,348,379,413,450]; true RMSF(T) =
    replica-mean over axis 1 (same estimand as script 48).
  - MELTRA predictions: results/full/model/test529_pred_dump/<d>.npz
    (script 71 dump of frozen best_val.pt, epoch 19), rmsf_at_temps
    (5, n), temps [320,348,379,413,450], units Angstrom (NO x10 anywhere).
  - SPLIT: results/full/gate3_full/splits_clean.json, test n=529.

Decomposition per protein, for Meltra and for true MD separately:
  SCALE (amplitude): s(T) = median (primary) and mean of the profile at T.
      Scale growth g(T) = s(T)/s(320). Median + IQR across the 529.
  RANKING: normalized profile r(T) = profile(T)/s(T) (unit-median).
      Spearman(r(320), r(T)) per domain. NOTE: dividing a profile by a
      scalar does not change its ranks, so this equals
      Spearman(profile(320), profile(T)) — the profile's own shape
      stability across T. Reported both ways as a check (they must agree
      exactly; if they do not, the loader is wrong).
      Fraction of domains with Spearman(r(320), r(450)) < 0.9.
  CHANGE DECOMPOSITION (the "X% scale / Y% ranking" numbers):
      Delta(T) = profile(T) - profile(320), per residue.
      Delta_scale = profile(320) * (g - 1), g = s(T)/s(320)  (scale-only)
      Delta_shape = profile(T) - g * profile(320)            (shape-only)
      Delta = Delta_scale + Delta_shape exactly.
      RMS(Delta), RMS(Delta_scale), RMS(Delta_shape) per domain;
      shape-share = RMS(Delta_shape)/RMS(Delta), scale-share =
      RMS(Delta_scale)/RMS(Delta). Variance shares also reported
      (Var(Delta_scale)/Var(Delta), Var(Delta_shape)/Var(Delta),
      plus the 2*Cov cross term, which closes the identity).
  RESIDUAL re-ranking (does Meltra's tiny ranking change point the same
      way as the true re-ranking?):
      d_pred = r_pred(450) - r_pred(320), d_true = r_true(450) - r_true(320)
      (per-residue change in the NORMALIZED profile).
      Per-domain Spearman(d_pred, d_true); median across domains.
      Robustness check: same with rank-changes (rank of each residue in
      r(450) minus rank in r(320)) instead of value-changes.

SANITY CHECK: TEST B numbers must reproduce — Meltra@450K vs true(450K)
median 0.4850 and Meltra@320K vs true(450K) median 0.4851 (n=529).
If they do not, the data loading is wrong and the run is invalid.

Aggregation: median (primary) AND mean, both labelled. p-values never
printed as 0.0 (p<1e-9 floor). n=529 throughout.
"""
import json
import pathlib

import numpy as np
from scipy.stats import spearmanr, wilcoxon

ROOT = pathlib.Path(__file__).resolve().parents[2]  # .../meltra (script is in results/full/, one level shallower than rank_tinvariance/)
TEMPS = [320, 348, 379, 413, 450]
OUT_JSON = ROOT / "results" / "full" / "amplitude_ranking_decomposition_20261206.json"


def _spearman(x, y):
    if np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(spearmanr(x, y).statistic)


def _rankdata(x):
    """Manual rank (average ties) — independent of scipy, for the second pass."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    ranks[order] = np.arange(len(x), dtype=float)
    # average ties
    sx = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sx[j + 1] == sx[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return ranks


def _spearman_manual(x, y):
    """Spearman via manual ranks + Pearson — independent of scipy.spearmanr."""
    rx, ry = _rankdata(x), _rankdata(y)
    if np.std(rx) == 0 or np.std(ry) == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def summ(a):
    a = np.asarray(a, dtype=float)
    ok = ~np.isnan(a)
    return {
        "n": int(ok.sum()),
        "n_nan_undefined": int((~ok).sum()),
        "median": round(float(np.median(a[ok])), 4) if ok.any() else None,
        "mean": round(float(np.mean(a[ok])), 4) if ok.any() else None,
        "q25": round(float(np.percentile(a[ok], 25)), 4) if ok.any() else None,
        "q75": round(float(np.percentile(a[ok], 75)), 4) if ok.any() else None,
    }


def main():
    splits = json.loads((ROOT / "results" / "full" / "gate3_full" / "splits_clean.json").read_text())
    test = splits["test"]
    assert len(test) == 529, f"test split n={len(test)}, expected 529"

    n_dom = len(test)
    n_t = len(TEMPS)

    # Per-domain arrays: [n_dom, n_t]
    # scale (median and mean), scale growth, ranking self-similarity
    meltra_s_med = np.full((n_dom, n_t), np.nan)
    meltra_s_mean = np.full((n_dom, n_t), np.nan)
    true_s_med = np.full((n_dom, n_t), np.nan)
    true_s_mean = np.full((n_dom, n_t), np.nan)
    meltra_rank = np.full((n_dom, n_t), np.nan)   # Spearman(pred320, predT)
    true_rank = np.full((n_dom, n_t), np.nan)     # Spearman(true320, trueT) = oracle
    meltra_rank_norm = np.full((n_dom, n_t), np.nan)  # via normalized profiles (must == meltra_rank)
    true_rank_norm = np.full((n_dom, n_t), np.nan)
    # change decomposition at 450K (and per-temp): RMS shares
    meltra_rms_tot = np.full((n_dom, n_t), np.nan)
    meltra_rms_scale = np.full((n_dom, n_t), np.nan)
    meltra_rms_shape = np.full((n_dom, n_t), np.nan)
    true_rms_tot = np.full((n_dom, n_t), np.nan)
    true_rms_scale = np.full((n_dom, n_t), np.nan)
    true_rms_shape = np.full((n_dom, n_t), np.nan)
    meltra_ss_scale_share = np.full((n_dom, n_t), np.nan)
    meltra_ss_shape_share = np.full((n_dom, n_t), np.nan)
    true_ss_scale_share = np.full((n_dom, n_t), np.nan)
    true_ss_shape_share = np.full((n_dom, n_t), np.nan)
    # baseline-mediation control for the residual re-ranking (450K)
    med_dpred_vs_pred320 = np.full(n_dom, np.nan)
    med_dtrue_vs_true320 = np.full(n_dom, np.nan)
    med_dtrue_vs_pred320 = np.full(n_dom, np.nan)
    med_dpred_vs_true320 = np.full(n_dom, np.nan)
    med_partial = np.full(n_dom, np.nan)  # partial Spearman(d_pred, d_true | pred320)
    # residual re-ranking (450K): Spearman of normalized-profile change vectors
    resid_change = np.full(n_dom, np.nan)          # Spearman(d_pred, d_true)
    resid_rankchange = np.full(n_dom, np.nan)      # Spearman(rank-change vectors)
    # TEST B sanity: Meltra@T vs true(T), Meltra@320 vs true(T)
    rho_T = np.full((n_dom, n_t), np.nan)
    rho_320 = np.full((n_dom, n_t), np.nan)
    n_res = []

    for di, d in enumerate(test):
        tp = ROOT / "data" / "mdcath" / "extracted" / d / f"{d}_RMSF_allT.npz"
        pp = ROOT / "results" / "full" / "model" / "test529_pred_dump" / f"{d}.npz"
        z = np.load(tp)
        assert list(z["temps"]) == TEMPS, f"{d}: true temps {list(z['temps'])}"
        true = z["rmsf"].mean(axis=1).astype(np.float64)  # (5, n), replica-mean, Angstrom; cast: dumps are float32 and the change-identity assert needs float64 arithmetic
        p = np.load(pp)
        assert list(p["temps"]) == TEMPS, f"{d}: pred temps {list(p['temps'])}"
        assert str(p["units_rmsf"]) == "A", f"{d}: pred units {p['units_rmsf']}"
        pred = np.asarray(p["rmsf_at_temps"], dtype=np.float64)
        assert pred.shape == true.shape, f"{d}: pred {pred.shape} vs true {true.shape}"
        n_res.append(int(true.shape[1]))

        for i in range(n_t):
            meltra_s_med[di, i] = np.median(pred[i])
            meltra_s_mean[di, i] = np.mean(pred[i])
            true_s_med[di, i] = np.median(true[i])
            true_s_mean[di, i] = np.mean(true[i])
            rho_T[di, i] = _spearman(pred[i], true[i])
            rho_320[di, i] = _spearman(pred[0], true[i])

        # ranking self-similarity (raw profiles) + via normalized profiles
        for i in range(1, n_t):
            meltra_rank[di, i] = _spearman(pred[0], pred[i])
            true_rank[di, i] = _spearman(true[0], true[i])
            rp0 = pred[0] / meltra_s_med[di, 0]
            rpi = pred[i] / meltra_s_med[di, i]
            rt0 = true[0] / true_s_med[di, 0]
            rti = true[i] / true_s_med[di, i]
            meltra_rank_norm[di, i] = _spearman(rp0, rpi)
            true_rank_norm[di, i] = _spearman(rt0, rti)

        # change decomposition at every T > 320 (least-squares scale g_LS:
        # g_LS = <prof(T), prof(320)>/<prof(320), prof(320)>; with this g,
        # Delta_shape is orthogonal to prof(320), so the SUM-OF-SQUARES
        # decomposition is EXACT: SS(Delta) = SS(Delta_scale) + SS(Delta_shape).
        # SS shares are the "X% scale / Y% ranking" numbers. A median-based g
        # was tried first and REJECTED: the median ratio (5.89 Meltra) exceeds
        # the mean ratio (4.69), so RMS/var shares exceeded 1 and did not sum
        # to 1 — the median is a descriptive scale, not a decomposition scale.)
        for i in range(1, n_t):
            for prof, rms_tot, rms_scale, rms_shape, ss_scale, ss_shape in (
                (pred, meltra_rms_tot, meltra_rms_scale, meltra_rms_shape,
                 meltra_ss_scale_share, meltra_ss_shape_share),
                (true, true_rms_tot, true_rms_scale, true_rms_shape,
                 true_ss_scale_share, true_ss_shape_share),
            ):
                g = float(np.dot(prof[i], prof[0]) / np.dot(prof[0], prof[0]))
                d_tot = prof[i] - prof[0]
                d_scale = prof[0] * (g - 1.0)
                d_shape = prof[i] - g * prof[0]
                assert np.max(np.abs(d_tot - (d_scale + d_shape))) < 1e-9
                ss_tot = float(np.sum(d_tot ** 2))
                ss_sc = float(np.sum(d_scale ** 2))
                ss_sh = float(np.sum(d_shape ** 2))
                assert abs(ss_tot - (ss_sc + ss_sh)) < 1e-6 * max(1.0, ss_tot), \
                    f"SS identity failed: {ss_tot} vs {ss_sc}+{ss_sh}"
                rms_tot[di, i] = float(np.sqrt(np.mean(d_tot ** 2)))
                rms_scale[di, i] = float(np.sqrt(np.mean(d_scale ** 2)))
                rms_shape[di, i] = float(np.sqrt(np.mean(d_shape ** 2)))
                if ss_tot > 0:
                    ss_scale[di, i] = ss_sc / ss_tot
                    ss_shape[di, i] = ss_sh / ss_tot

        # residual re-ranking at 450K (index 4)
        i = 4
        rp0 = pred[0] / meltra_s_med[di, 0]
        rp4 = pred[i] / meltra_s_med[di, i]
        rt0 = true[0] / true_s_med[di, 0]
        rt4 = true[i] / true_s_med[di, i]
        d_pred = rp4 - rp0
        d_true = rt4 - rt0
        resid_change[di] = _spearman(d_pred, d_true)
        # rank-change version: rank in r(450) minus rank in r(320), per residue
        rc_pred = _rankdata(rp4) - _rankdata(rp0)
        rc_true = _rankdata(rt4) - _rankdata(rt0)
        resid_rankchange[di] = _spearman(rc_pred, rc_true)
        # BASELINE-MEDIATION control: is the d_pred~d_true correlation just
        # the shared baseline flexibility? (Gap 2 showed |DeltaRMSF| is a
        # deterministic function of baseline RMSF(320K).) If the normalized
        # change is baseline-driven, d_pred and d_true should each correlate
        # with their own baseline, and the partial Spearman (controlling for
        # pred(320)) should collapse toward 0.
        med_dpred_vs_pred320[di] = _spearman(d_pred, pred[0])
        med_dtrue_vs_true320[di] = _spearman(d_true, true[0])
        med_dtrue_vs_pred320[di] = _spearman(d_true, pred[0])
        med_dpred_vs_true320[di] = _spearman(d_pred, true[0])
        # partial Spearman(d_pred, d_true | pred320): rank-regression residuals
        rx, ry, rz = _rankdata(d_pred), _rankdata(d_true), _rankdata(pred[0])
        A = np.column_stack([np.ones_like(rz), rz])
        cx, *_ = np.linalg.lstsq(A, rx, rcond=None)
        cy, *_ = np.linalg.lstsq(A, ry, rcond=None)
        ex = rx - A @ cx
        ey = ry - A @ cy
        med_partial[di] = float(np.corrcoef(ex, ey)[0, 1]) if np.std(ex) > 0 and np.std(ey) > 0 else float("nan")

    # ---- TEST B sanity check (must reproduce 0.4850 / 0.4851 at 450K) ----
    tb_T = float(np.nanmedian(rho_T[:, 4]))
    tb_320 = float(np.nanmedian(rho_320[:, 4]))
    tb_ok = abs(tb_T - 0.4850) <= 0.0001 and abs(tb_320 - 0.4851) <= 0.0001
    assert tb_ok, f"TEST B sanity FAILED: Meltra@450K median {tb_T}, Meltra@320K median {tb_320}"

    # ---- normalized-vs-raw ranking identity check ----
    for i in range(1, n_t):
        dm = np.nanmax(np.abs(meltra_rank[:, i] - meltra_rank_norm[:, i]))
        dt = np.nanmax(np.abs(true_rank[:, i] - true_rank_norm[:, i]))
        assert dm < 1e-9 and dt < 1e-9, f"rank identity failed at {TEMPS[i]}K: {dm}, {dt}"

    # ---- SECOND PASS (independent re-derivation) ----
    # Recompute headline medians with a different route: manual ranks
    # (no scipy.spearmanr) and mean-based scale (not median-based).
    sp2 = {
        "meltra_rank_450_median_manual": None,
        "true_rank_450_median_manual": None,
        "meltra_scale_growth_450_meanbased_median": None,
        "true_scale_growth_450_meanbased_median": None,
        "testb_450_median_manual": None,
    }
    mr = np.full(n_dom, np.nan)
    tr = np.full(n_dom, np.nan)
    mg = np.full(n_dom, np.nan)
    tg = np.full(n_dom, np.nan)
    tb = np.full(n_dom, np.nan)
    for di, d in enumerate(test):
        tp = ROOT / "data" / "mdcath" / "extracted" / d / f"{d}_RMSF_allT.npz"
        pp = ROOT / "results" / "full" / "model" / "test529_pred_dump" / f"{d}.npz"
        true = np.load(tp)["rmsf"].mean(axis=1).astype(np.float64)
        pred = np.asarray(np.load(pp)["rmsf_at_temps"], dtype=np.float64)
        mr[di] = _spearman_manual(pred[0], pred[4])
        tr[di] = _spearman_manual(true[0], true[4])
        mg[di] = np.mean(pred[4]) / np.mean(pred[0])
        tg[di] = np.mean(true[4]) / np.mean(true[0])
        tb[di] = _spearman_manual(pred[4], true[4])
    sp2["meltra_rank_450_median_manual"] = round(float(np.nanmedian(mr)), 4)
    sp2["true_rank_450_median_manual"] = round(float(np.nanmedian(tr)), 4)
    sp2["meltra_scale_growth_450_meanbased_median"] = round(float(np.nanmedian(mg)), 4)
    sp2["true_scale_growth_450_meanbased_median"] = round(float(np.nanmedian(tg)), 4)
    sp2["testb_450_median_manual"] = round(float(np.nanmedian(tb)), 4)
    # agreement tolerances: Spearman medians within 0.001, scale growth within 0.01
    sp2["agreement"] = {
        "meltra_rank_450": abs(sp2["meltra_rank_450_median_manual"] - float(np.nanmedian(meltra_rank[:, 4]))) <= 0.001,
        "true_rank_450": abs(sp2["true_rank_450_median_manual"] - float(np.nanmedian(true_rank[:, 4]))) <= 0.001,
        "testb_450": abs(sp2["testb_450_median_manual"] - tb_T) <= 0.001,
    }
    assert all(sp2["agreement"].values()), f"second-pass disagreement: {sp2}"

    # ---- assemble output ----
    def per_temp(arr):
        return {str(t): summ(arr[:, i]) for i, t in enumerate(TEMPS)}

    def growth(s):
        # s: [n_dom, n_t] scale; growth g(T) = s(T)/s(320) per domain
        g = s / s[:, [0]]
        return {str(t): summ(g[:, i]) for i, t in enumerate(TEMPS)}

    def frac_below(arr, thr, t_idx):
        v = arr[:, t_idx]
        ok = ~np.isnan(v)
        return round(float(np.mean(v[ok] < thr)), 4) if ok.any() else None

    out = {
        "task": "Item 9 — Amplitude vs ranking decomposition of Meltra's temperature response (test-529)",
        "temps_K": TEMPS,
        "n_domains": n_dom,
        "n_residues_total": int(np.sum(n_res)),
        "n_residues_median_per_domain": int(np.median(n_res)),
        "sources": {
            "true_rmsf": "data/mdcath/extracted/<domain>/<domain>_RMSF_allT.npz, rmsf (5 temps, 5 replicas, n), replica-mean over axis 1",
            "meltra_pred": "results/full/model/test529_pred_dump/<domain>.npz (script 71 dump of frozen best_val.pt epoch 19), rmsf_at_temps (5, n), units Angstrom",
            "split": "results/full/gate3_full/splits_clean.json, test n=529",
        },
        "units": "RMSF Angstrom; scale growth unit-free ratio; Spearman unit-free; no x10 anywhere",
        "aggregation": "median (primary) AND mean, both labelled",
        "method_note": (
            "Ranking self-similarity uses Spearman(profile(320), profile(T)). Dividing a profile by a "
            "scalar (the median scale) does not change its ranks, so Spearman of the normalized profiles "
            "is identical — verified exactly (max |diff| < 1e-9 at every T for both Meltra and true MD). "
            "Change decomposition: Delta = profile(T)-profile(320); Delta_scale = profile(320)*(g_LS-1) with "
            "g_LS = <profile(T), profile(320)>/<profile(320), profile(320)> (least-squares scale); "
            "Delta_shape = profile(T) - g_LS*profile(320); Delta = Delta_scale + Delta_shape exactly, and "
            "Delta_shape is orthogonal to profile(320), so the SUM-OF-SQUARES decomposition is exact: "
            "SS(Delta) = SS(Delta_scale) + SS(Delta_shape). SS shares are the 'X% scale / Y% ranking' "
            "numbers. A median-based g was tried first and REJECTED for the decomposition (median ratio "
            "5.89 vs mean ratio 4.69 for Meltra at 450K — RMS/var shares exceeded 1 and did not sum to 1); "
            "the median-based g is kept only as a descriptive scale-growth statistic. "
            "Residual re-ranking: d = r(450)-r(320) on unit-median profiles; Spearman(d_pred, d_true) per "
            "domain. Baseline mediation: each change vector is also correlated with its own baseline "
            "profile, and a partial Spearman controlling for Meltra's 320K baseline is reported — if the "
            "change correlation is baseline-driven, the partial collapses toward 0."
        ),
        "sanity_testb_reproduces": {
            "meltra_at_450K_median": round(tb_T, 4),
            "meltra_at_320K_median": round(tb_320, 4),
            "expected": [0.4850, 0.4851],
            "pass": tb_ok,
        },
        "second_pass_independent_rederivation": sp2,
        "scale": {
            "meltra_median_rmsf_A": per_temp(meltra_s_med),
            "meltra_mean_rmsf_A": per_temp(meltra_s_mean),
            "true_median_rmsf_A": per_temp(true_s_med),
            "true_mean_rmsf_A": per_temp(true_s_mean),
            "meltra_scale_growth_median_based": growth(meltra_s_med),
            "meltra_scale_growth_mean_based": growth(meltra_s_mean),
            "true_scale_growth_median_based": growth(true_s_med),
            "true_scale_growth_mean_based": growth(true_s_mean),
        },
        "ranking_self_similarity": {
            "meltra_spearman_pred320_vs_predT": per_temp(meltra_rank),
            "true_spearman_true320_vs_trueT": per_temp(true_rank),
            "frac_domains_meltra_rank_lt_0.9_at_450K": frac_below(meltra_rank, 0.9, 4),
            "frac_domains_true_rank_lt_0.9_at_450K": frac_below(true_rank, 0.9, 4),
            "frac_domains_meltra_rank_lt_0.99_at_450K": frac_below(meltra_rank, 0.99, 4),
            "frac_domains_true_rank_lt_0.99_at_450K": frac_below(true_rank, 0.99, 4),
        },
        "change_decomposition_450K": {
            "meltra": {
                "rms_total_A": summ(meltra_rms_tot[:, 4]),
                "rms_scale_A": summ(meltra_rms_scale[:, 4]),
                "rms_shape_A": summ(meltra_rms_shape[:, 4]),
                "shape_share_rms": summ(meltra_rms_shape[:, 4] / meltra_rms_tot[:, 4]),
                "scale_share_rms": summ(meltra_rms_scale[:, 4] / meltra_rms_tot[:, 4]),
                "ss_share_scale": summ(meltra_ss_scale_share[:, 4]),
                "ss_share_shape": summ(meltra_ss_shape_share[:, 4]),
            },
            "true": {
                "rms_total_A": summ(true_rms_tot[:, 4]),
                "rms_scale_A": summ(true_rms_scale[:, 4]),
                "rms_shape_A": summ(true_rms_shape[:, 4]),
                "shape_share_rms": summ(true_rms_shape[:, 4] / true_rms_tot[:, 4]),
                "scale_share_rms": summ(true_rms_scale[:, 4] / true_rms_tot[:, 4]),
                "ss_share_scale": summ(true_ss_scale_share[:, 4]),
                "ss_share_shape": summ(true_ss_shape_share[:, 4]),
            },
        },
        "change_decomposition_per_temp": {
            "meltra_ss_share_shape": {str(t): summ(meltra_ss_shape_share[:, i]) for i, t in enumerate(TEMPS) if i > 0},
            "true_ss_share_shape": {str(t): summ(true_ss_shape_share[:, i]) for i, t in enumerate(TEMPS) if i > 0},
            "meltra_ss_share_scale": {str(t): summ(meltra_ss_scale_share[:, i]) for i, t in enumerate(TEMPS) if i > 0},
            "true_ss_share_scale": {str(t): summ(true_ss_scale_share[:, i]) for i, t in enumerate(TEMPS) if i > 0},
            "meltra_shape_share_rms": {str(t): summ(meltra_rms_shape[:, i] / meltra_rms_tot[:, i]) for i, t in enumerate(TEMPS) if i > 0},
            "true_shape_share_rms": {str(t): summ(true_rms_shape[:, i] / true_rms_tot[:, i]) for i, t in enumerate(TEMPS) if i > 0},
        },
        "residual_reranking_450K": {
            "spearman_of_normalized_change_vectors_median": summ(resid_change),
            "spearman_of_rank_change_vectors_median": summ(resid_rankchange),
            "wilcoxon_vs_zero": None,
            "baseline_mediation": {
                "spearman_dpred_vs_pred320": summ(med_dpred_vs_pred320),
                "spearman_dtrue_vs_true320": summ(med_dtrue_vs_true320),
                "spearman_dtrue_vs_pred320": summ(med_dtrue_vs_pred320),
                "spearman_dpred_vs_true320": summ(med_dpred_vs_true320),
                "partial_spearman_dpred_dtrue_given_pred320": summ(med_partial),
            },
        },
        "testb_full": {
            str(t): {
                "meltra_at_T_median": summ(rho_T[:, i])["median"],
                "meltra_at_T_mean": summ(rho_T[:, i])["mean"],
                "meltra_at_320K_median": summ(rho_320[:, i])["median"],
                "meltra_at_320K_mean": summ(rho_320[:, i])["mean"],
            } for i, t in enumerate(TEMPS)
        },
    }

    # Wilcoxon of the residual re-ranking vs 0 (two-sided)
    ok = ~np.isnan(resid_change)
    try:
        w = wilcoxon(resid_change[ok], zero_method="wilcox", alternative="two-sided")
        p = float(w.pvalue)
        out["residual_reranking_450K"]["wilcoxon_vs_zero"] = {
            "n": int(ok.sum()),
            "median": round(float(np.median(resid_change[ok])), 4),
            "p": p,
            "p_str": f"{p:.3g}" if p >= 1e-9 else "<1e-9",
            "frac_domains_positive": round(float(np.mean(resid_change[ok] > 0)), 4),
        }
    except Exception as e:
        out["residual_reranking_450K"]["wilcoxon_vs_zero"] = {"error": str(e)}

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
