#!/usr/bin/env python3
"""Train the Idea 3 temperature-flexibility model (5M params, from scratch).

Data: mdCATH per-temperature RMSF summaries (scripts/22/26) + PDB structures.
FINAL IDEA loss (locked 2026-11-28) — PER-REPLICA training: the training
set is 5,398 domains x 5 temps x 5 replicas = 134,950 individual
(domain, temperature, replica) samples. The curve loss is the log-RMSF
MSE between the curve-predicted RMSF and EACH replica's RMSF (never the
replica mean); the spread loss is the per-replica Gaussian NLL
(literature P0 B1, 2026-11-28): mean = curve RMSF, std = spread head,
one NLL term per (temp, replica) sample — it replaces the old regression
on the empirical per-replica std (5 samples, std-of-std ~35%). The
trunk runs once per domain (curve params are temp/replica-independent)
and the loss visits all 25 samples of that domain. The replica-mean is
used ONLY for evaluation (persistence baseline). Sigma(T) loss
(literature P0 B2): log-Frobenius on the 3x3 covariances + trace
consistency (tr(Sigma) = RMSF^2), masked for domains without pilot
covariance labels (26 domains). Pairwise-coupling loss (P0 A2): DCCM
predicted from the composed joint covariance vs the 320 K DCCM labels.
Auxiliary (320 K only, where BackFlip .npz labels exist): anisotropy
and pairwise DCCM (sampled pairs).

Splits are by CATH superfamily (src/idea3/data.py). --holdout-temp excludes
one temperature from training and evaluates on it (extrapolation test).

CPU smoke test (validates the full architecture + parameter count):
  ~/workspace/tools/esm-venv/bin/python scripts/24_train_idea3.py \
      --smoke-test --domains 1ha8A00,1e8rA00

Full pilot run (GPU on Colab; CPU here is only for debugging):
  ~/workspace/tools/esm-venv/bin/python scripts/24_train_idea3.py \
      --list data/mdcath/idea3_pilot100.txt --epochs 30 --out results/full/idea3_pilot
"""
import argparse
import hashlib
import inspect
import json
import math
import pathlib
import random
import shutil
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from idea3.data import (AUX_FALLBACK_COUNT, COV_DIR, N_REPLICAS,
                        build_splits, domain_samples,  # noqa: E402
                        load_domain)
from idea3.model import (LowRankCouplingHead, Meltra, count_parameters,  # noqa: E402
                         gaussian_nll, log_frobenius_loss,
                         trace_consistency_loss)

TEMPS = [320, 348, 379, 413, 450]
# Full-scale per-replica training set (locked 2026-11-28):
# 5,398 domains x 5 temps x 5 replicas.
FULL_SCALE_SAMPLES = 134_950
SF_MAP = ROOT / "data" / "mdcath" / "cath_superfamily_map.json"


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def evaluate(model, items, device, temps=TEMPS):
    """items: list of (domain_data, temp). The model is run ONCE per
    domain (the trunk is temperature-independent); RMSF at each
    requested temperature comes from the fitted per-residue melting
    curve. Returns per-temp Spearman/MAE for the model AND for the
    persistence baseline (RMSF(320K) used as the prediction of RMSF(T)
    — the bar from the peer review, scripts/27: 0.83/0.75/0.64/0.49 at
    348/379/413/450K, n=24). The model must beat persistence at every
    temperature; at 320K persistence is trivially perfect by
    construction. Metrics are also reported split by regime
    (peer-review M6: folded vs already-disordered at 320K), because the
    disordered third carries no melting signal and would dilute the
    folded numbers if pooled."""
    model.eval()
    per_t = {t: {"rho": [], "mae": []} for t in temps}
    per_p = {t: {"rho": [], "mae": []} for t in temps}
    # Review F20 (2026-12-07): count of (domain, temp) pairs skipped for
    # rho because pred or tgt had zero variance (spearmanr would be nan).
    # Exposed in the returned metrics so the absence is on record.
    n_zero_var = [0]
    per_reg = {"folded": {t: {"rho": [], "mae": []} for t in temps},
               "disordered": {t: {"rho": [], "mae": []} for t in temps}}
    per_reg_p = {"folded": {t: {"rho": [], "mae": []} for t in temps},
                 "disordered": {t: {"rho": [], "mae": []} for t in temps}}
    # Group requested temperatures by domain: one trunk forward each.
    by_domain = {}
    for data, temp in items:
        by_domain.setdefault(data["domain"], (data, []))[1].append(temp)
    # Sigma(T) validation (only domains with pilot covariance labels):
    # log-Frobenius error of the predicted covariances + the median
    # trace ratio tr(Sigma_pred)/RMSF_pred^2 (1.0 = consistent).
    sigma_lf, sigma_tr, sigma_dir, sigma_cos = [], [], [], []
    # Run 1c (review R8/R9): per-temp cosine + predicted anisotropy,
    # logged every epoch. Logging only -- zero training impact.
    sigma_cos_t, sigma_aniso = [], []
    # Tm50 saturation (review R1b): Tm50 is bounded to [300,470] K by
    # construction (model.py), so very rigid residues pile up at 470 K
    # and disordered ones at 300 K; the ties distort Spearman. Report
    # the fraction of residues within 1 K of either bound, overall +
    # by regime. (Per split: evaluate() is called once per split --
    # val, and holdout-temp -- so each returned dict covers its split.)
    sat_n, sat_k = 0, 0
    sat_reg_n = {"folded": 0, "disordered": 0}
    sat_reg_k = {"folded": 0, "disordered": 0}
    for data, dtemps in by_domain.values():
        out = model(data["seq_idx"].to(device), data["R"].to(device),
                    data["t"].to(device))
        reg = "folded" if data.get("folded320", True) else "disordered"
        tm50 = out["curve"]["tm50"].detach().cpu().numpy()
        sat = (tm50 <= 301.0) | (tm50 >= 469.0)
        sat_n += int(sat.sum())
        sat_k += int(tm50.size)
        sat_reg_n[reg] += int(sat.sum())
        sat_reg_k[reg] += int(tm50.size)
        if "cov_pooled" in data:
            lf = float(log_frobenius_loss(
                out["sigma"], data["cov_pooled_log"].to(device)))
            sigma_lf.append(lf)
            tr = out["sigma"].diagonal(
                dim1=-2, dim2=-1).sum(-1)  # (5, n) nm^2
            rmsf_nm = out["rmsf_at_temps"] / 10.0  # (5, n) nm
            ratio = tr / (rmsf_nm ** 2 + 1e-9)
            sigma_tr.append(float(ratio.median()))
            # Direction diagnostic (review R2b): Frobenius distance
            # between TRACE-NORMALIZED predicted and label Sigma --
            # separates direction from amplitude (amplitude is carried
            # by the trace-consistency loss and the scale part of the
            # log-Frobenius loss). Both (5, n, 3, 3) nm^2; traces are
            # > 0 (RMSF > 0), guarded anyway.
            tgt = data["cov_pooled"].to(device)
            tr_p = out["sigma"].diagonal(dim1=-2, dim2=-1).sum(-1)
            tr_t = tgt.diagonal(dim1=-2, dim2=-1).sum(-1)
            dnorm = torch.linalg.norm(
                out["sigma"] / (tr_p[..., None, None] + 1e-12)
                - tgt / (tr_t[..., None, None] + 1e-12),
                ord="fro", dim=(-2, -1))
            sigma_dir.append(float(dnorm.mean()))
            # Principal-axis cosine (Run 1b): |cos| between the
            # leading eigenvectors of predicted and label Sigma — the
            # direction-only companion to direction_frobenius, and the
            # number ANM is compared against (0.652 @320K). eigh
            # returns ascending eigenvalues, so [..., -1] is leading.
            _wp, vp = torch.linalg.eigh(out["sigma"])
            _wt, vt = torch.linalg.eigh(tgt)
            cos = (vp[..., -1] * vt[..., -1]).sum(-1).abs()
            sigma_cos.append(float(cos.mean()))
            cos_np = cos.detach().cpu().numpy()
            sigma_cos_t.append(cos_np.mean(axis=1))  # (5,) per temp
            wp_np = _wp.detach().cpu().numpy()
            sigma_aniso.append(np.median(
                wp_np[..., -1] / np.maximum(wp_np[..., 0], 1e-12),
                axis=1))  # (5,) median lambda1/lambda3 per temp
        pred_all = Meltra.curve_rmsf(
            out["curve"],
            torch.tensor(dtemps, dtype=torch.float32, device=device))
        for k, temp in enumerate(dtemps):
            ti = TEMPS.index(temp)
            # Replica-mean is used here ONLY (evaluation + persistence
            # baseline); training never sees it (locked 2026-11-28).
            target = data["rmsf_mean"][ti].to(device)
            pred = pred_all[k].detach().cpu().numpy()
            tgt = target.cpu().numpy()
            # Review F20 fix (2026-12-07): NaN guard. If pred or tgt has
            # zero variance, spearmanr returns nan and np.mean over a list
            # containing one nan is nan — silently poisoning the headline.
            # 64_57 guards this way; evaluate did not. A zero-variance
            # domain is skipped for rho (but its MAE is still meaningful
            # and is kept), and the skip is counted so it is on record.
            rho = None
            if np.std(pred) > 0 and np.std(tgt) > 0:
                rho = float(spearmanr(pred, tgt).statistic)
                per_t[temp]["rho"].append(rho)
                per_reg[reg][temp]["rho"].append(rho)
            else:
                n_zero_var[0] += 1
            mae = float(np.mean(np.abs(pred - tgt)))
            per_t[temp]["mae"].append(mae)
            per_reg[reg][temp]["mae"].append(mae)
            base = data["rmsf_mean"][0].cpu().numpy()  # 320K
            rho_p = None
            if np.std(base) > 0 and np.std(tgt) > 0:
                rho_p = float(spearmanr(base, tgt).statistic)
                per_p[temp]["rho"].append(rho_p)
                per_reg_p[reg][temp]["rho"].append(rho_p)
            else:
                n_zero_var[0] += 1
            mae_p = float(np.mean(np.abs(base - tgt)))
            per_p[temp]["mae"].append(mae_p)
            per_reg_p[reg][temp]["mae"].append(mae_p)
    model.train()

    def _agg(per):
        # Review F18 fix (2026-12-07): report mean AND median AND n per
        # metric, per temperature. The old version returned mean only with
        # no n, and silently dropped a temperature whose list was empty
        # (``if v["rho"]``). An empty list now raises instead of vanishing.
        out = {}
        for t, v in per.items():
            if not v["rho"]:
                raise ValueError(
                    f"_agg: no per-domain values for temperature {t} K — "
                    "a temperature must never silently disappear from the output")
            out[t] = {
                "spearman_mean": round(float(np.mean(v["rho"])), 4),
                "spearman_median": round(float(np.median(v["rho"])), 4),
                "spearman_n": len(v["rho"]),
                "mae_A_mean": round(float(np.mean(v["mae"])), 4),
                "mae_A_median": round(float(np.median(v["mae"])), 4),
                "mae_A_n": len(v["mae"]),
            }
        return out
    by_regime = {}
    for reg in ("folded", "disordered"):
        m, p = _agg(per_reg[reg]), _agg(per_reg_p[reg])
        if m:
            by_regime[reg] = {"model": m, "persistence": p}
    metrics = {"model": _agg(per_t), "persistence": _agg(per_p),
               "by_regime": by_regime,
               "n_zero_var_rho_skipped": n_zero_var[0]}
    if sat_k:
        metrics["tm50_saturation"] = {
            "overall": round(sat_n / sat_k, 4),
            "n_residues": sat_k,
            "by_regime": {reg: round(sat_reg_n[reg] / sat_reg_k[reg], 4)
                          for reg in ("folded", "disordered")
                          if sat_reg_k[reg]}}
    if sigma_lf:
        metrics["sigma"] = {
            "log_frobenius": round(float(np.mean(sigma_lf)), 4),
            "trace_ratio_median": round(float(np.median(sigma_tr)), 4),
            "direction_frobenius": round(float(np.mean(sigma_dir)), 4),
            "principal_axis_cosine": round(float(np.mean(sigma_cos)), 4),
            "principal_axis_cosine_per_temp": {
                t: round(float(np.median([c[i] for c in sigma_cos_t])), 4)
                for i, t in enumerate(TEMPS)},
            "predicted_anisotropy_per_temp": {
                t: round(float(np.median([a[i] for a in sigma_aniso])), 4)
                for i, t in enumerate(TEMPS)},
            "predicted_anisotropy_mean": round(
                float(np.mean([float(np.mean(a)) for a in sigma_aniso])), 4),
            "n_domains": len(sigma_lf)}
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domains", default="")
    ap.add_argument("--list", default="")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=288)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--sigma-weight", type=float, default=1.0,
                    help="weight of the Sigma(T) loss (log-Frobenius + "
                    "trace consistency); masked where no covariance "
                    "labels exist; 0 disables it")
    ap.add_argument("--separate-trunk", action="store_true",
                    help="Run 1e: give the standard heads (curve + "
                    "spread + aniso) and the matrix heads (sigma + "
                    "coupling) their own task-specific last layer "
                    "(zero-init residual, so the model starts "
                    "identical to the shared-trunk version). Reduces "
                    "MTL gradient conflict between the Sigma "
                    "log-Frobenius loss and the curve head.")
    ap.add_argument("--coupling-weight", type=float, default=0.3,
                    help="weight of the pairwise-coupling DCCM loss "
                    "(320 K labels only); 0 disables it")
    ap.add_argument("--holdout-temp", type=int, default=0)
    ap.add_argument("--out", default="results/full/idea3_pilot")
    ap.add_argument("--drive-out", default="",
                    help="optional Drive dir (Colab) for the per-epoch "
                    "survival copies: best_val.pt, last.pt and "
                    "val_history.jsonl are written there every epoch "
                    "as well as to --out, so a disconnect loses at "
                    "most the current epoch. Run 1 had no such copy "
                    "and its checkpoint was lost when the runtime "
                    "died (2026-12-01).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}", flush=True)

    if args.list:
        domains = [ln.strip() for ln in open(args.list) if ln.strip()]
    elif args.domains:
        domains = args.domains.split(",")
    else:
        domains = [ln.strip()
                    for ln in open(ROOT / "data" / "mdcath" / "idea3_pilot100.txt")
                    if ln.strip()]
    if args.smoke_test:
        domains = domains[:2]
        args.epochs = 1
    print(f"{len(domains)} domains", flush=True)
    loaded = {}
    for d in domains:
        data = load_domain(d)
        if data is not None:
            loaded[d] = data
        else:
            print(f"skip {d}: files missing", flush=True)
    print(f"loaded {len(loaded)}/{len(domains)}", flush=True)
    # F16 (review 2026-12-07): how many domains fell back on the auxiliary
    # 320 K targets (aniso320 / dccm320). Counting/logging only — the
    # counter lives in idea3.data and is incremented in load_domain.
    print(f"auxiliary 320K targets: {AUX_FALLBACK_COUNT}", flush=True)
    if not loaded:
        raise SystemExit("no domains loaded — run scripts/22 first")

    # v2.2 fix: the split seed is FIXED at 42 — build_splits shuffles the
    # superfamily groups with its seed, so passing --seed here rebuilt a
    # different split per seed (seed 43 put 9 quarantined domains in train
    # and seed 44 put 8; the safety assert correctly refused both). The
    # Gate 3 splits must be identical for every seed; --seed controls only
    # weight init + per-epoch shuffling.
    splits = build_splits(list(loaded), SF_MAP, seed=42)
    print({k: len(v) for k, v in splits.items()}, flush=True)
    # Gate 3 quarantine (Ahmed's decision 2026-11-30): the 17
    # sequence-leaking val/test domains are excluded from val/test and
    # never moved to train. Fail fast if the quarantine file is missing —
    # never train on the unfiltered splits.
    _qpath = ROOT / "results" / "full" / "gate3_full" / "splits_clean.json"
    if not _qpath.exists():
        raise SystemExit(f"missing Gate 3 quarantine file: {_qpath} "
                         "(run scripts/43 first)")
    _quar = set(json.loads(_qpath.read_text())["quarantined"])
    assert not (_quar & set(splits["train"])), \
        "quarantined domain in train — refusing to train"
    splits["val"] = [d for d in splits["val"] if d not in _quar]
    splits["test"] = [d for d in splits["test"] if d not in _quar]
    if len(loaded) == 5398:  # full scale: exact Gate 3 counts
        assert (len(splits["train"]), len(splits["val"]),
                len(splits["test"])) == (4319, 533, 529), \
            (len(splits["train"]), len(splits["val"]), len(splits["test"]))
    print(f"Gate 3 quarantine applied: {len(_quar)} excluded from val/test "
          f"-> val {len(splits['val'])}, test {len(splits['test'])}",
          flush=True)
    # F13 (review 2026-12-07): MD5 of the splits, so FUTURE checkpoints
    # carry the split identity and a leakage audit becomes a file read
    # instead of a rebuild. Canonical JSON (sorted keys + sorted lists)
    # so the MD5 is stable across runs. Metadata only — it cannot change
    # the model, the training, or the frozen best_val.pt (which is
    # already saved and is never rewritten by this code).
    splits_md5 = hashlib.md5(json.dumps(
        {k: sorted(v) for k, v in splits.items()},
        sort_keys=True).encode()).hexdigest()
    print(f"splits MD5: {splits_md5}", flush=True)
    # Curve training fits the temperatures that are not held out
    # (--holdout-temp protocol: the held-out temp is predicted by the
    # fitted curve, never seen in training).
    fit_idx = [TEMPS.index(t) for t in TEMPS
               if t != args.holdout_temp]
    n_train_samples = len(splits["train"]) * len(fit_idx) * N_REPLICAS
    print(f"train samples (per-replica): {n_train_samples} "
          f"({len(splits['train'])} domains x {len(fit_idx)} temps x "
          f"{N_REPLICAS} replicas; full scale {FULL_SCALE_SAMPLES})",
          flush=True)
    n_sigma = sum(1 for d in loaded if "cov_pooled" in loaded[d])
    # Print the ACTUAL resolved sigma dir (MELTRA_COV_DIR or default).
    # (v2.1 fix: the old line hardcoded "data/mdcath/sigma_core/" and hid
    #  a wrong-dir launch — the LOTO runs on Kaggle showed this.)
    print(f"sigma labels: {n_sigma}/{len(loaded)} domains "
          f"(COV_DIR={COV_DIR}, core-aligned)", flush=True)

    # Version-agnostic construction: the Colab tree (Dec-1 tars)
    # predates the Run-1e separate_trunk parameter, so only pass it
    # when this Meltra accepts it. LOTO uses the shared trunk
    # (separate_trunk=False), so omitting it is identical.
    _mk = {"hidden": args.hidden, "n_layers": args.layers}
    if "separate_trunk" in inspect.signature(Meltra).parameters:
        _mk["separate_trunk"] = args.separate_trunk
    model = Meltra(**_mk).to(device)
    n_params = count_parameters(model)
    print(f"parameters: {n_params / 1e6:.2f}M", flush=True)
    if not args.smoke_test:
        assert 4e6 <= n_params <= 6e6, (
            f"parameter count {n_params} outside the 4-6M band — "
            "retune hidden/layers")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=1e-4)
    n_steps = max(1, args.epochs * len(splits["train"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps)

    model.train()
    step = 0
    t0 = time.time()
    # Smoke-test probe: log-Frobenius of the Sigma head on one
    # labelled domain before training, to compare against after the
    # first steps (finiteness + direction, not a convergence claim).
    sigma_probe, sig0 = None, None
    if args.smoke_test:
        for d in (splits["train"] + splits["val"] + splits["test"]):
            if "cov_pooled" in loaded[d]:
                sigma_probe = d
                break
        if sigma_probe is not None:
            model.eval()
            with torch.no_grad():
                pd = loaded[sigma_probe]
                o0 = model(pd["seq_idx"].to(device),
                           pd["R"].to(device), pd["t"].to(device))
                sig0 = float(log_frobenius_loss(
                    o0["sigma"], pd["cov_pooled_log"].to(device)))
                w0 = torch.linalg.eigvalsh(o0["sigma"][0])
                c0 = LowRankCouplingHead.coupling_matrix(
                    o0["coupling_z"][0])
                wc = torch.linalg.eigvalsh(0.5 * (c0 + c0.T))
                print(f"sigma probe {sigma_probe}: logFrobenius "
                      f"(untrained) {sig0:.4f}; Sigma eig min "
                      f"{float(w0.min()):.2e}; coupling C eig min "
                      f"{float(wc.min()):.2e}, diag mean "
                      f"{float(c0.diagonal().mean()):.4f}", flush=True)
            model.train()
    # Run 1b setup (review R5): the Run 1 script evaluated val ONCE,
    # after epoch 29, so no val curve and no best checkpoint existed.
    # Define the val items + output dirs BEFORE the loop so every
    # epoch can evaluate val, track the best mean Spearman, and save
    # best_val.pt / last.pt + val_history.jsonl to --out AND to
    # --drive-out (the Colab survival copy).
    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    drive_dir = (pathlib.Path(args.drive_out)
                 if args.drive_out else None)
    if drive_dir is not None:
        drive_dir.mkdir(parents=True, exist_ok=True)
    # LOTO cleanliness (verified 2026-12-02): when a temp is held out,
    # best-checkpoint selection must use ONLY the visible temps (never
    # the holdout), so the holdout is a true unseen-temperature test.
    # The holdout is evaluated once at the end, on best_val.pt.
    # (Before this fix, val_items covered all 5 temps, so the selection
    # mean included the holdout temp -- a selection leak.)
    sel_temps = ([t for t in TEMPS if t != args.holdout_temp]
                 if args.holdout_temp else TEMPS)
    val_items = [(loaded[d], t) for d in splits["val"] for t in sel_temps]
    best_rho = -1.0
    for epoch in range(args.epochs):
        rng = random.Random(args.seed + epoch)
        order = list(splits["train"])
        rng.shuffle(order)
        ep_loss, ep_n = 0.0, 0
        ep_sigma, ep_sigma_n = 0.0, 0
        ep_logfrob, ep_logfrob_n = 0.0, 0
        opt.zero_grad()
        for bi, d in enumerate(order):
            data = loaded[d]
            # One forward pass per domain: the curve predicts RMSF at
            # all temperatures. The loss then visits every
            # (temperature, replica) sample of this domain — 25
            # samples per domain, 134,950 at full scale.
            out = model(
                data["seq_idx"].to(device), data["R"].to(device),
                data["t"].to(device))
            pred = out["rmsf_at_temps"]
            # Per-replica curve loss: one log-MSE term per sample
            # against THAT replica's RMSF. The replica-mean is NEVER
            # a training target (locked 2026-11-28). The spread head
            # trains in the SAME loop as a per-replica Gaussian NLL
            # (P0 B1): mean = curve RMSF, std = spread head — a
            # likelihood over replicas, not a regression on the noisy
            # empirical std (5 samples).
            curve_loss = 0.0
            nll_loss = 0.0
            for ti, ri, _temp in domain_samples(fit_idx):
                y = data["rmsf"][ti, ri].to(device)
                curve_loss = curve_loss + F.mse_loss(
                    torch.log(pred[ti] + 1e-3),
                    torch.log(y + 1e-3))
                nll_loss = nll_loss + gaussian_nll(
                    pred[ti], out["spread"][ti], y)
            n_samp = len(fit_idx) * N_REPLICAS
            loss = curve_loss / n_samp + 0.3 * nll_loss / n_samp
            # Sigma(T) loss (P0 B2): log-Frobenius + trace
            # consistency (tr(Sigma) = RMSF^2). Masked when the
            # domain has no covariance labels (sigma_core/ covers
            # 5,398/5,398 domains, so this is a data bug when it
            # happens). pred is in Angstrom; Sigma is in nm^2.
            if "cov_pooled" in data and args.sigma_weight > 0:
                lf_part = log_frobenius_loss(
                    out["sigma"][fit_idx],
                    data["cov_pooled_log"][fit_idx].to(device))
                sig_loss = lf_part + trace_consistency_loss(
                    out["sigma"][fit_idx], pred[fit_idx] / 10.0)
                loss = loss + args.sigma_weight * sig_loss
                ep_sigma += float(sig_loss.detach())
                ep_sigma_n += 1
                # Pure log-Frobenius (Run 1b): the printed `sigma`
                # is logFrob + trace-consistency, so it cannot be
                # compared against the val log-Frobenius alone —
                # that mismatch hid a >=32% train/val gap in Run 1.
                ep_logfrob += float(lf_part.detach())
                ep_logfrob_n += 1
            # Pairwise coupling (P0 A2): DCCM predicted from the
            # composed joint covariance vs the 320 K DCCM labels.
            # Computed from this forward pass's outputs (no second
            # forward). Only at 320 K — no pairwise labels exist at
            # other temperatures.
            if ("dccm320" in data and args.coupling_weight > 0):
                n = data["n"]
                a = torch.randint(0, n, (2048,), device=device)
                b = torch.randint(0, n, (2048,), device=device)
                keep = a != b
                a, b = a[keep], b[keep]
                G0 = torch.einsum("nij,njk->nik",
                                  data["R"].to(device),
                                  out["sigma_L"][0])
                dccm_c = LowRankCouplingHead.dccm_from_coupling(
                    G0, out["sigma_L"][0], out["coupling_z"][0], a, b)
                tgt_d = data["dccm320"][a.cpu(), b.cpu()].to(device)
                loss = loss + args.coupling_weight * F.mse_loss(
                    dccm_c, tgt_d)
            # Auxiliary heads, 320 K only (labels exist only at 320 K).
            if "aniso320" in data:
                loss = loss + 0.3 * F.mse_loss(
                    torch.log(out["aniso"]),
                    torch.log(data["aniso320"].to(device)))
                if "dccm320" in data and step % 2 == 0:
                    n = data["n"]
                    a = torch.randint(0, n, (2048,), device=device)
                    b = torch.randint(0, n, (2048,), device=device)
                    keep = a != b
                    a, b = a[keep], b[keep]
                    out_p = model(
                        data["seq_idx"].to(device), data["R"].to(device),
                        data["t"].to(device),
                        pair_index=torch.stack([a, b]))
                    tgt_d = data["dccm320"][a.cpu(), b.cpu()].to(device)
                    loss = loss + 0.3 * F.mse_loss(out_p["dccm"], tgt_d)
            (loss / args.accum).backward()
            ep_loss += float(loss.detach())
            ep_n += 1
            if (bi + 1) % args.accum == 0 or bi + 1 == len(order):
                # NaN guard (c): finiteness check BEFORE
                # clip_grad_norm_. The clip PROPAGATES NaN (a NaN
                # total norm rescales every grad to NaN -- verified
                # in results/full/logfrob_stress_test.json), so the
                # check must precede it, never follow it. On
                # failure: skip opt.step(), zero the grads, log which
                # check failed, and continue to the next domain.
                loss_ok = bool(torch.isfinite(loss.detach()))
                grad_ok = all(
                    p.grad is None or bool(torch.isfinite(p.grad).all())
                    for p in model.parameters())
                if not (loss_ok and grad_ok):
                    print(f"SKIP step (epoch {epoch}, step {step}, "
                          f"domain {d}): non-finite "
                          f"{'loss' if not loss_ok else ''}"
                          f"{' grads' if not grad_ok else ''}",
                          flush=True)
                    opt.zero_grad()
                    continue
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                step += 1
            if args.smoke_test and step >= 3:
                break
        print(f"epoch {epoch} loss {ep_loss / max(ep_n, 1):.4f} "
              f"({time.time() - t0:.0f}s)"
              + (f" sigma {ep_sigma / max(ep_sigma_n, 1):.4f} "
                 f"logfrob {ep_logfrob / max(ep_logfrob_n, 1):.4f} "
                 f"(n={ep_sigma_n})" if ep_sigma_n else ""), flush=True)
        if args.smoke_test:
            break
        # Run 1b: per-epoch val (review R5). Skipped in smoke mode
        # (the full val set on CPU is the final validation's job).
        # Best = highest mean Spearman over the VISIBLE temps only
        # (sel_temps; the holdout temp is never in the selection).
        m_ep = evaluate(model, val_items, device, temps=sel_temps)
        mean_rho = float(np.mean(
            [v["spearman"] for v in m_ep["model"].values()]))
        print(f"val epoch {epoch}: {json.dumps(m_ep)}", flush=True)
        hist_path = out_dir / "val_history.jsonl"
        with open(hist_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"epoch": epoch,
                                 "train_loss": ep_loss / max(ep_n, 1),
                                 "train_logfrob":
                                     ep_logfrob / max(ep_logfrob_n, 1),
                                 "val": m_ep}) + "\n")
        torch.save({"state_dict": model.state_dict(),
                    "args": vars(args), "epoch": epoch,
                    "val_metrics": m_ep, "splits_md5": splits_md5},
                   out_dir / "last.pt")
        if drive_dir is not None:
            shutil.copy2(out_dir / "last.pt", drive_dir / "last.pt")
            shutil.copy2(hist_path, drive_dir / "val_history.jsonl")
        if mean_rho > best_rho:
            best_rho = mean_rho
            torch.save({"state_dict": model.state_dict(),
                        "args": vars(args), "epoch": epoch,
                        "val_metrics": m_ep, "splits_md5": splits_md5},
                       out_dir / "best_val.pt")
            if drive_dir is not None:
                shutil.copy2(out_dir / "best_val.pt",
                             drive_dir / "best_val.pt")

    # Smoke-test probe: Sigma loss after the first steps, vs before.
    if args.smoke_test and sigma_probe is not None:
        model.eval()
        with torch.no_grad():
            pd = loaded[sigma_probe]
            o1 = model(pd["seq_idx"].to(device),
                       pd["R"].to(device), pd["t"].to(device))
            sig1 = float(log_frobenius_loss(
                o1["sigma"], pd["cov_pooled_log"].to(device)))
            print(f"sigma probe {sigma_probe}: logFrobenius after "
                  f"{step} steps {sig1:.4f} (was {sig0:.4f})",
                  flush=True)
        model.train()

    # Validation (final; val_items was defined before the loop and
    # was already evaluated after every epoch). Visible temps only.
    metrics = evaluate(model, val_items, device, temps=sel_temps)
    print("val:", json.dumps(metrics), flush=True)
    if args.holdout_temp:
        # Evaluate the HOLDOUT on best_val.pt (selected on visible
        # temps only), not on the last epoch's weights.
        best = torch.load(out_dir / "best_val.pt", map_location=device,
                          weights_only=True)
        model.load_state_dict(best["state_dict"])
        ho_items = [(loaded[d], args.holdout_temp)
                    for d in splits["val"]]
        print(f"holdout {args.holdout_temp}K (best_val, "
              f"epoch {best['epoch']}):",
              json.dumps(evaluate(model, ho_items, device,
                                  temps=[args.holdout_temp])), flush=True)

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "args": vars(args),
                "splits": splits, "splits_md5": splits_md5,
                "val_metrics": metrics},
               out_dir / "checkpoint.pt")
    (out_dir / "metrics.json").write_text(json.dumps(
        {"params_M": round(n_params / 1e6, 2), "val": metrics,
         "holdout_temp": args.holdout_temp}, indent=2))
    print(f"wrote {out_dir / 'checkpoint.pt'}", flush=True)


if __name__ == "__main__":
    main()
