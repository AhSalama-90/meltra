"""Idea 3 model: temperature-conditioned frame-based GNN for RMSF(T).

From-scratch design (no code copied from BackFlip or any other repo).

Task (FINAL IDEA, locked 2026-11-28): given a protein backbone (N/CA/C
coordinates), predict in ONE forward pass, per residue:
  (1) a parametric melting curve RMSF(T) = b + A*sigmoid((T-Tm50)/w) —
      baseline, amplitude, per-residue melting temperature Tm50, width;
      RMSF at any temperature is generated analytically from the curve;
  (2) the replica spread — predicted std of RMSF across the 5 MD
      replicas, one value per training temperature (uncertainty);
  (3) Sigma(T) — per-residue 3x3 covariance per temperature, predicted
      as Cholesky factors LL^T in the residue's LOCAL frame (6 scalars
      per residue per T, rotation-invariant by construction) and
      rotated to the global frame by the residue frame R_i. Labels:
      pilot multi-temperature covariances (26 domains,
      data/mdcath/covariance/). A low-rank pairwise-coupling head
      (separate optional module) composes the marginals into an
      approximate 3N x 3N joint covariance, validated vs DCCM at
      320 K only — no full-temperature pairwise labels exist yet.
Auxiliary heads (320 K only): anisotropy and pairwise DCCM. All targets
are rotation-invariant scalars.

DESIGN LESSON (frame check, scripts/21, 2026-11-27): BackFlip-2 predicts
near-spherical covariances (median anisotropy 1.15 vs MD 3.8-5.0), so its
principal directions are ~random even though RMSF/DCCM are good. This
model therefore NEVER predicts raw 3x3 ellipsoid orientation. All targets
are rotation-invariant; all geometric features are expressed in per-residue
LOCAL frames, so scalar outputs are SE(3)-invariant by construction.
The Sigma(T) head follows the same rule: it predicts 6 Cholesky scalars
per residue per T in the local frame (the DynaProt/BackFlip-2 PSD recipe,
literature P0 A1); the global covariance is a deterministic rotation of
the predicted local covariance, never a learned global orientation. A raw
symmetric-matrix head can go non-PSD and is not used.

Architecture (target ~5M parameters, counted and asserted in the train
script):
  - Per-residue local frames from N/CA/C (AlphaFold-style Gram-Schmidt).
  - kNN graph (k=16) + sequence neighbours; edge features are invariant:
    RBF distance, relative vector in the receiver's frame, relative
    rotation R_i^T R_j (flattened), sequence-separation embedding.
  - 8 invariant message-passing layers, hidden 288, residual + LayerNorm.
  - Temperature conditioning by FiLM: an MLP maps T to per-layer
    scale/shift vectors.
  - Heads: curve (b, A via softplus; Tm50 in [300,470] K via scaled
    sigmoid; w in [5,100] K via scaled sigmoid), replica spread
    (softplus, one per temperature; trained by per-replica Gaussian
    NLL, literature P0 B1), Sigma(T) (6 Cholesky factors per residue
    per T in the local frame, rotated to global; log-Frobenius +
    trace-consistency loss, P0 B2), low-rank pairwise coupling
    (separate module, P0 A2), anisotropy (softplus + 1),
    DCCM on sampled residue pairs (tanh, in [-1, 1]).
  - The trunk is temperature-independent for the curve path (FiLM is
    skipped when no temperature is passed): curve parameters are
    properties of the structure, not of a query temperature.

No torch_scatter / torch_geometric dependency: aggregation uses
torch.index_add_ so the same code runs on Colab with plain torch.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {aa: i for i, aa in enumerate(AA_ORDER)}
N_AA = 21  # 20 standard + X/unknown

TEMPS = (320, 348, 379, 413, 450)  # mdCATH temperatures (K); single source of truth


def compute_frames(n_xyz, ca_xyz, c_xyz):
    """Per-residue local frames. Returns R (n,3,3), t (n,3).

    t = CA position. e1 = normalize(N - CA); e2 = component of (C - CA)
    orthogonal to e1, normalised; e3 = e1 x e2. All inputs (n,3) in Angstrom.
    """
    e1 = F.normalize(n_xyz - ca_xyz, dim=-1)
    v2 = c_xyz - ca_xyz
    v2 = v2 - (v2 * e1).sum(-1, keepdim=True) * e1
    e2 = F.normalize(v2, dim=-1)
    e3 = torch.cross(e1, e2, dim=-1)
    R = torch.stack([e1, e2, e3], dim=-1)  # columns are the axes
    return R, ca_xyz


def build_graph(ca_xyz, k=16, seq_window=2):
    """Edge list (2,E) and per-edge sequence separation.

    kNN in CA space plus all pairs with |i-j| <= seq_window.
    """
    n = ca_xyz.shape[0]
    d = torch.cdist(ca_xyz, ca_xyz)
    d.fill_diagonal_(float("inf"))
    knn = torch.topk(d, k=min(k, n - 1), dim=1, largest=False).indices
    src = torch.arange(n, device=ca_xyz.device).unsqueeze(1).expand(-1, knn.shape[1]).reshape(-1)
    dst = knn.reshape(-1)
    edges = torch.stack([src, dst])
    # Sequence neighbours (always included, duplicates removed later).
    ii, jj = torch.meshgrid(torch.arange(n, device=ca_xyz.device), torch.arange(n, device=ca_xyz.device), indexing="ij")
    mask = (ii - jj).abs() <= seq_window
    mask.fill_diagonal_(False)
    seq_edges = torch.stack([ii[mask], jj[mask]])
    edges = torch.cat([edges, seq_edges], dim=1)
    edges = torch.unique(edges, dim=1)
    sep = (edges[0] - edges[1]).abs().clamp(max=32)
    return edges, sep


class RBF(nn.Module):
    def __init__(self, n_centers=16, d_min=0.0, d_max=20.0):
        super().__init__()
        self.register_buffer(
            "centers", torch.linspace(d_min, d_max, n_centers))
        self.gamma = n_centers / (d_max - d_min)

    def forward(self, d):
        return torch.exp(-self.gamma * (d.unsqueeze(-1) - self.centers) ** 2)


class FiLM(nn.Module):
    """Temperature -> per-layer (scale, shift) for hidden features."""

    def __init__(self, hidden, n_layers):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU())
        self.heads = nn.ModuleList(
            [nn.Linear(64, 2 * hidden) for _ in range(n_layers)])

    def forward(self, t_norm):
        """t_norm: (1,) normalised temperature. Returns list of (gamma, beta)."""
        z = self.net(t_norm.reshape(1, -1))
        return [torch.chunk(h(z), 2, dim=-1) for h in self.heads]


class MPNNLayer(nn.Module):
    def __init__(self, hidden, edge_dim):
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * hidden + edge_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU())
        self.node_mlp = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU())
        self.norm = nn.LayerNorm(hidden)

    def forward(self, h, edge_index, edge_feat, gamma, beta):
        src, dst = edge_index[1], edge_index[0]
        m = self.edge_mlp(torch.cat([h[dst], h[src], edge_feat], dim=-1))
        agg = torch.zeros_like(h)
        agg.index_add_(0, dst, m)
        upd = self.node_mlp(torch.cat([h, agg], dim=-1))
        upd = upd * (1.0 + gamma) + beta
        return self.norm(h + upd)


# --- Sigma(T) losses and heads (FINAL IDEA head 3; literature P0 A1/A2/B2) ---
SIGMA_EIG_FLOOR_NM2 = 1e-6  # eigenvalue floor for matrix logs (nm^2)
# NaN guard (b): asymmetric tie-break added to the PREDICTED Sigma in
# the LOCAL frame, before rotation to global (see Meltra.forward).
# diag([1e-6, 2e-6, 3e-6]) nm^2 deterministically breaks exact
# isotropy, so the matrix-log backward never sees bit-exact
# degenerate eigenvalues (eigh-backward inf x 0 -> NaN; verified in
# results/full/logfrob_stress_test.json). Fixed in the local frame,
# so it rotates with the residue and preserves SE(3)-equivariance.
# Magnitude is negligible vs real traces (~0.1-1 nm^2: the largest
# entry 3e-6 is <= 3e-5 of a 0.1 nm^2 trace). Applied to the predicted
# Sigma ONLY, never to labels.
SIGMA_TIEBREAK_NM2 = (1e-6, 2e-6, 3e-6)
COUPLING_RANK = 8  # latent dims of the low-rank pairwise-coupling head
TEMP_NORMS = tuple((t - 385.0) / 65.0 for t in TEMPS)


def matrix_log_spd(m, eig_floor=SIGMA_EIG_FLOOR_NM2):
    """Matrix logarithm of a symmetric positive-definite matrix.

    m: (..., 3, 3). Eigendecomposition, eigenvalues floored before the
    log. The floor (1e-6 nm^2) sits below the smallest observed label
    eigenvalue (1.8e-3 nm^2 at 320 K, n=26 pilot domains), so it
    almost never binds on labels.

    NaN guard (a): the eigendecomposition + log ALWAYS run with
    autocast disabled and in at least fp32 (fp16/bf16 inputs are
    promoted to fp32; fp32/fp64 inputs keep their dtype). eigh
    backward is only verified in fp32, and reduced precision would
    shrink eigenvalue gaps toward the bit-exact degeneracy that
    NaNs the backward (see results/full/logfrob_stress_test.json).
    The result is cast back to the input dtype.
    """
    compute_dtype = (torch.float32 if m.dtype in
                     (torch.float16, torch.bfloat16) else m.dtype)
    with torch.autocast(device_type=m.device.type, enabled=False):
        mc = m.to(compute_dtype)
        mc = 0.5 * (mc + mc.transpose(-1, -2))
        w, q = torch.linalg.eigh(mc)
        w = w.clamp(min=eig_floor)
        log_m = (q * torch.log(w).unsqueeze(-2)) @ q.transpose(-1, -2)
    return log_m.to(m.dtype)


def log_frobenius_loss(pred, target_log):
    """||log Sigma_pred - log Sigma_target||_F^2, mean over all entries.

    Log-Euclidean (log-Frobenius) loss on 3x3 covariances (literature
    P0 B2): plain MSE on matrix entries over-weights large (unfolded,
    high-T) entries and ignores PSD geometry. target_log is the
    precomputed matrix log of the label covariance (data.py), so the
    eigendecomposition runs once at load time, not every step.
    NOTE on attribution: the literature report cites a secondary
    summary for "BackFlip-2 trains its covariance head under a
    log-Frobenius loss" — verify the exact loss in the BackFlip-2
    paper PDF before citing it in the manuscript.
    """
    log_p = matrix_log_spd(pred)
    return torch.mean((log_p - target_log) ** 2)


def trace_consistency_loss(sigma, rmsf_nm):
    """tr(Sigma) must equal RMSF^2 — ties the Sigma head to the curve
    head (literature P0 B2). Log-space MSE so the loss is scale-free
    across temperatures (RMSF grows ~5x from 320 K to 450 K).

    sigma: (..., n, 3, 3) in nm^2; rmsf_nm: (..., n) RMSF in nm.
    """
    tr = sigma.diagonal(dim1=-2, dim2=-1).sum(-1)
    return torch.mean(
        (torch.log(tr + 1e-9) - torch.log(rmsf_nm ** 2 + 1e-9)) ** 2)


def gaussian_nll(mu, sigma, y):
    """Per-replica Gaussian negative log-likelihood (literature P0 B1).

    mu: curve-predicted RMSF; sigma: spread-head std; y: one replica's
    RMSF. All in Angstrom, same shapes. The 0.5*log(2*pi) constant is
    kept so the value is a true NLL. sigma is floored at 1e-3 A.
    """
    s = sigma.clamp(min=1e-3)
    return torch.mean(
        torch.log(s) + (y - mu) ** 2 / (2.0 * s ** 2)
        + 0.5 * math.log(2.0 * math.pi))


class TempEmbed(nn.Module):
    """Normalised temperature scalar -> conditioning vector (shared by
    the Sigma and coupling heads, which both need T)."""

    def __init__(self, dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, dim), nn.SiLU())

    def forward(self, t_norm):
        """t_norm: (T,) -> (T, dim)."""
        return self.net(t_norm.reshape(-1, 1))


class SigmaHead(nn.Module):
    """Per-residue 3x3 covariance per temperature (FINAL IDEA head 3).

    Predicts the 6 Cholesky factors of Sigma in the residue's LOCAL
    frame (literature P0 A1: LL^T, never a raw 3x3 — a raw symmetric
    head can go non-PSD). The 6 factors are rotation-invariant
    scalars; the global covariance is Sigma_global = R L L^T R^T,
    a deterministic rotation by the input frame. Outputs in nm^2
    (the label unit); RMSF is in Angstrom, so trace consistency
    converts by /10.

    Initialisation: diagonal bias -1.6 -> softplus ~ 0.18 nm, i.e.
    an isotropic Sigma with trace ~0.1 nm^2 (RMSF ~3 A), between
    the folded (~0.05 nm^2) and disordered (~0.4 nm^2) pilot
    populations at 320 K (n=26 domains, median trace 0.38 nm^2).
    """

    def __init__(self, hidden, temp_dim=32):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(hidden + temp_dim, hidden // 2), nn.SiLU(),
            nn.Linear(hidden // 2, 6))
        with torch.no_grad():
            # [l11, l21, l22, l31, l32, l33]; diagonal -1.6.
            self.mlp[2].bias.copy_(torch.tensor(
                [-1.6, 0.0, -1.6, 0.0, 0.0, -1.6]))

    @staticmethod
    def cholesky_to_cov(L):
        """L: (..., 3, 3) lower-triangular -> Sigma = L L^T."""
        return L @ L.transpose(-1, -2)

    @staticmethod
    def local_to_global(R, sigma_local):
        """R: (n,3,3) frames; sigma_local: (T,n,3,3) -> (T,n,3,3)."""
        return torch.einsum("nij,tnjk,nlk->tnil", R, sigma_local, R)

    def forward(self, h, t_emb):
        """h: (n, hidden); t_emb: (T, temp_dim).
        Returns L (T,n,3,3) lower-triangular and Sigma_local (T,n,3,3).
        """
        n = h.shape[0]
        h_rep = h.unsqueeze(0).expand(t_emb.shape[0], -1, -1)
        t_rep = t_emb.unsqueeze(1).expand(-1, n, -1)
        raw = self.mlp(torch.cat([h_rep, t_rep], dim=-1))  # (T,n,6)
        L = torch.zeros(raw.shape[0], n, 3, 3,
                        dtype=raw.dtype, device=raw.device)
        L[..., 0, 0] = F.softplus(raw[..., 0]) + 1e-3
        L[..., 1, 0] = raw[..., 1]
        L[..., 1, 1] = F.softplus(raw[..., 2]) + 1e-3
        L[..., 2, 0] = raw[..., 3]
        L[..., 2, 1] = raw[..., 4]
        L[..., 2, 2] = F.softplus(raw[..., 5]) + 1e-3
        return L, self.cholesky_to_cov(L)


class LowRankCouplingHead(nn.Module):
    """Low-rank pairwise coupling (literature P0 A2 / P0 #5) — the
    missing half of Sigma: per-residue latent vectors z_i(T) in R^k
    whose Gram matrix is the scalar coupling matrix C between
    residues. The joint 3N x 3N covariance composes as
    Sigma_ij = C_ij * G_i G_j^T with G_i = R_i L_i (the global
    Cholesky factor of residue i's marginal), i.e. Sigma_joint =
    D^(1/2) C D^(1/2) with D^(1/2) = block-diag(G_i).

    PSD by construction: z_i = s_i * u_i with ||u_i|| = 1 and
    s_i in (0,1), so C = Z Z^T + diag(1 - ||z_i||^2) has unit
    diagonal and is a Gram matrix plus a non-negative diagonal.

    This is a SEPARATE optional module, not part of the marginal
    Sigma head: there are no full 3N x 3N labels — the only pairwise
    labels are the 320 K DCCM values (BackFlip .npz), so the coupling
    is trained/validated against DCCM at 320 K only (see
    dccm_from_coupling). Full-temperature coupling validation needs
    pairwise labels at all T, which do not exist yet.
    """

    def __init__(self, hidden, temp_dim=32, rank=COUPLING_RANK):
        super().__init__()
        self.rank = rank
        self.u_mlp = nn.Sequential(
            nn.Linear(hidden + temp_dim, hidden // 2), nn.SiLU(),
            nn.Linear(hidden // 2, rank))
        self.s_mlp = nn.Sequential(
            nn.Linear(hidden + temp_dim, hidden // 2), nn.SiLU(),
            nn.Linear(hidden // 2, 1))
        with torch.no_grad():
            self.s_mlp[2].bias.fill_(-1.0)  # s ~ 0.27 at init

    def forward(self, h, t_emb):
        """h: (n, hidden); t_emb: (T, temp_dim) -> z (T, n, rank)."""
        n = h.shape[0]
        h_rep = h.unsqueeze(0).expand(t_emb.shape[0], -1, -1)
        t_rep = t_emb.unsqueeze(1).expand(-1, n, -1)
        x = torch.cat([h_rep, t_rep], dim=-1)
        u = self.u_mlp(x)
        u = u / u.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        s = torch.sigmoid(self.s_mlp(x))
        return s * u

    @staticmethod
    def coupling_matrix(z):
        """z: (n, rank) -> C (n, n), unit diagonal, PSD by construction."""
        c = z @ z.T
        return c + torch.diag(1.0 - (z * z).sum(-1))

    @staticmethod
    def dccm_from_coupling(G, L, z, a, b):
        """Predicted DCCM for residue pairs (a, b) from the composed
        joint covariance: DCCM_ab = tr(Sigma_ab) / sqrt(tr(Sigma_aa)
        tr(Sigma_bb)) with Sigma_ab = C_ab * G_a G_b^T.
        G: (n,3,3) global Cholesky factors (R @ L); L: (n,3,3);
        z: (n, rank); a, b: (P,) pair indices. Returns (P,).
        """
        c_ab = (z[a] * z[b]).sum(-1)
        inner = (G[a] * G[b]).sum(dim=(-1, -2))
        denom = (L[a] * L[a]).sum(dim=(-1, -2)).sqrt() * (
            L[b] * L[b]).sum(dim=(-1, -2)).sqrt()
        return (c_ab * inner / denom.clamp(min=1e-9)).clamp(-1.0, 1.0)


class TaskTrunk(nn.Module):
    """One task-specific residual block (Linear + SiLU, zero-init).

    Used only when Meltra(separate_trunk=True): it gives the standard
    heads (curve + spread + aniso) and the matrix head (sigma +
    coupling) their own last-layer representation, branching off the
    shared trunk output h. The Linear is initialised to ZERO, so at
    init the block is exactly the identity (h_task == h) and the model
    starts identical to the shared-trunk version; the separation is
    learned during training. This is the Run 1e fix for the MTL
    gradient conflict seen in Run 1c (Sigma log-Frobenius gradients
    choking the curve head on the shared representation).
    """
    def __init__(self, hidden):
        super().__init__()
        self.lin = nn.Linear(hidden, hidden)
        with torch.no_grad():
            self.lin.weight.zero_()
            self.lin.bias.zero_()

    def forward(self, h):
        return h + F.silu(self.lin(h))


class Meltra(nn.Module):
    def __init__(self, hidden=288, n_layers=8, k_nn=16, edge_rbf=16,
                 separate_trunk=False):
        super().__init__()
        self.hidden = hidden
        self.n_layers = n_layers
        self.k_nn = k_nn
        self.separate_trunk = separate_trunk
        self.aa_embed = nn.Embedding(N_AA, hidden)
        # Edge features: RBF distance + rel vector (3) + rel rotation (9)
        # + seq-separation embedding.
        self.sep_embed = nn.Embedding(33, 16)
        edge_dim = edge_rbf + 3 + 9 + 16
        self.rbf = RBF(n_centers=edge_rbf)
        self.film = FiLM(hidden, n_layers)
        self.layers = nn.ModuleList(
            [MPNNLayer(hidden, edge_dim) for _ in range(n_layers)])
        self.out_norm = nn.LayerNorm(hidden)
        # FINAL IDEA head 1 (REPLACES the direct RMSF(T) head):
        # per-residue parametric melting curve (b, A, Tm50, w).
        # Last-layer bias initialised so the untrained curve is sane:
        # b ~ 0.5 A, A ~ 2 A, Tm50 ~ 385 K, w ~ 30 K.
        self.curve_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2), nn.SiLU(),
            nn.Linear(hidden // 2, 4))
        with torch.no_grad():
            self.curve_head[2].bias.copy_(torch.tensor(
                [-0.43, 1.85, 0.0, -1.03]))
        # FINAL IDEA head 2: replica spread — predicted std of RMSF
        # across the 5 MD replicas, one value per training temperature.
        self.spread_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2), nn.SiLU(),
            nn.Linear(hidden // 2, len(TEMPS)))
        with torch.no_grad():
            # softplus(-1.05) ~ 0.3 A, a typical replica std.
            self.spread_head[2].bias.fill_(-1.05)
        self.aniso_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2), nn.SiLU(),
            nn.Linear(hidden // 2, 1))
        self.dccm_head = nn.Sequential(
            nn.Linear(2 * hidden + 16, hidden), nn.SiLU(),
            nn.Linear(hidden, 1))
        # FINAL IDEA head 3: Sigma(T) covariance — per-residue 3x3
        # covariance per temperature, Cholesky LL^T in the local frame
        # (literature P0 A1). Labels: pilot multi-temperature
        # covariances (26 domains, data/mdcath/covariance/); the loss
        # is masked for domains without labels.
        self.temp_embed = TempEmbed()
        self.sigma_head = SigmaHead(hidden)
        self.sigma_t_enabled = True
        # P0 A2: low-rank pairwise coupling — separate optional
        # module; see LowRankCouplingHead (validated vs DCCM at
        # 320 K only; no full-temperature pairwise labels exist).
        self.coupling_head = LowRankCouplingHead(hidden)
        # Run 1e (separate_trunk): task-specific last layers. When
        # enabled, the standard heads (curve + spread + aniso) read
        # from h_curve and the matrix heads (sigma + coupling) from
        # h_sigma, so their gradients meet the shared trunk only
        # after passing through their own block. Disabled by default
        # (identical to the original shared-trunk model).
        if separate_trunk:
            self.curve_trunk = TaskTrunk(hidden)
            self.sigma_trunk = TaskTrunk(hidden)

    def _edge_features(self, R, t, edge_index, sep):
        i, j = edge_index[0], edge_index[1]
        d = torch.linalg.norm(t[j] - t[i], dim=-1)
        rbf = self.rbf(d)
        rel = torch.einsum("nij,nj->ni", R[i].transpose(1, 2), t[j] - t[i])
        rel_rot = torch.einsum(
            "nij,njk->nik", R[i].transpose(1, 2), R[j]).reshape(-1, 9)
        sep_e = self.sep_embed(sep)
        return torch.cat([rbf, rel, rel_rot, sep_e], dim=-1)

    @staticmethod
    def curve_rmsf(curve, temps):
        """RMSF(T) = b + A*sigmoid((T-Tm50)/w) from curve parameters.

        curve: dict of (n,) tensors {"b","A","tm50","w"}.
        temps: scalar or 1-D array-like of temperatures in K.
        Returns (n,) for a scalar temp, (len(temps), n) otherwise.
        """
        b = curve["b"]
        t = torch.as_tensor(temps, dtype=b.dtype, device=b.device)
        sig = torch.sigmoid(
            (t.reshape(-1, 1) - curve["tm50"].unsqueeze(0))
            / curve["w"].unsqueeze(0))
        out = curve["b"].unsqueeze(0) + curve["A"].unsqueeze(0) * sig
        return out.squeeze(0) if t.ndim == 0 else out

    def forward(self, seq_idx, R, t, temp_norm=None, pair_index=None):
        """seq_idx (n,), R (n,3,3), t (n,3).

        temp_norm is optional and only kept for backwards
        compatibility: curve parameters are temperature-independent
        properties of the structure, so the trunk runs UNCONDITIONED
        (FiLM skipped) when temp_norm is None. Pass a temp only to
        reproduce the old single-temperature behaviour (out["rmsf"] =
        curve evaluated at that temperature).

        Returns dict with:
          curve: {"b","A","tm50","w"} each (n,) — per-residue melting
            curve parameters, constraints enforced by construction
            (b, A >= 0 via softplus; Tm50 in [300,470] K and
            w in [5,100] K via scaled sigmoids).
          rmsf_at_temps: (5, n) RMSF at TEMPS, from the curve.
          spread: (5, n) predicted std of RMSF across the 5 MD
            replicas, one per temperature in TEMPS (softplus).
          sigma: (5, n, 3, 3) per-residue covariance per temperature
            in the GLOBAL frame, nm^2 (Sigma = R L L^T R^T).
          sigma_local: (5, n, 3, 3) same, in the local residue frame.
          sigma_L: (5, n, 3, 3) Cholesky factors L (local frame).
          coupling_z: (5, n, k) low-rank coupling latents per
            temperature (k = COUPLING_RANK); the coupling matrix is
            LowRankCouplingHead.coupling_matrix(z[ti]).
          aniso: (n,) 320 K anisotropy (softplus + 1).
          dccm: (P,) when pair_index (2,P) is given.
          rmsf: (n,) curve at temp_norm, only when temp_norm given.
        """
        edge_index, sep = build_graph(t, k=self.k_nn)
        edge_feat = self._edge_features(R, t, edge_index, sep)
        films = self.film(temp_norm) if temp_norm is not None else None
        h = self.aa_embed(seq_idx)
        for li, layer in enumerate(self.layers):
            if films is None:
                gamma, beta = 0.0, 0.0
            else:
                gamma, beta = films[li]
                gamma, beta = gamma[0], beta[0]
            h = layer(h, edge_index, edge_feat, gamma, beta)
        h = self.out_norm(h)
        if self.separate_trunk:
            h_curve = self.curve_trunk(h)
            h_sigma = self.sigma_trunk(h)
        else:
            h_curve = h
            h_sigma = h
        raw = self.curve_head(h_curve)
        curve = {
            "b": F.softplus(raw[:, 0]),
            "A": F.softplus(raw[:, 1]),
            "tm50": 300.0 + 170.0 * torch.sigmoid(raw[:, 2]),
            "w": 5.0 + 95.0 * torch.sigmoid(raw[:, 3]),
        }
        out = {
            "curve": curve,
            "rmsf_at_temps": self.curve_rmsf(
                curve,
                torch.tensor(TEMPS, dtype=torch.float32,
                             device=h.device)),
            "spread": F.softplus(self.spread_head(h_curve)).transpose(0, 1),
            "aniso": F.softplus(self.aniso_head(h_curve).squeeze(-1)) + 1.0,
        }
        # Sigma(T) head 3 + coupling head: temperature-conditioned on
        # the trunk features (the trunk itself stays unconditioned —
        # curve parameters are properties of the structure). Sigma is
        # in nm^2; RMSF is in Angstrom.
        t_norms = torch.tensor(TEMP_NORMS, dtype=torch.float32,
                               device=h.device)
        t_emb = self.temp_embed(t_norms)
        sigma_L, sigma_local = self.sigma_head(h_sigma, t_emb)
        # NaN guard (b): asymmetric tie-break in the LOCAL frame,
        # before rotation to global (see SIGMA_TIEBREAK_NM2). The
        # predicted Sigma is never exactly isotropic after this, so
        # the matrix-log backward in log_frobenius_loss never sees
        # bit-exact degenerate eigenvalues. sigma_L (the Cholesky
        # factors, used by the coupling path) is left untouched; only
        # the covariance itself is perturbed, and only the predicted
        # one -- labels are never touched.
        tiebreak = torch.tensor(
            SIGMA_TIEBREAK_NM2, dtype=sigma_local.dtype,
            device=sigma_local.device)
        sigma_local = sigma_local + torch.diag(tiebreak)
        out["sigma_L"] = sigma_L
        out["sigma_local"] = sigma_local
        out["sigma"] = SigmaHead.local_to_global(R, sigma_local)
        out["coupling_z"] = self.coupling_head(h_sigma, t_emb)
        if temp_norm is not None:
            out["rmsf"] = self.curve_rmsf(
                curve, temp_norm * 65.0 + 385.0)
        if pair_index is not None:
            a, b = pair_index[0], pair_index[1]
            sep_p = (a - b).abs().clamp(max=32)
            pair_feat = torch.cat(
                [h_sigma[a], h_sigma[b], self.sep_embed(sep_p)], dim=-1)
            out["dccm"] = torch.tanh(
                self.dccm_head(pair_feat).squeeze(-1))
        return out


# Backwards-compatible alias for the pre-naming class name.
TemperatureFlexModel = Meltra


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())
