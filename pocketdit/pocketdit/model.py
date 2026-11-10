"""Pocket-conditioned geometric DiT.

    pocket atoms ──► PocketEncoder (static, run once per complex) ──► h_p
                                                                      │
    ligand atoms + x_t ──► atom embedding ──► [DiTBlock × depth] ──► GeometricHead ──► x̂_1
                                               │ self-attn  (bias: d_ij(x_t), bond, graph distance)
                                               │ cross-attn (bias: d_ik(x_t, pocket))
                                               │ MLP
                                               └ adaLN-Zero on the flow time t

Symmetry: the trunk only sees distances and chirality volumes (SE(3)-invariant) and the head
outputs a weighted sum of relative vectors, so x̂_1 is SE(3)-equivariant by construction.
No rotation augmentation is needed.

Fragment mode (``forward_fragments``) runs the very same trunk and head on the pose assembled
from one rigid transform per fragment, and turns the per-atom displacements into a force and a
torque per fragment -- the rigid motion that best explains them (``rigid_motion``). The predicted
transform is ``(exp(omega) R_t, T_t + v)``, equivariant for the same reason as x̂_1.

Ligand-pocket geometry (``ModelConfig.lp_geometry``):

    legacy      one uniform RBF on 0-24 Å, every pocket atom in every cross-attention and in the
                head's mean -- the original model, kept bit-for-bit.
    short       a ligand atom sees only the pocket atoms within ``lp_short_cutoff`` (5 Å, flat to
                4 Å), on a fine distance grid, on the PoseBusters scale d / (r_vdw + r_vdw), and on
                which side of each pocket atom's surface it is. Everything farther away reaches it
                only through what those pocket atoms (pocket encoder) and the other ligand atoms
                (self-attention) know. A learned null key keeps an atom with nothing in reach finite.
                The head pushes along the line to each pocket atom in reach and along that atom's
                surface vectors -- the direction a relay through an invariant token could not carry.
    short+long  that plus a coarse channel to ``lp_long_cutoff`` (12 Å) in the attention and in a
                separate, distance-weighted head term.

``pair_film`` conditions the pair features on t (a distance means something different at every t
of the flow); ``dropout`` is residual dropout in the trunk and the pocket encoder.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from pocketdit import so3
from pocketdit.chem import LIG_FEATURE_SIZES, NUM_BOND_TYPES, NUM_SPD, POCKET_FEATURE_SIZES, VDW_RADII
from pocketdit.data import SURFACE_SCALES
from pocketdit.rigid import GAUGE_AXIS, GAUGE_FULL

INERTIA_DAMPING = 0.05  # Å², added to every fragment's inertia before it is inverted, see rigid_motion
LP_GEOMETRIES = ("legacy", "short", "short+long")
#: Short ligand-pocket channel, Gaussian centres as (start, stop, step) with sigma = step. Fine where
#: a contact is decided -- PoseBusters' clash line at 2.33-2.62 Å, hydrogen bonds at 2.6-3.2, van der
#: Waals contacts at 3.3-4.2 -- coarser below 2 Å, which never occurs in a crystal pose (the pocket
#: has no ions) and only has to say how deep an overlap is.
SHORT_GRID = ((0.4, 1.6, 0.4), (2.0, 4.6, 0.2))
#: The same pair on the PoseBusters scale d / (r_vdw_i + r_vdw_k), on which every element pair clashes
#: below 0.75 -- where one raw distance is a hydrogen bond for N-O and a clash for C-C.
VDW_GRID = ((0.4, 0.6, 0.1), (0.65, 1.1, 0.05), (1.2, 1.6, 0.1))
LONG_STEP = 0.75  # Å, spacing (and width) of the coarse channel


@dataclass
class ModelConfig:
    dim: int = 256
    depth: int = 6
    heads: int = 8
    mlp_ratio: float = 4.0
    pocket_depth: int = 2
    pair_dim: int = 64
    head_hidden: int = 64  # hidden size of the geometric output head
    num_rbf: int = 32
    lig_rbf_max: float = 20.0  # Å
    cross_rbf_max: float = 24.0  # Å; the pocket encoder's range, and the ligand-pocket one under "legacy"
    lp_geometry: str = "legacy"  # one of LP_GEOMETRIES, see the module docstring
    lp_short_flat: float = 4.0  # Å, the short channel is at full weight up to here ...
    lp_short_cutoff: float = 5.0  # Å, ... and gone from here on
    lp_long_flat: float = 10.0  # Å, the same for the coarse channel of "short+long"
    lp_long_cutoff: float = 12.0  # Å
    pair_film: bool = False  # scale and shift the pair features by a function of t
    dropout: float = 0.0  # residual dropout in the trunk and the pocket encoder


# --------------------------------------------------------------------------------------
# Small building blocks
# --------------------------------------------------------------------------------------
class RBF(nn.Module):
    def __init__(self, num: int, d_max: float) -> None:
        super().__init__()
        self.register_buffer("mu", torch.linspace(0.0, d_max, num), persistent=False)
        self.coeff = -0.5 / (d_max / num) ** 2

    def forward(self, d: torch.Tensor) -> torch.Tensor:
        return torch.exp(self.coeff * (d.unsqueeze(-1) - self.mu) ** 2)


class GridRBF(nn.Module):
    """Gaussians at explicit centres, given as ``(start, stop, step)`` segments, each as wide as its step."""

    def __init__(self, segments: tuple[tuple[float, float, float], ...]) -> None:
        super().__init__()
        mu, sigma = [], []
        for start, stop, step in segments:
            n = int(round((stop - start) / step)) + 1
            mu += [start + i * step for i in range(n)]
            sigma += [step] * n
        self.num = len(mu)
        self.register_buffer("mu", torch.tensor(mu), persistent=False)
        self.register_buffer("sigma", torch.tensor(sigma), persistent=False)

    def forward(self, d: torch.Tensor) -> torch.Tensor:
        return torch.exp(-0.5 * ((d.unsqueeze(-1) - self.mu) / self.sigma) ** 2)


def envelope(d: torch.Tensor, flat: float, cutoff: float) -> torch.Tensor:
    """1 up to ``flat``, a cosine down to 0 at ``cutoff``, 0 beyond: a cutoff without a step in it."""
    u = ((d - flat) / (cutoff - flat)).clamp(0.0, 1.0)
    return 0.5 * (1 + torch.cos(math.pi * u))


class TimeEmbed(nn.Module):
    def __init__(self, dim: int, freq_dim: int = 256) -> None:
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.freq_dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
        args = 1000.0 * t[:, None].float() * freqs[None]
        return self.mlp(torch.cat([torch.cos(args), torch.sin(args)], dim=-1))


class Mlp(nn.Sequential):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__(nn.Linear(dim, hidden), nn.GELU(approximate="tanh"), nn.Linear(hidden, dim))


class Mlp2(nn.Sequential):
    def __init__(self, dim_in: int, dim_out: int) -> None:
        super().__init__(nn.Linear(dim_in, dim_out), nn.SiLU(), nn.Linear(dim_out, dim_out))


class Attention(nn.Module):
    """Multi-head attention with an additive per-head bias, via ``F.scaled_dot_product_attention``."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, 2 * dim)
        self.out = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        B, Nq, D = x.shape
        q = self.q(x).view(B, Nq, self.heads, -1).transpose(1, 2)
        k, v = self.kv(ctx).view(B, ctx.shape[1], 2, self.heads, -1).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
        return self.out(o.transpose(1, 2).reshape(B, Nq, D))


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


def head_bias(proj: nn.Linear, pair: torch.Tensor, key_pad: torch.Tensor) -> torch.Tensor:
    """[B, Q, K, P] pair features -> [B, H, Q, K] attention bias with padded keys at -inf."""
    return proj(pair).permute(0, 3, 1, 2).masked_fill(key_pad, float("-inf"))


def chirality_feature(x: torch.Tensor, nbrs: torch.Tensor, sign: torch.Tensor) -> torch.Tensor:
    """sign * normalised signed volume of each stereocentre at pose x: [B, N]. > 0 = correct."""
    b = torch.arange(x.shape[0], device=x.device)[:, None, None]
    v = x[b, nbrs] - x.unsqueeze(2)  # [B, N, 3, 3]
    vol = (v[..., 0, :] * torch.linalg.cross(v[..., 1, :], v[..., 2, :])).sum(-1)
    return sign * vol / (v.norm(dim=-1).prod(dim=-1) + 1e-6)


# --------------------------------------------------------------------------------------
# Pocket encoder (static: does not depend on t or the ligand pose)
# --------------------------------------------------------------------------------------
def residual_dropout(p: float) -> nn.Module:
    return nn.Dropout(p) if p > 0 else nn.Identity()


class EncoderBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = Attention(dim, heads)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))
        self.drop = residual_dropout(dropout)

    def forward(self, h: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        x = self.norm1(h)
        h = h + self.drop(self.attn(x, x, bias))
        return h + self.drop(self.mlp(self.norm2(h)))


class PocketEncoder(nn.Module):
    def __init__(self, cfg: ModelConfig, num_rbf: int = 16) -> None:
        super().__init__()
        self.embed = nn.ModuleList(nn.Embedding(n, cfg.dim) for n in POCKET_FEATURE_SIZES)
        self.rbf = RBF(num_rbf, cfg.cross_rbf_max)
        self.bias = nn.ModuleList(nn.Linear(num_rbf, cfg.heads) for _ in range(cfg.pocket_depth))
        self.blocks = nn.ModuleList(
            EncoderBlock(cfg.dim, cfg.heads, cfg.mlp_ratio, cfg.dropout) for _ in range(cfg.pocket_depth)
        )
        self.norm = nn.LayerNorm(cfg.dim)
        # How exposed each atom is (the lengths of its surface vectors), so a token can tell a ligand
        # atom in reach whether it sits on a wall, in a crevice or on a tip.
        self.exposure = nn.Linear(len(SURFACE_SCALES), cfg.dim) if cfg.lp_geometry != "legacy" else None

    def forward(
        self, feat: torch.Tensor, pos: torch.Tensor, mask: torch.Tensor, surface: torch.Tensor | None = None
    ) -> torch.Tensor:
        h = sum(emb(feat[..., i]) for i, emb in enumerate(self.embed))
        if self.exposure is not None:
            h = h + self.exposure(surface.norm(dim=-1))
        rbf = self.rbf(torch.cdist(pos, pos))  # [B, M, M, R]
        key_pad = ~mask[:, None, None, :]
        for blk, proj in zip(self.blocks, self.bias, strict=True):
            h = blk(h, head_bias(proj, rbf, key_pad))
        return self.norm(h)


# --------------------------------------------------------------------------------------
# Ligand trunk
# --------------------------------------------------------------------------------------
class DiTBlock(nn.Module):
    def __init__(
        self, dim: int, heads: int, mlp_ratio: float, pair_dim: int, dropout: float = 0.0, null_key: bool = False
    ) -> None:
        super().__init__()
        self.norm1, self.norm2, self.norm3 = (nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6) for _ in range(3))
        self.self_attn = Attention(dim, heads)
        self.cross_attn = Attention(dim, heads)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))
        self.ll_bias = nn.Linear(pair_dim, heads)
        self.lp_bias = nn.Linear(pair_dim, heads)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 9 * dim))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)
        self.drop = residual_dropout(dropout)
        # Per-head logit of the null key (the last context token), for when no pocket atom is in reach.
        self.null_bias = nn.Parameter(torch.zeros(heads)) if null_key else None

    def forward(
        self,
        x: torch.Tensor,  # [B, N, D] ligand tokens
        c: torch.Tensor,  # [B, D] time conditioning
        h_p: torch.Tensor,  # [B, M, D] pocket tokens, [B, M + 1, D] with the null key last
        z_ll: torch.Tensor,  # [B, N, N, P]
        z_lp: torch.Tensor,  # [B, N, M, P]
        lig_pad: torch.Tensor,  # [B, 1, 1, N] True = padding
        poc_pad: torch.Tensor,  # [B, 1, 1, M]
        reach: torch.Tensor | None = None,  # [B, 1, N, M] log of the reach envelope, -inf out of reach
    ) -> torch.Tensor:
        s1, a1, g1, s2, a2, g2, s3, a3, g3 = self.ada(c).chunk(9, dim=-1)
        h = modulate(self.norm1(x), s1, a1)
        x = x + g1.unsqueeze(1) * self.drop(self.self_attn(h, h, head_bias(self.ll_bias, z_ll, lig_pad)))
        h = modulate(self.norm2(x), s2, a2)
        bias = head_bias(self.lp_bias, z_lp, poc_pad)
        if reach is not None:
            bias = bias + reach
        if self.null_bias is not None:
            null = self.null_bias.view(1, -1, 1, 1).expand(*bias.shape[:3], 1)
            bias = torch.cat([bias, null.to(bias.dtype)], dim=-1)
        x = x + g2.unsqueeze(1) * self.drop(self.cross_attn(h, h_p, bias))
        return x + g3.unsqueeze(1) * self.drop(self.mlp(modulate(self.norm3(x), s3, a3)))


class GeometricHead(nn.Module):
    """Equivariant update  Δx_i = mean_j w_ij r_ij + mean_k w_ik r_ik  (ligand j, pocket k).

    w are invariant scalars from token and pair features; r are soft unit vectors x_i - x_j.

    With a non-legacy ``geometry`` the pocket term is local instead: only the pocket atoms in reach
    (the short envelope f) push, each along the line to it and along its surface vectors s_k,

        Σ_k f_ik (w_ik r_ik + Σ_s u_iks s_ks) / (1 + Σ_k f_ik),

    normalised by the number in reach rather than by the whole pocket, so that one clash is not
    averaged against ~240 atoms that have nothing to do with it. "short+long" adds a separate
    distance-weighted central term over the coarse envelope, normalised the same way.
    """

    def __init__(self, dim: int, pair_dim: int, hidden: int, geometry: str = "legacy") -> None:
        super().__init__()
        self.geometry = geometry
        n_lp = 1 if geometry == "legacy" else 1 + len(SURFACE_SCALES)  # w, then one u per surface vector
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        self.q_ll, self.k_ll, self.z_ll = nn.Linear(dim, hidden), nn.Linear(dim, hidden), nn.Linear(pair_dim, hidden)
        self.q_lp, self.k_lp, self.z_lp = nn.Linear(dim, hidden), nn.Linear(dim, hidden), nn.Linear(pair_dim, hidden)
        self.w_ll = nn.Sequential(nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))
        self.w_lp = nn.Sequential(nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, n_lp))
        last = [self.ada[-1], self.w_ll[-1], self.w_lp[-1]]
        if geometry == "short+long":
            self.q_far, self.k_far, self.z_far = (
                nn.Linear(dim, hidden), nn.Linear(dim, hidden), nn.Linear(pair_dim, hidden)
            )  # fmt: skip
            self.w_far = nn.Sequential(nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))
            last.append(self.w_far[-1])
        for layer in last:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    @staticmethod
    def _soft_unit(v: torch.Tensor) -> torch.Tensor:
        return v / (v.norm(dim=-1, keepdim=True) + 1.0)

    def forward(self, h, c, h_p, z_ll, z_lp, x, x_p, lig_mask, poc_mask, geo: dict | None = None) -> torch.Tensor:
        shift, scale = self.ada(c).chunk(2, dim=-1)
        h = modulate(self.norm(h), shift, scale)
        if geo is None:
            w_ll = self.w_ll(self.q_ll(h)[:, :, None] * self.k_ll(h)[:, None] + self.z_ll(z_ll)).squeeze(-1)
            w_lp = self.w_lp(self.q_lp(h)[:, :, None] * self.k_lp(h_p)[:, None] + self.z_lp(z_lp)).squeeze(-1)
            w_ll = w_ll.float() * lig_mask[:, None, :]
            w_lp = w_lp.float() * poc_mask[:, None, :]
            r_ll = self._soft_unit(x[:, :, None] - x[:, None])  # [B, N, N, 3]
            r_lp = self._soft_unit(x[:, :, None] - x_p[:, None])  # [B, N, M, 3]
            n_l = lig_mask.sum(1).clamp(min=1)[:, None, None]
            n_p = poc_mask.sum(1).clamp(min=1)[:, None, None]
            return (w_ll.unsqueeze(-1) * r_ll).sum(2) / n_l + (w_lp.unsqueeze(-1) * r_lp).sum(2) / n_p

        w_ll = self.w_ll(self.q_ll(h)[:, :, None] * self.k_ll(h)[:, None] + self.z_ll(z_ll)).squeeze(-1)
        w_ll = w_ll.float() * lig_mask[:, None, :]
        r_ll = self._soft_unit(x[:, :, None] - x[:, None])
        out = (w_ll.unsqueeze(-1) * r_ll).sum(2) / lig_mask.sum(1).clamp(min=1)[:, None, None]

        r_lp = self._soft_unit(x[:, :, None] - x_p[:, None])  # [B, N, M, 3]
        f = geo["f_short"]  # [B, N, M], 0 on padded pocket atoms
        wu = self.w_lp(self.q_lp(h)[:, :, None] * self.k_lp(h_p)[:, None] + self.z_lp(z_lp)).float()
        push = wu[..., :1] * r_lp + torch.einsum("bnms,bmsc->bnmc", wu[..., 1:], geo["surface"].float())
        out = out + (f.unsqueeze(-1) * push).sum(2) / (1 + f.sum(2, keepdim=True))
        if geo.get("f_long") is not None:
            f = geo["f_long"]
            w = self.w_far(self.q_far(h)[:, :, None] * self.k_far(h_p)[:, None] + self.z_far(z_lp)).float()
            out = out + (f.unsqueeze(-1) * w * r_lp).sum(2) / (1 + f.sum(2, keepdim=True))
        return out


# --------------------------------------------------------------------------------------
# Fragment mode: one rigid transform per fragment
# --------------------------------------------------------------------------------------
def fragment_onehot(batch: dict, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """[B, F, N], 1 where atom n belongs to fragment f (padding atoms belong to none)."""
    num = batch["frag_free"].shape[1]
    onehot = batch["frag_idx"][:, None, :] == torch.arange(num, device=batch["frag_idx"].device)[None, :, None]
    return (onehot & batch["lig_mask"][:, None, :]).to(dtype)


def _per_atom(batch: dict, per_fragment: torch.Tensor) -> torch.Tensor:
    """Broadcast a [B, F, ...] tensor to the atoms: [B, N, ...]."""
    b = torch.arange(per_fragment.shape[0], device=per_fragment.device)[:, None]
    return per_fragment[b, batch["frag_idx"]]


def assemble(batch: dict, rot: torch.Tensor, trans: torch.Tensor) -> torch.Tensor:
    """Atom coordinates [B, N, 3] of the pose with fragment f at ``(rot[f], trans[f])``.

    Atom i goes to ``R_f @ local_i + T_f``: the template fragment, rotated about its own centroid,
    with the centroid put at ``T_f``. Internal geometry is the template's whatever the transforms.
    """
    local = batch["frag_local"].to(rot.dtype)
    x = (_per_atom(batch, rot) @ local.unsqueeze(-1)).squeeze(-1) + _per_atom(batch, trans)
    return x * batch["lig_mask"].unsqueeze(-1)


def rigid_motion(
    delta: torch.Tensor, x: torch.Tensor, rot: torch.Tensor, trans: torch.Tensor, batch: dict
) -> tuple[torch.Tensor, torch.Tensor]:
    """Force and torque per fragment: the rigid motion ``(omega, v)`` closest to the displacements.

    Least squares over ``v + omega x r_i ≈ Δx_i`` (r_i relative to the fragment centroid, which is
    ``trans``) gives ``v = mean Δx_i``, the force, and ``I omega = mean r_i x Δx_i``, the torque, with
    ``I = mean(|r|² 1 - r r^T)`` the fragment's inertia. Solving with the inertia rather than taking
    the torque as it is matters: a ring's in-plane and out-of-plane moments differ by two, so a raw
    torque would turn it at different rates for the same displacements depending on the axis.

    ``INERTIA_DAMPING`` keeps the solve finite where a moment is close to zero, and how small it can
    be is set by the smallest real moment, which is not where one would guess: a bent three-atom
    fragment -- the most common size -- turns about the axis through its two outer atoms with a
    moment of only 0.09-0.18 Å² on the examples (two-atom fragments: 0.43-0.56; rings: 0.6 and up).
    Damping trades fidelity on that axis against the gain of the map, and both ends cost. At
    0.05 Å² a perfectly rigid displacement field comes back shrunk by at most 36% about the weak
    axis and by 5% in the median (0.1: 53% / 9%). At 0.02 (18% / 2%) the gain is high enough that
    one of five single-complex overfits stalled at 2.1 Å, where 0.05 and 0.1 all reached 0.3-0.8 Å.

    The gauge is removed explicitly. A collinear fragment's torque has no component along its own
    axis in exact arithmetic, and the target never asks for one (it is pinned to the nearest member
    of the gauge circle, whose relative rotation is perpendicular to the axis); projecting it out
    keeps a nearly collinear fragment from amplifying rounding through its tiny axial moment. A
    single atom has no rotation at all.
    """
    onehot = fragment_onehot(batch, delta.dtype)
    count = onehot.sum(-1).clamp(min=1)[..., None]  # [B, F, 1]
    force = onehot @ delta / count
    r = x - _per_atom(batch, trans)
    torque = onehot @ torch.linalg.cross(r, delta) / count
    eye = torch.eye(3, dtype=x.dtype, device=x.device)
    outer = (r * r).sum(-1)[..., None, None] * eye - r.unsqueeze(-1) * r.unsqueeze(-2)  # [B, N, 3, 3]
    inertia = torch.einsum("bfn,bnij->bfij", onehot, outer) / count[..., None]
    omega = torch.linalg.solve(inertia + INERTIA_DAMPING * eye, torque.unsqueeze(-1)).squeeze(-1)

    kind = batch["frag_free"]
    axis = (rot @ batch["frag_axis"].to(rot.dtype).unsqueeze(-1)).squeeze(-1)  # the free axis, world frame
    omega = torch.where((kind == GAUGE_AXIS)[..., None], omega - (omega * axis).sum(-1, keepdim=True) * axis, omega)
    omega = torch.where((kind == GAUGE_FULL)[..., None], torch.zeros_like(omega), omega)
    return omega, force


class PocketDiT(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        if cfg.lp_geometry not in LP_GEOMETRIES:
            raise ValueError(f"lp_geometry must be one of {LP_GEOMETRIES}, got {cfg.lp_geometry!r}")
        local = cfg.lp_geometry != "legacy"
        self.cfg = cfg
        self.pocket_encoder = PocketEncoder(cfg)
        self.lig_embed = nn.ModuleList(nn.Embedding(n, cfg.dim) for n in LIG_FEATURE_SIZES)
        self.chiral_embed = nn.Sequential(nn.Linear(1, cfg.dim), nn.SiLU(), nn.Linear(cfg.dim, cfg.dim))
        self.time_embed = TimeEmbed(cfg.dim)
        # pair features
        self.ll_rbf = RBF(cfg.num_rbf, cfg.lig_rbf_max)
        self.lp_rbf = None if local else RBF(cfg.num_rbf, cfg.cross_rbf_max)
        self.ll_dist = Mlp2(cfg.num_rbf, cfg.pair_dim)
        self.lp_dist = None if local else Mlp2(cfg.num_rbf, cfg.pair_dim)
        self.bond_embed = nn.Embedding(NUM_BOND_TYPES, cfg.pair_dim)
        self.spd_embed = nn.Embedding(NUM_SPD, cfg.pair_dim)
        self.blocks = nn.ModuleList(
            DiTBlock(cfg.dim, cfg.heads, cfg.mlp_ratio, cfg.pair_dim, cfg.dropout, null_key=local)
            for _ in range(cfg.depth)
        )
        self.head = GeometricHead(cfg.dim, cfg.pair_dim, cfg.head_hidden, cfg.lp_geometry)
        # Everything below is created only when used, so a legacy model has the original parameters
        # in the original order (same initialisation under a seed, old checkpoints load strictly).
        if local:
            self.short_rbf, self.vdw_rbf = GridRBF(SHORT_GRID), GridRBF(VDW_GRID)
            self.short_dist = Mlp2(self.short_rbf.num + self.vdw_rbf.num + len(SURFACE_SCALES), cfg.pair_dim)
            self.register_buffer("vdw", torch.tensor(VDW_RADII), persistent=False)
            self.null_token = nn.Parameter(torch.zeros(cfg.dim))
        if cfg.lp_geometry == "short+long":
            self.long_rbf = GridRBF(((0.0, cfg.lp_long_cutoff, LONG_STEP),))
            self.long_dist = Mlp2(self.long_rbf.num, cfg.pair_dim)
        if cfg.pair_film:
            self.film_ll, self.film_lp = nn.Linear(cfg.dim, 2 * cfg.pair_dim), nn.Linear(cfg.dim, 2 * cfg.pair_dim)
            for layer in (self.film_ll, self.film_lp):  # zero: starts as the unconditioned model
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)

    def encode_pocket(self, batch: dict) -> torch.Tensor:
        surface = batch.get("poc_surface")
        if self.cfg.lp_geometry != "legacy" and surface is None:
            raise KeyError("lp_geometry != 'legacy' needs batch['poc_surface'] (made by data.crop_pocket)")
        return self.pocket_encoder(batch["poc_feat"], batch["poc_pos"], batch["poc_mask"], surface)

    def forward(self, batch: dict, x_t: torch.Tensor, t: torch.Tensor, h_p: torch.Tensor | None = None) -> torch.Tensor:
        """Predict the clean ligand pose x̂_1 [B, N, 3] (Å) from the noisy pose x_t at time t [B]."""
        return (x_t + self.displacement(batch, x_t, t, h_p)) * batch["lig_mask"].unsqueeze(-1)

    def forward_fragments(
        self, batch: dict, rot: torch.Tensor, trans: torch.Tensor, t: torch.Tensor, h_p: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict the clean transform of every fragment from the current ones at time t [B].

        ``rot`` [B, F, 3, 3] and ``trans`` [B, F, 3] (Å) place each fragment's template, rotated about
        its centroid and with the centroid put at ``trans``. Returns ``(R̂_1, T̂_1)`` in the same form.
        The trunk and head are the all-atom ones, run on the assembled pose; only the read-out of
        their per-atom displacements differs (``rigid_motion``). Zero-initialised, it returns its
        input, like ``forward``.
        """
        x_t = assemble(batch, rot, trans)
        delta = self.displacement(batch, x_t, t, h_p)
        with torch.autocast(device_type=x_t.device.type, enabled=False):
            rot, trans = rot.float(), trans.float()
            omega, force = rigid_motion(delta.float(), x_t.float(), rot, trans, batch)
            return so3.exp(omega) @ rot, trans + force

    def lp_pair_features(self, batch: dict, x_t: torch.Tensor) -> tuple[torch.Tensor, dict, torch.Tensor]:
        """Ligand-pocket pair features of the local geometries, their envelopes, and the attention reach.

        Returns ``z_lp`` [B, N, M, P], the head's ``geo`` (envelopes on [B, N, M], 0 on padding, and
        the surface vectors) and ``reach`` [B, 1, N, M], the log of the outermost envelope: an additive
        attention mask that is 0 inside, tapers with the envelope, and is -inf out of reach.
        """
        cfg, x_p, keep = self.cfg, batch["poc_pos"], batch["poc_mask"][:, None, :].float()
        rel = x_t[:, :, None] - x_p[:, None]  # [B, N, M, 3], from the pocket atom to the ligand atom
        d = rel.norm(dim=-1)
        f_short = envelope(d, cfg.lp_short_flat, cfg.lp_short_cutoff) * keep
        r_vdw = self.vdw[batch["lig_feat"][..., 0]][:, :, None] + self.vdw[batch["poc_feat"][..., 0]][:, None, :]
        # > 0 when the ligand atom is on the open side of the pocket atom, < 0 when it is in the protein.
        facing = torch.einsum("bnmc,bmsc->bnms", rel / d.clamp(min=1e-6)[..., None], batch["poc_surface"].float())
        z = self.short_dist(torch.cat([self.short_rbf(d), self.vdw_rbf(d / r_vdw), facing], dim=-1))
        z_lp = f_short.unsqueeze(-1).to(z.dtype) * z
        geo = {"f_short": f_short, "f_long": None, "surface": batch["poc_surface"]}
        outer = f_short
        if cfg.lp_geometry == "short+long":
            f_long = envelope(d, cfg.lp_long_flat, cfg.lp_long_cutoff) * keep
            z = self.long_dist(self.long_rbf(d))
            z_lp = z_lp + f_long.unsqueeze(-1).to(z.dtype) * z
            geo["f_long"] = outer = f_long
        reach = torch.where(outer > 0, outer.clamp(min=1e-30).log(), torch.full_like(outer, float("-inf")))
        return z_lp, geo, reach[:, None]

    def displacement(
        self, batch: dict, x_t: torch.Tensor, t: torch.Tensor, h_p: torch.Tensor | None = None
    ) -> torch.Tensor:
        """The head's per-atom equivariant displacement Δx [B, N, 3] at pose x_t and time t [B]."""
        if h_p is None:
            h_p = self.encode_pocket(batch)
        lig_mask, poc_mask, x_p = batch["lig_mask"], batch["poc_mask"], batch["poc_pos"]

        h = sum(emb(batch["lig_feat"][..., i]) for i, emb in enumerate(self.lig_embed))
        chi = chirality_feature(x_t, batch["chiral_nbrs"], batch["chiral_sign"])
        h = h + self.chiral_embed(chi.unsqueeze(-1))
        c = self.time_embed(t)

        z_ll = self.ll_dist(self.ll_rbf(torch.cdist(x_t, x_t)))
        z_ll = z_ll + self.bond_embed(batch["lig_bond"]) + self.spd_embed(batch["lig_spd"])
        if self.cfg.lp_geometry == "legacy":
            z_lp = self.lp_dist(self.lp_rbf(torch.cdist(x_t, x_p)))
            geo, reach, ctx = None, None, h_p
        else:
            z_lp, geo, reach = self.lp_pair_features(batch, x_t)
            ctx = torch.cat([h_p, self.null_token.to(h_p.dtype).expand(h_p.shape[0], 1, -1)], dim=1)
        if self.cfg.pair_film:
            # The same distance means something else at every t (in x_t a true 3-4 Å contact reads as
            # 8.6 Å at t = 0 and 3.8 Å at t = 0.9), so let t rescale what the pair features say.
            gain, shift = self.film_ll(c)[:, None, None].chunk(2, dim=-1)
            z_ll = z_ll * (1 + gain) + shift
            gain, shift = self.film_lp(c)[:, None, None].chunk(2, dim=-1)
            z_lp = z_lp * (1 + gain) + shift

        lig_pad, poc_pad = ~lig_mask[:, None, None, :], ~poc_mask[:, None, None, :]
        for blk in self.blocks:
            h = blk(h, c, ctx, z_ll, z_lp, lig_pad, poc_pad, reach)

        return self.head(h, c, h_p, z_ll, z_lp, x_t, x_p, lig_mask, poc_mask, geo)
