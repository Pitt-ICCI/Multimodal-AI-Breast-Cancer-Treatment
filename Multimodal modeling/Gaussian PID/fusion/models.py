"""Fusion models compared in the paper.

All models share one encoder. The embeddings of the four DCE-MRI phases and the four kinetic
maps are projected to 64 dimensions and averaged into one MRI vector, and the mammography
embedding is projected to 64 dimensions. The models differ only in how the two vectors are fused.

MRI input order: pre, post1, post2, post3 (phases), then PE, TTP, WIS, WOS (kinetic maps).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder(nn.Module):
    def __init__(self, mri_dim=4096, mammo_dim=4096, dim=64):
        super().__init__()
        self.phase_proj = nn.Sequential(nn.Linear(mri_dim, dim), nn.LayerNorm(dim))
        self.kinetic_proj = nn.Sequential(nn.Linear(mri_dim, dim), nn.LayerNorm(dim))
        self.mammo_proj = nn.Sequential(nn.Linear(mammo_dim, dim), nn.LayerNorm(dim))
        self.phase_emb = nn.Embedding(4, dim)
        self.kinetic_emb = nn.Embedding(4, dim)

    def forward(self, mri, mammo):
        """mri [B, 8, mri_dim], mammo [B, mammo_dim] -> MRI tokens [B, 8, dim], x_mri [B, dim], x_mammo [B, dim]."""
        phases = self.phase_proj(mri[:, :4]) + self.phase_emb.weight
        kinetics = self.kinetic_proj(mri[:, 4:]) + self.kinetic_emb.weight
        tokens = torch.cat([phases, kinetics], dim=1)
        x_mri = (phases.mean(dim=1) + kinetics.mean(dim=1)) / 2
        x_mammo = self.mammo_proj(mammo)
        return tokens, x_mri, x_mammo


def classifier(in_dim, hidden=64, dropout=0.4):
    return nn.Sequential(
        nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
        nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Dropout(dropout),
        nn.Linear(hidden // 2, 1),
    )


# ── Fusion operators: (MRI tokens, x_mri, x_mammo) -> fused vector ───────────

class Concat(nn.Module):
    """Balanced concatenation: [x_mri; x_mammo]."""
    def __init__(self, dim):
        super().__init__()
        self.out_dim = 2 * dim

    def forward(self, tokens, x_mri, x_mammo):
        return torch.cat([x_mri, x_mammo], dim=-1)


class ScalarWeighting(nn.Module):
    """Learned modality weights: [a * x_mri; b * x_mammo]."""
    def __init__(self, dim):
        super().__init__()
        self.out_dim = 2 * dim
        self.a = nn.Parameter(torch.ones(1))
        self.b = nn.Parameter(torch.ones(1))

    def forward(self, tokens, x_mri, x_mammo):
        return torch.cat([self.a * x_mri, self.b * x_mammo], dim=-1)


class LowRankBilinear(nn.Module):
    """Low-rank bilinear pooling (MLB): [x_mri; x_mammo; tanh(U x_mri) * tanh(V x_mammo)]."""
    def __init__(self, dim, rank=8):
        super().__init__()
        self.out_dim = 2 * dim + rank
        self.U = nn.Linear(dim, rank, bias=False)
        self.V = nn.Linear(dim, rank, bias=False)
        self.dropout = nn.Dropout(0.3)

    def forward(self, tokens, x_mri, x_mammo):
        interaction = self.dropout(torch.tanh(self.U(x_mri)) * torch.tanh(self.V(x_mammo)))
        return torch.cat([x_mri, x_mammo, interaction], dim=-1)


class SqueezeExcitation(nn.Module):
    """Squeeze-and-excitation gating of the concatenated vector."""
    def __init__(self, dim, reduction=16):
        super().__init__()
        self.out_dim = 2 * dim
        self.gate = nn.Sequential(
            nn.Linear(2 * dim, 2 * dim // reduction), nn.ReLU(),
            nn.Linear(2 * dim // reduction, 2 * dim), nn.Sigmoid(),
        )

    def forward(self, tokens, x_mri, x_mammo):
        c = torch.cat([x_mri, x_mammo], dim=-1)
        return self.gate(c) * c


class FiLM(nn.Module):
    """MRI-conditioned scale and shift of the mammography vector: [x_mri; g * x_mammo + b]."""
    def __init__(self, dim):
        super().__init__()
        self.out_dim = 2 * dim
        self.scale = nn.Linear(dim, dim)
        self.shift = nn.Linear(dim, dim)
        nn.init.zeros_(self.scale.weight)
        nn.init.ones_(self.scale.bias)
        nn.init.zeros_(self.shift.weight)
        nn.init.zeros_(self.shift.bias)

    def forward(self, tokens, x_mri, x_mammo):
        return torch.cat([x_mri, self.scale(x_mri) * x_mammo + self.shift(x_mri)], dim=-1)


class CrossAttention(nn.Module):
    """Mammography queries the eight MRI tokens (full concatenation):
    [attended MRI; x_mri; x_mammo]."""
    def __init__(self, dim):
        super().__init__()
        self.out_dim = 3 * dim
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim)
        self.log_temperature = nn.Parameter(torch.zeros(1))
        for layer in (self.q, self.k, self.v):
            nn.init.xavier_uniform_(layer.weight)

    def attention(self, tokens, x_mammo):
        q = self.q(x_mammo).unsqueeze(1)                                   # [B, 1, dim]
        scale = q.shape[-1] ** -0.5 / torch.exp(self.log_temperature)
        return F.softmax(q @ self.k(tokens).transpose(1, 2) * scale, dim=-1)  # [B, 1, 8]

    def forward(self, tokens, x_mri, x_mammo):
        attended = (self.attention(tokens, x_mammo) @ self.v(tokens)).squeeze(1)
        return torch.cat([attended, x_mri, x_mammo], dim=-1)


FUSIONS = {
    "concat": Concat,
    "scalar": ScalarWeighting,
    "mlb": LowRankBilinear,
    "se": SqueezeExcitation,
    "film": FiLM,
    "cross_attention": CrossAttention,
}


class FusionModel(nn.Module):
    def __init__(self, fusion="concat", dim=64, hidden=64, dropout=0.4):
        super().__init__()
        self.encoder = Encoder(dim=dim)
        self.fusion = FUSIONS[fusion](dim)
        self.classifier = classifier(self.fusion.out_dim, hidden, dropout)

    def forward(self, mri, mammo):
        return self.classifier(self.fusion(*self.encoder(mri, mammo))).squeeze(-1)


# ── PID-inspired model ───────────────────────────────────────────────────────

class SharedUnique(nn.Module):
    """Splits one modality vector into a shared and a modality-specific (unique) component."""
    def __init__(self, in_dim, out_dim, dropout):
        super().__init__()
        def branch():
            return nn.Sequential(nn.Linear(in_dim, out_dim), nn.LayerNorm(out_dim),
                                 nn.GELU(), nn.Dropout(dropout))
        self.shared = branch()
        self.unique = branch()

    def forward(self, x):
        return self.shared(x), self.unique(x)


class PIDFusionModel(nn.Module):
    """Shared and modality-specific latent pathways: [s_mri; s_mammo; u_mri; u_mammo] -> classifier."""
    def __init__(self, dim=64, latent_dim=32, hidden=32, dropout=0.4):
        super().__init__()
        self.encoder = Encoder(dim=dim)
        self.mri_split = SharedUnique(dim, latent_dim, dropout)
        self.mammo_split = SharedUnique(dim, latent_dim, dropout)
        self.classifier = classifier(4 * latent_dim, hidden, dropout)

    def forward(self, mri, mammo):
        _, x_mri, x_mammo = self.encoder(mri, mammo)
        s_mri, u_mri = self.mri_split(x_mri)
        s_mammo, u_mammo = self.mammo_split(x_mammo)
        logits = self.classifier(torch.cat([s_mri, s_mammo, u_mri, u_mammo], dim=-1)).squeeze(-1)
        return logits, (s_mri, s_mammo, u_mri, u_mammo)
