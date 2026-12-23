"""Building blocks and the isotropic looped denoisers.

Both families share one single-stage layout, so the only difference is the block:

    latent (B, 4, 32, 32) -> 2x2 patch embedding -> `depth` distinct blocks applied `loops` times on a 16x16 grid
                          -> adaptive final layer -> velocity (B, 4, 32, 32)

    kind "T"  transformer block with adaLN-Zero conditioning, fixed 2D sine-cosine positions
    kind "C"  ConvNeXt V2 block made conditional: 7x7 depthwise convolution -> LayerNorm with shift and scale from the
              conditioning vector -> linear x4 -> GELU -> GRN -> linear -> zero-initialised gate -> residual.
              No positional embedding.

The patch embedding, the timestep / class embedders and the final layer are never shared. The pass index enters through
a learned embedding (zero-initialised, one row per pass) that is added to the conditioning vector.

Origins. CBlock and GRN are derived from the ConvNeXt V2 code (MIT licence, Copyright (c) Meta Platforms, Inc. and
affiliates; see LICENSE), with adaptive normalisation and a gate added; the reshape that turns patches into an image is
that of the same code. The timestep features follow timestep_embedding of openai/guided-diffusion (MIT licence,
Copyright (c) 2021 OpenAI). TBlock and the fixed positions re-implement the design of DiT (Peebles and Xie, 2023) and
SiT (Ma et al., 2024); no source file of those projects is included.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------------------------------------------------
class TimestepEmbedder(nn.Module):
    """Cosine and sine features of 1000 t, then a two-layer MLP. t is in [0, 1]."""

    def __init__(self, hidden, freq_dim=256):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(nn.Linear(freq_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden))

    def forward(self, t):
        half = self.freq_dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
        args = (t * 1000.0)[:, None].float() * freqs[None]
        return self.mlp(torch.cat([torch.cos(args), torch.sin(args)], dim=-1))


def sincos_positions(dim, grid):
    """Fixed 2D sine-cosine positions, (grid * grid, dim), row-major: the first half of the channels encodes the row,
    the second half the column, each as sines then cosines at dim / 4 geometrically spaced frequencies."""
    assert dim % 4 == 0
    omega = 1.0 / 10000 ** (np.arange(dim // 4, dtype=np.float64) / (dim // 4))

    def encode(coord):
        angle = np.outer(coord, omega)
        return np.concatenate([np.sin(angle), np.cos(angle)], axis=1)

    rows, cols = np.divmod(np.arange(grid * grid), grid)
    return torch.from_numpy(np.concatenate([encode(rows), encode(cols)], axis=1)).float()


# ---------------------------------------------------------------------------------------------------------------------
# Blocks
# ---------------------------------------------------------------------------------------------------------------------
class TBlock(nn.Module):
    """Transformer block with adaLN-Zero. x: (B, N, D) tokens; c: conditioning after SiLU, (B, D)."""

    def __init__(self, dim, heads, mlp_ratio=4.0):
        super().__init__()
        assert dim % heads == 0
        self.heads = heads
        hidden = int(dim * mlp_ratio)
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)
        self.ada = nn.Linear(dim, 6 * dim)
        self.q_norm = self.k_norm = None

    def enable_qk_norm(self):
        """RMSNorm with a learned scale on the queries and keys of every head."""
        head_dim = self.qkv.in_features // self.heads
        self.q_norm = nn.RMSNorm(head_dim, eps=1e-6)
        self.k_norm = nn.RMSNorm(head_dim, eps=1e-6)

    def forward(self, x, c):
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada(c).unsqueeze(1).chunk(6, dim=-1)
        B, N, D = x.shape
        h = self.norm1(x) * (1 + scale1) + shift1
        q, k, v = self.qkv(h).view(B, N, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        if self.q_norm is not None:
            q, k = self.q_norm(q).to(v.dtype), self.k_norm(k).to(v.dtype)
        h = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, D)
        x = x + gate1 * self.proj(h)
        h = self.norm2(x) * (1 + scale2) + shift2
        return x + gate2 * self.fc2(F.gelu(self.fc1(h), approximate="tanh"))


class GRN(nn.Module):
    """Global Response Normalization of ConvNeXt V2, channels last (B, H, W, C). The spatial norm is computed in fp32."""

    def __init__(self, dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, 1, dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, 1, dim))

    def forward(self, x):
        gx = torch.linalg.vector_norm(x, ord=2, dim=(1, 2), keepdim=True, dtype=torch.float32)
        nx = (gx / (gx.mean(dim=-1, keepdim=True) + 1e-6)).to(x.dtype)
        return torch.addcmul(x + self.beta.to(x.dtype), self.gamma.to(x.dtype), x * nx)


class CBlock(nn.Module):
    """ConvNeXt V2 block with adaptive LayerNorm and a zero-initialised gate.
    x: (B, D, H, W) in channels_last memory format; c: conditioning after SiLU, (B, D)."""

    def __init__(self, dim, mlp_ratio=4.0, kernel=7):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.dwconv = nn.Conv2d(dim, dim, kernel, padding=kernel // 2, groups=dim)
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, hidden)
        self.grn = GRN(hidden)
        self.pwconv2 = nn.Linear(hidden, dim)
        self.ada = nn.Linear(dim, 3 * dim)

    def forward(self, x, c):
        shift, scale, gate = self.ada(c)[:, None, None, :].chunk(3, dim=-1)
        h = self.dwconv(x).permute(0, 2, 3, 1)  # channels last
        h = self.norm(h) * (1 + scale) + shift
        h = self.pwconv2(self.grn(F.gelu(self.pwconv1(h))))
        return x + (gate * h).permute(0, 3, 1, 2)


# ---------------------------------------------------------------------------------------------------------------------
# Isotropic denoiser
# ---------------------------------------------------------------------------------------------------------------------
class LoopedDenoiser(nn.Module):
    """`depth` distinct blocks applied `loops` times at one resolution and one width."""

    exit_weight = 0.0  # the exit loss exists for the hourglass ConvNeXt only

    def __init__(self, kind, dim, depth, loops=1, heads=None, in_ch=4, input_size=32, patch=2, num_classes=1000):
        super().__init__()
        assert kind in ("T", "C")
        self.kind, self.dim, self.depth, self.loops = kind, dim, depth, loops
        self.channels_last = kind == "C"  # memory format for train.py and sample.py
        self.in_ch, self.input_size, self.patch, self.num_classes = in_ch, input_size, patch, num_classes
        self.grid = input_size // patch

        self.x_embed = nn.Conv2d(in_ch, dim, patch, stride=patch)
        if kind == "T":
            self.register_buffer("pos_embed", sincos_positions(dim, self.grid).unsqueeze(0), persistent=False)
        self.t_embed = TimestepEmbedder(dim)
        self.y_embed = nn.Embedding(num_classes + 1, dim)  # index num_classes: "no class", used for guidance
        self.loop_embed = nn.Parameter(torch.zeros(loops, dim))
        self.blocks = nn.ModuleList([TBlock(dim, heads) if kind == "T" else CBlock(dim) for _ in range(depth)])
        self.final_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.final_ada = nn.Linear(dim, 2 * dim)
        self.final_linear = nn.Linear(dim, patch * patch * in_ch)
        self.initialize_weights()

    def initialize_weights(self):
        """Xavier for linear layers, small normals for the embedders, zeros for every gate and for the output layer.
        A new model therefore predicts exactly zero."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        w = self.x_embed.weight.data
        nn.init.xavier_uniform_(w.view(w.shape[0], -1))
        nn.init.zeros_(self.x_embed.bias)
        nn.init.normal_(self.y_embed.weight, std=0.02)
        nn.init.normal_(self.t_embed.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embed.mlp[2].weight, std=0.02)
        for b in self.blocks:
            nn.init.zeros_(b.ada.weight)
            nn.init.zeros_(b.ada.bias)
            if self.kind == "C":
                nn.init.trunc_normal_(b.dwconv.weight, std=0.02)
                nn.init.zeros_(b.dwconv.bias)
        for m in (self.final_ada, self.final_linear):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def readout(self, h, c):
        if self.kind == "C":
            h = h.permute(0, 2, 3, 1).reshape(h.shape[0], -1, self.dim)
        shift, scale = self.final_ada(F.silu(c)).unsqueeze(1).chunk(2, dim=-1)
        h = self.final_linear(self.final_norm(h) * (1 + scale) + shift)
        B, p, ch, g = h.shape[0], self.patch, self.in_ch, self.grid
        return torch.einsum("nhwpqc->nchpwq", h.reshape(B, g, g, p, p, ch)).reshape(B, ch, g * p, g * p)

    def forward(self, x, t, y, loops=None):
        """x: (B, 4, 32, 32) noisy latent; t: (B,) in [0, 1], 1 = noise; y: (B,) class ids, num_classes = no class.
        loops: number of passes, default as trained. Passes beyond the trained number reuse the last pass embedding."""
        c = self.t_embed(t) + self.y_embed(y)
        h = self.x_embed(x)
        if self.kind == "T":
            h = h.flatten(2).transpose(1, 2) + self.pos_embed
        else:
            h = h.contiguous(memory_format=torch.channels_last)
        for i in range(loops or self.loops):
            cond = F.silu(c + self.loop_embed[min(i, self.loops - 1)])
            for block in self.blocks:
                h = block(h, cond)
        return self.readout(h, c)
