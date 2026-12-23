"""Hourglass (U-shaped) looped denoisers.

    latent (B, 4, 32, 32) -> stem -> 2 blocks at 32x32 -> down -> 2 blocks at 16x16 -> down
                          -> middle stage at 8x8: `depth` distinct blocks applied `loops` times (the loop)
                          -> up, merge skip -> 2 blocks at 16x16 -> up, merge skip -> 2 blocks at 32x32
                          -> adaptive final layer -> velocity (B, 4, 32, 32)

The widths are dim, 2 dim and 4 dim, so the looped middle stage holds most of the parameters. The eight outer blocks
are ordinary blocks that run once. Every block sees the timestep, the class and, in the middle stage, the pass index
through one conditioning vector.

kind "C"  ConvNeXt V2 blocks. Each middle block also has the per-pass state of the paper, a small vector (`state_dim`)
          that it keeps between its passes: after a pass it stores a gated summary of the pooled feature map, and in the
          next pass that vector scales and shifts the input of the block's non-linearity. The vector starts empty at
          every network call.
kind "T"  the same layout with transformer blocks: 1x1 stem, fixed 2D sine-cosine positions added on entering every
          stage, optional normalisation of queries and keys, no state between passes.

Exit loss (kind "C"): forward(..., exit_pass=k) also decodes the middle feature map after pass k, with the same skips,
decoder and final layer. This adds no parameters. See exit_loss.py.

Origins. StateCBlock and Down are derived from the ConvNeXt V2 code (MIT licence, Copyright (c) Meta Platforms, Inc. and
affiliates; see LICENSE); the other blocks come from models.py.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from looped_gen.models import CBlock, TBlock, TimestepEmbedder, sincos_positions

# The constructors below create the conditioning layer of the parent block and then replace it by one of the right input
# width. The discarded layer is deliberate: it keeps the random stream, and so the initial weights of a seed, equal to
# those of the paper's training runs.


class StageCBlock(CBlock):
    """CBlock whose conditioning vector has its own width `cdim`."""

    def __init__(self, dim, cdim):
        super().__init__(dim)
        self.ada = nn.Linear(cdim, 3 * dim)


class StageTBlock(TBlock):
    """TBlock whose conditioning vector has its own width `cdim`."""

    def __init__(self, dim, cdim, heads):
        super().__init__(dim, heads)
        self.ada = nn.Linear(cdim, 6 * dim)


class StateCBlock(StageCBlock):
    """StageCBlock with a per-image vector z (B, state_dim) handed from one pass to the next."""

    def __init__(self, dim, cdim, state_dim, mlp_ratio=4.0):
        super().__init__(dim, cdim)
        self.z_norm = nn.LayerNorm(dim, eps=1e-6)
        self.z_in = nn.Linear(dim, state_dim)
        self.z_gate = nn.Linear(state_dim, state_dim)
        self.z_mod = nn.Linear(state_dim, 2 * int(dim * mlp_ratio))

    def init_state_layers(self):
        nn.init.zeros_(self.z_mod.weight)          # no influence at the start of training
        nn.init.constant_(self.z_gate.bias, 1.0)   # starts by mostly keeping the old vector

    def forward(self, x, c, z=None):
        """Returns (x, new z). z is None in the first pass."""
        shift, scale, gate = self.ada(c)[:, None, None, :].chunk(3, dim=-1)
        h = self.dwconv(x).permute(0, 2, 3, 1)
        h = self.norm(h) * (1 + scale) + shift
        u = self.pwconv1(h)
        if z is not None:
            z_scale, z_shift = self.z_mod(z)[:, None, None, :].chunk(2, dim=-1)
            u = u * (1 + z_scale) + z_shift
        x = x + (gate * self.pwconv2(self.grn(F.gelu(u)))).permute(0, 3, 1, 2)
        v = self.z_in(self.z_norm(x.mean(dim=(2, 3))))
        a = torch.sigmoid(self.z_gate(v))
        return x, v if z is None else a * z + (1 - a) * v


class Stage(nn.Module):
    """`depth` distinct blocks applied `loops` times at one resolution. x: (B, D, H, W), channels_last."""

    def __init__(self, kind, dim, cdim, depth, loops, grid, heads=None, state_dim=0):
        super().__init__()
        self.kind, self.loops, self.state_dim = kind, loops, state_dim
        if kind == "T":
            self.blocks = nn.ModuleList([StageTBlock(dim, cdim, heads) for _ in range(depth)])
            pos = sincos_positions(dim, grid).t().reshape(1, dim, grid, grid).contiguous()
            self.register_buffer("pos_embed", pos, persistent=False)
        elif state_dim:
            self.blocks = nn.ModuleList([StateCBlock(dim, cdim, state_dim) for _ in range(depth)])
        else:
            self.blocks = nn.ModuleList([StageCBlock(dim, cdim) for _ in range(depth)])
        self.loop_embed = nn.Parameter(torch.zeros(loops, cdim)) if loops > 1 else None

    def forward(self, h, c, loops=None, exit_pass=None):
        """Returns the final feature map, or (final map, map after pass `exit_pass`) when exit_pass is given."""
        B, D, H, W = h.shape
        if self.kind == "T":
            h = h + self.pos_embed.to(h.dtype)
        z = [None] * len(self.blocks)
        h_exit = None
        for i in range(loops or self.loops):
            # passes beyond the trained number reuse the last pass embedding
            cond = F.silu(c if self.loop_embed is None else c + self.loop_embed[min(i, self.loops - 1)])
            for j, block in enumerate(self.blocks):
                if self.kind == "T":
                    h = block(h.flatten(2).transpose(1, 2), cond).transpose(1, 2).reshape(B, D, H, W)
                    h = h.contiguous(memory_format=torch.channels_last)
                elif self.state_dim:
                    h, z[j] = block(h, cond, z[j])
                else:
                    h = block(h, cond)
            if i + 1 == exit_pass:
                h_exit = h
        return h if exit_pass is None else (h, h_exit)


class Down(nn.Module):
    """LayerNorm, then a 2x2 convolution with stride 2 (the ConvNeXt downsampling layer)."""

    def __init__(self, din, dout):
        super().__init__()
        self.norm = nn.LayerNorm(din, eps=1e-6)
        self.conv = nn.Conv2d(din, dout, 2, stride=2)

    def forward(self, x):
        return self.conv(self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2))


class Up(nn.Module):
    """2x upsampling (1x1 convolution and pixel shuffle); the encoder skip is concatenated and merged by a 1x1 convolution."""

    def __init__(self, din, dout):
        super().__init__()
        self.expand = nn.Conv2d(din, 4 * dout, 1)
        self.merge = nn.Conv2d(2 * dout, dout, 1)

    def forward(self, x, skip):
        return self.merge(torch.cat([F.pixel_shuffle(self.expand(x), 2), skip], dim=1))


class HourglassDenoiser(nn.Module):
    """enc: blocks per outer stage, highest resolution first; the decoder mirrors it. depth x loops: the middle stage.
    head_mults (kind "T"): attention heads of each resolution. exit_weight: weight of the exit loss in training."""

    channels_last = True  # memory format for train.py and sample.py, for both kinds: the feature maps are 2D throughout

    def __init__(self, kind, dim, depth, loops, enc=(2, 2), state_dim=0, head_mults=None, qk_norm=False,
                 exit_weight=0.0, in_ch=4, input_size=32, num_classes=1000):
        super().__init__()
        assert kind in ("T", "C") and not (kind == "T" and (state_dim or exit_weight))
        assert not exit_weight or loops > 1
        n = len(enc)
        widths = [dim * 2 ** i for i in range(n + 1)]
        cdim = widths[-1]
        heads = head_mults or [None] * (n + 1)
        self.kind, self.depth, self.loops, self.exit_weight = kind, depth, loops, float(exit_weight)
        self.in_ch, self.input_size, self.num_classes = in_ch, input_size, num_classes

        self.stem = nn.Conv2d(in_ch, dim, 3, padding=1) if kind == "C" else nn.Conv2d(in_ch, dim, 1)
        self.t_embed = TimestepEmbedder(cdim)
        self.y_embed = nn.Embedding(num_classes + 1, cdim)  # index num_classes: "no class", used for guidance

        def outer(i):
            return Stage(kind, widths[i], cdim, enc[i], 1, input_size >> i, heads[i])

        self.enc = nn.ModuleList([outer(i) for i in range(n)])
        self.down = nn.ModuleList([Down(widths[i], widths[i + 1]) for i in range(n)])
        self.mid = Stage(kind, widths[-1], cdim, depth, loops, input_size >> n, heads[-1], state_dim)
        self.up = nn.ModuleList([Up(widths[i + 1], widths[i]) for i in reversed(range(n))])
        self.dec = nn.ModuleList([outer(i) for i in reversed(range(n))])
        self.final_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.final_ada = nn.Linear(cdim, 2 * dim)
        self.final_linear = nn.Linear(dim, in_ch)
        self.initialize_weights()
        if qk_norm:
            for m in self.modules():
                if isinstance(m, TBlock):
                    m.enable_qk_norm()

    @property
    def blocks(self):
        """Every block of the network, in the order encoder, middle, decoder."""
        return [b for stage in (*self.enc, self.mid, *self.dec) for b in stage.blocks]

    def initialize_weights(self):
        """Xavier for linear and point-wise layers, small normals for the embedders, zeros for every gate and for the
        output layer. A new model therefore predicts exactly zero."""
        def basic(m):
            if isinstance(m, nn.Linear) or (isinstance(m, nn.Conv2d) and m.groups == 1):
                nn.init.xavier_uniform_(m.weight.view(m.weight.shape[0], -1))
                nn.init.zeros_(m.bias)
        self.apply(basic)
        nn.init.normal_(self.y_embed.weight, std=0.02)
        nn.init.normal_(self.t_embed.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embed.mlp[2].weight, std=0.02)
        for b in self.blocks:
            nn.init.zeros_(b.ada.weight)
            nn.init.zeros_(b.ada.bias)
            if isinstance(b, CBlock):
                nn.init.trunc_normal_(b.dwconv.weight, std=0.02)
                nn.init.zeros_(b.dwconv.bias)
            if isinstance(b, StateCBlock):
                b.init_state_layers()
        for m in (self.final_ada, self.final_linear):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def decode(self, h, skips, c):
        for up, stage, skip in zip(self.up, self.dec, reversed(skips)):
            h = stage(up(h, skip), c)
        h = h.permute(0, 2, 3, 1)
        shift, scale = self.final_ada(F.silu(c))[:, None, None, :].chunk(2, dim=-1)
        return self.final_linear(self.final_norm(h) * (1 + scale) + shift).permute(0, 3, 1, 2)

    def forward(self, x, t, y, loops=None, exit_pass=None):
        """x: (B, 4, 32, 32) noisy latent; t: (B,) in [0, 1], 1 = noise; y: (B,) class ids, num_classes = no class.
        loops: number of middle passes, default as trained.
        exit_pass=k: returns (output, output decoded from the middle feature map after pass k)."""
        c = self.t_embed(t) + self.y_embed(y)
        h = self.stem(x).contiguous(memory_format=torch.channels_last)
        skips = []
        for stage, down in zip(self.enc, self.down):
            h = stage(h, c)
            skips.append(h)
            h = down(h)
        if exit_pass is None:
            return self.decode(self.mid(h, c, loops), skips, c)
        h, h_exit = self.mid(h, c, loops, exit_pass)
        return self.decode(h, skips, c), self.decode(h_exit, skips, c)
