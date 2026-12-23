"""Weight-tied ViT-5-Small / bViT presets with stack or per-layer repetition."""

from functools import partial
from itertools import chain

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from third_party.vit5.models_vit5 import RMSNorm, vit_models

OFFICIAL_COMMIT = "b7b0796062f4b51ae00523cb77c7117ae2dff536"
MODEL_SIZES = {"small": (384, 6), "base": (768, 12), "large": (1024, 16)}
VIT5_MODEL_SIZES = {"tiny": (192, 3), "small": MODEL_SIZES["small"]}


class RecurrentViT5Small(vit_models):
    def __init__(self, depth=6, repeats=6, image_size=224, num_classes=1000,
                 drop_path_rate=0.05, attention_backend="sdpa", grad_checkpointing=False,
                 architecture="vit5", model_size="small", qkv_bias=None, itermode="blockwise",
                 midloop=0, dynamic_input=False):
        if midloop not in (0, 1):
            raise ValueError("midloop must be 0 or 1")
        if itermode not in ("blockwise", "layerwise"):
            raise ValueError("itermode must be blockwise or layerwise")
        if architecture not in ("vit5", "bvit"):
            raise ValueError("Invalid architecture or model size")
        model_sizes = VIT5_MODEL_SIZES if architecture == "vit5" else MODEL_SIZES
        if model_size not in model_sizes:
            raise ValueError("Invalid architecture or model size")
        if dynamic_input and architecture != "vit5":
            raise ValueError("Dynamic inputs are supported for ViT-5 only")
        is_vit5 = architecture == "vit5"
        width, heads = model_sizes[model_size]
        qkv_bias = (not is_vit5) if qkv_bias is None else qkv_bias
        if depth < 1 or repeats < 1:
            raise ValueError("depth and repeats must be positive integers")
        if image_size < 16 or image_size % 16:
            raise ValueError("image_size must be a positive multiple of patch size 16")
        if not 0 <= drop_path_rate < 1:
            raise ValueError("drop_path_rate must be in [0, 1)")
        if attention_backend not in ("sdpa", "eager"):
            raise ValueError("attention_backend must be sdpa or eager")
        super().__init__(
            img_size=image_size, patch_size=16, embed_dim=width, depth=depth,
            num_heads=heads, mlp_ratio=4, num_classes=num_classes, qkv_bias=qkv_bias,
            num_registers=4 if is_vit5 else 0, flash=attention_backend == "sdpa",
            norm_layer=partial(RMSNorm, eps=1e-6), rope=is_vit5, reg_theta=100,
            qk_norm=is_vit5, layer_scale=is_vit5, init_scale=1e-4, drop_path_rate=drop_path_rate,
        )
        self.architecture = architecture
        self.model_size = model_size
        self.dynamic_input = bool(dynamic_input)
        if self.dynamic_input:
            self.patch_embed.strict_img_size = False
        if not is_vit5:
            # bViT Eq. (1): absolute positions cover CLS as well as patches.
            self.pos_embed = torch.nn.Parameter(torch.empty(1, self.patch_embed.num_patches + 1, width))
            torch.nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.depth = depth
        self.repeats = repeats
        self.itermode = itermode
        self.midloop = midloop
        self.block_applications = (min(depth, 2) + max(depth - 2, 0) * repeats
                                   if midloop else depth * repeats)
        self.grad_checkpointing = grad_checkpointing

    def forward_features(self, images, *, return_loops=False):
        # Add positions and tokens once; carry CLS and registers across loops.
        if self.dynamic_input:
            height, width = images.shape[-2:]
            if height != width or height < 16 or height % 16:
                raise ValueError("Dynamic ViT-5 inputs must be square with a positive multiple-of-16 side")
        x = self.patch_embed(images)
        if self.architecture == "vit5":
            positions = self.pos_embed
            if self.dynamic_input and x.shape[1] != positions.shape[1]:
                grid_h, grid_w = self.patch_embed.grid_size
                positions = positions.float().reshape(1, grid_h, grid_w, self.embed_dim).permute(0, 3, 1, 2)
                positions = F.interpolate(positions, size=(height // 16, width // 16),
                                          mode="bicubic", align_corners=False)
                positions = positions.flatten(2).transpose(1, 2).to(x.dtype)
            x = x + positions
            x = torch.cat((self.cls_token.expand(x.shape[0], -1, -1), x,
                           self.reg_token.expand(x.shape[0], -1, -1)), dim=1)
        else:
            x = torch.cat((self.cls_token.expand(x.shape[0], -1, -1), x), dim=1) + self.pos_embed
        recurrent_blocks = list(self.blocks)
        if self.midloop:
            recurrent_blocks = recurrent_blocks[1:-1]
        if self.itermode == "blockwise":
            blocks = (block for _ in range(self.repeats) for block in recurrent_blocks)
        else:
            blocks = (block for block in recurrent_blocks for _ in range(self.repeats))
        if self.midloop:
            # At depth one, the first and last block are the same: run it once.
            blocks = chain(self.blocks[:1], blocks, self.blocks[-1:] if self.depth > 1 else ())
        loops = []
        if return_loops and not recurrent_blocks:
            raise ValueError("Loop probing requires at least one recurrent block")
        for block in blocks:
            if self.grad_checkpointing and self.training:
                x = checkpoint(block, x, use_reentrant=False, preserve_rng_state=True)
            else:
                x = block(x)
            # The last recurrent block executes once per pass in either iteration mode.
            if return_loops and block is recurrent_blocks[-1]:
                readout = self.blocks[-1](x) if self.midloop else x
                loops.append(self.norm(readout[:, 0]))
        if return_loops:
            return torch.stack(loops, dim=1)
        return self.norm(x)[:, 0]
