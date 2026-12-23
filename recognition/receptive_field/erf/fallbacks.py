"""Stand-ins for the few functions the recognition model code takes from two optional packages.

The ViT code imports PatchEmbed, Mlp, DropPath, to_2tuple and trunc_normal_ from timm.layers (timm >= 0.9) and rearrange /
repeat from einops. If the real packages are installed they are used and this file does nothing. Otherwise minimal
versions are registered for the running process. They cover inference only, keep timm's parameter names (so a strict
checkpoint load still checks the layout), and refuse anything they do not implement.

Written for this package after the public interfaces of timm (Apache-2.0) and einops (MIT).
"""
import importlib.util
import sys
import types

import torch
from torch import nn


def _pair(v):
    return tuple(v) if isinstance(v, (tuple, list)) else (v, v)


class PatchEmbed(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768, norm_layer=None, flatten=True, bias=True,
                 strict_img_size=True):
        super().__init__()
        self.img_size, self.patch_size = _pair(img_size), _pair(patch_size)
        self.grid_size = tuple(s // p for s, p in zip(self.img_size, self.patch_size))
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.flatten, self.strict_img_size = flatten, strict_img_size
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=self.patch_size, stride=self.patch_size, bias=bias)
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x):
        size = tuple(x.shape[-2:])
        if self.strict_img_size:
            assert size == self.img_size, (size, self.img_size)
        assert all(s % p == 0 for s, p in zip(size, self.patch_size)), size
        x = self.proj(x)
        return self.norm(x.flatten(2).transpose(1, 2) if self.flatten else x)


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, norm_layer=None, bias=True,
                 drop=0.0):
        super().__init__()
        hidden = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden, bias=bias)
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop)
        self.norm = norm_layer(hidden) if norm_layer is not None else nn.Identity()
        self.fc2 = nn.Linear(hidden, out_features or in_features, bias=bias)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x):
        return self.drop2(self.fc2(self.norm(self.drop1(self.act(self.fc1(x))))))


class DropPath(nn.Module):
    def __init__(self, drop_prob=0.0, scale_by_keep=True):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.training and self.drop_prob:
            raise NotImplementedError("install timm to train")
        return x


def rearrange(x, pattern, **sizes):
    p = "".join(pattern.split())
    if p == "...(dr)->...dr" and set(sizes) == {"r"}:
        return x.reshape(*x.shape[:-1], x.shape[-1] // sizes["r"], sizes["r"])
    if p == "...dr->...(dr)" and not sizes:
        return x.reshape(*x.shape[:-2], x.shape[-2] * x.shape[-1])
    raise NotImplementedError(f"install einops: rearrange {pattern!r}")


def repeat(x, pattern, **sizes):
    if "".join(pattern.split()) == "...n->...(nr)" and set(sizes) == {"r"}:
        return x.unsqueeze(-1).expand(*x.shape, sizes["r"]).reshape(*x.shape[:-1], x.shape[-1] * sizes["r"])
    raise NotImplementedError(f"install einops: repeat {pattern!r}")


def _available(name):
    if name in sys.modules:
        return True
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


def _register(name, **members):
    mod = types.ModuleType(name)
    mod.__dict__.update(members)
    sys.modules[name] = mod


def install():
    """-> the packages for which a stand-in was registered."""
    used = []
    if not _available("timm.layers"):
        _register("timm.layers", PatchEmbed=PatchEmbed, Mlp=Mlp, DropPath=DropPath, to_2tuple=_pair,
                  trunc_normal_=torch.nn.init.trunc_normal_)
        used.append("timm.layers")
    if not _available("einops"):
        _register("einops", rearrange=rearrange, repeat=repeat)
        used.append("einops")
    return used
