"""Stand-ins for two packages that the looped ViT's own model file imports: ``timm.layers`` and ``einops``.

They are registered only when the real package is missing (older timm releases have no ``timm.layers``), so that the
released checkpoints can be read with torch alone. If timm >= 0.9 and einops are installed, nothing here is used.

The classes re-implement the interface of ``timm.layers`` (pytorch-image-models, Apache License 2.0) for the default
arguments that the ViT uses; parameter names are the same, so a strict ``load_state_dict`` checks the layout. The einops
functions cover only the three patterns that occur in the ViT's rotary embedding and raise on anything else."""
import importlib.util
import sys
import types

from torch import nn


def _missing(name):
    if name in sys.modules:
        return False
    try:
        return importlib.util.find_spec(name) is None
    except ModuleNotFoundError:
        return True


def _pair(v):
    return tuple(v) if isinstance(v, (tuple, list)) else (v, v)


class PatchEmbed(nn.Module):
    """Image to patch tokens: one convolution with kernel = stride = patch size."""

    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768, strict_img_size=True):
        super().__init__()
        self.img_size, self.patch_size = _pair(img_size), _pair(patch_size)
        self.grid_size = tuple(s // p for s, p in zip(self.img_size, self.patch_size))
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.strict_img_size = strict_img_size
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.Identity()

    def forward(self, x):
        hw = tuple(x.shape[-2:])
        if self.strict_img_size and hw != self.img_size:
            raise ValueError(f"input {hw} differs from the model's {self.img_size}")
        if hw[0] % self.patch_size[0] or hw[1] % self.patch_size[1]:
            raise ValueError(f"input {hw} is not a multiple of the patch size {self.patch_size}")
        return self.norm(self.proj(x).flatten(2).transpose(1, 2))


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features or in_features)
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop)
        self.norm = nn.Identity()
        self.fc2 = nn.Linear(hidden_features or in_features, out_features or in_features)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x):
        return self.drop2(self.fc2(self.norm(self.drop1(self.act(self.fc1(x))))))


class DropPath(nn.Module):
    """Stochastic depth. The networks here are only evaluated, where it is the identity."""

    def __init__(self, drop_prob=0.):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.training and self.drop_prob:
            raise NotImplementedError("this stand-in supports evaluation only; install timm >= 0.9 to train")
        return x


def _norm_pattern(p):
    return " ".join(p.replace("(", " ( ").replace(")", " ) ").split())


def _rearrange(x, pattern, **kw):
    p = _norm_pattern(pattern)
    if p == _norm_pattern("... (d r) -> ... d r") and set(kw) == {"r"}:
        return x.reshape(*x.shape[:-1], x.shape[-1] // kw["r"], kw["r"])
    if p == _norm_pattern("... d r -> ... (d r)") and not kw:
        return x.reshape(*x.shape[:-2], x.shape[-2] * x.shape[-1])
    raise NotImplementedError(f"rearrange {pattern!r} {kw}: please install einops")


def _repeat(x, pattern, **kw):
    if _norm_pattern(pattern) == _norm_pattern("... n -> ... (n r)") and set(kw) == {"r"}:
        return x.unsqueeze(-1).expand(*x.shape, kw["r"]).reshape(*x.shape[:-1], x.shape[-1] * kw["r"])
    raise NotImplementedError(f"repeat {pattern!r} {kw}: please install einops")


def install():
    """Register the stand-ins for whatever is missing. Returns the names that were replaced."""
    replaced = []
    if _missing("timm.layers"):
        m = types.ModuleType("timm.layers")
        m.__dict__.update(PatchEmbed=PatchEmbed, Mlp=Mlp, DropPath=DropPath, to_2tuple=_pair,
                          trunc_normal_=nn.init.trunc_normal_)
        sys.modules["timm.layers"] = m
        replaced.append("timm.layers")
    if _missing("einops"):
        m = types.ModuleType("einops")
        m.__dict__.update(rearrange=_rearrange, repeat=_repeat)
        sys.modules["einops"] = m
        replaced.append("einops")
    return replaced
