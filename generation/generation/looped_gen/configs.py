"""Configurations of the paper's generators, by public name.

Names: <family>-<size>-<blocks>x<passes>
    C   isotropic (single-stage) ConvNeXt V2 denoiser        T   isotropic transformer (SiT-style) denoiser
    HC  hourglass ConvNeXt V2 denoiser                       HT  hourglass transformer (SiT-style) denoiser
    S / B / H   about 9M / 34M / 104M parameters (the 12x1 models store 12 blocks and have about 32M)
    3x4         3 distinct blocks applied in 4 passes with the same weights; 12x1 is an ordinary unlooped model

In the hourglass models blocks x passes describes the middle stage; the outer stages are not looped.
"-exit" marks the hourglass ConvNeXt fine-tuned with the exit loss (see exit_loss.py).

SNAPSHOTS names the further checkpoints the paper uses: the same model at another training length, in a file of its own.
"""

_HC = dict(layout="hourglass", kind="C", enc=[2, 2], state_dim=128)
_HT = dict(layout="hourglass", kind="T", enc=[2, 2], head_mults=[2, 4, 8], qk_norm=True)

CONFIGS = {
    # isotropic, S
    "T-S-12x1": dict(layout="isotropic", kind="T", dim=384, heads=6, depth=12, loops=1),
    "C-S-12x1": dict(layout="isotropic", kind="C", dim=480, depth=12, loops=1),
    "T-S-3x4": dict(layout="isotropic", kind="T", dim=384, heads=6, depth=3, loops=4),
    "C-S-3x4": dict(layout="isotropic", kind="C", dim=480, depth=3, loops=4),
    # isotropic, B
    "T-B-3x4": dict(layout="isotropic", kind="T", dim=768, heads=12, depth=3, loops=4),
    "C-B-3x4": dict(layout="isotropic", kind="C", dim=960, depth=3, loops=4),
    # isotropic, H
    "T-H-3x4": dict(layout="isotropic", kind="T", dim=1344, heads=16, depth=3, loops=4),
    "C-H-3x4": dict(layout="isotropic", kind="C", dim=1680, depth=3, loops=4),
    "T-H-6x4": dict(layout="isotropic", kind="T", dim=960, heads=16, depth=6, loops=4),
    "C-H-6x4": dict(layout="isotropic", kind="C", dim=1208, depth=6, loops=4),
    # hourglass ConvNeXt
    "HC-B-3x4": dict(_HC, dim=176, depth=3, loops=4),
    "HC-H-3x4": dict(_HC, dim=320, depth=3, loops=4),
    "HC-H-6x4": dict(_HC, dim=256, depth=6, loops=4),
    "HC-H-3x8": dict(_HC, dim=320, depth=3, loops=8),
    "HC-H-3x4-exit": dict(_HC, dim=320, depth=3, loops=4, exit_weight=0.5),
    # hourglass transformer
    "HT-H-3x4": dict(_HT, dim=256, depth=3, loops=4),
    "HT-H-6x4": dict(_HT, dim=208, depth=6, loops=4),
}

# checkpoint name: (model, training step)
SNAPSHOTS = {
    "T-H-3x4-400K": ("T-H-3x4", 400_000),
    "C-H-3x4-400K": ("C-H-3x4", 400_000),
    "HC-H-3x4-400K": ("HC-H-3x4", 400_000),
    "HT-H-3x4-400K": ("HT-H-3x4", 400_000),
    "HC-H-3x4-450K": ("HC-H-3x4", 450_000),
    "HC-H-3x4-exit-450K": ("HC-H-3x4-exit", 450_000),
}
CHECKPOINTS = (*CONFIGS, *SNAPSHOTS)  # every public checkpoint name


def base_name(name):
    """The model behind a checkpoint name: "HC-H-3x4-400K" -> "HC-H-3x4"; model names stay as they are."""
    name = SNAPSHOTS[name][0] if name in SNAPSHOTS else name
    if name not in CONFIGS:
        raise ValueError(f"unknown model '{name}'. Models: {', '.join(CHECKPOINTS)}")
    return name


def build_from_config(config):
    """The model described by a configuration dictionary (the format of CONFIGS and of the exported checkpoints)."""
    if "layout" not in config:
        raise ValueError("the model configuration has no 'layout' entry, so the file was written by an older export of these "
                         "models (often under the same file name). This code cannot read it. Replace it with the file of the "
                         "current release, or export the full training checkpoint again with tools/export_checkpoint.py")
    from looped_gen.hourglass import HourglassDenoiser
    from looped_gen.models import LoopedDenoiser
    cfg = dict(config)
    layout = cfg.pop("layout")
    return {"isotropic": LoopedDenoiser, "hourglass": HourglassDenoiser}[layout](**cfg)


def build_model(name, **overrides):
    """Build a model by its public name, e.g. build_model("HC-H-3x4"). overrides replace entries of its config."""
    return build_from_config(dict(CONFIGS[base_name(name)], **overrides))
