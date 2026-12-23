"""Gradient of one feature-map cell with respect to the input, for every pass of a loop.

Protocol (Luo et al., 2016; the variant popularised by RepLKNet): run the network on one image, take one cell of a
feature map, sum its channels to a scalar, and differentiate the scalar with respect to the input. The absolute value of
that gradient, summed over the input channels, is the map of one image; maps are averaged over images. No activation is
applied to the cell before the sum.

The sum over channels is one particular read-out. As a control, `readout="random"` replaces it by the inner product with
a fixed random unit vector.
"""
import os
import zlib

import torch

READOUTS = ("sum", "random")


def reference_numerics():
    """32-bit floats without the TF32 shortcut and deterministic kernels. Call it after loading a model: some loaders
    switch TF32 on for speed."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def plain_attention():
    """Context manager: scaled dot-product attention by its written-out formula instead of a fused kernel, whose backward
    pass is not deterministic."""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    return sdpa_kernel(SDPBackend.MATH)


def freeze(model):
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def random_unit_vector(tag, n, device):
    """The same vector for the same text `tag`, on every machine."""
    g = torch.Generator().manual_seed(zlib.crc32(tag.encode()))
    u = torch.randn(n, generator=g, dtype=torch.float64)
    return (u / u.norm()).to(device=device, dtype=torch.float32)


def cell_gradient(feature_map, cell, x, readout="sum", tag="", keep_graph=True):
    """feature_map (B, C, h, w) computed from x (B, c, H, W); cell = (row, column).
    -> (B, H, W) float64: |gradient of the read-out with respect to x| summed over the input channels, one map per image.
    The images of a batch do not interact in the networks measured here, so one backward pass serves the whole batch."""
    v = feature_map[:, :, cell[0], cell[1]]
    if readout == "random":
        v = v * random_unit_vector(tag, v.shape[1], v.device)
    elif readout != "sum":
        raise ValueError(f"readout must be one of {READOUTS}")
    (g,) = torch.autograd.grad(v.sum(), x, retain_graph=keep_graph)
    return g.double().abs().sum(1)


def tokens_to_map(tokens, grid):
    """(B, N, D) tokens in raster order -> (B, D, grid, grid)."""
    return tokens.transpose(1, 2).reshape(tokens.shape[0], tokens.shape[2], grid, grid)


class CallRecorder:
    """Records what a module returns each time it is called. In a looped network the same module runs once per pass, so
    call k gives the features after pass k, taken from the model's own forward pass.

        with CallRecorder(shared_block) as rec:
            model(x)
        rec.outputs[0]     # after pass 1, still attached to the autograd graph
    """

    def __init__(self, module):
        self.module, self.outputs = module, []

    def _hook(self, module, args, output):
        self.outputs.append(output[0] if isinstance(output, tuple) else output)

    def __enter__(self):
        self._handle = self.module.register_forward_hook(self._hook)
        return self

    def __exit__(self, *exc):
        self._handle.remove()
        return False
