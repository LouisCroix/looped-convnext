"""Parameter and compute counts."""
import torch


def count_params(model):
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def count_macs(model, loops=None, device="cpu"):
    """Multiply-accumulate operations of one network call on one 32x32x4 latent, without guidance.

    This is the quantity that DiT, SiT and the paper print as "GFLOPs" (divide by 1e9). Convolutions and matrix
    products are counted; normalisations, activations and additions are not. loops: number of passes (default: as
    trained). The model must be in fp32 on `device`."""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.utils.flop_counter import FlopCounterMode
    x = torch.zeros(1, model.in_ch, model.input_size, model.input_size, device=device)
    t = torch.zeros(1, device=device)
    y = torch.zeros(1, dtype=torch.long, device=device)
    # the "math" attention backend is made of matrix products that the counter sees; fused kernels can be missed
    with sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as counter:
        model(x, t, y, loops=loops)
    return counter.get_total_flops() / 2


def autocast_bf16(device):
    """bfloat16 autocast on a GPU, as in all of the paper's training and sampling; fp32 on a CPU."""
    kind = torch.device(device).type
    return torch.autocast(kind, dtype=torch.bfloat16, enabled=kind == "cuda")
