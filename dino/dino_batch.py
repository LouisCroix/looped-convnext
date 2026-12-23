"""A100 DINO memory estimates calibrated against the project's training logs.

These are estimates, not allocation probes. See docs/recurrent_cnn_dino.md.
No CUDA initialization or model construction is required for a dry run.
"""
import math

from recurrent_cnn import CONV_MODEL_STAGE_WIDTHS, parse_stage_array

GIB = 2 ** 30
RESERVE_GIB = 4.
# Effective activation bytes per block element for FP16/BF16, including runtime
# overhead observed with 224/96 multi-crop and normal (non-checkpointed) training.
CONV_BYTES_PER_ELEMENT = 50.
VIT_BYTES_PER_ELEMENT = 66.
VIT_WIDTHS = {'t': 192, 's': 384}


def head_parameters(width, a):
    dims = [width] + [a.hidden_dim] * (a.head_layers - 1) + [a.bottleneck_dim]
    mlp = sum(left * right + right for left, right in zip(dims, dims[1:]))
    return mlp + a.bottleneck_dim * a.out_dim + a.out_dim


def estimate_memory(a):
    """Return fixed GiB and GiB/source-image for the resolved active model."""
    views = 2 + a.local_crops
    precision = 2. if a.amp_dtype == 'float32' else 1.
    if a.model_type == 'conv':
        depths = parse_stage_array(a.arr1, 'ARR1')
        repeats = parse_stage_array(a.arr2, 'ARR2')
        widths = CONV_MODEL_STAGE_WIDTHS[a.conv_model.lower()]
        active = sum(depth > 0 for depth in depths)
        widths = widths[:active]
        # Stem, unique blocks, downsamplers, final normalization; no classifier.
        params = 51 * widths[0]
        per_block_linear = 65 if a.convnext_version == 2 else 58
        params += sum(depth * (8 * width ** 2 + per_block_linear * width)
                      for depth, width in zip(depths, widths))
        params += sum(2 * left + 4 * left * right + right for left, right in zip(widths, widths[1:]))
        params += 2 * widths[-1]
        pressure = 0.
        for stage, width in enumerate(widths):
            stride = 4 * 2 ** stage
            global_area = (a.global_size // stride) ** 2
            local_area = (a.local_size // stride) ** 2
            pressure += width * depths[stage] * repeats[stage] * (2 * global_area + a.local_crops * local_area)
        activation = CONV_BYTES_PER_ELEMENT * pressure * precision
        width = widths[-1]
        model = f'conv-{a.conv_model.lower()}'
    else:
        width = VIT_WIDTHS[a.vit_model]
        heads = width // 64
        applications = (min(a.vit_depth, 2) + max(a.vit_depth - 2, 0) * a.vit_repeats
                        if a.midloop else a.vit_depth * a.vit_repeats)
        # Patch projection + absolute positions + CLS/registers + final RMSNorm.
        params = (769 + (a.global_size // 16) ** 2 + 5 + 1) * width
        params += a.vit_depth * (12 * width ** 2 + 10 * width + 128)
        global_tokens = (a.global_size // 16) ** 2 + 5
        local_tokens = (a.local_size // 16) ** 2 + 5
        pressure = width * applications * (2 * global_tokens + a.local_crops * local_tokens)
        activation = VIT_BYTES_PER_ELEMENT * pressure * precision
        if a.attention_backend == 'eager':
            # Explicit attention/softmax matrices add quadratic token storage.
            activation += 8 * heads * applications * (2 * global_tokens ** 2 + a.local_crops * local_tokens ** 2)
        model = f'vit-{a.vit_model}-midloop{a.midloop}'
    params += head_parameters(width, a)
    # Student, teacher, gradients, AdamW moments, and a DDP gradient bucket in FP32.
    fixed = params * 24 / GIB
    # Multi-view head outputs and FP32 teacher probabilities / repeated log-softmax.
    head_storage = a.out_dim * (6 * views + 8 * (views - 1) + 8)
    per_image = (activation + head_storage) / GIB
    return dict(model=model, parameters=params, fixed_gib=fixed, per_image_gib=per_image,
                calibration='a100_dino_v1', checkpointing_credit=False)


def select_batch_size(a, world):
    """Pick the largest memory-fitting divisor, or honor explicit accumulation."""
    if not math.isfinite(a.gpu_memory_gb) or a.gpu_memory_gb <= RESERVE_GIB:
        raise ValueError(f'gpu_memory_gb must exceed the {RESERVE_GIB:g} GiB reserve')
    if world < 1 or a.global_batch_size < 1 or a.global_batch_size % world:
        raise ValueError('global batch must be positive and divisible by world_size')
    estimate = estimate_memory(a)
    budget = a.gpu_memory_gb - RESERVE_GIB
    memory_limit = math.floor((budget - estimate['fixed_gib']) / estimate['per_image_gib'])
    per_rank = a.global_batch_size // world
    limit = min(memory_limit, per_rank)
    if a.grad_accum_steps:
        if a.grad_accum_steps < 1 or per_rank % a.grad_accum_steps:
            raise ValueError('grad_accum_steps must divide global_batch_size/world_size')
        batch = per_rank // a.grad_accum_steps
        if batch > limit:
            raise ValueError('Requested accumulation implies a batch above the memory estimate; '
                             'increase accumulation or set --batch-size explicitly to override')
    else:
        batch = next((value for value in range(limit, 0, -1) if per_rank % value == 0), 0)
    if batch < 1:
        raise ValueError('No batch fits the estimated GPU budget; reduce model/views or set --batch-size explicitly')
    info = dict(estimate, gpu_memory_gb=a.gpu_memory_gb, reserve_gib=RESERVE_GIB,
                memory_batch_limit=memory_limit, selected_batch_size=batch,
                estimated_peak_gib=estimate['fixed_gib'] + batch * estimate['per_image_gib'],
                grad_accum_steps=per_rank // batch)
    return batch, info
