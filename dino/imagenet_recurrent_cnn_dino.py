"""DINO v1 with weight-tied ConvNeXt or ViT-5.

Recipe: https://github.com/facebookresearch/dino (Apache-2.0).
This implementation uses optimizer-window centering for gradient accumulation.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import signal
import textwrap
import time
import uuid

import numpy as np
from PIL import ImageFilter, ImageOps
import torch
from torch import nn
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler
from torchvision import transforms as T

from imagenet_data import NumericImageFolder
from dino_batch import select_batch_size
from recurrent_cnn import (RecurrentCNN, validate_stage_arrays,
                           validate_conv_model, validate_convnext_version)
from speedups import compile_model, compiled_graphs, configure_compiler, restore_original_code

FORMAT = 'recurrent_convnext_dino_v1'
STOP = False
ARCH_KEYS = 'convnext_version conv_model arr1 arr2 head_layers hidden_dim bottleneck_dim out_dim'.split()
VIT_DEFAULTS = dict(model_type='conv', vit_model='t', vit_depth=8, vit_repeats=6, midloop=0,
                    itermode='blockwise', attention_backend='sdpa', grad_checkpointing=False,
                    dynamic_input=True)
VIT_ARCH_KEYS = 'model_type vit_depth vit_repeats midloop itermode dynamic_input global_size head_layers hidden_dim bottleneck_dim out_dim'.split()
VIT_SPEC = dict(vit_width=192, vit_heads=3, vit_patch_size=16, vit_registers=4)
VIT_SPECS = {'t': VIT_SPEC, 's': dict(vit_width=384, vit_heads=6, vit_patch_size=16, vit_registers=4)}
# Keep launcher defaults distinct from historical direct-Python defaults.
SHELL_DEFAULTS = dict(model_type='vit', conv_model='a', arr1='2,2,6,2', arr2='6,6,6,6',
                      bank_chunk=4096)
# Source: https://dl.fbaipublicfiles.com/dino/dino_vitbase16_pretrain/args.txt
# BF16 AMP and the A100-80GB microbatch are project adaptations of the FP32 recipe.
NANO_DEFAULTS = dict(arr1='2,2,8,2', arr2='6,6,6,6', epochs=400, warmup_epochs=10,
    global_batch_size=1024, base_lr=.00075, reference_batch_size=256,
    min_lr=2e-6, weight_decay=.04, weight_decay_end=.4, clip_grad=.3,
    amp_dtype='bfloat16', workers=10, teacher_momentum=.996, teacher_temp=.07,
    warmup_teacher_temp=.04, teacher_temp_warmup_epochs=50, freeze_last_layer=3,
    norm_last_layer=True, out_dim=65536, global_size=224, local_size=96, local_crops=10,
    global_scale=(.25, 1.), local_scale=(.05, .25))
VIT_SMALL_DEFAULTS = {key: value for key, value in NANO_DEFAULTS.items() if key not in ('arr1', 'arr2')}


def model_recipe_defaults(a):
    """Select defaults from the final active model; explicit CLI values still win."""
    if a.model_type == 'conv' and a.conv_model.lower() == 'n':
        return NANO_DEFAULTS
    if a.model_type == 'vit' and a.vit_model == 's':
        return VIT_SMALL_DEFAULTS
    return {}


def normalize_model_config(a):
    """Fill new fields for legacy ConvNeXt checkpoints without rewriting old hashes."""
    for key, default in VIT_DEFAULTS.items():
        if not hasattr(a, key):
            setattr(a, key, default)
    if a.model_type == 'conv' and hasattr(a, 'reg_mode'):
        modes = a.reg_mode.split(',') if isinstance(a.reg_mode, str) else a.reg_mode
        if any(map(int, modes)) or getattr(a, 'delta_mode', False) or getattr(a, 'reg_head', False):
            raise ValueError('This checkpoint requires the original register-enabled ConvNeXt implementation')
    if a.model_type not in ('conv', 'vit'):
        raise ValueError('model_type must be conv or vit')
    if a.model_type == 'vit':
        if a.vit_model not in VIT_SPECS:
            raise ValueError('vit_model must be t or s')
        for key, value in VIT_SPECS[a.vit_model].items():
            if hasattr(a, key) and getattr(a, key) != value:
                raise ValueError(f'{key} must be {value} for VIT_MODEL={a.vit_model}')
            setattr(a, key, value)
    return a


def architecture_config(a):
    normalize_model_config(a)
    keys = VIT_ARCH_KEYS if a.model_type == 'vit' else ARCH_KEYS
    result = {key: getattr(a, key) for key in keys}
    if a.model_type == 'vit':
        result.update(VIT_SPECS[a.vit_model])
        # Preserve legacy Tiny hashes; Small must carry its distinct selector.
        if a.vit_model != 't':
            result['vit_model'] = a.vit_model
    return result


def export_architecture(a):
    result = dict(architecture_config(a), model_type=a.model_type)
    if a.model_type == 'vit':
        result.update(vit_model=a.vit_model, attention_backend=a.attention_backend,
                      grad_checkpointing=a.grad_checkpointing)
    return result


RUNTIME_KEYS = set('gpu_memory_gb batch_size_source auto_batch_info defaults_profile data_root output_dir wandb_project wandb_name wandb_mode wandb_entity workers save_every log_every resume checkpoint eval_only dry_run smoke_test run_id knn_every knn_k knn_temperature knn_train_limit knn_val_limit query_chunk bank_chunk eval_batch_size compile'.split())


def add_compile_argument(parser):
    parser.add_argument('--compile', action=argparse.BooleanOptionalAction, default=None,
                        help='compile the ConvNeXt blocks with torch.compile; needs a C++ compiler; with bfloat16 and '
                             'float32, results differ only by rounding. Default: on for a ConvNeXt on a CUDA device, '
                             'falling back to the original code with a warning if that cannot be set up; '
                             'with --compile, such a failure stops')


def resolve_compile(a, cuda, convnext):
    """Replace an unset --compile by its default. Returns whether a failure may fall back to the original code."""
    unset = a.compile is None
    if unset:
        a.compile = cuda and convnext
    return unset


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    def add(name, default, typ=None):
        p.add_argument('--' + name.replace('_', '-'), default=default, type=typ or type(default))
    for name, default in dict(data_root=os.environ.get("DATA_ROOT", "data/imagenet"),
            output_dir='', wandb_project='', wandb_name='', wandb_entity='', wandb_mode='online',
            resume='', checkpoint='', conv_model='t', arr1='3,3,3,1', arr2='5,5,5,5',
            amp_dtype='float16').items():
        add(name, default)
    for name, default in dict(convnext_version=2, epochs=300, warmup_epochs=10,
            batch_size=0, global_batch_size=1024, grad_accum_steps=0, reference_batch_size=256,
            workers=8, seed=0, save_every=20, log_every=50, head_layers=3, hidden_dim=2048,
            bottleneck_dim=256, out_dim=65536, global_size=224, local_size=96,
            local_crops=8, teacher_temp_warmup_epochs=30, freeze_last_layer=1,
            knn_every=0, knn_k=20, knn_train_limit=0, knn_val_limit=0,
            query_chunk=256, bank_chunk=16384, eval_batch_size=128, limit_train=0).items():
        add(name, default)
    for name, default in dict(base_lr=.0005, min_lr=1e-6, weight_decay=.04, weight_decay_end=.4,
            beta1=.9, beta2=.999, adam_eps=1e-8, teacher_momentum=.996,
            teacher_temp=.07, warmup_teacher_temp=.04, student_temp=.1, center_momentum=.9,
            clip_grad=3., drop_path_rate=.1, knn_temperature=.07,
            flip_prob=.5, jitter_prob=.8, gray_prob=.2, global_blur1=1., global_blur2=.1,
            local_blur=.5, solarize_prob=.2).items():
        add(name, default)
    for name, default in [('global_scale', (.4, 1.)), ('local_scale', (.05, .4)),
                          ('color_jitter', (.4, .4, .2, .1)), ('blur_sigma', (.1, 2.))]:
        p.add_argument('--' + name.replace('_', '-'), nargs=len(default), type=float, default=default)
    for name in ['norm_last_layer', 'dry_run', 'eval_only', 'smoke_test']:
        p.add_argument('--' + name.replace('_', '-'), action=argparse.BooleanOptionalAction, default=False)
    p.add_argument('--model-type', choices=('conv', 'vit'), default='conv')
    p.add_argument('--gpu-memory-gb', type=float, default=80.,
                   help='GPU GiB budget for automatic batch estimation (A100 80GB default; use 40 for A100 40GB)')
    p.add_argument('--vit-model', choices=('t', 's'), default='t')
    p.add_argument('--vit-depth', type=int, default=8)
    p.add_argument('--vit-repeats', type=int, default=6)
    p.add_argument('--midloop', type=int, choices=(0, 1), default=0)
    p.add_argument('--itermode', choices=('blockwise', 'layerwise'), default='blockwise')
    p.add_argument('--attention-backend', choices=('sdpa', 'eager'), default='sdpa')
    p.add_argument('--grad-checkpointing', action=argparse.BooleanOptionalAction, default=False)
    p.add_argument('--defaults-profile', choices=('python', 'shell'), default='python', help=argparse.SUPPRESS)
    add_compile_argument(p)
    p.set_defaults(dynamic_input=True)
    initial = p.parse_args(argv)
    if initial.defaults_profile == 'shell':
        p.set_defaults(**SHELL_DEFAULTS)
    selected = p.parse_args(argv)
    p.set_defaults(**model_recipe_defaults(selected))
    a = p.parse_args(argv)
    if a.smoke_test:
        if a.model_type == 'conv':
            a.convnext_version = 2
            a.conv_model = 'n' if a.conv_model.lower() == 'n' else 'a'
            a.arr1, a.arr2 = '1,0,0,0', '1,0,0,0'
        else:
            a.vit_depth, a.vit_repeats = 3, 2
        a.hidden_dim, a.bottleneck_dim, a.out_dim = 32, 16, 32
        a.global_size, a.local_size, a.local_crops = 32, 16, 2
        a.batch_size, a.grad_accum_steps = 2, 2
        a.global_batch_size = 4 * int(os.environ.get('WORLD_SIZE', '1'))
        a.epochs, a.warmup_epochs, a.teacher_temp_warmup_epochs = 2, 0, 0
        a.freeze_last_layer = min(a.freeze_last_layer, a.epochs)
        a.workers, a.limit_train, a.wandb_mode, a.amp_dtype = 0, 8, 'disabled', 'float32'
        a.knn_k, a.knn_train_limit, a.knn_val_limit = 2, 8, 8
    return a


def training_config(a):
    normalize_model_config(a)
    # Older checkpoints stored inactive stage options in the training configuration.
    ignored = {'reg_mode', 'n_reg', 'delta_mode', 'reg_head', 'delta_backend', 'delta_chunk_size'}
    ignored |= set(ARCH_KEYS) | set(VIT_ARCH_KEYS) | set(VIT_DEFAULTS) | set(VIT_SPEC)
    if a.model_type == 'conv':
        ignored.discard('global_size')
    if a.model_type == 'vit':
        ignored.difference_update(('attention_backend', 'grad_checkpointing'))
    return {k: v for k, v in vars(a).items() if k not in RUNTIME_KEYS and k not in ignored}


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:10]


def slug(value):
    return re.sub(r'[^a-zA-Z0-9_.-]', '-', str(value))


def resolve_config(a, world):
    normalize_model_config(a)
    if a.model_type == 'conv':
        depths, repeats = validate_stage_arrays(a.arr1, a.arr2)
        validate_convnext_version(a.convnext_version)
        validate_conv_model(a.conv_model, a.convnext_version)
        active = sum(d > 0 for d in depths)
        if min(a.global_size, a.local_size if a.local_crops else a.global_size) < 4 * 2 ** (active - 1):
            raise ValueError('crop size is too small for active downsampling stages')
    else:
        if a.vit_depth < 1 or a.vit_repeats < 1:
            raise ValueError('vit_depth and vit_repeats must be positive')
        if a.midloop not in (0, 1) or a.itermode not in ('blockwise', 'layerwise'):
            raise ValueError('invalid ViT loop configuration')
        if a.attention_backend not in ('sdpa', 'eager') or not a.dynamic_input:
            raise ValueError('DINO ViT requires dynamic inputs and sdpa or eager attention')
        sizes = [a.global_size] + ([a.local_size] if a.local_crops else [])
        if any(size < 16 or size % 16 for size in sizes):
            raise ValueError('ViT crop sizes must be positive multiples of 16')
    if a.compile and a.model_type == 'vit':
        raise ValueError('--compile supports ConvNeXt only')
    if not 0 <= a.drop_path_rate < 1:
        raise ValueError('drop_path_rate must be in [0,1)')
    if not 0 < a.blur_sigma[0] <= a.blur_sigma[1]:
        raise ValueError('invalid blur_sigma')
    if any(v < 0 for v in a.color_jitter) or a.color_jitter[3] > .5:
        raise ValueError('invalid color_jitter')
    a.world_size = world
    for key in ['epochs', 'reference_batch_size', 'head_layers', 'hidden_dim', 'bottleneck_dim',
                'out_dim', 'global_size', 'local_size', 'query_chunk', 'bank_chunk', 'eval_batch_size', 'knn_k']:
        if getattr(a, key) <= 0:
            raise ValueError(f'{key} must be positive')
    for key in ['workers', 'local_crops', 'save_every', 'log_every', 'knn_every', 'limit_train', 'knn_train_limit', 'knn_val_limit']:
        if getattr(a, key) < 0:
            raise ValueError(f'{key} must be nonnegative')
    for key in ['warmup_epochs', 'teacher_temp_warmup_epochs', 'freeze_last_layer']:
        if not 0 <= getattr(a, key) <= a.epochs:
            raise ValueError(f'{key} must be in [0, epochs]')
    for key in ['student_temp', 'teacher_temp', 'warmup_teacher_temp', 'knn_temperature', 'adam_eps']:
        if getattr(a, key) <= 0:
            raise ValueError(f'{key} must be positive')
    for key in ['flip_prob', 'jitter_prob', 'gray_prob', 'global_blur1', 'global_blur2', 'local_blur',
                'solarize_prob', 'teacher_momentum', 'center_momentum', 'beta1', 'beta2']:
        if not 0 <= getattr(a, key) <= 1:
            raise ValueError(f'{key} must be in [0,1]')
    for key in ['base_lr', 'min_lr', 'weight_decay', 'weight_decay_end', 'clip_grad']:
        if getattr(a, key) < 0:
            raise ValueError(f'{key} must be nonnegative')
    for key in ['global_scale', 'local_scale']:
        lo, hi = getattr(a, key)
        if not 0 < lo <= hi <= 1:
            raise ValueError(f'invalid {key}')
    if a.amp_dtype not in ('float16', 'bfloat16', 'float32'):
        raise ValueError('amp_dtype must be float16, bfloat16 or float32')
    if a.wandb_mode not in ('online', 'offline', 'disabled'):
        raise ValueError('invalid wandb_mode')
    if a.batch_size < 0:
        raise ValueError('batch_size must be nonnegative; 0 selects the automatic estimate')
    if a.batch_size == 0:
        a.batch_size, a.auto_batch_info = select_batch_size(a, world)
        a.batch_size_source = 'auto'
    elif not hasattr(a, 'batch_size_source'):
        a.batch_size_source = 'explicit'
    micro = world * a.batch_size
    if micro <= 0 or a.global_batch_size <= 0 or a.global_batch_size % micro:
        raise ValueError('global batch must be divisible by world_size * batch_size')
    expected = a.global_batch_size // micro
    if a.grad_accum_steps not in (0, expected):
        raise ValueError('grad_accum_steps conflicts with requested global batch')
    a.grad_accum_steps = expected
    a.peak_lr = a.base_lr * a.global_batch_size / a.reference_batch_size


def names(a):
    arch = architecture_config(a)
    if a.model_type == 'conv':
        arch_slug = (f'cnV{a.convnext_version}{a.conv_model}-a{a.arr1}-r{a.arr2}'
                     f'-h{a.head_layers}x{a.hidden_dim}x{a.bottleneck_dim}x{a.out_dim}-{fingerprint(arch)}')
    else:
        size = 'tiny' if a.vit_model == 't' else 'small'
        arch_slug = (f'vit5{size}-d{a.vit_depth}-r{a.vit_repeats}-mid{a.midloop}-{a.itermode}'
                     f'-h{a.head_layers}x{a.hidden_dim}x{a.bottleneck_dim}x{a.out_dim}-{fingerprint(arch)}')
    train_slug = (f'e{a.epochs}-w{a.warmup_epochs}-b{a.global_batch_size}-lr{a.peak_lr:g}'
                  f'-wd{a.weight_decay:g}-{a.weight_decay_end:g}-t{a.warmup_teacher_temp:g}-{a.teacher_temp:g}'
                  f'-tw{a.teacher_temp_warmup_epochs}-m{a.teacher_momentum:g}'
                  f'-c{a.global_size}-{a.local_size}x{a.local_crops}-dp{a.drop_path_rate:g}'
                  f'-{a.amp_dtype}-s{a.seed}-{fingerprint(training_config(a))}')
    arch_slug, train_slug = slug(arch_slug), slug(train_slug)
    if len(arch_slug) > 90:
        arch_slug = arch_slug[:79] + '-' + fingerprint(arch)
    if len(train_slug) > 170:
        train_slug = train_slug[:159] + '-' + fingerprint(training_config(a))
    a.run_id = uuid.uuid4().hex[:12]
    a.wandb_project = slug(a.wandb_project or 'dino')[:30] + '-' + arch_slug
    a.wandb_name = (slug(a.wandb_name)[:30] + '-' if a.wandb_name else '') + train_slug
    a.output_dir = str(Path(a.output_dir or 'outputs') / arch_slug / (a.wandb_name + '-' + a.run_id))


class GaussianBlur:
    def __init__(self, probability, sigma):
        self.probability, self.sigma = probability, sigma

    def __call__(self, image):
        return image.filter(ImageFilter.GaussianBlur(random.uniform(*self.sigma))) if random.random() < self.probability else image


class Solarize:
    def __init__(self, probability):
        self.probability = probability

    def __call__(self, image):
        return ImageOps.solarize(image) if random.random() < self.probability else image


class MultiCropTransform:
    def __init__(self, a):
        def transform(size, scale, blur, solarize=0.):
            return T.Compose([T.RandomResizedCrop(size, scale=scale, interpolation=T.InterpolationMode.BICUBIC),
                T.RandomHorizontalFlip(a.flip_prob), T.RandomApply([T.ColorJitter(*a.color_jitter)], p=a.jitter_prob),
                T.RandomGrayscale(a.gray_prob), GaussianBlur(blur, a.blur_sigma), Solarize(solarize),
                T.ToTensor(), T.Normalize((.485, .456, .406), (.229, .224, .225))])
        self.global1 = transform(a.global_size, a.global_scale, a.global_blur1)
        self.global2 = transform(a.global_size, a.global_scale, a.global_blur2, a.solarize_prob)
        self.local = transform(a.local_size, a.local_scale, a.local_blur)
        self.count = a.local_crops

    def __call__(self, image):
        return [self.global1(image), self.global2(image)] + [self.local(image) for _ in range(self.count)]


def init_dino_weights(module):
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        nn.init.trunc_normal_(module.weight, std=.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def build_backbone(a, teacher=False):
    normalize_model_config(a)
    if a.model_type == 'vit':
        from recurrent_vit5 import RecurrentViT5Small
        return RecurrentViT5Small(depth=a.vit_depth, repeats=a.vit_repeats,
            image_size=a.global_size, num_classes=0, architecture='vit5',
            model_size='tiny' if a.vit_model == 't' else 'small',
            midloop=a.midloop, itermode=a.itermode, dynamic_input=a.dynamic_input,
            attention_backend=a.attention_backend, grad_checkpointing=a.grad_checkpointing and not teacher,
            drop_path_rate=0. if teacher else a.drop_path_rate)
    model = RecurrentCNN(stage_depths=a.arr1, stage_repeats=a.arr2,
        convnext_version=a.convnext_version, conv_model=a.conv_model,
        drop_path_rate=0. if teacher else a.drop_path_rate)
    model.head = nn.Identity()
    return model


def feature_dim(backbone):
    return backbone.readout_width if hasattr(backbone, 'readout_width') else backbone.num_features


def backbone_features(backbone, images):
    output = backbone.forward_features(images)
    return output[0] if isinstance(output, tuple) else output


def load_teacher_state(path):
    # Hash and load the same open inode, even if training atomically replaces latest.
    with open(path, 'rb') as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
        stream.seek(0)
        state = torch.load(stream, map_location='cpu', weights_only=False)
    if state.get('format') == FORMAT:
        config = normalize_model_config(argparse.Namespace(**state['config']))
        weights = {k[len('backbone.'):]: v for k, v in state['teacher'].items() if k.startswith('backbone.')}
    elif state.get('format') == FORMAT + '_backbone':
        config = normalize_model_config(argparse.Namespace(**state['architecture']))
        weights = state['model']
    else:
        raise ValueError('Expected a full DINO checkpoint or exported teacher backbone')
    config.drop_path_rate = 0.
    source = dict(path=str(Path(path).resolve()), sha256=digest.hexdigest(), pretraining_epoch=state.get('epoch'),
                  epoch_known='epoch' in state, format=state['format'])
    return config, weights, source


def load_conv_teacher_state(path):
    config, weights, source = load_teacher_state(path)
    if config.model_type != 'conv':
        raise ValueError('Linear probing supports ConvNeXt only')
    return config, weights, source


def load_exported_backbone(payload):
    """Reconstruct a classifier-free backbone from teacher_backbone.pth."""
    from argparse import Namespace
    a = Namespace(**payload['architecture'])
    normalize_model_config(a)
    a.drop_path_rate = 0.
    backbone = build_backbone(a, teacher=True)
    backbone.load_state_dict(payload['model'], strict=True)
    return backbone.eval()


class DINOHead(nn.Module):
    def __init__(self, width, a):
        super().__init__()
        dims = [width] + [a.hidden_dim] * (a.head_layers - 1) + [a.bottleneck_dim]
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.GELU())
        self.mlp = nn.Sequential(*layers)
        self.mlp.apply(init_dino_weights)
        self.last_layer = nn.utils.parametrizations.weight_norm(nn.Linear(a.bottleneck_dim, a.out_dim, bias=False))
        with torch.no_grad():
            self.last_layer.parametrizations.weight.original0.fill_(1.)
        self.last_layer.parametrizations.weight.original0.requires_grad_(not a.norm_last_layer)

    def forward(self, x):
        return self.last_layer(F.normalize(self.mlp(x), dim=-1))


class MultiCropModel(nn.Module):
    def __init__(self, a, teacher=False):
        super().__init__()
        self.backbone = build_backbone(a, teacher=teacher)
        self.head = DINOHead(feature_dim(self.backbone), a)

    def forward(self, crops):
        # Group by resolution, then restore view ordering (including equal global/local sizes).
        groups = {}
        for i, crop in enumerate(crops):
            groups.setdefault(tuple(crop.shape[-2:]), []).append(i)
        features = [None] * len(crops)
        for indices in groups.values():
            batch = torch.cat([crops[i] for i in indices])
            output = backbone_features(self.backbone, batch)
            for i, chunk in zip(indices, output.split([len(crops[i]) for i in indices])):
                features[i] = chunk
        return self.head(torch.cat(features))


class DINOLoss(nn.Module):
    def __init__(self, out_dim, student_temp=.1, center_momentum=.9):
        super().__init__()
        self.student_temp, self.center_momentum = student_temp, center_momentum
        self.register_buffer('center', torch.zeros(1, out_dim))

    def forward(self, student, teacher, crops, temperature):
        s = (student.float() / self.student_temp).chunk(crops)
        t = F.softmax((teacher.float() - self.center) / temperature, dim=-1).detach().chunk(2)
        terms = [-(q * F.log_softmax(v, dim=-1)).sum(-1).mean()
                 for i, q in enumerate(t) for j, v in enumerate(s) if i != j]
        return torch.stack(terms).mean()

    @torch.no_grad()
    def update_center(self, total, count):
        count = total.new_tensor(float(count))
        if dist.is_initialized():
            dist.all_reduce(total)
            dist.all_reduce(count)
        self.center.mul_(self.center_momentum).add_(total / count, alpha=1 - self.center_momentum)


@torch.no_grad()
def update_teacher(student, teacher, momentum):
    for source, target in zip(student.parameters(), teacher.parameters()):
        target.mul_(momentum).add_(source, alpha=1 - momentum)


def cosine(start, end, index, length):
    return end + (start - end) * .5 * (1 + math.cos(math.pi * min(index / max(length - 1, 1), 1.)))


def schedules(a, index, windows):
    warm = a.warmup_epochs * windows
    total = a.epochs * windows
    lr = a.peak_lr * index / max(warm - 1, 1) if index < warm else cosine(a.peak_lr, a.min_lr, index - warm, total - warm)
    return lr, cosine(a.weight_decay, a.weight_decay_end, index, total), cosine(a.teacher_momentum, 1., index, total)


def temperature(a, epoch):
    if epoch < a.teacher_temp_warmup_epochs:
        return a.warmup_teacher_temp + (a.teacher_temp - a.warmup_teacher_temp) * epoch / max(a.teacher_temp_warmup_epochs - 1, 1)
    return a.teacher_temp


def optimizer_for(model, a):
    regular, exempt = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (exempt if name.endswith('.bias') or parameter.ndim == 1 else regular).append(parameter)
    return torch.optim.AdamW([{'params': regular, 'weight_decay': a.weight_decay},
                             {'params': exempt, 'weight_decay': 0.}], lr=a.peak_lr,
                            betas=(a.beta1, a.beta2), eps=a.adam_eps)


def autocast(a, device):
    return torch.autocast(device.type, dtype=getattr(torch, a.amp_dtype)) if a.amp_dtype != 'float32' else nullcontext()


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if state['cuda'] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda'])


def atomic_save(state, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(state, temporary)
    os.replace(temporary, path)


def sync_flag(value, device):
    flag = torch.tensor(int(value), device=device)
    if dist.is_initialized():
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    return bool(flag.item())


def seed_worker(_):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def knn_batch_sizes(a, datasets, rank):
    """Sizes of the kNN batches of this rank; the last batch of a split is usually shorter."""
    counts = [len(range(rank, len(dataset), a.world_size)) for dataset in datasets]
    return sorted({size for n in counts for size in (min(n, a.eval_batch_size), n % a.eval_batch_size)} - {0})


def compile_backbones(a, device, teacher, student=None, knn_sizes=(), fall_back=False):
    """Compile the backbones in place and build every graph of the run, on random images.

    Weights, gradients and random generators are left as they were. If this fails on any
    rank, every rank raises or, with fall_back, returns to the original code and sets
    a.compile to False.
    """
    state, error, summary = rng_state(), None, ''
    try:
        summary = build_graphs(a, device, teacher, student, knn_sizes)
    except Exception as exc:
        error = exc
    restore_rng(state)
    messages = [error and f'{type(error).__name__}: {error}']
    if dist.is_initialized():
        messages *= dist.get_world_size()
        dist.all_gather_object(messages, messages[0])
    if any(messages):
        reason = '--compile failed before the first batch\n' + '\n'.join(
            f'rank {rank}: {message}' for rank, message in enumerate(messages) if message)
        if not fall_back:
            raise RuntimeError(reason) from error
        error = None  # its traceback holds the images
        a.compile = False
        models = [model for model in (teacher, student) if model is not None]
        for model in models:
            model.zero_grad(set_to_none=True)
        restore_original_code([model.backbone for model in models])
        summary = ('WARNING: Running the original, slower code, because compilation could not be set up '
                   '(--no-compile skips the attempt, --compile stops instead): ' + textwrap.shorten(reason, 1000))
    if not dist.is_initialized() or dist.get_rank() == 0:
        print(summary, flush=True)


def build_graphs(a, device, teacher, student, knn_sizes):
    compiler = configure_compiler()
    crops, images = [], []
    if student is not None:
        sizes = [a.global_size] * 2 + [a.local_size] * a.local_crops
        crops = [torch.randn(a.batch_size, 3, size, size, device=device) for size in sizes]
    if knn_sizes:
        images = torch.randn(max(knn_sizes), 3, 224, 224, device=device)

    def outputs(train):
        torch.manual_seed(a.seed)  # the same DropPath masks for the original and the compiled blocks
        with autocast(a, device):
            with torch.no_grad():
                result = [backbone_features(teacher.backbone, images[:size]) for size in knn_sizes]
                if student is not None:
                    result.append(teacher(crops[:2]))
            if student is not None:
                with torch.set_grad_enabled(train):
                    result.append(student(crops))
        if train and student is not None:
            result[-1].sum().backward()
            student.zero_grad(set_to_none=True)
        # Groups to compare: kNN features, teacher logits, student logits of global and of local crops.
        groups = [torch.cat(result[:len(knn_sizes)])] if knn_sizes else []
        if student is not None:
            groups += [result[-2], *result[-1].detach().tensor_split([2 * a.batch_size])]
        return [group.float() for group in groups if len(group)]

    start, graphs = time.monotonic(), compiled_graphs()
    expected = outputs(train=False)
    for model in filter(None, (teacher, student)):
        compile_model(model.backbone)
    # The median over the images: rounding in half precision can move a single image much further.
    difference = max(((x - y).norm(dim=1) / y.norm(dim=1)).median().item() for x, y in zip(outputs(train=True), expected))
    graphs = compiled_graphs() - graphs
    # Rounding gives about 3e-5 in float32 and up to 0.05 in half precision.
    if not difference < (.001 if a.amp_dtype == 'float32' else .1):
        raise RuntimeError(f'compiled and original outputs differ by {difference:.2g}')
    if not compiled_graphs():
        raise RuntimeError('nothing was compiled; is TORCH_COMPILE_DISABLE or TORCHDYNAMO_DISABLE set?')
    return (f'Compiled {graphs} graphs in {time.monotonic() - start:.0f} s; '
            f'median relative output difference from the original {difference:.1e}; compiler={compiler}')


def train_epoch(a, student, teacher, criterion, optimizer, scaler, loader, epoch, device, index, successful):
    student.train()
    teacher.eval()
    raw = student.module if isinstance(student, DDP) else student
    windows = len(loader) // a.grad_accum_steps
    if windows == 0:
        raise ValueError('dataset cannot form one complete accumulation window')
    iterator = iter(loader)
    start = time.monotonic()
    loss_sum = entropy_sum = grad_sum = 0.
    overflows = completed = 0
    temp = temperature(a, epoch)
    for _ in range(windows):
        if sync_flag(STOP, device):
            return None, index, successful
        lr, wd, momentum = schedules(a, index, windows)
        for group in optimizer.param_groups:
            group['lr'] = lr
        optimizer.param_groups[0]['weight_decay'] = wd
        optimizer.zero_grad(set_to_none=True)
        center_sum = torch.zeros_like(criterion.center)
        count = 0
        for micro in range(a.grad_accum_steps):
            images, _ = next(iterator)
            images = [image.to(device, non_blocking=True) for image in images]
            sync = student.no_sync() if isinstance(student, DDP) and micro < a.grad_accum_steps - 1 else nullcontext()
            with sync:
                with autocast(a, device):
                    with torch.no_grad():
                        teacher_output = teacher(images[:2])
                    output = student(images)
                loss = criterion(output, teacher_output, len(images), temp)
                if sync_flag(not torch.isfinite(loss).item(), device):
                    raise FloatingPointError('nonfinite DINO loss on at least one rank')
                scaler.scale(loss / a.grad_accum_steps).backward()
            with torch.no_grad():
                logits = teacher_output.float()
                center_sum += logits.sum(0, keepdim=True)
                count += len(logits)
                probs = F.softmax((logits - criterion.center) / temp, -1)
                entropy_sum += float(-(probs * probs.clamp_min(1e-30).log()).sum(-1).mean()) / a.grad_accum_steps
                loss_sum += loss.item() / a.grad_accum_steps
        scaler.unscale_(optimizer)
        finite = torch.stack([torch.isfinite(p.grad).all() for p in raw.parameters() if p.grad is not None]).all().item()
        overflow = sync_flag(not finite, device)
        if overflow:
            overflows += 1
            if not scaler.is_enabled():
                raise FloatingPointError('nonfinite gradients without FP16 scaler')
            scaler.update(new_scale=scaler.get_scale() * .5)
        else:
            norms = []
            for parameter in raw.parameters():
                if parameter.grad is not None:
                    norms.append(parameter.grad.float().norm())
                    if a.clip_grad:
                        nn.utils.clip_grad_norm_([parameter], a.clip_grad)
            grad_sum += float(torch.stack(norms).norm()) if norms else 0.
            if epoch < a.freeze_last_layer:
                for parameter in raw.head.last_layer.parameters():
                    parameter.grad = None
            scaler.step(optimizer)
            scaler.update()
            update_teacher(raw, teacher, momentum)
            criterion.update_center(center_sum, count)
            successful += 1
        index += 1
        completed += 1
        if a.log_every and completed % a.log_every == 0 and (not dist.is_initialized() or dist.get_rank() == 0):
            print(json.dumps(dict(epoch=epoch, window=completed, windows=windows,
                                  loss=loss_sum / completed, lr=lr, overflow_windows=overflows)), flush=True)
    stats = torch.tensor([loss_sum, entropy_sum, grad_sum], device=device, dtype=torch.float64)
    if dist.is_initialized():
        dist.all_reduce(stats)
    stats /= completed * a.world_size
    if device.type == 'cuda':
        torch.cuda.synchronize()
    return dict(loss=stats[0].item(), teacher_entropy=stats[1].item(), grad_norm=stats[2].item(),
                lr=lr, weight_decay=wd, teacher_temperature=temp, teacher_momentum=momentum,
                center_norm=criterion.center.norm().item(), overflow_windows=overflows,
                successful_updates=successful, schedule_index=index,
                images_per_second=completed * a.global_batch_size / (time.monotonic() - start),
                peak_memory_bytes=torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else 0,
                dropped_microbatches=len(loader) % a.grad_accum_steps), index, successful


@torch.no_grad()
def weighted_knn(bank, labels, queries, targets, k=20, temperature=.07, query_chunk=256, bank_chunk=16384, device='cpu', *, return_predictions=False):
    if not 0 < k <= len(bank) or not len(queries):
        raise ValueError('k must fit feature bank and queries must be nonempty')
    classes = int(max(labels.max(), targets.max())) + 1
    predictions = []
    correct = torch.zeros(2, dtype=torch.float64)
    for start in range(0, len(queries), query_chunk):
        query = queries[start:start + query_chunk].to(device)
        best_values = query.new_empty((len(query), 0))
        best_indices = torch.empty((len(query), 0), dtype=torch.long, device=device)
        for offset in range(0, len(bank), bank_chunk):
            similarities = query @ bank[offset:offset + bank_chunk].to(device).T
            values, indices = similarities.topk(min(k, similarities.shape[1]), dim=1)
            values = torch.cat((best_values, values), 1)
            indices = torch.cat((best_indices, indices + offset), 1)
            best_values, selected = values.topk(min(k, values.shape[1]), dim=1)
            best_indices = indices.gather(1, selected)
        neighbors = labels[best_indices.cpu()].to(device)
        votes = query.new_zeros((len(query), classes))
        weights = ((best_values - best_values.max(1, keepdim=True).values) / temperature).exp()
        votes.scatter_add_(1, neighbors, weights)
        prediction = votes.topk(min(5, classes), dim=1).indices.cpu()
        if return_predictions:
            predictions.append(prediction)
        truth = targets[start:start + len(query), None]
        correct[0] += (prediction[:, :1] == truth).any(1).sum()
        correct[1] += (prediction == truth).any(1).sum()
    result = {'top1': float(correct[0] * 100 / len(queries)), 'top5': float(correct[1] * 100 / len(queries))}
    if return_predictions:
        result['predictions'] = torch.cat(predictions)
    return result


def subset_random(dataset, limit, seed):
    if limit and limit < len(dataset):
        indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed))[:limit].tolist()
        return Subset(dataset, indices)
    return dataset


def knn_datasets(a):
    transform = T.Compose([T.Resize(256, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224),
                           T.ToTensor(), T.Normalize((.485, .456, .406), (.229, .224, .225))])
    datasets = [NumericImageFolder(Path(a.data_root) / split, transform) for split in ('train', 'val')]
    if datasets[0].class_to_idx != datasets[1].class_to_idx:
        raise ValueError('train/val class mappings differ')
    datasets = [subset_random(ds, limit, a.seed) for ds, limit in zip(datasets, (a.knn_train_limit, a.knn_val_limit))]
    if not 0 < a.knn_k <= len(datasets[0]) or not len(datasets[1]):
        raise ValueError('k must fit feature bank and validation set must be nonempty')
    return datasets


@torch.no_grad()
def evaluate_knn(a, teacher, device, rank, datasets=None, *, return_predictions=False):
    if return_predictions and a.world_size != 1:
        raise ValueError('Ordered validation predictions require single-process evaluation')
    state = rng_state()
    was_training = teacher.training
    teacher.eval()
    try:
        if datasets is None:
            datasets = knn_datasets(a)
        # Each rank writes its own disjoint CPU feature shard; shared output directory is required.
        for split, dataset in zip(('train', 'val'), datasets):
            local = Subset(dataset, list(range(rank, len(dataset), a.world_size)))
            loader = DataLoader(local, batch_size=a.eval_batch_size, num_workers=a.workers, worker_init_fn=seed_worker)
            features, labels = [], []
            for images, target in loader:
                with autocast(a, device):
                    output = backbone_features(teacher.backbone, images.to(device))
                features.append(F.normalize(output.float(), dim=1).cpu())
                labels.append(target)
            payload = (torch.cat(features) if features else torch.empty(0, feature_dim(teacher.backbone)),
                       torch.cat(labels) if labels else torch.empty(0, dtype=torch.long))
            atomic_save(payload, Path(a.output_dir) / f'knn_{split}_rank{rank}.pth')
        if dist.is_initialized():
            dist.barrier()
        result = None
        if rank == 0:
            merged = []
            for split in ('train', 'val'):
                shards = [torch.load(Path(a.output_dir) / f'knn_{split}_rank{r}.pth', weights_only=True) for r in range(a.world_size)]
                merged.append((torch.cat([s[0] for s in shards]), torch.cat([s[1] for s in shards])))
            result = weighted_knn(*merged[0], *merged[1], a.knn_k, a.knn_temperature, a.query_chunk, a.bank_chunk, device,
                                  return_predictions=return_predictions)
            result.update(train_samples=len(datasets[0]), val_samples=len(datasets[1]))
        if dist.is_initialized():
            values = [result]
            dist.broadcast_object_list(values, src=0)
            result = values[0]
        for split in ('train', 'val'):
            (Path(a.output_dir) / f'knn_{split}_rank{rank}.pth').unlink()
        return result
    finally:
        teacher.train(was_training)
        restore_rng(state)


def load_checkpoint(path):
    state = torch.load(path, map_location='cpu', weights_only=False)
    if state.get('format') != FORMAT:
        raise ValueError('not a DINO training checkpoint')
    return state


def restore_arguments(a, checkpoint):
    saved = normalize_model_config(argparse.Namespace(**checkpoint['config']))
    normalize_model_config(a)
    if a.model_type != saved.model_type:
        raise ValueError('resume configuration mismatch: model_type')
    if a.model_type == 'vit' and a.vit_model != saved.vit_model:
        raise ValueError('resume configuration mismatch: vit_model')
    current_values = dict(architecture_config(a), **training_config(a))
    saved_values = dict(architecture_config(saved), **training_config(saved))
    differences = [key for key in current_values if json.dumps(current_values[key]) != json.dumps(saved_values.get(key))]
    if differences:
        raise ValueError('resume configuration mismatch: ' + ', '.join(sorted(differences)))
    saved = vars(saved)
    for key in ('output_dir', 'wandb_project', 'wandb_name', 'run_id'):
        setattr(a, key, saved[key])


def request_stop(signum, frame):
    global STOP
    STOP = True


def run(a):
    if a.checkpoint and not a.eval_only:
        raise ValueError('--checkpoint is for --eval-only; use --resume for training')
    if a.resume and (a.checkpoint or a.eval_only):
        raise ValueError('--resume cannot be combined with --checkpoint or --eval-only')
    world, rank, local = (int(os.environ.get(k, default)) for k, default in [('WORLD_SIZE', '1'), ('RANK', '0'), ('LOCAL_RANK', '0')])
    checkpoint = load_checkpoint(a.resume or a.checkpoint) if (a.resume or a.checkpoint) else None
    if a.eval_only:
        if checkpoint is None:
            raise ValueError('--eval-only requires --checkpoint')
        saved = normalize_model_config(argparse.Namespace(**checkpoint['config']))
        for key, value in export_architecture(saved).items():
            setattr(a, key, value)
    if a.resume and a.batch_size == 0:
        # Auto defaults must never alter the original run's accumulation semantics.
        a.batch_size = checkpoint['config']['batch_size']
        a.batch_size_source = 'resume'
    resolve_config(a, world)
    if a.resume and not a.eval_only:
        restore_arguments(a, checkpoint)
    else:
        names(a)
    if a.dry_run:
        print(json.dumps(vars(a), indent=2))
        return
    device = torch.device('cuda', local) if torch.cuda.is_available() else torch.device('cpu')
    fall_back = resolve_compile(a, cuda=device.type == 'cuda', convnext=a.model_type == 'conv')
    if device.type == 'cpu' and a.amp_dtype == 'float16':
        raise ValueError('CPU execution requires --amp-dtype float32 or bfloat16')
    if device.type == 'cuda':
        torch.cuda.set_device(device)
        if a.amp_dtype == 'bfloat16' and not torch.cuda.is_bf16_supported():
            raise RuntimeError('BF16 AMP requires a CUDA device with BF16 support')
    if world > 1:
        dist.init_process_group('nccl' if device.type == 'cuda' else 'gloo')
        # Rank zero owns the run identity and shared filesystem destination.
        shared = [{key: getattr(a, key) for key in ('run_id', 'output_dir', 'wandb_project', 'wandb_name')} if rank == 0 else None]
        dist.broadcast_object_list(shared, src=0)
        for key, value in shared[0].items():
            setattr(a, key, value)
    for sig in (signal.SIGTERM, signal.SIGUSR1, signal.SIGINT):
        signal.signal(sig, request_stop)
    random.seed(a.seed + rank)
    np.random.seed(a.seed + rank)
    torch.manual_seed(a.seed + rank)
    if a.smoke_test:
        torch.set_num_threads(1)
    output = Path(a.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    student = MultiCropModel(a).to(device)
    if world > 1:
        student = DDP(student, device_ids=[local] if device.type == 'cuda' else None)
    raw = student.module if isinstance(student, DDP) else student
    teacher = MultiCropModel(a, teacher=True).to(device)
    teacher.load_state_dict(raw.state_dict())
    teacher.requires_grad_(False)
    teacher.eval()
    if rank == 0:
        print(f'model_type={a.model_type} backbone_parameters={sum(p.numel() for p in raw.backbone.parameters())} '
              f'dino_head_parameters={sum(p.numel() for p in raw.head.parameters())} '
              f'block_applications={getattr(raw.backbone, "block_applications", "unknown")}', flush=True)
    if a.eval_only:
        teacher.load_state_dict(checkpoint['teacher'])
        datasets = knn_datasets(a)
        if a.compile:
            compile_backbones(a, device, teacher, knn_sizes=knn_batch_sizes(a, datasets, rank), fall_back=fall_back)
        if rank == 0:
            print(f'compile={a.compile}', flush=True)
        result = evaluate_knn(a, teacher, device, rank, datasets)
        if rank == 0:
            print(json.dumps(result))
            (output / 'knn.json').write_text(json.dumps(result, indent=2))
        return
    criterion = DINOLoss(a.out_dim, a.student_temp, a.center_momentum).to(device)
    optimizer = optimizer_for(raw, a)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda' and a.amp_dtype == 'float16')
    dataset = NumericImageFolder(Path(a.data_root) / 'train', MultiCropTransform(a))
    dataset = subset_random(dataset, a.limit_train, a.seed)
    sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=True, seed=a.seed, drop_last=True)
    # Explicit generator is reseeded each epoch; workers do not persist across epochs.
    generator = torch.Generator()
    loader = DataLoader(dataset, batch_size=a.batch_size, sampler=sampler, num_workers=a.workers,
                        pin_memory=device.type == 'cuda', drop_last=True, worker_init_fn=seed_worker, generator=generator)
    windows = len(loader) // a.grad_accum_steps
    if not windows:
        raise ValueError('dataset cannot form one complete accumulation window')
    epoch_start = index = successful = 0
    best = -1.
    if checkpoint:
        if checkpoint['windows_per_epoch'] != windows:
            raise ValueError('dataset length changed since checkpoint')
        raw.load_state_dict(checkpoint['student'])
        teacher.load_state_dict(checkpoint['teacher'])
        criterion.load_state_dict(checkpoint['criterion'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        scaler.load_state_dict(checkpoint['scaler'])
        epoch_start, index, successful = checkpoint['epoch'], checkpoint['schedule_index'], checkpoint['successful_updates']
        best = checkpoint['best_knn']
        restore_rng(checkpoint['rng'][rank])
    datasets = None
    if a.compile:
        if a.knn_every:
            datasets = knn_datasets(a)
        compile_backbones(a, device, teacher, raw, knn_batch_sizes(a, datasets, rank) if datasets else (), fall_back)
        graphs = compiled_graphs()
    tracker = None
    before_logging = rng_state()
    if rank == 0:
        (output / 'config.json').write_text(json.dumps(vars(a), indent=2))
        print(json.dumps(vars(a), indent=2), flush=True)
        if a.wandb_mode != 'disabled':
            import wandb
            tracker = wandb.init(project=a.wandb_project, name=a.wandb_name, entity=a.wandb_entity or None,
                                 id=a.run_id, resume='allow', mode=a.wandb_mode, config=vars(a), dir=str(output))
        if a.resume and (output / 'metrics.jsonl').exists():
            records = [json.loads(line) for line in (output / 'metrics.jsonl').read_text().splitlines()]
            (output / 'metrics.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in records if r['epoch'] < epoch_start))
    restore_rng(before_logging)
    for epoch in range(epoch_start, a.epochs):
        sampler.set_epoch(epoch)
        generator.manual_seed(a.seed + epoch * world + rank)
        metrics, index, successful = train_epoch(a, student, teacher, criterion, optimizer, scaler, loader, epoch, device, index, successful)
        if metrics is None:
            if rank == 0:
                print('Stop requested; resume from the last completed epoch checkpoint.', flush=True)
            break
        metrics['epoch'] = epoch
        improved = False
        if a.knn_every and ((epoch + 1) % a.knn_every == 0 or epoch + 1 == a.epochs):
            metrics['knn'] = evaluate_knn(a, teacher, device, rank, datasets)
            improved = metrics['knn']['top1'] > best
            best = max(best, metrics['knn']['top1'])
        if a.compile and compiled_graphs() > graphs:
            print(f'rank {rank}: compiled {compiled_graphs() - graphs} more graphs in epoch {epoch}; expected none', flush=True)
            graphs = compiled_graphs()
        states = [None] * world
        if dist.is_initialized():
            dist.all_gather_object(states, rng_state())
        else:
            states[0] = rng_state()
        if rank == 0:
            state = dict(format=FORMAT, config=vars(a), student=raw.state_dict(), teacher=teacher.state_dict(),
                         criterion=criterion.state_dict(), optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                         epoch=epoch + 1, schedule_index=index, successful_updates=successful,
                         windows_per_epoch=windows, best_knn=best, rng=states)
            atomic_save(state, output / 'checkpoint_latest.pth')
            if a.save_every and (epoch + 1) % a.save_every == 0:
                atomic_save(state, output / f'checkpoint_{epoch + 1:04d}.pth')
            if improved:
                atomic_save(state, output / 'checkpoint_best_knn.pth')
            atomic_save(dict(format=FORMAT + '_backbone', model=teacher.backbone.state_dict(),
                             architecture=export_architecture(a)), output / 'teacher_backbone.pth')
            with (output / 'metrics.jsonl').open('a') as stream:
                stream.write(json.dumps(metrics) + '\n')
            print(json.dumps(metrics), flush=True)
            if tracker:
                tracker.log(metrics, step=epoch + 1)
        if dist.is_initialized():
            dist.barrier()
        restore_rng(states[rank])
    if tracker:
        tracker.finish()


def main(argv=None):
    try:
        run(parse_args(argv))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
