"""Offline, fixed-basis spatial PCA and recurrence diagnostics for DINO teachers.

See docs/looped_dino_pca.md. No training forward or checkpoint is modified.
"""
import argparse
from contextlib import nullcontext
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import textwrap
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

import imagenet_recurrent_cnn_dino as dino
from imagenet_data import NumericImageFolder
from recurrent_cnn import RepeatedStage


OFFICIAL_COMMIT = '7c446df5b9f45747937fb0d72314eb9f7b66930a'
OFFICIAL_URL = ('https://dl.fbaipublicfiles.com/dino/'
                'dino_deitsmall16_pretrain/dino_deitsmall16_pretrain.pth')
ROOT = Path(__file__).resolve().parents[1]
MEAN = np.array([.485, .456, .406], dtype=np.float32)
STD = np.array([.229, .224, .225], dtype=np.float32)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)


def finite(x):
    if not torch.isfinite(x).all():
        raise ValueError('Nonfinite spatial features')


class Moments:
    """Merge centered FP64 batch moments, without retaining dense feature banks."""
    def __init__(self):
        self.n = 0
        self.mean = self.m2 = None

    def update(self, x):
        x = x.detach().to(device='cpu', dtype=torch.float64)
        finite(x)
        if x.ndim != 2 or not len(x):
            raise ValueError('Moments require a nonempty N x C array')
        n, mean = len(x), x.mean(0)
        centered = x - mean
        m2 = centered.T @ centered
        if self.n:
            delta = mean - self.mean
            m2 += self.m2 + torch.outer(delta, delta) * (self.n * n / (self.n + n))
            mean = self.mean + delta * (n / (self.n + n))
        self.n += n
        self.mean, self.m2 = mean, m2

    def pca(self, dimensions=3, whiten=0.):
        if self.n < 2:
            raise ValueError('PCA requires at least two spatial samples')
        covariance = self.m2 / self.n
        values, vectors = torch.linalg.eigh(covariance)
        values, vectors = values.flip(0).clamp_min(0), vectors.flip(1)
        tolerance = float(values[0]) * max(self.n, len(values)) * torch.finfo(torch.float64).eps
        values[values <= tolerance] = 0
        # Fix sign reproducibly; repeated eigenvalues still define a nonunique subspace.
        columns = torch.arange(vectors.shape[1])
        signs = vectors[vectors.abs().argmax(0), columns].sign()
        vectors *= signs
        total = float(values.sum())
        probabilities = values / total if total else torch.zeros_like(values)
        effective_rank = float(torch.exp(-(probabilities[probabilities > 0] *
                                          probabilities[probabilities > 0].log()).sum())) if total else 0.
        components = vectors[:, :dimensions].clone()
        scale = torch.ones(min(dimensions, len(values)), dtype=torch.float64)
        if whiten:
            scale = values[:dimensions].clamp_min(float(values[0]) * 1e-5).pow(-whiten) if total else scale * 0
        if not total:
            components.zero_()
        return dict(mean=self.mean.numpy(), components=components.numpy(), scale=scale.numpy(),
                    eigenvalues=values.numpy(), explained_variance_ratio=probabilities.numpy(),
                    total_variance=total, effective_rank=effective_rank,
                    rank=int((values > 0).sum()),
                    dimensions_90=int(torch.searchsorted(probabilities.cumsum(0), .9)) + 1 if total else 0,
                    n=self.n, whiten=whiten)


def fit_pca(x, whiten=0.):
    moments = Moments()
    moments.update(torch.as_tensor(x).reshape(-1, x.shape[-1]))
    return moments.pca(whiten=whiten)


def project(x, pca):
    return ((np.asarray(x, dtype=np.float64) - pca['mean']) @ pca['components']) * pca['scale']


def color_limits(scores):
    return np.percentile(scores.reshape(-1, scores.shape[-1]), [1, 99], axis=0)


def to_rgb(scores, limits):
    width = limits[1] - limits[0]
    rgb = np.full_like(scores, .5)
    np.divide(scores - limits[0], width, out=rgb, where=width > 1e-12)
    rgb = np.clip(rgb, 0, 1)
    if rgb.shape[-1] < 3:
        rgb = np.pad(rgb, [(0, 0)] * (rgb.ndim - 1) + [(0, 3 - rgb.shape[-1])], constant_values=.5)
    return rgb.astype(np.float32)


class TapStatistics:
    def __init__(self):
        self.moments = Moments()
        self.norms = []  # At most sampled positions, never dense feature vectors.

    def update(self, x):
        self.moments.update(x)
        self.norms.append(x.detach().to(device='cpu', dtype=torch.float64).norm(dim=-1).numpy())

    def result(self):
        pca = self.moments.pca()
        norms = np.concatenate(self.norms)
        counts, edges = np.histogram(norms, bins=32)
        return dict(samples=pca['n'], pc1_ratio=float(pca['explained_variance_ratio'][0]),
                    pc3_ratio=float(pca['explained_variance_ratio'][:3].sum()),
                    dimensions_90=pca['dimensions_90'], rank=pca['rank'],
                    effective_rank=pca['effective_rank'], total_variance=pca['total_variance'],
                    eigenvalues=pca['eigenvalues'].tolist(),
                    norm=dict(mean=float(norms.mean()), std=float(norms.std()), min=float(norms.min()),
                              max=float(norms.max()), histogram=counts.tolist(), edges=edges.tolist()))


class PairStatistics:
    def __init__(self):
        self.joint = Moments()
        self.cosine_sum = self.cosine_count = self.relative_sum = self.images = 0

    def update(self, previous, current):
        previous, current = previous.double().cpu(), current.double().cpu()
        self.joint.update(torch.cat([previous.flatten(0, 1), current.flatten(0, 1)], dim=1))
        pnorm, cnorm = previous.norm(dim=-1), current.norm(dim=-1)
        valid = (pnorm > 1e-12) & (cnorm > 1e-12)
        self.cosine_sum += float(((previous * current).sum(-1)[valid] / (pnorm * cnorm)[valid]).sum())
        self.cosine_count += int(valid.sum())
        denom = previous.flatten(1).norm(dim=1)
        valid_image = denom > 1e-12
        self.relative_sum += float(((current - previous).flatten(1).norm(dim=1)[valid_image] /
                                    denom[valid_image]).sum())
        self.images += int(valid_image.sum())

    def result(self):
        c = len(self.joint.mean) // 2
        matrix = self.joint.m2
        denominator = float(matrix[:c, :c].norm() * matrix[c:, c:].norm())
        return dict(linear_cka=float(matrix[:c, c:].square().sum()) / denominator if denominator > 0 else None,
                    mean_cosine=self.cosine_sum / self.cosine_count if self.cosine_count else None,
                    relative_l2=self.relative_sum / self.images if self.images else None,
                    valid_cosine_positions=self.cosine_count, valid_relative_images=self.images)


def vit_schedule(model):
    """Describe actual block calls, and choose loop endpoints without relabeling layerwise calls."""
    depth, repeats = model.depth, model.repeats
    sequence = []
    middle = list(range(1, depth - 1)) if model.midloop else list(range(depth))
    if model.midloop:
        sequence.append((0, 1, 'prefix', True))
    if model.itermode == 'blockwise':
        for repeat in range(1, repeats + 1):
            sequence.extend((block, repeat, 'loop', j == len(middle) - 1)
                            for j, block in enumerate(middle))
    else:
        sequence.extend((block, repeat, 'block_repeat', True)
                        for block in middle for repeat in range(1, repeats + 1))
    if model.midloop and depth > 1:
        sequence.append((depth - 1, 1, 'suffix', True))
    return [dict(stage='vit', block_index=block + 1, repeat=repeat, kind=kind, observe=observe,
                 expanded_index=i + 1,
                 label=(f'loop {repeat}' if kind == 'loop' else
                        f'block {block + 1} / repeat {repeat}' if kind == 'block_repeat' else kind))
            for i, (block, repeat, kind, observe) in enumerate(sequence)]


def describe_taps(model, kind):
    if kind == 'official':
        taps = [dict(stage='vit', block_index=12, repeat=1, kind='reference',
                     expanded_index=12, label='DINOv1 final', feature_location='final_norm_patch')]
    elif kind == 'vit':
        taps = [dict(tap, feature_location='block_output_then_final_norm_patch')
                for tap in vit_schedule(model) if tap['observe']]
    else:
        taps, expanded = [], 0
        for stage_index, stage in enumerate((m for m in model.features if isinstance(m, RepeatedStage)), 1):
            for repeat, group in enumerate(stage.execution_groups, 1):
                expanded += len(group)
                taps.append(dict(stage=f'stage{stage_index}', block_index=group[-1] + 1,
                                 block_indices=[i + 1 for i in group], repeat=repeat,
                                 kind='stage_pass', expanded_index=expanded, label=f'pass {repeat}',
                                 feature_location='stage_pass_output'))
    for i, tap in enumerate(taps):
        tap['id'] = f't{i:03d}'
    return taps


@torch.inference_mode()
def extract_spatial(model, kind, images, callback):
    """Stream borrowed NHWC snapshots to callback; hook removal is exception-safe."""
    taps = describe_taps(model, kind)
    if kind == 'conv':
        lookup = {(int(t['stage'][5:]), t['repeat']): t for t in taps}
        observed = []
        def observe(stage, repeat, final, features):
            tap = lookup[(stage, repeat)]
            observed.append(tap['id'])
            callback(tap, features.permute(0, 2, 3, 1))
        result = model.forward_spatial_features(images, feature_observer=observe)
        if observed != [t['id'] for t in taps]:
            raise RuntimeError('Unexpected CNN execution order')
        return result
    if kind == 'official':
        tokens = model.get_intermediate_layers(images, n=1)[0]
        h, w = images.shape[-2] // 16, images.shape[-1] // 16
        if tokens.shape[1] != 1 + h * w:
            raise ValueError('Unexpected official DINO token layout')
        callback(taps[0], tokens[:, 1:].reshape(len(images), h, w, -1))
        return tokens[:, 0]
    schedule, cursor = vit_schedule(model), 0
    lookup = {t['expanded_index']: t for t in taps}
    h, w = images.shape[-2] // 16, images.shape[-1] // 16
    def observe(block_index):
        def hook(module, inputs, output):
            nonlocal cursor
            if cursor >= len(schedule) or schedule[cursor]['block_index'] != block_index:
                raise RuntimeError('Unexpected ViT execution order')
            position = schedule[cursor]
            cursor += 1
            if position['observe']:
                if output.shape[1] != 1 + h * w + model.num_registers:
                    raise ValueError('Unexpected local ViT token layout')
                features = model.norm(output)[:, 1:1 + h * w].reshape(len(images), h, w, -1)
                callback(lookup[position['expanded_index']], features)
        return hook
    handles = [block.register_forward_hook(observe(i + 1)) for i, block in enumerate(model.blocks)]
    try:
        result = model.forward_features(images)
        if cursor != len(schedule):
            raise RuntimeError('Missing ViT block applications')
        return result
    finally:
        for handle in handles:
            handle.remove()


def load_local(path):
    path = Path(path).expanduser().resolve()
    before = path.stat()
    digest = sha256(path)
    # Repository training snapshots contain NumPy/Python RNG state as well as tensors.
    # Match the existing trainer/diagnostics loader for these trusted local checkpoints.
    state = torch.load(path, map_location='cpu', weights_only=False)
    after = path.stat()
    if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
        raise RuntimeError('Checkpoint changed while loading; use a stable numbered snapshot')
    if 'architecture' in state and 'model' in state:
        architecture = dict(state['architecture'])
        if architecture.get('model_type') == 'vit':
            architecture.setdefault('vit_model', 't')
        state = dict(state, architecture=architecture)
        model = dino.load_exported_backbone(state)
        size = architecture.get('global_size', 224)
        key = 'model'
    elif state.get('format') == dino.FORMAT and 'config' in state and 'teacher' in state:
        config = argparse.Namespace(**state['config'])
        if getattr(config, 'model_type', 'conv') == 'vit' and not hasattr(config, 'vit_model'):
            config.vit_model = 't'
        config = dino.normalize_model_config(config)
        # Strictly check the entire teacher, including the saved projection head.
        teacher = dino.MultiCropModel(config, teacher=True)
        teacher.load_state_dict(state['teacher'], strict=True)
        model = teacher.backbone
        architecture, size, key = dino.export_architecture(config), config.global_size, 'teacher'
    else:
        raise ValueError(f'Unsupported DINO checkpoint: {path}')
    kind = architecture.get('model_type', 'conv')
    metadata = dict(path=str(path), sha256=digest, epoch=state.get('epoch'), weight_key=key,
                    architecture=architecture, model_type=kind, input_size=size)
    return model.requires_grad_(False).eval(), kind, metadata


def official_source(path):
    """Load only the pinned official architecture, isolated from repo/global `utils`."""
    path = Path(path).expanduser()
    expected = json.loads((ROOT / 'third_party/dino_v1/source.json').read_text())
    if not path.is_file():
        raise FileNotFoundError(f'Missing official DINO source: {path}')
    if sha256(path) != expected['vision_transformer_sha256']:
        raise ValueError(f'Official source must match DINO commit {OFFICIAL_COMMIT}')
    spec = importlib.util.spec_from_file_location('_looped_pca_official_dino', path)
    module = importlib.util.module_from_spec(spec)
    # This is initialization only: every parameter is subsequently strictly loaded.
    source = path.read_text().replace('from utils import trunc_normal_', 'from torch.nn.init import trunc_normal_')
    exec(compile(source, str(path), 'exec'), module.__dict__)
    return module


def load_official(source, weights, size):
    source = Path(source).expanduser().resolve()
    module = official_source(source)
    weights = Path(weights).expanduser().resolve()
    if not weights.is_file():
        raise FileNotFoundError(f'Missing official DINOv1 weights: {weights}. Download {OFFICIAL_URL}')
    model = module.vit_small(patch_size=16, num_classes=0)
    model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True), strict=True)
    return model.requires_grad_(False).eval(), 'official', dict(
        path=str(weights), sha256=sha256(weights), epoch=None, weight_key='backbone',
        model_type='official', input_size=size, source_commit=OFFICIAL_COMMIT,
        source_path=str(source), source_sha256=sha256(source), weights_url=OFFICIAL_URL,
        initialization_import='torch.nn.init.trunc_normal_; all parameters strictly loaded',
        architecture=dict(name='dino_vits16', depth=12, width=384, patch_size=16, registers=0))


def select_samples(dataset, args):
    groups = {}
    for i, label in enumerate(dataset.targets):
        groups.setdefault(label, []).append(i)
    rng = np.random.default_rng(args.seed)
    shuffled = {label: rng.permutation(indices).tolist() for label, indices in sorted(groups.items())}
    statistics = [i for indices in shuffled.values() for i in indices[:args.stats_per_class]]
    if args.vis_manifest:
        paths = json.loads(Path(args.vis_manifest).read_text())
        if not isinstance(paths, list) or not paths or not all(isinstance(p, str) for p in paths):
            raise ValueError('Visual manifest must be a nonempty JSON list of paths relative to val/')
        lookup = {str(Path(p).relative_to(dataset.root)): i for i, (p, _) in enumerate(dataset.samples)}
        visual = [lookup[p] for p in paths]
        if len(set(visual)) != len(visual):
            raise ValueError('Duplicate visual image paths')
    else:
        eligible = [label for label, indices in shuffled.items() if len(indices) >= args.vis_per_class]
        if not eligible:
            raise ValueError('No class has enough visual images; reduce --vis-per-class')
        labels = rng.permutation(eligible)[:args.vis_classes]
        visual = [i for label in labels for i in shuffled[int(label)][:args.vis_per_class]]
    return statistics, visual


def transform(size):
    return T.Compose([T.Resize(int(size / .875), interpolation=T.InterpolationMode.BICUBIC),
                      T.CenterCrop(size), T.ToTensor(), T.Normalize(MEAN.tolist(), STD.tolist())])


class IndexedImages(Dataset):
    def __init__(self, dataset, indices, size):
        self.dataset, self.indices, self.transform = dataset, indices, transform(size)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        original = self.indices[index]
        path, label = self.dataset.samples[original]
        return self.transform(self.dataset.loader(path)), label, original


def sampled_positions(height, width, index, cap, seed):
    generator = torch.Generator().manual_seed((seed + index * 1000003) % (2**63 - 1))
    return torch.randperm(height * width, generator=generator)[:cap]


def infer(model, kind, dataset, statistics, visual, size, args):
    """One pass over the union; stats sample membership never depends on visual selection."""
    taps = describe_taps(model, kind)
    stat_set, vis_rows = set(statistics), {i: row for row, i in enumerate(visual)}
    union = sorted(stat_set | set(visual))
    loader = DataLoader(IndexedImages(dataset, union, size), batch_size=args.batch_size,
                        num_workers=args.workers, shuffle=False, pin_memory=args.device.startswith('cuda'))
    models = {mode: dict(stats={t['id']: TapStatistics() for t in taps}, pairs={}, visual={})
              for mode in args.normalizations}
    inputs = np.empty((len(visual), size, size, 3), dtype=np.uint8)
    model = model.to(args.device).eval()
    for batch_index, (images, labels, indices) in enumerate(loader):
        indices = indices.tolist()
        stat_rows = [j for j, i in enumerate(indices) if i in stat_set]
        for j, i in enumerate(indices):
            if i in vis_rows:
                display = images[j].permute(1, 2, 0).numpy() * STD + MEAN
                inputs[vis_rows[i]] = np.round(np.clip(display, 0, 1) * 255).astype(np.uint8)
        previous = {mode: {} for mode in args.normalizations}
        def consume(tap, features):
            features = features.detach().float()
            finite(features)
            _, height, width, channels = features.shape
            tap_id, stage = tap['id'], tap['stage']
            tap['grid'] = [height, width]
            tap['channels'] = channels
            for mode, accum in models.items():
                value = F.normalize(features, dim=-1) if mode == 'l2' else features
                if tap_id not in accum['visual']:
                    accum['visual'][tap_id] = np.empty((len(visual), height, width, channels), dtype=np.float32)
                for j, i in enumerate(indices):
                    if i in vis_rows:
                        accum['visual'][tap_id][vis_rows[i]] = value[j].cpu().numpy()
                if not stat_rows:
                    continue
                selected = torch.stack([value[j].reshape(-1, channels)[sampled_positions(
                    height, width, indices[j], args.max_positions, args.seed).to(value.device)] for j in stat_rows])
                selected = selected.cpu()
                accum['stats'][tap_id].update(selected.flatten(0, 1))
                if stage in previous[mode]:
                    previous_id, previous_features = previous[mode][stage]
                    pair = accum['pairs'].setdefault(tap_id, PairStatistics())
                    pair.update(previous_features, selected)
                previous[mode][stage] = (tap_id, selected)
        context = (torch.autocast(device_type=torch.device(args.device).type, dtype=torch.bfloat16)
                   if args.precision == 'bf16' else nullcontext())
        with torch.inference_mode(), context:
            extract_spatial(model, kind, images.to(args.device), consume)
        if batch_index % 25 == 0:
            print(f'  batches {batch_index + 1}/{len(loader)}', flush=True)
    # extract_spatial creates its own descriptors; retain shapes from the actual arrays.
    for tap in taps:
        array = models[args.normalizations[0]]['visual'][tap['id']]
        tap.update(grid=list(array.shape[1:3]), channels=array.shape[-1])
    return taps, models, inputs


def save_basis(arrays, prefix, pca, limits):
    for key in ('mean', 'components', 'scale', 'eigenvalues', 'explained_variance_ratio'):
        arrays[f'{prefix}_{key}'] = pca[key]
    arrays[f'{prefix}_limits'] = limits


def read_basis(arrays, prefix):
    return {key: arrays[f'{prefix}_{key}'] for key in ('mean', 'components', 'scale')}


def candidate_metrics(scores):
    result = []
    for index, score in enumerate(scores):
        row = {}
        for side, mask in [('positive', score > 0), ('negative', score < 0)]:
            iou = None
            if index:
                old = scores[index - 1] > 0 if side == 'positive' else scores[index - 1] < 0
                union = (old | mask).sum()
                iou = float((old & mask).sum() / union) if union else None
            row[side] = dict(fraction=float(mask.mean()), adjacent_iou=iou)
        result.append(row)
    return result


def build_visual_cache(features, taps, visual, dataset, whiten):
    arrays, groups = {}, []
    labels = sorted(set(dataset.targets[i] for i in visual))
    for group_index, label in enumerate(labels):
        rows = [row for row, index in enumerate(visual) if dataset.targets[index] == label]
        prefix = f'g{group_index:03d}'
        final = features[taps[-1]['id']][rows]
        full = fit_pca(final, whiten)
        full_scores = project(final, full)
        save_basis(arrays, prefix + '_full', full, color_limits(full_scores))
        # Unwhitened PC1 defines a single, fixed threshold direction for all loops.
        pc1 = fit_pca(final)
        save_basis(arrays, prefix + '_pc1', pc1, color_limits(project(final, pc1)))
        scores = np.stack([project(features[t['id']][rows], pc1)[..., 0] for t in taps])
        arrays[prefix + '_scores'] = scores.astype(np.float32)
        arrays[prefix + '_dynamic_positive'] = scores > 0
        arrays[prefix + '_dynamic_negative'] = scores < 0
        group = dict(id=prefix, label=int(label), rows=rows, full_rank=full['rank'],
                     masks=candidate_metrics(scores), candidates={})
        for side, mask in [('positive', scores[-1] > 0), ('negative', scores[-1] < 0)]:
            arrays[prefix + '_' + side + '_mask'] = mask
            selected = final[mask]
            status = dict(samples=len(selected), available=False)
            if len(selected) >= 4:
                pca = fit_pca(selected, whiten)
                status['rank'] = pca['rank']
                if pca['rank']:
                    save_basis(arrays, prefix + '_' + side, pca, color_limits(project(selected, pca)))
                    status['available'] = True
            group['candidates'][side] = status
        groups.append(group)
    return arrays, groups


def pyplot():
    os.environ.setdefault('MPLCONFIGDIR', f'/tmp/looped-dino-pca-matplotlib-{os.getuid()}')
    os.environ.setdefault('XDG_CACHE_HOME', f'/tmp/looped-dino-pca-cache-{os.getuid()}')
    Path(os.environ['XDG_CACHE_HOME']).mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def save_figure(fig, base, plt):
    for extension in ('png', 'pdf'):
        fig.savefig(str(base) + '.' + extension, dpi=150, bbox_inches='tight')
    plt.close(fig)


def cached_rgb(features, derived, group, tap, variant):
    prefix = group['id'] + '_' + variant
    if variant != 'full' and not group['candidates'][variant]['available']:
        return None
    value = features[tap['id']][group['rows']]
    rgb = to_rgb(project(value, read_basis(derived, prefix)), derived[prefix + '_limits'])
    if variant != 'full':
        rgb[~derived[prefix + '_mask']] = 0
    return rgb


def render_stage(path, candidate_side='both'):
    path = Path(path)
    metadata = json.loads((path / 'summary.json').read_text())
    plt = pyplot()
    with np.load(path / 'visual_features.npz') as features, np.load(path / 'pca.npz') as derived:
        inputs = features['inputs']
        taps, groups = metadata['taps'], metadata['groups']
        variants = ['full', 'positive', 'negative']
        if candidate_side != 'both':
            variants = ['full', candidate_side, 'negative' if candidate_side == 'positive' else 'positive']
        for group in groups:
            prefix, rows = group['id'], group['rows']
            for start in range(0, len(taps), 8):
                page = taps[start:start + 8]
                for variant in variants + ['pc1_candidates']:
                    fig, axes = plt.subplots(len(page) + 1, len(rows), squeeze=False,
                                             figsize=(3 * len(rows), 2.7 * (len(page) + 1)), layout='constrained')
                    scores = derived[prefix + '_scores']
                    limit = max(float(np.abs(scores[-1]).max()), 1e-12)
                    for col, row in enumerate(rows):
                        axes[0, col].imshow(inputs[row])
                        axes[0, col].set_title(metadata['visual_paths'][row], fontsize=8)
                    for r, tap in enumerate(page, 1):
                        rgb = cached_rgb(features, derived, group, tap, variant) if variant != 'pc1_candidates' else None
                        for col in range(len(rows)):
                            ax = axes[r, col]
                            if variant == 'pc1_candidates':
                                score = scores[start + r - 1, col]
                                ax.imshow(score, cmap='coolwarm', vmin=-limit, vmax=limit)
                                if score.min() < 0 < score.max() and min(score.shape) >= 2:
                                    ax.contour(score, levels=[0], colors='black', linewidths=.6)
                                ax.set_title(f'positive={(score > 0).mean():.1%}; negative={(score < 0).mean():.1%}', fontsize=8)
                            elif rgb is not None:
                                ax.imshow(rgb[col], interpolation='nearest')
                            else:
                                ax.text(.5, .5, 'Candidate too small / zero variance', ha='center', va='center',
                                        transform=ax.transAxes, fontsize=8)
                        axes[r, 0].set_ylabel(tap['label'])
                    for ax in axes.flat:
                        ax.set_xticks([])
                        ax.set_yticks([])
                    fig.suptitle(f"{metadata['model_label']} / {metadata['stage']} / class {group['label']} / {variant}\n"
                                 'Fixed final-tap basis and color limits; PC1 sides are candidate regions')
                    save_figure(fig, path / f'{prefix}_{variant}_page{start // 8 + 1}', plt)
    render_curves(metadata, path, plt)


def render_curves(metadata, path, plt):
    taps, results = metadata['taps'], metadata['statistics']
    x = np.arange(1, len(taps) + 1)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    panels = [(['pc1_ratio', 'pc3_ratio'], 'Explained variance fraction'),
              (['dimensions_90', 'effective_rank'], 'Spectral dimensions'),
              (['total_variance'], 'Total variance'), (['mean_cosine', 'linear_cka'], 'Adjacent-tap similarity'),
              (['relative_l2'], 'Adjacent relative L2'), ([], 'Sampled feature norms')]
    for ax, (keys, title) in zip(axes.flat, panels):
        for key in keys:
            ax.plot(x, [results[t['id']].get(key) for t in taps], marker='o', label=key)
        if not keys:
            for key in ('mean', 'min', 'max'):
                ax.plot(x, [results[t['id']]['norm'][key] for t in taps], marker='o', label=key)
        ax.set_title(title)
        ax.set_xticks(x, [t['label'] for t in taps], rotation=65, fontsize=7)
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
    fig.suptitle(f"{metadata['model_label']} / {metadata['stage']} / {metadata['normalization']}")
    save_figure(fig, path / 'spectra_and_recurrence', plt)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    for group in metadata['groups']:
        for side, style in [('positive', '-'), ('negative', '--')]:
            name = f"class {group['label']} {side}"
            for ax, key in zip(axes, ['fraction', 'adjacent_iou']):
                ax.plot(x, [row[side][key] for row in group['masks']], style, label=name)
    for ax, title in zip(axes, ['PCA candidate fraction', 'Adjacent candidate-mask IoU']):
        ax.set(title=title, xlabel='Observed tap', ylim=(0, 1.02))
        ax.grid(alpha=.25)
    axes[1].legend(fontsize=6, loc='upper left', bbox_to_anchor=(1, 1))
    save_figure(fig, path / 'candidate_stability', plt)


def render_reference(output, report):
    """Final-tap reference panels; each row deliberately uses its own fitted basis."""
    plt = pyplot()
    for normalization in report['settings']['normalizations']:
        for whitening in report['whitening']:
            stages = [s for m in report['models'] for s in m['stages']
                      if s['normalization'] == normalization and s['whiten'] == whitening]
            if not stages:
                continue
            from contextlib import ExitStack
            with ExitStack() as stack:
                caches = []
                for item in stages:
                    path = output / item['path']
                    meta = json.loads((path / 'summary.json').read_text())
                    caches.append((meta, stack.enter_context(np.load(path / 'visual_features.npz')),
                                   stack.enter_context(np.load(path / 'pca.npz'))))
                for group_index, first_group in enumerate(caches[0][0]['groups']):
                    rows = first_group['rows']
                    fig, axes = plt.subplots(len(caches) + 1, len(rows), squeeze=False,
                                             figsize=(3 * len(rows), 2.7 * (len(caches) + 1)), layout='constrained')
                    for col, row in enumerate(rows):
                        axes[0, col].imshow(caches[0][1]['inputs'][row])
                    for r, (meta, features, derived) in enumerate(caches, 1):
                        group = meta['groups'][group_index]
                        rgb = cached_rgb(features, derived, group, meta['taps'][-1], 'full')
                        for col in range(len(rows)):
                            axes[r, col].imshow(rgb[col], interpolation='nearest')
                        axes[r, 0].set_ylabel(textwrap.fill(meta['model_label'], 28) + f"\n{meta['stage']}",
                                              fontsize=8, rotation=0, ha='right', va='center', labelpad=12)
                    for ax in axes.flat:
                        ax.set_xticks([])
                        ax.set_yticks([])
                    fig.suptitle(f"Class {first_group['label']} / {normalization} / whitening={whitening}\n"
                                 'Independent PCA per model/stage: colors do not identify shared semantic parts')
                    save_figure(fig, output / f'reference_{normalization}_w{whitening}_g{group_index:03d}', plt)


def run(args):
    output = Path(args.output_dir).expanduser().resolve()
    if args.render_only:
        report = json.loads((output / 'report.json').read_text())
        if report['status'] != 'complete':
            raise ValueError('Render-only requires a complete analysis cache')
        for model in report['models']:
            for stage in model['stages']:
                render_stage(output / stage['path'], args.candidate_side)
        render_reference(output, report)
        report['render_candidate_side'] = args.candidate_side
        write_json(output / 'report.json', report)
        return report
    if not args.checkpoints:
        raise ValueError('Supply --checkpoints for analysis')
    paths = [Path(p).expanduser().resolve() for p in args.checkpoints]
    if len(set(paths)) != len(paths):
        raise ValueError('Duplicate checkpoints')
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.official:
        official_source(args.official_source)
        if not Path(args.official_weights).expanduser().is_file():
            raise FileNotFoundError(f'Missing official DINOv1 weights: {args.official_weights}. Download {OFFICIAL_URL}; '
                                    'use --no-official for local-model smoke tests')
    if output.exists() and any(output.iterdir()) and not args.overwrite:
        raise FileExistsError(f'Output directory is not empty: {output}')
    dataset = NumericImageFolder(Path(args.data_root).expanduser() / 'val')
    statistics, visual = select_samples(dataset, args)
    if len(statistics) < 2:
        raise ValueError('Statistics require at least two selected images')
    def records(indices):
        return [dict(index=i, path=str(Path(dataset.samples[i][0]).relative_to(dataset.root)),
                     label=dataset.targets[i]) for i in indices]
    subset = dict(statistics=records(statistics), visual=records(visual), seed=args.seed)
    subset_hash = hashlib.sha256(json.dumps(subset, sort_keys=True).encode()).hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / 'subset.json', subset)
    whitening = [0., .5] if args.whiten else [0.]
    report = dict(format_version=1, status='running', subset_sha256=subset_hash, settings=vars(args).copy(),
                  runtime=dict(torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda,
                               device=args.device, gpu=torch.cuda.get_device_name(args.device)
                               if args.device.startswith('cuda') else None),
                  whitening=whitening, models=[], interpretation=(
                      'PCA regions are candidates, not segmentation ground truth. Different model/stage colors '
                      'are independent. Stability, variance or rank alone does not establish semantic quality.'))
    write_json(output / 'report.json', report)
    first_size = None
    for model_index in range(len(paths) + int(args.official)):
        started = time.perf_counter()
        if model_index < len(paths):
            model, kind, metadata = load_local(paths[model_index])
        else:
            model, kind, metadata = load_official(args.official_source, args.official_weights, first_size)
        size = metadata['input_size']
        if size < 16 or (kind in ('vit', 'official') and size % 16):
            raise ValueError('ViT input size must be a positive multiple of patch size 16')
        if first_size is None:
            first_size = size
        epoch_label = metadata['epoch'] if metadata['epoch'] is not None else 'unknown'
        model_label = ('Official DINOv1 ViT-S/16' if kind == 'official' else
                       f"m{model_index:02d} {kind} / epoch {epoch_label} / {metadata['sha256'][:8]}")
        model_dir = f"m{model_index:02d}_{kind}_{metadata['sha256'][:10]}"
        print(f'Analyzing {model_label}, epoch={metadata["epoch"]}, input={size}', flush=True)
        taps, inferred, inputs = infer(model, kind, dataset, statistics, visual, size, args)
        del model
        item = dict(metadata, label=model_label, stages=[], preprocessing=dict(
            resize=int(size / .875), crop=size, interpolation='bicubic', mean=MEAN.tolist(), std=STD.tolist()))
        for normalization, accum in inferred.items():
            stats = {t['id']: accum['stats'][t['id']].result() for t in taps}
            for tap_id, pair in accum['pairs'].items():
                stats[tap_id].update(pair.result())
            for stage in dict.fromkeys(t['stage'] for t in taps):
                stage_taps = [t for t in taps if t['stage'] == stage]
                features = {t['id']: accum['visual'][t['id']] for t in stage_taps}
                for whiten in whitening:
                    relative = f'{model_dir}/{normalization}/{stage}/whiten_{whiten}'
                    path = output / relative
                    path.mkdir(parents=True, exist_ok=True)
                    derived, groups = build_visual_cache(features, stage_taps, visual, dataset, whiten)
                    np.savez_compressed(path / 'visual_features.npz', inputs=inputs, **features)
                    np.savez_compressed(path / 'pca.npz', **derived)
                    stage_metadata = dict(stage=stage, model_label=model_label, normalization=normalization,
                                          whiten=whiten, taps=stage_taps, groups=groups,
                                          candidate_side=args.candidate_side, statistics={t['id']: stats[t['id']] for t in stage_taps},
                                          visual_paths=[r['path'] for r in subset['visual']],
                                          spectral_covariance='centered, denominator N, unwhitened',
                                          relative_l2_denominator='previous tap sampled spatial feature Frobenius norm',
                                          color_limits='final-tap fit group, channel percentiles 1 and 99')
                    write_json(path / 'summary.json', stage_metadata)
                    render_stage(path, args.candidate_side)
                    item['stages'].append(dict(path=relative, stage=stage, normalization=normalization, whiten=whiten))
        item['elapsed_seconds'] = time.perf_counter() - started
        report['models'].append(item)
        write_json(output / 'report.json', report)
        print(f'Completed {model_label} in {item["elapsed_seconds"]:.1f}s', flush=True)
    render_reference(output, report)
    report['status'] = 'complete'
    write_json(output / 'report.json', report)
    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints', nargs='+', default=[])
    parser.add_argument('--data-root', default=os.environ.get("DATA_ROOT", "data/imagenet"))
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--precision', choices=['fp32', 'bf16'], default='fp32')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--vis-classes', type=int, default=8)
    parser.add_argument('--vis-per-class', type=int, default=3)
    parser.add_argument('--stats-per-class', type=int, default=1)
    parser.add_argument('--max-positions', type=int, default=64)
    parser.add_argument('--vis-manifest', help='JSON list of image paths relative to val/')
    parser.add_argument('--normalizations', nargs='+', choices=['none', 'l2'], default=['none'])
    parser.add_argument('--whiten', action='store_true', help='Also generate DINOv1 exponent-0.5 whitening control')
    parser.add_argument('--candidate-side', choices=['both', 'positive', 'negative'], default='both',
                        help='Preferred candidate shown first; both signs are always retained')
    parser.add_argument('--official', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--official-source', default=str(ROOT / 'third_party/dino_v1/vision_transformer.py'),
                        help=f'Exact upstream source at {OFFICIAL_COMMIT}')
    parser.add_argument('--official-weights', default=str(ROOT / '.cache/dino_v1/dino_deitsmall16_pretrain.pth'))
    parser.add_argument('--render-only', action='store_true')
    parser.add_argument('--overwrite', action='store_true', help='Replace known output filenames; does not delete unrelated files')
    args = parser.parse_args(argv)
    for name in ['batch_size', 'vis_classes', 'vis_per_class', 'stats_per_class', 'max_positions']:
        if getattr(args, name) < 1:
            parser.error(f'--{name.replace("_", "-")} must be positive')
    if args.workers < 0 or len(set(args.normalizations)) != len(args.normalizations):
        parser.error('workers must be nonnegative and normalizations unique')
    return args


if __name__ == '__main__':
    run(parse_args())
