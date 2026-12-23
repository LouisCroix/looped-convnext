"""DINO class-mean PCA -> t-SNE and DINOv2-style final-patch assignment.

Spatial readouts use the last pass of the selected stage; recurrent execution is unchanged.
See docs/dino_final_features.md for paper conventions and explicit adaptations.
"""
import argparse
import os
from contextlib import nullcontext
import csv
import importlib.util
import itertools
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import analyze_looped_dino_pca as spatial
import imagenet_recurrent_cnn_dino as dino
from imagenet_data import NumericImageFolder
from recurrent_cnn import RepeatedStage


DEFAULT_TASKS = ['class_tsne', 'patch_matching']
CLASS_TASKS = {'class_tsne', 'class_neighbors', 'class_spectrum'}
SPATIAL_TASKS = {'pc1', 'patch_matching', 'pca_rgb'}


@torch.inference_mode()
def final_features(model, kind, images, want_spatial=False, conv_stage=None):
    """Global pre-projector feature and optional spatial NHWC map from one forward.

    ViT: final norm CLS / patches, excluding CLS and trailing registers from maps.
    CNN: native pooled head_norm readout / selected stage output.
    The only hook observes final norm or selected stage, never intermediate loops.
    """
    if not want_spatial:
        global_features = model(images) if kind == 'official' else dino.backbone_features(model, images)
        spatial.finite(global_features)
        return global_features, None
    captured = []
    if kind == 'conv':
        stages = [m for m in model.features if isinstance(m, RepeatedStage)]
        stage = len(stages) if conv_stage is None else conv_stage
        if not 1 <= stage <= len(stages):
            raise ValueError(f'Conv stage {stage} requested but only {len(stages)} stages active')
        module = stages[stage - 1]
        def observe(module, inputs, output):
            captured.append(output[0].detach().permute(0, 2, 3, 1))
    else:
        module = model.norm
        height, width = images.shape[-2] // 16, images.shape[-1] // 16
        def observe(module, inputs, output):
            registers = 0 if kind == 'official' else model.num_registers
            if output.shape[1] != 1 + height * width + registers:
                raise ValueError('Unexpected final ViT token layout')
            captured.append(output[:, 1:1 + height * width].detach().reshape(len(images), height, width, -1))
    handle = module.register_forward_hook(observe)
    try:
        global_features = model(images) if kind == 'official' else dino.backbone_features(model, images)
        if len(captured) != 1:
            raise RuntimeError(f'Expected exactly one final readout; observed {len(captured)}')
        spatial.finite(global_features)
        spatial.finite(captured[0])
        return global_features, captured[0]
    finally:
        handle.remove()


def feature_definition(kind, model, conv_stage=None):
    if kind == 'conv':
        location = f'final active stage {model.active_stages}' if conv_stage is None else f'stage {conv_stage}'
        return dict(global_readout='native forward_features: spatial average then head_norm',
                    spatial_readout=f'{location}, final pass',
                    paper_adaptation='CNN has no CLS/patch tokens; uses native global readout and selected spatial map')
    return dict(global_readout='final norm CLS, before DINO projection head',
                spatial_readout='final norm patches only, excludes CLS and all registers',
                paper_adaptation='local ViT-5 architecture differs from the original DINO ViT'
                if kind == 'vit' else 'official DINOv1 backbone; DINOv2 matching method applied to its features')


def sample_classes(dataset, per_class, limit, seed):
    groups = {}
    for i, label in enumerate(dataset.targets):
        groups.setdefault(label, []).append(i)
    generator = np.random.default_rng(seed)
    labels = sorted(groups)
    if limit:
        labels = sorted(generator.choice(labels, min(limit, len(labels)), replace=False).tolist())
    indices = []
    for label in labels:
        group = groups[label]
        indices.extend(group if not per_class else generator.permutation(group)[:per_class].tolist())
    return labels, sorted(indices)


def select_pairs(dataset, args):
    if args.pairs_manifest:
        records = json.loads(Path(args.pairs_manifest).read_text())
        if isinstance(records, dict):
            records = records.get('pairs')
        if not isinstance(records, list) or not records:
            raise ValueError('Pair manifest must be a nonempty JSON list of {source, target}')
        lookup = {str(Path(path).relative_to(dataset.root)): i for i, (path, _) in enumerate(dataset.samples)}
        def index(value):
            return lookup[value['path'] if isinstance(value, dict) else value]

        pairs = []
        for row in records:
            if not isinstance(row, dict) or set(row) != {'source', 'target'}:
                raise ValueError('Each pair must have exactly source and target paths relative to val/')
            try:
                pairs.append((index(row['source']), index(row['target'])))
            except (KeyError, TypeError) as error:
                raise ValueError(f'Pair image missing from validation dataset: {row}') from error
    else:
        selection = argparse.Namespace(seed=args.seed, stats_per_class=1, vis_manifest=None,
                                       vis_classes=args.match_classes, vis_per_class=args.match_per_class)
        _, visual = spatial.select_samples(dataset, selection)
        groups = {}
        for index in visual:
            groups.setdefault(dataset.targets[index], []).append(index)
        pairs = [pair for group in groups.values() for pair in itertools.combinations(group, 2)]
    keys = [tuple(sorted(pair)) for pair in pairs]
    if any(a == b for a, b in pairs) or len(set(keys)) != len(keys):
        raise ValueError('Self-pairs and duplicate image pairs are not allowed')
    return pairs


class ClassMeans:
    def __init__(self, labels):
        self.labels = list(labels)
        self.lookup = {label: i for i, label in enumerate(labels)}
        self.sums = None
        self.counts = torch.zeros(len(labels), dtype=torch.int64)

    def update(self, features, labels):
        features = features.detach().to(device='cpu', dtype=torch.float64)
        spatial.finite(features)
        if self.sums is None:
            self.sums = torch.zeros(len(self.labels), features.shape[-1], dtype=torch.float64)
        positions = torch.tensor([self.lookup[int(label)] for label in labels])
        self.sums.index_add_(0, positions, features)
        self.counts.index_add_(0, positions, torch.ones(len(positions), dtype=torch.int64))

    def result(self):
        if self.sums is None or (self.counts == 0).any():
            raise ValueError('Every selected class must have at least one image')
        return (self.sums / self.counts[:, None]).numpy(), self.counts.numpy()


def class_neighbors(means, labels):
    groups = {
        'dogs': range(151, 269),
        'birds': [*range(7, 25), *range(80, 101), *range(127, 147)],
        'primates': range(365, 385), 'cats': range(281, 294), 'snakes': range(52, 69),
    }
    norms = np.linalg.norm(means, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError('Cosine neighbors require nonzero class means')
    unit = means / norms
    similarity = unit @ unit.T
    np.fill_diagonal(similarity, -np.inf)
    k = min(10, len(labels) - 1)
    labels = np.asarray(labels)
    nearest = labels[np.argsort(-similarity, axis=1, kind='stable')[:, :k]]
    fractions = {}
    for name, ids in groups.items():
        rows = np.isin(labels, ids)
        fractions[name] = float(np.isin(nearest[rows], ids).mean()) if rows.any() else None
    return dict(k=k, same_group_fraction=fractions, neighbors=dict(zip(map(str, labels), nearest.tolist())))


def class_spectrum(eigenvalues, rank):
    values = eigenvalues.clip(min=0)
    total = values.sum()
    positive = values[values > 0] / total if total else None
    return dict(rank=int(rank), eigenvalues=values.tolist(),
                effective_rank=float(np.exp(-positive @ np.log(positive))) if total else None,
                pca30_explained_fraction=float(values[:30].sum() / total) if total else None)


def class_embedding(means, args):
    """DINO appendix H defaults: PCA 30, perplexity 20, LR 200, 5000 steps."""
    from sklearn.manifold import TSNE
    import sklearn
    from threadpoolctl import threadpool_limits
    if len(means) < 2:
        raise ValueError('Class t-SNE requires at least two represented classes')
    dimensions = min(args.pca_dim, len(means) - 1, means.shape[-1])
    moments = spatial.Moments()
    moments.update(torch.from_numpy(means))
    pca = moments.pca(dimensions=dimensions)
    reduced = spatial.project(means, pca)
    perplexity = min(args.perplexity, max(1., (len(means) - 1) / 3)) if len(means) <= args.perplexity else args.perplexity
    metadata = dict(pca_dim_requested=args.pca_dim, pca_dim=dimensions, pca_rank=pca['rank'],
                    perplexity_requested=args.perplexity, perplexity=perplexity,
                    learning_rate=args.learning_rate, max_iter=args.tsne_iterations,
                    init='random', random_state=args.seed, method='barnes_hut',
                    sklearn=sklearn.__version__, class_normalization=args.class_normalization,
                    small_dataset_adjustment=(dimensions != args.pca_dim or perplexity != args.perplexity))
    arrays = dict(means=means, pca_mean=pca['mean'], pca_components=pca['components'],
                  pca_eigenvalues=pca['eigenvalues'], pca_features=reduced)
    if not pca['rank']:
        metadata.update(status='unavailable', reason='All class means have zero centered variance')
        arrays['embedding'] = np.empty((0, 2))
    else:
        estimator = TSNE(n_components=2, perplexity=perplexity, learning_rate=args.learning_rate,
                         max_iter=args.tsne_iterations, n_iter_without_progress=args.tsne_iterations,
                         min_grad_norm=0., init='random', random_state=args.seed, method='barnes_hut', n_jobs=1)
        with threadpool_limits(limits=args.cpu_threads):
            arrays['embedding'] = estimator.fit_transform(reduced)
        if not np.isfinite(arrays['embedding']).all() or not np.isfinite(estimator.kl_divergence_):
            raise ValueError('Nonfinite t-SNE optimization; inspect class means and parameters')
        metadata.update(status='complete', iterations=int(estimator.n_iter_) + 1,
                        kl_divergence=float(estimator.kl_divergence_))
    return arrays, metadata


def assign_patches(source, target, source_mask, target_mask, radius=2., max_matches=20):
    """Euclidean minimum-cost one-to-one assignment, then distance-ranked two-end NMS."""
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist
    a = np.flatnonzero(source_mask)
    b = np.flatnonzero(target_mask)
    empty = dict(source_indices=np.empty(0, dtype=np.int64), target_indices=np.empty(0, dtype=np.int64),
                 distances=np.empty(0), selected=np.empty(0, dtype=np.int64))
    if not len(a) or not len(b):
        return empty
    cost = cdist(source.reshape(-1, source.shape[-1])[a], target.reshape(-1, target.shape[-1])[b],
                 metric='euclidean')
    if not np.isfinite(cost).all():
        raise ValueError('Nonfinite patch assignment distances')
    rows, cols = linear_sum_assignment(cost)
    source_indices, target_indices = a[rows], b[cols]
    distances = cost[rows, cols]
    source_xy = np.column_stack(np.unravel_index(source_indices, source.shape[:2]))
    target_xy = np.column_stack(np.unravel_index(target_indices, target.shape[:2]))
    keep = []
    for index in np.argsort(distances, kind='stable'):
        if keep and (np.any(((source_xy[keep] - source_xy[index])**2).sum(-1) <= radius**2) or
                     np.any(((target_xy[keep] - target_xy[index])**2).sum(-1) <= radius**2)):
            continue
        keep.append(int(index))
        if len(keep) == max_matches:
            break
    return dict(source_indices=source_indices, target_indices=target_indices, distances=distances,
                selected=np.asarray(keep, dtype=np.int64))


def cache_rgb_basis(arrays, variant, samples):
    """Use one unwhitened basis and shared channel limits across a same-class triplet."""
    info = dict(samples=len(samples), available=False)
    if len(samples) < 4:
        return info
    pca = spatial.fit_pca(samples)
    info['rank'] = pca['rank']
    if pca['rank'] < 3:
        return info
    limits = spatial.color_limits(spatial.project(samples, pca))
    spatial.save_basis(arrays, 'rgb_' + variant, pca, limits)
    info.update(available=True, explained_fraction=float(pca['explained_variance_ratio'][:3].sum()))
    return info


def rgb_groups(dataset, pairs):
    grouped = {}
    for pair in pairs:
        for index in pair:
            grouped.setdefault(dataset.targets[index], {})[index] = None
    if any(len(indices) != 3 for indices in grouped.values()):
        raise ValueError('pca_rgb requires exactly three distinct images per class. '
                         'Use --match-per-class 3 or supply complete triplets.')
    return [list(indices) for indices in grouped.values()]


def rgb_analysis(maps, side):
    """Joint PC1 and a second PCA on retained patches across three images."""
    if len(maps) != 3:
        raise ValueError('Expected three spatial maps')
    pca = spatial.fit_pca(maps)
    scores = spatial.project(maps, pca)[..., 0]
    arrays = dict(pc1_scores=scores, pc1_mean=pca['mean'], pc1_component=pca['components'][:, 0],
                  pc1_eigenvalues=pca['eigenvalues'])
    variants = {}
    for name, mask in [('positive', scores > 0), ('negative', scores < 0)]:
        if side in ('both', name):
            arrays[name + '_mask'] = mask
            variants[name] = cache_rgb_basis(arrays, name, maps[mask])
    return arrays, variants


def pair_analysis(source, target, args):
    spatial.finite(torch.from_numpy(source))
    spatial.finite(torch.from_numpy(target))
    joint = np.concatenate([source.reshape(-1, source.shape[-1]), target.reshape(-1, target.shape[-1])])
    pca = spatial.fit_pca(joint)
    source_scores, target_scores = spatial.project(source, pca)[..., 0], spatial.project(target, pca)[..., 0]
    arrays = dict(pc1_mean=pca['mean'], pc1_component=pca['components'][:, 0],
                  pc1_eigenvalues=pca['eigenvalues'], source_scores=source_scores, target_scores=target_scores)
    sides = ['positive', 'negative'] if args.foreground_side == 'both' else [args.foreground_side]
    matching = 'patch_matching' in args.tasks
    result = dict(pca_rank=pca['rank'], sides={},
                  foreground='joint pair PCA, maximum-absolute loading positive, threshold zero')
    if matching:
        result.update(
            distance='Euclidean, original selected spatial feature space, no L2 normalization',
            assignment='minimum sum of Euclidean distances, one-to-one rectangular assignment',
            nms='ascending assignment distance; suppress if either endpoint is within radius',
            radius_patch_units=args.nms_radius, max_matches=args.max_matches)
    for side in sides:
        source_mask = source_scores > 0 if side == 'positive' else source_scores < 0
        target_mask = target_scores > 0 if side == 'positive' else target_scores < 0
        arrays[f'{side}_source_mask'], arrays[f'{side}_target_mask'] = source_mask, target_mask
        if not matching:
            result['sides'][side] = dict(source_candidates=int(source_mask.sum()),
                                         target_candidates=int(target_mask.sum()))
            continue
        matched = assign_patches(source, target, source_mask, target_mask, args.nms_radius, args.max_matches)
        for key, value in matched.items():
            arrays[f'{side}_{key}'] = value
        result['sides'][side] = dict(source_candidates=int(source_mask.sum()), target_candidates=int(target_mask.sum()),
                                     assignment_count=len(matched['distances']), shown_count=len(matched['selected']),
                                     status='complete' if len(matched['selected']) else 'unavailable')
    return arrays, result


def infer(model, kind, dataset, labels, class_indices, pairs, size, args):
    matching_indices = sorted({index for pair in pairs for index in pair})
    match_rows = {index: row for row, index in enumerate(matching_indices)}
    class_set = set(class_indices)
    union = sorted(class_set | set(matching_indices))
    if not union:  # Standalone resource measurement uses one deterministic batch.
        union = list(range(min(args.batch_size, len(dataset))))
    loader = DataLoader(spatial.IndexedImages(dataset, union, size), batch_size=args.batch_size,
                        num_workers=args.workers, shuffle=False, pin_memory=args.device.startswith('cuda'))
    classes = ClassMeans(labels) if class_indices else None
    maps = None
    inputs = np.empty((len(matching_indices), size, size, 3), dtype=np.uint8)
    model = model.to(args.device).eval()
    started = time.perf_counter()
    for batch_index, (images, targets, indices) in enumerate(loader):
        indices = indices.tolist()
        need_patches = any(index in match_rows for index in indices)
        context = (torch.autocast(torch.device(args.device).type, dtype=torch.bfloat16)
                   if args.precision == 'bf16' else nullcontext())
        with context:
            global_features, patches = final_features(model, kind, images.to(args.device), need_patches, args.conv_stage)
        if classes is not None:
            selected = [row for row, index in enumerate(indices) if index in class_set]
            if selected:
                value = global_features[selected].float()
                if args.class_normalization == 'l2':
                    value = F.normalize(value, dim=-1)
                classes.update(value, targets[selected].tolist())
        if need_patches:
            if maps is None:
                maps = np.empty((len(matching_indices), *patches.shape[1:]), dtype=np.float32)
            for row, index in enumerate(indices):
                if index in match_rows:
                    maps[match_rows[index]] = patches[row].float().cpu().numpy()
                    display = images[row].permute(1, 2, 0).numpy() * spatial.STD + spatial.MEAN
                    inputs[match_rows[index]] = np.round(np.clip(display, 0, 1) * 255).astype(np.uint8)
        if batch_index % 100 == 0 or batch_index == len(loader) - 1:
            elapsed = time.perf_counter() - started
            processed = min((batch_index + 1) * args.batch_size, len(union))
            rate = processed / max(elapsed, 1e-12)
            print(f'  {processed}/{len(union)} images, {rate:.1f} images/s, '
                  f'ETA {(len(union) - processed) / max(rate, 1e-12) / 60:.1f} min', flush=True)
    means, counts = classes.result() if classes is not None else (None, None)
    return dict(means=means, counts=counts, maps=maps, inputs=inputs,
                matching_indices=matching_indices, inference_seconds=time.perf_counter() - started,
                forwarded_images=len(union))


def render_class(path):
    path = Path(path)
    summary = json.loads((path / 'summary.json').read_text())
    plt = spatial.pyplot()
    with np.load(path / 'class_embedding.npz') as cache:
        embedding = cache['embedding']
        labels = cache['labels']
        fig, ax = plt.subplots(figsize=(12, 10), layout='constrained')
        if len(embedding):
            ax.scatter(embedding[:, 0], embedding[:, 1], s=12, c='steelblue', alpha=.75)
            # Label a deterministic spread of at most 40 points; CSV contains every class.
            selected = np.linspace(0, len(labels) - 1, min(40, len(labels)), dtype=int)
            for index in selected:
                ax.annotate(summary['class_names'][str(int(labels[index]))], embedding[index], fontsize=5,
                            xytext=(3, 3), textcoords='offset points')
        else:
            ax.text(.5, .5, summary['reason'], ha='center', transform=ax.transAxes)
        ax.set_title(f"{summary['model_label']} / final global class means\n"
                     f"PCA {summary['pca_dim']} -> t-SNE; perplexity={summary['perplexity']}, "
                     f"LR={summary['learning_rate']}, max_iter={summary['max_iter']}")
        ax.set(xlabel='t-SNE 1', ylabel='t-SNE 2')
        spatial.save_figure(fig, path / 'class_tsne', plt)


def patch_center(index, grid, image):
    row, col = divmod(int(index), grid[1])
    return ((col + .5) * image.shape[1] / grid[1] - .5,
            (row + .5) * image.shape[0] / grid[0] - .5)


def render_rgb_pair(path, pair, cache, inputs, maps, plt):
    rows = pair['cache_rows']
    variants = pair['pca_rgb']
    fig, axes = plt.subplots(len(rows), 1 + len(variants), figsize=(3 * (1 + len(variants)), 3 * len(rows)),
                             layout='constrained')
    axes[0, 0].set_title('Input')
    for row, index in enumerate(rows):
        axes[row, 0].imshow(inputs[index])
    for col, (variant, info) in enumerate(variants.items(), 1):
        axes[0, col].set_title('All patches' if variant == 'full' else f'PC1 {variant}')
        if not info['available']:
            for ax in axes[:, col]:
                ax.text(.5, .5, 'Insufficient rank', ha='center', va='center')
            continue
        prefix = 'rgb_' + variant
        scores = spatial.project(maps[rows], spatial.read_basis(cache, prefix))
        rgb = spatial.to_rgb(scores, cache[prefix + '_limits'])
        if variant != 'full':
            mask = (cache[variant + '_mask'] if len(rows) == 3 else
                    np.stack([cache[f'{variant}_{end}_mask'] for end in ('source', 'target')]))
            rgb[~mask] = 0
        for row in range(len(rows)):
            axes[row, col].imshow(rgb[row], interpolation='nearest')
    for ax in axes.flat:
        ax.set_axis_off()
    spatial.save_figure(fig, path / f"{pair['id']}_pca_rgb", plt)


def render_matching(path, pair_ids=None, task='patch_matching'):
    path = Path(path)
    summary = json.loads((path / 'summary.json').read_text())
    plt = spatial.pyplot()
    from matplotlib.patches import ConnectionPatch
    records = summary['pairs']
    if pair_ids and set(pair_ids) - {p['id'] for p in records}:
        raise ValueError('Unknown pair ID in --render-pairs')
    if pair_ids:
        records = [p for p in records if p['id'] in pair_ids]
    if task == 'pca_rgb' and 'rgb_groups' in summary:
        selected = {row for p in records for row in p['cache_rows']}
        records = [g for g in summary['rgb_groups'] if selected.intersection(g['cache_rows'])]
    with np.load(path / 'features.npz') as features:
        inputs = features['inputs']
        maps = features['features'] if task == 'pca_rgb' else None
        for pair in records:
            with np.load(path / f"{pair['id']}.npz") as cache:
                if task == 'pca_rgb':
                    render_rgb_pair(path, pair, cache, inputs, maps, plt)
                    continue
                source_image, target_image = inputs[pair['cache_rows']]
                for side, status in pair['sides'].items():
                    fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout='constrained')
                    for ax, image, endpoint in zip(axes, [source_image, target_image], ['source', 'target']):
                        mask = cache[f'{side}_{endpoint}_mask']
                        expanded = F.interpolate(torch.from_numpy(mask.astype(np.float32))[None, None],
                                                 size=image.shape[:2], mode='nearest')[0, 0].numpy()
                        ax.imshow((image * (.25 + .75 * expanded[..., None])).astype(np.uint8))
                        ax.set_title(pair[endpoint], fontsize=8)
                        ax.set_xticks([])
                        ax.set_yticks([])
                    if task == 'pc1':
                        fig.suptitle(f"{summary['model_label']} / {pair['id']} / PC1 {side}")
                        spatial.save_figure(fig, path / f"{pair['id']}_{side}_pc1", plt)
                        continue
                    selected = cache[f'{side}_selected']
                    for color_index, index in enumerate(selected):
                        color = plt.get_cmap('turbo')(color_index / max(1, len(selected) - 1))
                        a = patch_center(cache[f'{side}_source_indices'][index],
                                         cache[f'{side}_source_mask'].shape, source_image)
                        b = patch_center(cache[f'{side}_target_indices'][index],
                                         cache[f'{side}_target_mask'].shape, target_image)
                        axes[0].plot(*a, 'o', color=color, markersize=4)
                        axes[1].plot(*b, 'o', color=color, markersize=4)
                        connection = ConnectionPatch(xyA=a, xyB=b, coordsA='data', coordsB='data',
                                                     axesA=axes[0], axesB=axes[1], color=color, alpha=.75, linewidth=.8)
                        fig.add_artist(connection)
                    message = f"{len(selected)} / {status['assignment_count']} assignments after NMS"
                    if not len(selected):
                        message = 'No valid candidate matches'
                    fig.suptitle(f"{summary['model_label']} / {pair['id']} / PC1 {side} candidate\n"
                                 f'{message}; final high-dimensional features, Euclidean distance')
                    spatial.save_figure(fig, path / f"{pair['id']}_{side}", plt)


def save_class(path, inferred, labels, class_names, label, args):
    path.mkdir(parents=True, exist_ok=True)
    arrays, metadata = class_embedding(inferred['means'], args)
    arrays.update(labels=np.asarray(labels, dtype=np.int64), counts=inferred['counts'])
    np.savez_compressed(path / 'class_embedding.npz', **arrays)
    metadata.update(model_label=label, class_names=class_names,
                    images=int(inferred['counts'].sum()), classes=len(labels),
                    feature_mean='arithmetic average of final global features over selected validation images')
    spatial.write_json(path / 'summary.json', metadata)
    with (path / 'class_embedding.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['class_label', 'class_name', 'images', 'tsne_x', 'tsne_y'])
        for i, class_label in enumerate(labels):
            coordinate = arrays['embedding'][i].tolist() if len(arrays['embedding']) else ['', '']
            writer.writerow([class_label, class_names[str(class_label)], int(inferred['counts'][i]), *coordinate])
    return metadata


def save_matching(path, inferred, pairs, dataset, label, args, groups):
    path.mkdir(parents=True, exist_ok=True)
    rows = {index: i for i, index in enumerate(inferred['matching_indices'])}
    np.savez_compressed(path / 'features.npz', features=inferred['maps'], inputs=inferred['inputs'],
                        dataset_indices=np.asarray(inferred['matching_indices']))
    report = dict(model_label=label, pairs=[], accuracy='not evaluated: no part/keypoint ground truth')
    matching = 'patch_matching' in args.tasks
    if groups:
        report['rgb_groups'] = []
        for i, group in enumerate(groups):
            group_id = f'group{i:03d}'
            indices = [rows[index] for index in group]
            arrays, variants = rgb_analysis(inferred['maps'][indices], args.foreground_side)
            np.savez_compressed(path / f'{group_id}.npz', **arrays)
            report['rgb_groups'].append(dict(id=group_id, cache_rows=indices,
                                             label=int(dataset.targets[group[0]]), pca_rgb=variants))
    with ((path / 'matches.csv').open('w', newline='') if matching else nullcontext()) as stream:
        if matching:
            writer = csv.writer(stream)
            writer.writerow(['pair', 'side', 'source_patch', 'target_patch', 'euclidean_distance', 'shown_after_nms'])
        for i, (source, target) in enumerate(pairs):
            pair_id = f'pair{i:03d}'
            a, b = rows[source], rows[target]
            record = {}
            if matching or 'pc1' in args.tasks:
                arrays, record = pair_analysis(inferred['maps'][a], inferred['maps'][b], args)
                np.savez_compressed(path / f'{pair_id}.npz', **arrays)
            record.update(id=pair_id, cache_rows=[a, b],
                          source=str(Path(dataset.samples[source][0]).relative_to(dataset.root)),
                          target=str(Path(dataset.samples[target][0]).relative_to(dataset.root)))
            report['pairs'].append(record)
            if not matching:
                continue
            for side in record['sides']:
                selected = set(arrays[f'{side}_selected'].tolist())
                for j, (u, v, distance) in enumerate(zip(arrays[f'{side}_source_indices'],
                        arrays[f'{side}_target_indices'], arrays[f'{side}_distances'])):
                    writer.writerow([pair_id, side, int(u), int(v), float(distance), j in selected])
    spatial.write_json(path / 'summary.json', report)
    return report


def run(args):
    output = Path(args.output_dir).expanduser().resolve()
    if args.render_only:
        report = json.loads((output / 'report.json').read_text())
        if report['status'] != 'complete':
            raise ValueError('Render-only requires complete caches')
        available = set(report['settings']['tasks'])
        if 'patch_matching' in available or ('pca_rgb' in available and report['format_version'] == 1):
            available.add('pc1')
        tasks = args.tasks or [t for t in report['settings']['tasks'] if t in SPATIAL_TASKS or t == 'class_tsne']
        if not tasks or set(tasks) - (available & {'class_tsne', *SPATIAL_TASKS}):
            raise ValueError('Select cached renderable tasks: class_tsne, pc1, patch_matching, pca_rgb')
        if args.render_pairs and not SPATIAL_TASKS.intersection(tasks):
            raise ValueError('--render-pairs requires a spatial task')
        for model in report['models']:
            root = output / model['directory']
            for task in tasks:
                if task == 'class_tsne':
                    render_class(root / task)
                else:
                    render_matching(root / 'patch_matching', args.render_pairs, task)
        return report
    if not args.checkpoints:
        raise ValueError('Supply --checkpoints for feature extraction')
    for dependency in (['scipy'] if 'patch_matching' in args.tasks else []) + (['sklearn'] if 'class_tsne' in args.tasks else []):
        if importlib.util.find_spec(dependency) is None:
            raise ImportError(f'Missing {dependency}; install requirements-dino-analysis.txt')
    paths = [Path(p).expanduser().resolve() for p in args.checkpoints]
    if len(set(paths)) != len(paths):
        raise ValueError('Duplicate checkpoints')
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.official:
        spatial.official_source(args.official_source)
        if not Path(args.official_weights).expanduser().is_file():
            raise FileNotFoundError(f'Missing official weights: {args.official_weights}; download {spatial.OFFICIAL_URL}')
    if output.exists() and any(output.iterdir()) and not args.overwrite:
        raise FileExistsError(f'Output directory is not empty: {output}')
    dataset = NumericImageFolder(Path(args.data_root).expanduser() / 'val')
    labels, class_indices = [], []
    if CLASS_TASKS.intersection(args.tasks):
        labels, class_indices = sample_classes(dataset, args.class_per_class, args.class_limit, args.seed)
        if len(labels) < 2:
            raise ValueError('Class analysis requires at least two classes')
    pairs = select_pairs(dataset, args) if SPATIAL_TASKS.intersection(args.tasks) else []
    groups = rgb_groups(dataset, pairs) if 'pca_rgb' in args.tasks else []
    names = {str(value): name for name, value in dataset.class_to_idx.items()}
    if args.class_names and 'class_tsne' in args.tasks:
        supplied = json.loads(Path(args.class_names).read_text())
        if not isinstance(supplied, dict) or not all(isinstance(value, str) for value in supplied.values()):
            raise ValueError('Class names must be a JSON object mapping numeric labels to text')
        names.update(supplied)
    def record(index):
        return dict(index=index, path=str(Path(dataset.samples[index][0]).relative_to(dataset.root)),
                    label=dataset.targets[index])
    subset = dict(classes=[record(i) for i in class_indices],
                  pairs=[dict(source=record(a), target=record(b)) for a, b in pairs])
    if groups:
        subset['rgb_groups'] = [[record(i) for i in group] for group in groups]
    if not class_indices and not pairs:
        subset['resources'] = [record(i) for i in range(min(args.batch_size, len(dataset)))]
    output.mkdir(parents=True, exist_ok=True)
    spatial.write_json(output / 'subset.json', subset)
    report = dict(format_version=2, status='running', settings=vars(args).copy(), models=[],
                  subset_sha256=spatial.sha256(output / 'subset.json'),
                  runtime=dict(torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda),
                  scope='final pass of selected stage; trained recurrence preserved; no loop comparisons',
                  paper_conventions=dict(class_tsne='DINO appendix H: class means, PCA 30, perplexity 20, LR 200, 5000 steps',
                    patch_matching='DINOv2 section 7.5: PCA candidate foreground, Euclidean assignment, NMS',
                    pca_rgb='Three same-class images, joint PC1, refit retained patches, shared 1/99 percentiles'))
    spatial.write_json(output / 'report.json', report)
    torch.set_num_threads(args.cpu_threads)
    first_size = None
    for i in range(len(paths) + int(args.official)):
        started = time.perf_counter()
        model, kind, metadata = (spatial.load_local(paths[i]) if i < len(paths) else
                                spatial.load_official(args.official_source, args.official_weights, first_size))
        size = metadata['input_size']
        if kind in ('vit', 'official') and (size < 16 or size % 16):
            raise ValueError('ViT input size must be a positive multiple of 16')
        first_size = size if first_size is None else first_size
        label = f"m{i:02d} {kind} / epoch {metadata['epoch']} / {metadata['sha256'][:8]}"
        directory = f"m{i:02d}_{kind}_{metadata['sha256'][:10]}"
        destination = output / directory
        destination.mkdir(parents=True, exist_ok=True)
        definition = feature_definition(kind, model, args.conv_stage)
        if kind == 'conv' and args.conv_stage is not None:
            label += f' / stage {args.conv_stage}'
        print(f'Analyzing {label}: input={size}', flush=True)
        if args.device.startswith('cuda'):
            torch.cuda.reset_peak_memory_stats(args.device)
        inferred = infer(model, kind, dataset, labels, class_indices, pairs, size, args)
        if inferred['maps'] is not None:
            definition['spatial_shape_hwc'] = list(inferred['maps'].shape[1:])
        gpu_peak = torch.cuda.max_memory_allocated(args.device) if args.device.startswith('cuda') else None
        if 'resources' in args.tasks:
            parameters = sum(p.numel() for p in model.parameters())
        del model
        item = dict(metadata, directory=directory, label=label, features=definition,
                    forwarded_images=inferred['forwarded_images'], inference_seconds=inferred['inference_seconds'],
                    images_per_second=inferred['forwarded_images'] / max(inferred['inference_seconds'], 1e-12),
                    peak_cuda_allocated_bytes=gpu_peak,
                    preprocessing=dict(resize=int(size / .875), crop=size, interpolation='bicubic',
                                       mean=spatial.MEAN.tolist(), std=spatial.STD.tolist()), tasks={})
        if 'resources' in args.tasks:
            item['tasks']['resources'] = dict(backbone_parameters=parameters, peak_cuda_allocated_bytes=gpu_peak)
        if 'class_tsne' in args.tasks:
            result = save_class(destination / 'class_tsne', inferred, labels, names, label, args)
            item['tasks']['class_tsne'] = {key: result[key] for key in ('status', 'images', 'classes', 'pca_dim', 'perplexity')}
        elif class_indices:
            np.savez_compressed(destination / 'class_means.npz', means=inferred['means'],
                                counts=inferred['counts'], labels=labels)
        if 'class_neighbors' in args.tasks:
            neighbors = class_neighbors(inferred['means'], labels)
            spatial.write_json(destination / 'class_neighbors.json', neighbors)
            item['tasks']['class_neighbors'] = dict(k=neighbors['k'], same_group_fraction=neighbors['same_group_fraction'])
        if 'class_spectrum' in args.tasks:
            if 'class_tsne' in args.tasks:
                with np.load(destination / 'class_tsne/class_embedding.npz') as cache:
                    spectrum = class_spectrum(cache['pca_eigenvalues'], result['pca_rank'])
            else:
                pca = spatial.fit_pca(inferred['means'])
                spectrum = class_spectrum(pca['eigenvalues'], pca['rank'])
            spatial.write_json(destination / 'class_spectrum.json', spectrum)
            item['tasks']['class_spectrum'] = {k: v for k, v in spectrum.items() if k != 'eigenvalues'}
        if pairs:
            result = save_matching(destination / 'patch_matching', inferred, pairs, dataset, label, args, groups)
            for task in SPATIAL_TASKS.intersection(args.tasks):
                counts = dict(groups=len(groups)) if task == 'pca_rgb' else dict(pairs=len(result['pairs']))
                item['tasks'][task] = dict(**counts, images=len(inferred['matching_indices']),
                                           foreground_side=args.foreground_side, cache='patch_matching')
        del inferred
        item['elapsed_seconds'] = time.perf_counter() - started
        report['models'].append(item)
        spatial.write_json(output / 'report.json', report)
        print(f'Completed {label}: {item["elapsed_seconds"] / 60:.1f} min', flush=True)
    report['status'] = 'complete'
    report['elapsed_seconds'] = sum(model['elapsed_seconds'] for model in report['models'])
    spatial.write_json(output / 'report.json', report)
    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--conv-stage', type=int, choices=[3],
                        help='Use ConvNeXt stage 3 final pass for all spatial tasks (default: last active stage)')
    parser.add_argument('--checkpoints', nargs='+', default=[])
    parser.add_argument('--tasks', nargs='+', choices=sorted(CLASS_TASKS | SPATIAL_TASKS | {'resources'}),
                        help='Default: class_tsne patch_matching. Render-only defaults to cached plots.')
    parser.add_argument('--data-root', default=os.environ.get("DATA_ROOT", "data/imagenet"))
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--cpu-threads', type=int, default=1)
    parser.add_argument('--precision', choices=['fp32', 'bf16'], default='fp32')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--class-per-class', type=int, default=0, help='0: all validation images per class')
    parser.add_argument('--class-limit', type=int, default=0, help='0: all classes; positive selects seeded classes')
    parser.add_argument('--class-normalization', choices=['none', 'l2'], default='none')
    parser.add_argument('--class-names', help='Optional JSON mapping numeric labels to human-readable names')
    parser.add_argument('--pca-dim', type=int, default=30)
    parser.add_argument('--perplexity', type=float, default=20.)
    parser.add_argument('--learning-rate', type=float, default=200.)
    parser.add_argument('--tsne-iterations', type=int, default=5000)
    parser.add_argument('--match-classes', type=int, default=341)
    parser.add_argument('--match-per-class', type=int, default=3)
    parser.add_argument('--pairs-manifest', help='Previous subset.json or JSON list of {source, target} paths relative to val/')
    parser.add_argument('--foreground-side', choices=['both', 'positive', 'negative'], default='positive')
    parser.add_argument('--nms-radius', type=float, default=2., help='Euclidean endpoint radius in feature-grid cells')
    parser.add_argument('--max-matches', type=int, default=20)
    parser.add_argument('--official', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--official-source', default=str(spatial.ROOT / 'third_party/dino_v1/vision_transformer.py'))
    parser.add_argument('--official-weights', default=str(spatial.ROOT / '.cache/dino_v1/dino_deitsmall16_pretrain.pth'))
    parser.add_argument('--render-only', action='store_true')
    parser.add_argument('--render-pairs', nargs='+', help='Cached IDs, e.g. pair001 pair022')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args(argv)
    for name in ('batch_size', 'cpu_threads', 'pca_dim', 'match_classes', 'max_matches'):
        if getattr(args, name) < 1:
            parser.error(f'--{name.replace("_", "-")} must be positive')
    if args.match_per_class < 2 or min(args.workers, args.class_per_class, args.class_limit, args.nms_radius) < 0:
        parser.error('match-per-class must be >=2; workers, class limits, and nms radius must be nonnegative')
    if (args.perplexity <= 0 or args.learning_rate <= 0 or args.tsne_iterations < 251 or
            not np.isfinite([args.perplexity, args.learning_rate, args.nms_radius]).all()):
        parser.error('perplexity/LR must be finite and positive; iterations >=251; radius finite')
    if args.conv_stage is not None and args.render_only:
        parser.error('--conv-stage selects inference features; render-only uses the cached stage')
    if args.render_pairs and not args.render_only:
        parser.error('--render-pairs requires --render-only')
    if args.tasks is None and not args.render_only:
        args.tasks = DEFAULT_TASKS.copy()
    if args.tasks and len(set(args.tasks)) != len(args.tasks):
        parser.error('Tasks must be unique')
    return args


if __name__ == '__main__':
    run(parse_args())
