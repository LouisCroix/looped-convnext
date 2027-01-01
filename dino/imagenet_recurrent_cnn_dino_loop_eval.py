"""Weighted ImageNet kNN sweep for a frozen Looped DINO ConvNeXt or ViT teacher."""

import argparse
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist

import imagenet_recurrent_cnn_dino as dino
import imagenet_recurrent_cnn_loop_eval as loop
import imagenet_recurrent_vit_loop_eval as vit_loop
from recurrent_cnn import validate_stage_arrays
from speedups import compiled_graphs


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--sweep-mode', choices=['stage3', 'all', 'vit'], default='stage3')
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--amp', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--amp-dtype', choices=['float16', 'bfloat16', 'float32'], default=None)
    parser.add_argument('--batch-size', '--eval-batch-size', dest='eval_batch_size', type=int, default=256)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--knn-k', type=int, default=20)
    parser.add_argument('--knn-temperature', type=float, default=.07)
    parser.add_argument('--knn-train-limit', '--limit-train', type=int, default=0)
    parser.add_argument('--knn-val-limit', '--limit-val', type=int, default=0)
    parser.add_argument('--query-chunk', type=int, default=256)
    parser.add_argument('--bank-chunk', type=int, default=16384)
    parser.add_argument('--overwrite', action='store_true')
    dino.add_compile_argument(parser)
    args = parser.parse_args(argv)
    if args.compile and args.sweep_mode == 'vit':
        parser.error('--compile supports ConvNeXt only')
    if min(args.eval_batch_size, args.knn_k, args.query_chunk, args.bank_chunk) < 1:
        parser.error('batch size, k and chunk sizes must be positive')
    if min(args.workers, args.knn_train_limit, args.knn_val_limit) < 0:
        parser.error('worker count and sample limits must be nonnegative')
    if not math.isfinite(args.knn_temperature) or args.knn_temperature <= 0:
        parser.error('kNN temperature must be finite and positive')
    if args.amp_dtype is None:
        args.amp_dtype = 'bfloat16' if args.amp else 'float32'
    if args.amp is False or (args.amp is None and args.device == 'cpu'):
        args.amp_dtype = 'float32'
    return args


@dataclass(frozen=True)
class ViTLoopSpec:
    depth: int
    training_repeats: int
    midloop: int
    itermode: str
    vit_model: str


def build_teacher(path, mode):
    config, weights, source = dino.load_teacher_state(path)
    if config.model_type == 'vit':
        if mode != 'vit':
            raise ValueError('DINO ViT checkpoints require SWEEP_MODE=vit')
        spec = ViTLoopSpec(config.vit_depth, config.vit_repeats, config.midloop,
                           config.itermode, config.vit_model)
    else:
        if mode == 'vit':
            raise ValueError('SWEEP_MODE=vit requires a DINO ViT checkpoint')
        spec = loop.LoopSpec(*validate_stage_arrays(config.arr1, config.arr2))
        training = loop.training_sweep_repeats(spec, mode)
        if not training:
            raise ValueError('Stage 3 is disabled in this checkpoint')
        # Allocate execution and drop-path schedules for the longest forward pass.
        config.arr2 = loop.sweep_stage_repeats(spec, 2 * training, mode)
    teacher = torch.nn.Module()
    teacher.backbone = dino.build_backbone(config, teacher=True)
    teacher.backbone.load_state_dict(weights, strict=True)
    teacher.requires_grad_(False).eval()
    return teacher, spec, source, getattr(config, 'seed', 0)


def sweep_metadata(args, source, mode, architecture, counts):
    # Only named when on: sweeps without it keep their metadata, and one sweep never mixes both.
    compiled = dict(compile=True) if getattr(args, 'compile', False) else {}
    return dict(checkpoint=source, data_root=str(args.data_root.resolve()), sweep_mode=mode,
                    **architecture, repeat_counts=counts,
                    seed=args.seed, k=args.knn_k, temperature=args.knn_temperature,
                    train_limit=args.knn_train_limit, val_limit=args.knn_val_limit,
                    amp_dtype=args.amp_dtype, device=args.device, world_size=args.world_size,
                    batch_size=args.eval_batch_size, query_chunk=args.query_chunk, bank_chunk=args.bank_chunk, **compiled)


def save_sweep(base, records, metadata, training, mode, stage_fields):
    records.sort(key=lambda row: row['repeats'])
    loop.atomic_json_save(dict(metadata=metadata, records=records), base.with_suffix('.json'))
    fields = ('repeats', *stage_fields,
              'block_applications', 'top1', 'top5', 'train_samples', 'val_samples', 'elapsed_sec')
    loop.write_csv(records, base.with_suffix('.csv'), fields)
    loop.save_plot(records, training, base.with_suffix('.png'), mode,
                   weights_label='DINO Teacher kNN', metric='top1')



def run(args, device):
    mode = args.sweep_mode
    fall_back = dino.resolve_compile(args, cuda=device.type == 'cuda', convnext=mode != 'vit')
    teacher, spec, source, seed = build_teacher(args.checkpoint, mode)
    if args.seed is None:
        args.seed = seed
    if mode == 'vit':
        training = spec.training_repeats
        architecture = asdict(spec)
        stage_fields = ()
    else:
        training = loop.training_sweep_repeats(spec, mode)
        architecture = dict(training_stage_repeats=list(spec.training_stage_repeats))
        stage_fields = tuple(f'stage{i}_repeats' for i in range(1, 5))
    counts = loop.sweep_repeat_counts(training)
    if args.output_dir is None:
        args.output_dir = args.checkpoint.parent / f'{args.checkpoint.stem}_knn_loop_eval' / args.amp_dtype / mode
    base = args.output_dir / f'{mode}_knn_loop_sweep'
    result_path = base.with_suffix('.json')
    metadata = sweep_metadata(args, source, mode, architecture, counts)

    def resume():
        args.output_dir.mkdir(parents=True, exist_ok=True)
        if args.overwrite or not result_path.exists():
            return [], False
        saved = json.loads(result_path.read_text())
        # By default, a sweep that was made with the original code stays with it.
        original = args.compile and fall_back and 'compile' not in saved['metadata']
        if original:
            del metadata['compile']
        if saved['metadata'] != metadata:
            hint = ', or --no-compile (COMPILE=0) to continue a sweep of the original code' if 'compile' in metadata else ''
            raise ValueError('Checkpoint or evaluation settings changed. '
                             f'Use --overwrite or a new output directory{hint}.')
        return saved['records'], original

    records, original = loop._primary_call(args, resume)
    if original:
        args.compile = False
        metadata.pop('compile', None)  # on the other ranks too
        if args.rank == 0:
            print('This sweep was made with the original code, so it continues with it; '
                  '--overwrite or a new output directory starts one with compiled code', flush=True)
    completed = {r['repeats'] for r in records}

    def save():
        save_sweep(base, records, metadata, training, mode, stage_fields)

    datasets = None
    for repeats in counts:
        if repeats in completed:
            continue
        if datasets is None:
            teacher.to(device)
            datasets = dino.knn_datasets(args)
            if args.compile:
                loop.set_sweep_repeats(teacher.backbone, spec, training, mode)
                dino.compile_backbones(args, device, teacher, knn_sizes=dino.knn_batch_sizes(args, datasets, args.rank),
                                       fall_back=fall_back)
                if not args.compile:  # it fell back
                    if records:
                        raise RuntimeError('This sweep was started with compiled code, which could not be set up now; '
                                           'use --no-compile with --overwrite or a new output directory')
                    del metadata['compile']
                graphs = compiled_graphs()
            if args.rank == 0:
                print(f'compile={args.compile}', flush=True)
        if mode == 'vit':
            vit_loop.set_eval_repeats(teacher.backbone, spec, repeats)
            stage_counts = {}
        else:
            loop.set_sweep_repeats(teacher.backbone, spec, repeats, mode)
            stage_counts = dict(zip(stage_fields, teacher.backbone.stage_repeats))
        if args.rank == 0:
            print(f'kNN repeats={repeats}/{counts[-1]} mode={mode} training={training}', flush=True)
        start = time.monotonic()
        metrics = dino.evaluate_knn(args, teacher, device, args.rank, datasets=datasets)
        record = dict(repeats=repeats, **stage_counts,
                      block_applications=teacher.backbone.block_applications,
                      **metrics, elapsed_sec=time.monotonic() - start)
        records.append(record)
        loop._primary_call(args, save)
        if args.rank == 0:
            print(json.dumps(record), flush=True)
    if args.compile and datasets is not None and compiled_graphs() > graphs:
        print(f'rank {args.rank}: compiled {compiled_graphs() - graphs} more graphs during the sweep; expected none', flush=True)
    if datasets is None:
        loop._primary_call(args, save)
    if args.rank == 0:
        print(f'Results saved to {result_path}')


def main(argv=None):
    args = parse_args(argv)
    args.rank = int(os.environ.get('RANK', 0))
    args.world_size = int(os.environ.get('WORLD_SIZE', 1))
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.cuda.set_device(int(os.environ.get('LOCAL_RANK', 0)))
        if args.amp_dtype == 'bfloat16' and not torch.cuda.is_bf16_supported():
            raise RuntimeError('BF16 AMP requires a CUDA device with BF16 support')
    if args.world_size > 1:
        dist.init_process_group('nccl' if device.type == 'cuda' else 'gloo')
    try:
        run(args, device)
    finally:
        if args.world_size > 1:
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
