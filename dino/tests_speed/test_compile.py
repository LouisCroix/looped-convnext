#!/usr/bin/env python
"""--compile in DINO pretraining and kNN evaluation, through the real command lines on a CPU.

    python dino/tests_speed/test_compile.py

Uses random pictures and a tiny model. The first run compiles for a few minutes; later runs use the
compiler's cache. REFERENCE_REPO=/path/to/checkout also compares runs without --compile bit for bit
with that checkout of the original code, and resumes across the two.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image
import torch

DINO = Path(__file__).resolve().parents[1]
REFERENCE = Path(os.environ['REFERENCE_REPO']) / 'dino' if os.environ.get('REFERENCE_REPO') else None
HAS_COMPILER = shutil.which(os.environ.get('CXX') or 'g++') is not None
sys.path.insert(0, str(DINO))

MODEL = '''--conv-model a --arr1 1,2,0,0 --arr2 2,2,0,0 --drop-path-rate 0.5 --hidden-dim 16 --bottleneck-dim 8
    --out-dim 32 --global-size 32 --local-size 16 --local-crops 2 --batch-size 2 --epochs 2 --warmup-epochs 1
    --teacher-temp-warmup-epochs 1 --limit-train 16 --workers 0 --save-every 1 --log-every 1 --wandb-mode disabled
    --knn-every 1'''.split()
# 10 and 5 images in batches of 4: batch sizes 4, 2 and 1.
KNN = '--eval-batch-size 4 --knn-k 3 --knn-train-limit 10 --knn-val-limit 5 --workers 0'.split()
RUN_SPECIFIC = {'output_dir', 'run_id', 'resume', 'images_per_second', 'elapsed_sec', 'compile'}


def execute(script, *args, code=DINO, processes=1, env=None, error=None):
    """Run a script; return its output. error: text of the failure that is expected."""
    command = [sys.executable]
    if processes > 1:
        command += ['-m', 'torch.distributed.run', '--standalone', '--local-addr=127.0.0.1', f'--nproc-per-node={processes}']
    environment = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '2', **(env or {})}
    result = subprocess.run([*command, str(code / script), *map(str, args)], env=environment,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if error is None:
        assert result.returncode == 0, result.stdout[-3000:]
        assert 'more graphs' not in result.stdout, result.stdout[-3000:]
    else:
        assert result.returncode != 0 and error in result.stdout, result.stdout[-3000:]
    return result.stdout


def make_data(root):
    generator = np.random.default_rng(0)
    for split, count in (('train', 12), ('val', 6)):
        for label in ('a', 'b'):
            (root / split / label).mkdir(parents=True)
            for i in range(count):
                pixels = generator.integers(0, 256, (40, 48, 3), dtype=np.uint8)
                Image.fromarray(pixels).save(root / split / label / f'{i}.png')


def train(folder, *args, code=DINO, processes=1, precision='float32', **options):
    """Pretrain for two epochs; return the run's folder and its output."""
    output = execute('imagenet_recurrent_cnn_dino.py', '--data-root', DATA, '--output-dir', folder,
                     '--global-batch-size', 4 * processes, '--amp-dtype', precision, *MODEL, *KNN, *args,
                     code=code, processes=processes, **options)
    if options.get('error'):
        return None, output
    runs = [path.parent for path in Path(folder).rglob('config.json')]
    assert len(runs) == 1, runs
    return runs[0], output


def resume(run, copy, *args, **options):
    """Repeat the second epoch of a run in a copy of its folder."""
    copy = Path(copy) / run.name
    shutil.copytree(run, copy)
    for path in copy.glob('checkpoint_0001.pth'):
        state = load(path)
        state['config']['output_dir'] = str(copy)
        torch.save(state, path)
    train(copy.parent, '--resume', copy / 'checkpoint_0001.pth', *args, **options)
    return copy


def load(path):
    return torch.load(path, map_location='cpu', weights_only=False)


def contents(run):
    result = {path.name: load(path) for path in sorted(run.glob('*.pth'))}
    result['metrics'] = [json.loads(line) for line in (run / 'metrics.jsonl').read_text().splitlines()]
    return result


def compare(a, b, limit=0., path=''):
    """Check that two nested values are equal; floating-point ones up to a relative L2 distance of limit."""
    if torch.is_tensor(a) and limit and a.is_floating_point():
        assert a.dtype == b.dtype and a.shape == b.shape and a.is_contiguous() == b.is_contiguous(), path
        difference, scale = (a.double() - b.double()).norm(), a.double().norm()
        assert difference <= limit * scale + 1e-12, (path, (difference / scale).item())
    elif torch.is_tensor(a):
        assert a.dtype == b.dtype and torch.equal(a, b), path
    elif isinstance(a, np.ndarray):
        assert np.array_equal(a, b), path
    elif isinstance(a, dict):
        assert [k for k in a if k not in RUN_SPECIFIC] == [k for k in b if k not in RUN_SPECIFIC], path
        for key in a:
            if key not in RUN_SPECIFIC:
                compare(a[key], b[key], limit, f'{path}/{key}')
    elif isinstance(a, (list, tuple)):
        assert type(a) is type(b) and len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, limit, f'{path}/{i}')
    elif isinstance(a, float) and limit:
        assert abs(a - b) <= limit * abs(a) + 1e-12, (path, a, b)
    else:
        assert type(a) is type(b) and a == b, (path, a, b)


def name(run):
    """Folder name of a run without its random part; it contains hashes of the configuration."""
    return run.parent.name, run.name.rsplit('-', 1)[0]


def test_default_is_identical_to_reference(folder):
    if REFERENCE is None:
        return 'skipped, set REFERENCE_REPO'
    for processes in (1, 2):
        mine = train(folder / f'mine{processes}', processes=processes)[0]
        reference = train(folder / f'reference{processes}', processes=processes, code=REFERENCE)[0]
        assert name(mine) == name(reference)
        compare(contents(reference), contents(mine))
    reference = contents(folder.glob('reference1/*/*').__next__())
    mine = folder.glob('mine1/*/*').__next__()
    compare(reference, contents(resume(mine, folder / 'by_reference', code=REFERENCE)))
    compare(reference, contents(resume(folder.glob('reference1/*/*').__next__(), folder / 'by_mine')))


def test_compiled_training(folder):
    """Same run, same random draws, results equal up to rounding; checkpoints interchangeable."""
    if not HAS_COMPILER:
        return 'skipped, no C++ compiler'
    summary = ''
    for precision, limit in (('float32', 1e-3), ('bfloat16', .1)):
        eager = train(folder / f'eager_{precision}', precision=precision)[0]
        compiled, output = train(folder / f'compiled_{precision}', '--compile', precision=precision)
        summary = next(line for line in output.splitlines() if line.startswith('Compiled'))
        assert name(eager) == name(compiled)
        compare(first_step(eager), first_step(compiled), limit)
        compare(contents(eager)['checkpoint_latest.pth']['rng'], contents(compiled)['checkpoint_latest.pth']['rng'])
    eager, compiled = (next(folder.glob(f'{kind}_float32/*/*')) for kind in ('eager', 'compiled'))
    compare(contents(eager), contents(resume(eager, folder / 'a', '--compile')), 1e-2)
    compare(contents(compiled), contents(resume(compiled, folder / 'b')), 1e-2)
    if REFERENCE is not None:
        compare(contents(compiled), contents(resume(compiled, folder / 'c', code=REFERENCE)), 1e-2)
    return 'ok, ' + summary.split('; compiler')[0]


def first_step(run):
    state = contents(run)['checkpoint_0001.pth']
    return {key: state[key] for key in ('student', 'teacher', 'criterion')}


def test_two_processes(folder):
    if not HAS_COMPILER:
        return 'skipped, no C++ compiler'
    eager = train(folder / 'eager', processes=2)[0]
    compiled = train(folder / 'compiled', '--compile', processes=2)[0]
    compare(contents(eager), contents(compiled), 1e-2)


def test_knn_evaluation(folder):
    checkpoint = train(folder / 'run')[0] / 'checkpoint_latest.pth'

    def evaluate(out, *args):
        execute('imagenet_recurrent_cnn_dino.py', '--eval-only', '--checkpoint', checkpoint, '--data-root', DATA,
                '--output-dir', folder / out, '--batch-size', 1, '--global-batch-size', 1, '--amp-dtype', 'float32', *KNN, *args)
        return json.loads(next((folder / out).rglob('knn.json')).read_text())

    def sweep(out, *args, **options):
        execute('imagenet_recurrent_cnn_dino_loop_eval.py', '--checkpoint', checkpoint, '--data-root', DATA,
                '--output-dir', folder / out, '--sweep-mode', 'all', '--device', 'cpu', *KNN, *args, **options)
        return json.loads((folder / out / 'all_knn_loop_sweep.json').read_text())

    single, loops = evaluate('eval'), sweep('sweep')
    assert 'compile' not in loops['metadata']
    if REFERENCE is not None:
        compare(sweep('sweep_reference', code=REFERENCE), loops)
    if not HAS_COMPILER:
        return 'partly skipped, no C++ compiler'
    assert evaluate('eval_compiled', '--compile') == single
    compiled = sweep('sweep_compiled', '--compile')
    assert compiled['metadata'].pop('compile') is True
    compare(loops, compiled)
    # One results file never mixes both.
    sweep('sweep', '--compile', error='settings changed')


def test_class_loop_export(folder):
    """analyze_dino_class_loops.py writes sweep files with its own arguments, which have no --compile."""
    try:
        import scipy  # noqa: F401, in requirements-dino-analysis.txt
    except ImportError:
        return 'skipped, needs scipy'
    script = """import sys; sys.path.insert(0, sys.argv[1])
import analyze_dino_class_loops as script
args = script.parse_args(['--conv-checkpoint', 'c', '--vit-checkpoint', 'v', '--data-root', 'd', '--output-dir', sys.argv[2]])
args.output_dir.mkdir()
spec = script.match.sweep.loop.LoopSpec((3, 3, 3, 1), (6, 6, 6, 6))
stages = {f'stage{i}_repeats': 6 for i in range(1, 5)}
script.export_sweep(args, 'conv', spec, 'c', [dict(stages, repeats=6, block_applications=60, top1=1., top5=2.,
                                                   train_samples=1, val_samples=1, elapsed_sec=1.)])
"""
    (folder / 'export.py').write_text(script)
    execute('export.py', DINO, folder / 'mine', code=folder)
    mine = (folder / 'mine/all_knn_loop_sweep.json').read_text()
    assert 'compile' not in json.loads(mine)['metadata']
    if REFERENCE is not None:
        execute('export.py', REFERENCE, folder / 'reference', code=folder)
        assert mine == (folder / 'reference/all_knn_loop_sweep.json').read_text()


def test_failures_are_loud(folder):
    train(folder / 'vit', '--compile', '--model-type', 'vit', error='--compile supports ConvNeXt only')
    no_compiler = {'CXX': 'no-such-compiler'}
    train(folder / 'compiler', '--compile', env=no_compiler, error='--compile needs a C++ compiler')
    if not HAS_COMPILER:
        return 'partly skipped, no C++ compiler'
    train(folder / 'disabled', '--compile', env={'TORCHDYNAMO_DISABLE': '1'}, error='nothing was compiled')
    # One failing rank stops both, before the first batch.
    wrapper = folder / 'one_rank_without_compiler.py'
    wrapper.write_text(f"import os, runpy, sys\nif os.environ['RANK'] == '1':\n    os.environ['CXX'] = 'no-such-compiler'\n"
                       f"sys.path.insert(0, {str(DINO)!r})\n"
                       f"runpy.run_path({str(DINO / 'imagenet_recurrent_cnn_dino.py')!r}, run_name='__main__')\n")
    execute(wrapper.name, '--data-root', DATA, '--output-dir', folder / 'ranks', '--global-batch-size', 8,
            '--amp-dtype', 'float32', *MODEL, *KNN, '--compile', code=folder, processes=2,
            error='rank 1: RuntimeError: --compile needs a C++ compiler')


if __name__ == '__main__':
    selected = sys.argv[1:]
    with tempfile.TemporaryDirectory() as temporary:
        DATA = Path(temporary) / 'data'
        make_data(DATA)
        for key, test in list(globals().items()):
            if key.startswith('test_') and (not selected or key in selected):
                folder = Path(temporary) / key
                folder.mkdir()
                print(f'{key}: {test(folder) or "ok"}', flush=True)
