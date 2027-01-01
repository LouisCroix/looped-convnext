#!/usr/bin/env python
"""--compile and --no-compile in DINO pretraining and kNN evaluation, through the real command lines on a CPU.

    python dino/tests_speed/test_compile.py

Uses random pictures and a tiny model. The first run compiles for a few minutes; later runs use the
compiler's cache. REFERENCE_REPO=/path/to/checkout also compares runs with --no-compile bit for bit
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
# Runs a script on the CPU with the default of a CUDA device. On FAILING_RANK, the set-up fails after everything was compiled.
AS_ON_CUDA = f"""import importlib, os, sys
sys.path.insert(0, {str(DINO)!r})
import imagenet_recurrent_cnn_dino as dino
resolve, build = dino.resolve_compile, dino.build_graphs
dino.resolve_compile = lambda a, cuda, convnext: resolve(a, True, convnext)
def build_and_fail(*args):
    build(*args)
    raise RuntimeError('simulated failure')
if os.environ.get('RANK', '0') == os.environ.get('FAILING_RANK'):
    dino.build_graphs = build_and_fail
importlib.import_module(sys.argv[1]).main(sys.argv[2:])
"""
FALL_BACK = 'WARNING: Running the original, slower code'


def execute(script, *args, code=DINO, processes=1, env=None, error=None, as_on_cuda=False, failing_rank=None):
    """Run a script; return its output. error: text of the failure that is expected."""
    if as_on_cuda:
        code, script, args = DATA.parent, 'as_on_cuda.py', (Path(script).stem, *args)
        (code / script).write_text(AS_ON_CUDA)
    if failing_rank is not None:
        env = {**(env or {}), 'FAILING_RANK': str(failing_rank)}
    command = [sys.executable]
    if processes > 1:
        command += ['-m', 'torch.distributed.run', '--standalone', '--local-addr=127.0.0.1', f'--nproc-per-node={processes}']
    environment = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '2', **(env or {})}
    result = subprocess.run([*command, str(code / script), *map(str, args)], env=environment,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if error is None:
        assert result.returncode == 0, result.stdout[-3000:]
        assert 'more graphs' not in result.stdout, result.stdout[-3000:]
        assert result.stdout.count(FALL_BACK) == (failing_rank is not None), result.stdout[-3000:]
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


def recorded_option(run):
    """The option in config.json and in the last checkpoint."""
    values = {json.loads((run / 'config.json').read_text())['compile'], load(run / 'checkpoint_latest.pth')['config']['compile']}
    assert len(values) == 1, values
    return values.pop()


def test_when_to_compile(folder):
    from imagenet_recurrent_cnn_dino import parse_args, resolve_compile
    import imagenet_recurrent_cnn_dino_loop_eval as sweep
    for parse, options in ((parse_args, []), (sweep.parse_args, ['--checkpoint', 'c', '--data-root', 'd'])):
        for option, expected in ((None, None), ('--compile', True), ('--no-compile', False)):
            for cuda in (True, False):
                for convnext in (True, False):
                    a = parse(options + ([option] if option else []))
                    assert a.compile is expected
                    assert resolve_compile(a, cuda, convnext) is (option is None)
                    assert a.compile is (cuda and convnext if option is None else expected)


def test_no_compile_is_identical_to_reference(folder):
    if REFERENCE is None:
        return 'skipped, set REFERENCE_REPO'
    for processes in (1, 2):
        mine = train(folder / f'mine{processes}', '--no-compile', processes=processes)[0]
        reference = train(folder / f'reference{processes}', processes=processes, code=REFERENCE)[0]
        assert name(mine) == name(reference)
        compare(contents(reference), contents(mine))
    reference = contents(folder.glob('reference1/*/*').__next__())
    mine = folder.glob('mine1/*/*').__next__()
    compare(reference, contents(resume(mine, folder / 'by_reference', code=REFERENCE)))
    compare(reference, contents(resume(folder.glob('reference1/*/*').__next__(), folder / 'by_mine', '--no-compile')))


def test_default_without_cuda_is_no_compile(folder):
    off, default = (train(folder / kind, *args)[0] for kind, args in (('off', ['--no-compile']), ('default', [])))
    compare(contents(off), contents(default))
    assert not recorded_option(off) and not recorded_option(default)


def test_default_with_cuda(folder):
    """Compiled like with --compile. If one of two processes fails, both continue with the original code."""
    if not HAS_COMPILER:
        return 'skipped, no C++ compiler'
    off = train(folder / 'off', '--no-compile', processes=2)[0]
    compiled = train(folder / 'compiled', '--compile', processes=2)[0]
    default = train(folder / 'default', processes=2, as_on_cuda=True)[0]
    compare(contents(compiled), contents(default))
    assert recorded_option(compiled) and recorded_option(default)
    fallen_back = train(folder / 'fallen_back', processes=2, as_on_cuda=True, failing_rank=1)[0]
    compare(contents(off), contents(fallen_back))
    assert not recorded_option(fallen_back) and name(off) == name(fallen_back)
    train(folder / 'stopped', '--compile', processes=2, as_on_cuda=True, failing_rank=1, error='rank 1: RuntimeError: simulated failure')
    # Other reasons.
    no_compiler = train(folder / 'no_compiler', as_on_cuda=True, failing_rank=0, env={'CXX': 'no-such-compiler'})
    disabled = train(folder / 'disabled', as_on_cuda=True, failing_rank=0, env={'TORCHDYNAMO_DISABLE': '1'})
    assert 'needs a C++ compiler' in no_compiler[1] and 'nothing was compiled' in disabled[1]
    compare(contents(no_compiler[0]), contents(disabled[0]))


def test_launchers_pass_the_option(folder):
    checkpoint = folder / 'empty.pth'
    checkpoint.touch()
    environment = {**os.environ, 'DRY_RUN': '1', 'PYTHON_BIN': sys.executable, 'DATA_ROOT': str(DATA), 'CHECKPOINT': str(checkpoint)}
    environment.pop('COMPILE', None)
    for launcher, settings in (('run_imagenet_recurrent_cnn_dino.sh', {'MODEL_TYPE': 'conv', 'CHECKPOINT': ''}),
                               ('run_imagenet_recurrent_cnn_dino_loop_eval.sh', {})):
        for value, expected in ((None, []), ('', []), ('1', ['--compile']), ('0', ['--no-compile']), ('2', None)):
            result = subprocess.run(['bash', str(DINO / 'script' / launcher)], capture_output=True, text=True,
                                    env={**environment, **settings, **({} if value is None else {'COMPILE': value})})
            if expected is None:
                assert result.returncode and 'COMPILE must be 0' in result.stderr, result.stderr
            else:
                assert result.returncode == 0, result.stderr
                command = result.stdout.splitlines()[0].split()
                assert [word for word in command if word.endswith('compile')] == expected, command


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
    compare(contents(compiled), contents(resume(compiled, folder / 'b', '--no-compile')), 1e-2)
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

    def evaluate(out, *args, **options):
        execute('imagenet_recurrent_cnn_dino.py', '--eval-only', '--checkpoint', checkpoint, '--data-root', DATA,
                '--output-dir', folder / out, '--batch-size', 1, '--global-batch-size', 1, '--amp-dtype', 'float32', *KNN, *args,
                **options)
        return json.loads(next((folder / out).rglob('knn.json')).read_text())

    def sweep(out, *args, **options):
        execute('imagenet_recurrent_cnn_dino_loop_eval.py', '--checkpoint', checkpoint, '--data-root', DATA,
                '--output-dir', folder / out, '--sweep-mode', 'all', '--device', 'cpu', *KNN, *args, **options)
        return json.loads((folder / out / 'all_knn_loop_sweep.json').read_text())

    single, loops = evaluate('eval', '--no-compile'), sweep('sweep', '--no-compile')
    compare(loops, sweep('sweep_default'))
    assert 'compile' not in loops['metadata']
    if REFERENCE is not None:
        compare(sweep('sweep_reference', code=REFERENCE), loops)
    if not HAS_COMPILER:
        return 'partly skipped, no C++ compiler'
    assert evaluate('eval_compiled', '--compile') == single
    compiled = sweep('sweep_compiled', '--compile')
    assert compiled['metadata'].pop('compile') is True
    compare(loops, compiled)
    # The default with a CUDA device, and falling back.
    assert evaluate('eval_default', as_on_cuda=True) == evaluate('eval_fallen_back', as_on_cuda=True, failing_rank=0) == single
    default = sweep('sweep_compiled_default', as_on_cuda=True)
    assert default['metadata'].pop('compile') is True
    compare(compiled, default)
    fallen_back = sweep('sweep_fallen_back', as_on_cuda=True, failing_rank=0)
    compare(loops, fallen_back)
    # One results file never mixes both. By default, one of the original code stays with it, finished or not, on every rank.
    sweep('sweep', '--compile', as_on_cuda=True, error='to continue a sweep of the original code')
    assert sweep('sweep', as_on_cuda=True) == loops
    results = folder / 'sweep_fallen_back' / 'all_knn_loop_sweep.json'
    for processes in (1, 2):
        saved = json.loads(results.read_text())
        saved['metadata']['world_size'] = processes
        saved['records'].pop()
        results.write_text(json.dumps(saved))
        repeated = sweep('sweep_fallen_back', as_on_cuda=True, processes=processes)
        assert repeated['records'][:-1] == saved['records']
        compare(loops['records'], repeated['records'])
        assert 'compile' not in repeated['metadata']
    results = folder / 'sweep_compiled' / 'all_knn_loop_sweep.json'
    saved = json.loads(results.read_text())
    saved['records'].pop()
    results.write_text(json.dumps(saved))
    sweep('sweep_compiled', as_on_cuda=True, failing_rank=0, error='This sweep was started with compiled code')
    sweep('sweep_compiled', '--no-compile', error='Use --overwrite or a new output directory.')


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
