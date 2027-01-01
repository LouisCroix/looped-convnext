# Speed-ups

ImageNet training and loop evaluation (`recognition/`), DINO pretraining and evaluation of ConvNeXt (`dino/`), and bulk sampling (`generation/`) run faster code by default on a CUDA device. One option brings back the original code path.

| Part | Default on a CUDA device | Original code path | Insist on the fast path |
|---|---|---|---|
| ImageNet trainer and loop evaluation | all three switches below | `--no-fast`, `FAST=0` | `--fast`, `FAST=1` |
| DINO trainer (also `--eval-only`) and loop evaluation, ConvNeXt only | compiled backbones | `--no-compile`, `COMPILE=0` | `--compile`, `COMPILE=1` |
| `sample.py` with `--npz` or `--latents` | compiled network and VAE decoder | `--no-compile` | `--compile` |

- **Original code path.** It gives the same results as the code before the speed-ups, bit for bit. (On a GPU this can be seen only with deterministic kernels; without them the original code does not always repeat itself either.) Without a CUDA device, with a ViT, and for grids of samples it is also the default.
- **Falling back.** By default, if the C++ compiler is missing, `torch.compile` fails or is disabled, or compiled and original outputs differ too much (not checked for sampling), the run logs one warning with the reason and continues with the original code. This happens before the first batch only; a later failure stops the run. After a fallback, a batch size chosen for the compiled model may run out of memory.
- **Several processes.** In training and evaluation, a failure in one process makes all of them fall back. Sampling processes (`--world`, `--rank`) are independent and each decides for itself, so one can fall back while the others do not; look for the warning in every log.
- **Insisting.** With `--fast` or `--compile`, such a failure stops the run.
- **What was used.** The log says so. The two trainers also store it in `config.json` and in the checkpoints, and the loop evaluations store it in their result files if the fast path was used. For sampling and for `--eval-only`, only the log has it.
- **Resuming.** Training can be resumed with either code path, in both directions, also from checkpoints written before the speed-ups existed. The loop evaluations do not mix both in one result file. By default, a sweep whose results were made with the original code, before the speed-ups existed or after falling back, continues with the original code, and the log says so; `OVERWRITE=1` starts it again with the fast path. An unfinished sweep made with the fast path stops if that cannot be set up any more.

No other script has these defaults. `train.py` in `generation/generation/` keeps its own `--compile`, which is off unless given.

## Recognition

| Switch | What it does | Results in bfloat16 and float32 |
|---|---|---|
| `--compile` | compiles each block, the stem, and the downsampling layers with `torch.compile` | equal up to rounding |
| `--fast-grn` | computes Global Response Normalization (GRN) and its gradient in one step; ConvNeXt V2 only, needs no compiler | equal up to rounding |
| `--joint-validation` | scores raw and EMA weights in one pass over the validation set; training only | identical |

`--no-compile`, `--no-fast-grn`, and `--no-joint-validation` leave one out. On a GPU, a switch given alone does not turn off the others; `--no-fast --fast-grn` turns on only one.

### Why the original code is slower

Most of the GPU time of a training step goes into GRN. Autocast runs it in float32 on the widest tensor of the block, as many small separate operations, and each one stores its result for the backward pass. Compiling fuses the small operations. `--fast-grn` replaces them by one operation with a hand-written gradient.

### Measurements

One RTX A5000 (24 GB), PyTorch 2.14.1, ConvNeXt V2-Tiny widths, `ARR1=3,3,3,1`, 224 × 224 random images, 7 × 7 kernels, bfloat16. Images per second, median of seven interleaved repeats, with mixup, AdamW, and the weight average but without image loading. The columns `--fast-grn` and `--compile` have only that switch on (with `--no-fast`).

| `ARR2` | Images per GPU | Original code | `--fast-grn` | `--compile` | both (default) |
|---|---:|---:|---:|---:|---:|
| 4,4,4,4 | 64 | 108 | 146 (1.35×) | 318 (2.94×) | 331 (3.06×) |
| 2,2,2,2 | 128 | 217 | 294 (1.35×) | 638 (2.93×) | 671 (3.09×) |
| 1,1,3,3 | 128 | 314 | 419 (1.33×) | 859 (2.73×) | 901 (2.87×) |
| 4,4,4,4, V1 blocks | 64 | 256 | – | 359 (1.40×) | – |
| 4,4,4,4, evaluation | 128 | 365 | 428 (1.17×) | 1046 (2.87×) | 1050 (2.88×) |

In these rows, the same setting measured twice differed by at most 0.2% in the median; single repeats were within 2% of the median.

- **Four GPUs, ImageNet images.** The trainer's loop, with image loading and the gloo backend, went from 106 to 312 images per second per GPU for `ARR2=4,4,4,4` (2.95×, 64 images per GPU) and from 304 to 801 for `1,1,3,3` (2.63×, 128 images per GPU). These are medians of two runs; each value comes from the second pass over a subset of 81,920 or 163,840 images.
- **Memory.** Peak training memory for `ARR2=4,4,4,4` at 64 images falls from 19.4 to 13.2 GiB with only `--fast-grn` and to 9.2 GiB with `--compile`. At 128 images, the launcher's default, `--compile` needs 18.0 GiB; the original code does not fit a 24 GB card.
- **Validation.** `--joint-validation` saves one of two passes over the validation images. On four GPUs that was 13 s per epoch for a compiled `ARR2=1,1,3,3` model, where image loading is the limit, and 2 s for `4,4,4,4`.
- **Image loading.** The image loader can become the limit, as in the validation above. In the training runs, the wait for data was at most 5% of the time. Without training, four ranks with eight workers each read about 1150 images per second per rank on 24 CPU cores. Set `WORKERS` in the launcher if the GPUs wait for data.

Not measured: other GPU types, NCCL, more than four GPUs, and a complete 300-epoch run.

### Compilation

- PyTorch needs a C++ compiler: `g++`, or the one named by `CXX`. The switches were tested with PyTorch 2.14.1 only.
- Before the first epoch every rank compiles all graphs of the run on random images: training and evaluation, the shorter last validation batch, and the raw and EMA weights. With an empty cache this took 56 s in a run on four GPUs with eight compile threads per rank. It compares the compiled logits with the original ones and restores the weights, gradients, and random generators. The log shows the number of graphs, the time, the logit difference, the compiler, and the cache folder.
- The comparison fails if the logits differ by more than 10% with autocast (1% without). Rounding stays well below that for most trained models. One small model comes close, with about 8%; on single images, 12 of 300 random draws were over the limit, so its evaluation with one image per batch can by chance fall back, or stop with `--fast`. Batches of 2 to 128 images stayed under it in every test.
- Later compilations are not expected. If one happens, the log has a warning.
- PyTorch stores compiled code in `TORCHINDUCTOR_CACHE_DIR`, by default a folder in the system's temporary directory. Choose a local folder that survives between jobs to start faster. Do not share it between machines with different CPUs or system libraries. If a job is killed while it compiles and the next start fails, delete this folder and start again: PyTorch can leave a cut-off file there. Such a file can also crash the process, and then there is no fallback; the original code path does not read the folder.
- The number of graphs does not depend on the number of blocks or passes, because the loop over passes stays in Python.
- With several GPUs, PyTorch may warn once that "Grad strides do not match bucket view strides". It concerns speed, not correctness.

### Rounding

The switches change the order of operations, not the formulas. DropPath, mixup, and data augmentation draw the same random numbers as before. With bfloat16 (the default) and float32, results differ only by rounding. With float16, the original and compiled code can overflow at different loss scales, so the loss scaler may skip different updates.

One training step with trained weights on a GPU, `--fast` against `--no-fast` (relative L2 difference, largest of three V2-Tiny models):

| | float64 | float32 | bfloat16 |
|---|---:|---:|---:|
| Logits | 2e-15 | 5e-5 | 2e-2 |
| Whole gradient | 5e-15 | 2e-4 | 9e-2 |
| Worst single gradient tensor | 2e-14 | 5e-4 | 1.4e-1 |

For scale, the bfloat16 gradient of the original code differs from its float32 gradient by 0.08, 0.47, and 0.15 for these models, and that of `--fast` by 0.08, 0.44, and 0.16.

Top-1 answers of trained models on ImageNet validation images, `--no-fast` against `--fast`:

- Five released models, raw and EMA weights, all 50,000 images, bfloat16: top-1 accuracy with `--fast` is −0.018 to +0.034 percentage points from that with `--no-fast`, and 0.26% to 0.43% of the answers change. For scale, switching the original code from bfloat16 to float32 changes accuracy by −0.034 to +0.014 points and 0.45% to 0.70% of the answers.
- One V2-Atto model, 6,000 images, float32 on a CPU: no answer changes.

## DINO

- The student and teacher backbones are compiled as described above; the head, the loss, and the teacher update are not. Before the first batch, the run builds all graphs and compares compiled and original outputs on random images. With an empty cache and eight compile threads per process this took 57 s on one GPU and 58 s on four. Short runs and evaluations pay this start-up time too; `--no-compile` avoids it.
- With bfloat16 and float32, results differ only by rounding. With float16, the default for V2-Atto, the original and compiled code can overflow at different loss scales, so the loss scaler may skip different updates. Do not expect equal loss curves. In a float16 test of 300 updates, neither skipped an update, and the mean losses over each 100 updates differed by about 0.0001 or less; another random seed changed them by up to 0.02.
- On four RTX A5000 with ImageNet images and the gloo backend, the V2-Atto recipe went from 155 to 320 images per second in total at 16 images per GPU (2.07×) and from 165 to 438 at 32 (2.65×). These are medians of two runs, from the second pass over 16,384 images with the original code and 32,768 with the default.
- The automatic batch size (`BS_PER_GPU` not set) does not take the lower memory into account; a larger value may fit.
- Random crops, DropPath, the checkpoint format, and run names stay the same.
- With the complete ImageNet bank, compiling changes the nearest-neighbor top-1 accuracy of a V2-Atto teacher by −0.002 percentage points in float32 and by +0.034 in bfloat16.
- Not tested: a full training run and NCCL.

## Sampling

- `sample.py` builds one graph per batch size before the first sample and prints "compiled for batch sizes ...". For a few images this takes longer than the sampling itself; use `--no-compile` there. With an empty cache and eight compile threads, `HC-H-3x4` took 41 s for one batch size and 62 s for two.
- On a GPU no C++ compiler is needed.
- Samples differ by rounding, so they repeat bit for bit only with the same setting. FID-50K has not been repeated with compiled code.

## Tests and benchmark

```bash
# Tests on the CPU. REFERENCE_REPO names a checkout of the code before the speed-ups;
# it adds the bit-for-bit comparison of the original code path.
export REFERENCE_REPO=/path/to/reference
python recognition/tests_speed/run_all.py
python dino/tests_speed/test_compile.py
CUDA_VISIBLE_DEVICES= python generation/generation/tests/test_compile.py

# The recognition model tests on a GPU.
SPEED_TEST_DEVICE=cuda python recognition/tests_speed/test_model.py

# Recognition speed on an idle GPU. Unknown options go to the trainer.
python recognition/tests_speed/benchmark.py --arr1 3,3,3,1 --arr2 4,4,4,4 --batch-size 64 --grad-accum-steps 8
```

The benchmark repeats two of its settings ("again"); their distance from each other shows the noise.
