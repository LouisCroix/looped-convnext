# Speed switches

Options of `imagenet_recurrent_cnn_official.py` (training) and `imagenet_recurrent_cnn_loop_eval.py` (loop-count evaluation). All are off by default, and without them both scripts give the same results as before, bit for bit. (On a GPU this can be seen only with deterministic kernels; without them the original code does not always repeat itself either.)

| Option | What it does | Results in bfloat16 and float32 |
|---|---|---|
| `--compile` | compiles each block, the stem, and the downsampling layers with `torch.compile` | equal up to rounding |
| `--fast-grn` | computes Global Response Normalization (GRN) and its gradient in one step; ConvNeXt V2 only, needs no compiler | equal up to rounding |
| `--joint-validation` | scores raw and EMA weights in one pass over the validation set; training only | identical |
| `--fast` | all of the above; `--fast --no-compile` leaves one out | equal up to rounding |

The launchers turn on `--fast` with `FAST=1`. The DINO trainer and its loop evaluation, and `sample.py` and `train.py` in `generation/generation/`, have a `--compile` option of their own; see their READMEs. No other script in this repository has these options.

## Why the default is slow

On an RTX A5000, 57–59% of the GPU time of a training step goes into GRN. Autocast runs it in float32 on the widest tensor of the block, as many small separate operations, and each one stores its result for the backward pass. The linear layers take 18–20% and the depthwise convolutions 8%. Compiling fuses the small operations. `--fast-grn` replaces them by one operation with a hand-written gradient.

## Measurements

All speeds, times, and memory values in this file are preliminary: they come from a prototype of the switches, on idle GPUs. The speed of the final code has not been measured. The prototype also compiled the readout and the head, which the final code leaves out; in one test that made a difference of 3%. One RTX A5000 (24 GB), PyTorch 2.14.1, ConvNeXt V2-Tiny widths, `ARR1=3,3,3,1`, 224 × 224 random images, 7 × 7 kernels, bfloat16. Images per second, median of interleaved repeats, with AdamW and the weight average but without image loading and mixup.

| `ARR2` | Images per GPU | Default | `--fast-grn` | `--compile` | both |
|---|---:|---:|---:|---:|---:|
| 4,4,4,4 | 64 | 108 | 148 (1.36×) | 320 (2.97×) | 333 (3.07×) |
| 2,2,2,2 | 128 | 219 | 299 (1.37×) | 659 (3.00×) | 687 (3.14×) |
| 1,1,3,3 | 128 | 318 | 428 (1.35×) | 892 (2.80×) | 930 (2.94×) |
| 4,4,4,4, V1 blocks | 64 | 261 | – | 370 (1.41×) | – |
| 4,4,4,4, evaluation | 128 | 368 | 431 (1.17×) | 1075 (2.92×) | 1079 (2.94×) |

In these rows, the same setting measured twice differed by at most 0.5% in the median.

- **Four GPUs, ImageNet images.** The trainer's loop, with image loading, mixup, and the gloo backend, went from 106 to 290 images per second per GPU for `ARR2=4,4,4,4` (2.72×, 64 images per GPU) and from 305 to 743 for `1,1,3,3` (2.44×, 128 images per GPU). This prototype compiled the blocks only and had no `--fast-grn`.
- **Memory.** Peak training memory for `ARR2=4,4,4,4` at 64 images falls from 19.3 to 13.0 GiB with `--fast-grn` and to 9.1 GiB with `--compile`. The launcher's default of 128 images per GPU does not fit a 24 GB card without the switches; it needs 17.9 GiB with `--compile`. Peaks of the final code at 8 to 32 images per GPU extrapolate to within 0.3 GiB of the training values in the README.
- **Validation.** `--joint-validation` saves one of two passes over the validation images. On four GPUs that was 15 s per epoch for a compiled `ARR2=1,1,3,3` model, where image loading is the limit, and 3 s for `4,4,4,4`.
- **Image loading.** At the higher speeds the image loader can become the limit. Four ranks with eight workers each read about 700 images per second per rank on 24 CPU cores. Set `WORKERS` in the launcher if the GPUs wait for data.

Not measured: the final code's speed, other GPU types, NCCL, more than four GPUs, and a complete 300-epoch run with the switches.

## Compilation

- PyTorch needs a C++ compiler: `g++`, or the one named by `CXX`. The switches were tested with PyTorch 2.14.1 only.
- Before the first epoch every rank compiles all graphs of the run on random images: training and evaluation, the shorter last validation batch, and the raw and EMA weights. With an empty cache this took about 75 s in the prototype (one GPU, `ARR2=4,4,4,4`). It compares the compiled logits with the original ones and restores the weights, gradients, and random generators. If anything fails on one rank, all ranks stop. The run never continues uncompiled without notice. The log shows the number of graphs, the time, the logit difference, the compiler, and the cache folder.
- The comparison stops the run if the logits differ by more than 10% with autocast (1% without). Rounding stays well below that for most trained models. The raw weights of the `ARR1=3,3,3,0 ARR2=1,1,1,0` model come close, with about 8%; on single images, 12 of 300 random draws were over the limit, so evaluation with one image per batch can be refused by chance. Batches of 2 to 128 images stayed under it in every test.
- Later compilations are not expected. If one happens, the log has a warning.
- PyTorch stores compiled code in `TORCHINDUCTOR_CACHE_DIR`, by default a folder in the system's temporary directory. Choose a local folder that survives between jobs to start faster. Do not share it between machines with different CPUs or system libraries. If a job is killed while it compiles and the next start fails, delete this folder and start again: PyTorch can leave a cut-off file there.
- The number of graphs does not depend on the number of blocks or passes, because the loop over passes stays in Python.
- With several GPUs, PyTorch may warn once that "Grad strides do not match bucket view strides". It concerns speed, not correctness.

## Rounding

The switches change the order of operations, not the formulas. DropPath, mixup, and data augmentation draw the same random numbers as before. With bfloat16 and float32, results differ only by rounding. With float16, the original and compiled code can overflow at different loss scales, so the loss scaler may skip different updates.

One training step with trained weights on a GPU, `--fast` against the default (relative L2 difference, largest of three V2-Tiny models: `ARR1=3,3,3,1` with `ARR2=4,4,4,4` and `1,1,3,3`, and `ARR1=3,3,1,1` with `1,1,9,3`):

| | float64 | float32 | bfloat16 |
|---|---:|---:|---:|
| Logits | 2e-15 | 5e-5 | 2e-2 |
| Whole gradient | 5e-15 | 2e-4 | 9e-2 |
| Worst single gradient tensor | 2e-14 | 5e-4 | 1.4e-1 |

For scale, the bfloat16 gradient of the default code differs from its float32 gradient by 0.08, 0.47, and 0.15 for these models, and that of `--fast` by 0.08, 0.44, and 0.16.

Top-1 answers of trained models on validation images, default against `--fast`:

- 17 supervised checkpoints (one of an unfinished run), raw and EMA weights, 300 images, bfloat16: 35 of 10,200 answers change (0.34%). Running the default code in float32 changes 73. Correct answers: 7582 by default, 7570 with `--fast`, 7572 in float32.
- V2-Atto `ARR1=2,2,6,2 ARR2=2,2,2,2`, 6,000 images, float32 on a CPU: no answer changes.
- Loop evaluation of `ARR1=3,3,3,1 ARR2=2,2,2,2` with 1 to 4 passes, 300 images, bfloat16: 244, 267, 248, 223 correct by default and 245, 267, 249, 224 with `--fast`.

Accuracy on all 50,000 validation images has not been compared yet.

## Tests and benchmark

```bash
# Tests; CPU only, about seven minutes. REFERENCE_REPO names a checkout of the code before
# the switches were added, and adds the bit-for-bit comparison of the default path.
REFERENCE_REPO=/path/to/reference python recognition/tests_speed/run_all.py
SPEED_TEST_DEVICE=cuda python recognition/tests_speed/test_model.py

# Speed on an idle GPU. Unknown options go to the trainer.
python recognition/tests_speed/benchmark.py --arr1 3,3,3,1 --arr2 4,4,4,4 --batch-size 64 --grad-accum-steps 8
```

The benchmark repeats two of its settings ("again"); their distance from each other shows the noise.
