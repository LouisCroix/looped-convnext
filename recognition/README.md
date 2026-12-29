# Image recognition with Looped ConvNeXt

[Paper](https://looped-convnext.github.io/static/paper.pdf) · [Project page](https://looped-convnext.github.io/) · [Models](https://huggingface.co/Looped-ConvNeXt/collections)

Code for supervised training, fine-tuning, and evaluation of Looped ConvNeXt and ViT-5 on ImageNet-1K.

## Setup

Run all commands from the repository root. Install PyTorch and torchvision for your CUDA version, then set `DATA_ROOT` to the directory containing `train/` and `val/`, each with one folder per class.

```bash
git clone https://github.com/LouisCroix/looped-convnext.git
cd looped-convnext
python -m pip install -r requirements.txt
export DATA_ROOT=/path/to/imagenet
```

## Train on ImageNet

Train Looped ConvNeXt V2-Tiny for 300 epochs on four GPUs with four passes per stage.

```bash
ARR1=3,3,3,1 ARR2=4,4,4,4 GPUS_PER_NODE=4 WANDB_MODE=disabled \
    bash recognition/script/run_imagenet_recurrent_cnn_official.sh
```

`ARR1` sets the number of distinct blocks in each stage. `ARR2` sets how many times to run those blocks with shared weights. For fine-tuning from FCMAE weights, see the [V2-Tiny launcher](script/run_imagenet_recurrent_convnextv2_tiny_fcmae_finetune.sh).

## Evaluate across loop counts

Vary the number of passes through stage 3 and measure ImageNet validation accuracy with the same checkpoint.

```bash
CHECKPOINT=/path/to/checkpoint_best_raw.pt \
    bash recognition/script/run_imagenet_recurrent_cnn_loop_eval.sh
```

Set `SWEEP_MODE=all` to vary all stages together.

## Faster training and evaluation

Set `FAST=1` in either launcher, or pass `--fast` to the Python scripts, to turn on the speed switches. They are off by default.

```bash
ARR1=3,3,3,1 ARR2=4,4,4,4 KERNEL_SIZE=7 GPUS_PER_NODE=4 FAST=1 WANDB_MODE=disabled \
    bash recognition/script/run_imagenet_recurrent_cnn_official.sh
```

`--fast` compiles the blocks with `torch.compile`, computes Global Response Normalization and its gradient in one step, and scores the raw and EMA weights in one pass over the validation set. The table gives images per second on one RTX A5000 (24 GB) with PyTorch 2.14, 224 × 224 images, 7 × 7 kernels, and bfloat16, without image loading and mixup. The numbers are preliminary: they come from a prototype of the switches, and the speed of the code in this repository has not been measured yet.

| `ARR1` | `ARR2` | Images per GPU | Training, default → fast | Peak memory |
|---|---|---:|---:|---:|
| 3,3,3,1 | 4,4,4,4 | 64 | 108 → 333 (3.1×) | 19.3 → 9.1 GiB |
| 3,3,3,1 | 2,2,2,2 | 128 | 219 → 687 (3.1×) | 19.7 → 9.3 GiB |
| 3,3,3,1 | 1,1,3,3 | 128 | 318 → 930 (2.9×) | 13.4 → 6.5 GiB |

Training on ImageNet images with four of these GPUs gained less: 2.7× for `ARR2=4,4,4,4` and 2.4× for `1,1,3,3`, with a prototype that only compiled the blocks.

With bfloat16 (the launchers' default) and float32, results differ from the default only by rounding. With float16, the original and compiled code can overflow at different loss scales, so the loss scaler may skip different updates. Checkpoints keep their names, shapes, and format, so released weights load unchanged and a run can be resumed with or without `--fast`. Compilation needs a C++ compiler (`g++`, or set `CXX`) and took a little over a minute in the prototype, at the start of the first run; set `TORCHINDUCTOR_CACHE_DIR` to a folder that survives between jobs to reuse the result. Other GPU types have not been measured. See [SPEED_NOTES.md](SPEED_NOTES.md) for the individual switches, tests, and benchmark.
