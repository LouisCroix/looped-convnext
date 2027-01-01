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

This is on by default on GPUs; `FAST=0` (or `--no-fast`) gives the original code path. The two launchers above compile the model with `torch.compile`, compute Global Response Normalization in one step, and, in training, score the raw and EMA weights in one validation pass.

Compilation needs a C++ compiler (`g++`, or set `CXX`) and happens before the first batch. If it cannot be set up, the run logs a warning and uses the original code. Results differ from the original code path only by rounding, and checkpoints are interchangeable. See [SPEED_NOTES.md](SPEED_NOTES.md) for details.

Training speed in images per second on one RTX A5000 (24 GB) with `ARR1=3,3,3,1`, 7 × 7 kernels, and bfloat16, without image loading:

| `ARR2` | Images per GPU | `FAST=0` → default | Peak memory |
|---|---:|---:|---:|
| 4,4,4,4 | 64 | 108 → 331 (3.1×) | 19.4 → 9.2 GiB |
| 1,1,3,3 | 128 | 314 → 901 (2.9×) | 13.5 → 6.6 GiB |
