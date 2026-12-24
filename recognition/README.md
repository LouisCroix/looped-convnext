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
