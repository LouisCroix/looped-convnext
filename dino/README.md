# DINO self-supervision with Looped ConvNeXt

[Paper](https://looped-convnext.github.io/static/paper.pdf) · [Project page](https://looped-convnext.github.io/) · [Models](https://huggingface.co/Looped-ConvNeXt/collections)

Code for DINO pretraining, nearest-neighbor evaluation, and dense-feature analysis of Looped ConvNeXt and ViT-5 on ImageNet-1K.

## Setup

Run all commands from the repository root. Install PyTorch and torchvision for your CUDA version, then set `DATA_ROOT` to the directory containing `train/` and `val/`, each with one folder per class.

```bash
git clone https://github.com/LouisCroix/looped-convnext.git
cd looped-convnext
python -m pip install -r requirements.txt
export DATA_ROOT=/path/to/imagenet
```

## Pretrain on ImageNet

Train Looped ConvNeXt V2-Atto for 300 epochs on four GPUs with six passes per stage.

```bash
MODEL_TYPE=conv CONV_MODEL=a ARR2=6,6,6,6 GPUS_PER_NODE=4 WANDB_MODE=disabled \
    bash dino/script/run_imagenet_recurrent_cnn_dino.sh
```

For ViT-5 Tiny, replace `MODEL_TYPE=conv CONV_MODEL=a ARR2=6,6,6,6` with `MODEL_TYPE=vit VIT_MODEL=t VIT_REPEATS=6`.

## Evaluate the teacher

Use the frozen ConvNeXt teacher to measure weighted 20-NN accuracy as the number of passes through all stages changes.

```bash
CHECKPOINT=/path/to/checkpoint_best_knn.pth SWEEP_MODE=all \
    bash dino/script/run_imagenet_recurrent_cnn_dino_loop_eval.sh
```

For a linear probe, use the [linear evaluation launcher](script/run_imagenet_recurrent_cnn_dino_linear.sh). To visualize how spatial features change across passes, see [dense PCA](dense_pca/README.md).
