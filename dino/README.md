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

### Faster ConvNeXt training

This is on by default on GPUs; `COMPILE=0` (or `--no-compile`) gives the original code path. The launcher above and the loop evaluation below compile the ConvNeXt backbones with `torch.compile` before the first batch. This needs a C++ compiler (`g++`, or set `CXX`); if it cannot be set up, the run logs a warning and uses the original code. Results differ by rounding; see [the notes](../recognition/SPEED_NOTES.md#dino) for details and for float16.

Source images per second on one RTX A5000 (24 GB) with the V2-Atto recipe above, without image loading:

| `BS_PER_GPU` | `COMPILE=0` → default | Peak memory |
|---:|---:|---:|
| 16 | 40 → 94 (2.3×) | 10.0 → 5.1 GiB |
| 32 | 43 → 121 (2.8×) | 19.2 → 9.6 GiB |

## Evaluate the teacher

Use the frozen ConvNeXt teacher to measure weighted 20-NN accuracy as the number of passes through all stages changes.

```bash
CHECKPOINT=/path/to/checkpoint_best_knn.pth SWEEP_MODE=all \
    bash dino/script/run_imagenet_recurrent_cnn_dino_loop_eval.sh
```

For a linear probe, use the [linear evaluation launcher](script/run_imagenet_recurrent_cnn_dino_linear.sh). To visualize how spatial features change across passes, see [dense PCA](dense_pca/README.md).
