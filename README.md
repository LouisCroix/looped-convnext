# Looped ConvNeXt and Vision Transformers

This repository contains ImageNet recognition, DINO self-supervised learning, and class-conditional image generation experiments.

## Setup

Use a Linux checkout with symbolic links enabled. Run the commands below from the repository root in a Python 3.11 environment. Install a compatible pair of PyTorch and torchvision builds for your hardware, then run the following commands.

```bash
python -m pip install -r requirements.txt
export DATA_ROOT=/path/to/imagenet
export PYTHON_BIN="$(command -v python)"
```

ImageNet training expects `train/` and `val/` under `DATA_ROOT`, with one directory per class. The default dataset directory is `data/imagenet`. Supply your own datasets and model checkpoints.

## Entry points

| Task | Start here |
|---|---|
| Supervised ConvNeXt | `python recognition/imagenet_recurrent_cnn_official.py --help` |
| Supervised ViT | `python recognition/imagenet_recurrent_vit5_small.py --help` |
| DINO pretraining | `python dino/imagenet_recurrent_cnn_dino.py --help` |
| DINO linear evaluation | `python dino/imagenet_recurrent_cnn_dino_linear.py --help` |
| Dense features | [PCA instructions](dino/dense_pca/README.md) |
| Receptive fields | [Recognition](recognition/receptive_field/README.md) and [generation](generation/receptive_field/README.md) |
| Image generation | [Sampling, training and results](generation/generation/README.md) |

The Bash launchers in `recognition/script/` and `dino/script/` accept environment overrides. For Slurm jobs, create `logs/` first and pass your site's account, partition and other scheduling options to `sbatch`. Set `WANDB_MODE=disabled` to disable experiment tracking where supported.

Preview DINO configurations without launching training.

```bash
DRY_RUN=1 MODEL_TYPE=conv bash dino/script/run_imagenet_recurrent_cnn_dino.sh
DRY_RUN=1 MODEL_TYPE=vit bash dino/script/run_imagenet_recurrent_cnn_dino.sh
```

For the DINO comparison scripts, set `CONV_CHECKPOINT` and `VIT_CHECKPOINT` to the corresponding checkpoint paths. For diagnostics, set `RUN_DIR` to the directory containing the numbered checkpoints.

## CPU checks

These tests use synthetic inputs and local fixtures.

```bash
python dino/dense_pca/tests/test_cpu.py
python recognition/receptive_field/tests/run_all.py
python generation/generation/tests/test_cpu.py
```
