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

Set `COMPILE=1` (or append `--compile`) to compile the student and teacher backbones with `torch.compile`. It needs a C++ compiler (`g++`, or set `CXX`) and compiles before the first batch, which took about 40 s in a prototype without nearest-neighbor evaluation; set `TORCHINDUCTOR_CACHE_DIR` to a folder that survives between jobs to reuse the result. The table gives source images per second on one RTX A5000 (24 GB) with the V2-Atto recipe above and PyTorch 2.14, without image loading. All speeds and memory values in this section are preliminary: they come from the prototype, and the speed of the code in this repository has not been measured yet.

| `BS_PER_GPU` | Default | `COMPILE=1` | Peak memory |
|---:|---:|---:|---:|
| 16 | 40 | 90 (2.3×) | 9.9 → 5.0 GiB |
| 32 | 43 | 120 (2.8×) | 19.1 → 9.5 GiB |
| 64 | does not fit | 128 | 18.2 GiB |

With image loading, three runs of the prototype on one GPU with 16 images per batch reached 73 to 89 images per second, against 40 without the option.

The automatic batch size does not take the lower memory into account; a larger `BS_PER_GPU` may fit. With bfloat16 and float32, results differ from the default only by rounding. With float16, the default for V2-Atto, the original and compiled code can overflow at different loss scales, so the loss scaler may skip different updates. Random draws, the checkpoint format, and run names are the same, and a run can be resumed with or without the option. We have not repeated a full training run with it.

The loop evaluation below accepts `COMPILE=1` as well. In the prototype, the teacher's forward pass was 2.1× faster in float32 and 3.1× faster in bfloat16 (`AMP=1`); raise `WORKERS` if data loading becomes the limit. [test_compile.py](tests_speed/test_compile.py) checks the option.

## Evaluate the teacher

Use the frozen ConvNeXt teacher to measure weighted 20-NN accuracy as the number of passes through all stages changes.

```bash
CHECKPOINT=/path/to/checkpoint_best_knn.pth SWEEP_MODE=all \
    bash dino/script/run_imagenet_recurrent_cnn_dino_loop_eval.sh
```

For a linear probe, use the [linear evaluation launcher](script/run_imagenet_recurrent_cnn_dino_linear.sh). To visualize how spatial features change across passes, see [dense PCA](dense_pca/README.md).
