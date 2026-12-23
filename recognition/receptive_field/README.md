# Receptive fields of looped networks

Code for the receptive-field measurements of "ConvNets Beat Transformers in Parameter-Matched Looped Vision Models". A looped network
applies the same blocks several times. These scripts measure how wide an area of the input a feature depends on after each
pass, in two kinds of model:

1. looped ConvNeXt and looped ViT recognition models (supervised classifiers and self-supervised DINO backbones), with
   respect to the 224 x 224 image;
2. looped latent denoisers, per pass and per noise level, with respect to the noisy 32 x 32 latent.

## What is measured

Gradient-based effective receptive field (Luo et al., 2016, in the form used by RepLKNet, Ding et al., 2022). One cell of a
feature map is chosen, its channels are summed, and the sum is differentiated with respect to the input. The map is the
absolute value of the gradient, summed over the input channels and averaged over images. No ReLU is applied before the sum.
The networks run in 32-bit floats, in evaluation mode.

Numbers for one map (definitions in `erf/stats.py`):

| Column | Meaning | Uniform map |
|---|---|---|
| `smallest_share_50_pct`, `A50_pct` | smallest share of the pixels that holds half of the gradient mass, largest pixels first | 50% |
| `centred_square_50_pct` | area of the centred square that holds half of the mass | 50% |
| `sigma_px`, `sigma` | root mean squared distance from the probed cell | |
| `outside_half_box_pct` | mass outside a centred box of half the image side | 75% |
| `outside_cell_pct` | mass outside the probed cell | |
| `A50_without_own_cell_pct` | A50 with the probed latent cell removed (generators) | 50% |

The first two are different measures. The smallest share tells how concentrated the gradient is, wherever it lies; the
centred square tells how far it spreads around the probe. Do not compare one with the other.

`theoretical_field.py` gives the other notion: which pixels can reach a cell at all, from the architecture alone.
`THEORY.md` explains why both should grow with looping and where the argument stops; `toy_field_growth.py` prints its table.

## Requirements

`pip install -r requirements.txt` (PyTorch, NumPy, Pillow). Generator paths below are relative to `generation/receptive_field/`.

| For | You need | Passed as |
|---|---|---|
| recognition | torchvision and the local model code in `recognition/` (supervised) or `dino/` (DINO), selected from the checkpoint | override with `--code` or `RECOGNITION_CODE` |
| recognition | a checkpoint: slim file (below), DINO teacher backbone, DINO training checkpoint, or supervised training checkpoint | `--ckpt` or `--checkpoint` |
| recognition, `prepare_latents.py` | ImageNet validation images, one sub-folder per class | `--val_dir` or `IMAGENET_VAL` |
| generators | the `generation` package of this release | `--code` or `GENERATION_CODE`; default `../generation` |
| generators | a generator checkpoint, exported or from training. The 23 exported files of this release are in `../generation/checkpoints` | `--ckpt` or `--checkpoint` |
| generators, `prepare_latents.py` | ImageNet validation images, `pip install diffusers`, and the VAE `stabilityai/sd-vae-ft-ema` (335 MB, downloaded on first use) | `--val_dir`; `--vae` for a local folder with `config.json` and `diffusion_pytorch_model.safetensors` |
| generators | latents: the `.npz` from `prepare_latents.py`, or a folder with `val_moments.npy` and `val_labels.npy` | `--latents` or `LATENTS` |

### Checkpoint files

**Safe loading.** All checkpoints are opened with PyTorch's safe loader, which runs no code from the file. Training
checkpoints also hold random-number states as NumPy arrays; the loader is told to accept those. All layouts in the table
load this way, so none of the commands below needs `--trust_checkpoint`. You need that option only if the script stops with
"the safe loader refused this file", that is, for a file that stores other Python objects. It then unpickles the file, which
can run code stored in it. Use it only for files you trust.

**Slim files.** A training checkpoint of a recognition model stores all options of its run: folders, user names,
experiment-tracker fields. Do not share it as it is. This command writes a file with the description of the network and the
EMA (supervised) or teacher (DINO) weights, and nothing else:

```bash
python tools/export_recognition_checkpoint.py TRAINING_CHECKPOINT --out convnext_t_3331_x5.pt
```

It prints everything it stored except the weight values; `--list_weights` adds the weight names. We compared the maps of
slim and original files for the four recognition models of the paper (all passes, 16 images). They are identical.

## Reproducing the figures

Run the examples from `recognition/receptive_field/` unless indicated otherwise. The defaults are the paper's settings (100 images, one per class, for recognition; 128
images and 9 probes for the generators). Times are for one RTX A5000 (24 GB).

### Receptive fields per loop pass (main figure; both supplementary figures)

```bash
export IMAGENET_VAL=/path/to/imagenet/val

# supervised pair, 5 passes
python measure_recognition.py --ckpt convnext_t_3331_x5.pt --name supervised_convnext --out results
python measure_recognition.py --ckpt vit_small_6_x5.pt     --name supervised_vit      --out results
# DINO pair, 6 passes
python measure_recognition.py --ckpt dino_convnext_atto_2262_x6.pth --name dino_convnext --out results
python measure_recognition.py --ckpt dino_vit_tiny_8_x6.pth         --name dino_vit      --out results

python summarise.py results

# theoretical panels
python theoretical_field.py --depths 2 2 6 2 --passes 6 --out results/theory_dino
python theoretical_field.py --depths 3 3 3 1 --passes 5 --out results/theory_supervised
```

About 30 to 50 seconds per model. A run with the same `--name` and `--out` replaces the earlier result file, also when
`--taps` or `--readouts` differ. `results/recognition.csv` should contain, in percent of the image:

| Model (layer) | smallest share, pass 1, 2, ... | centred square, pass 1, 2, ... |
|---|---|---|
| supervised ConvNeXt-T 3-3-3-1, 5 passes (stage 3) | 5.25 / 8.68 / 11.56 / 13.21 / 13.74 | 5.79 / 9.80 / 13.13 / 14.97 / 15.66 |
| same (stage 4) | 23.10 / 25.35 / 29.29 / 31.33 / 31.87 | 28.11 / 31.55 / 38.32 / 41.58 / 44.70 |
| supervised ViT small, 6 blocks, 5 passes | 3.09 / 8.57 / 12.51 / 15.24 / 19.13 | 3.56 / 9.85 / 15.75 / 18.70 / 24.50 |
| DINO ConvNeXt Atto 2-2-6-2, 6 passes (stage 3) | 2.87 / 4.92 / 6.56 / 7.90 / 9.09 / 9.98 | 3.20 / 5.24 / 7.09 / 8.58 / 9.86 / 10.84 |
| same (stage 4) | 11.04 / 14.60 / 18.04 / 20.50 / 21.96 / 22.79 | 11.76 / 15.61 / 19.40 / 22.54 / 24.18 / 25.20 |
| DINO ViT tiny, 8 blocks, 6 passes | 1.01 / 3.63 / 6.00 / 9.61 / 12.82 / 15.27 | 1.78 / 4.27 / 7.46 / 10.86 / 15.41 / 17.97 |

The main figure prints the centred square, the two supplementary figures the smallest share. The theoretical reach of
stage 1 is 13, 25, 37, 49, 56, 56 of 56 cells a side (DINO model) and 19, 37, 55, 56, 56 (supervised model).

### Width of the gradient field inside the generators (supplementary figure)

```bash
cd ../../generation/receptive_field
CK=../generation/checkpoints        # the weight files of this release, seen from the receptive_field folder
python prepare_latents.py --val_dir /path/to/imagenet/val --n 128 --out latents.npz

# panels (a) and (b): repeat for HC-H-3x4, C-H-3x4, HT-H-6x4 and T-H-3x4 (800K steps)
python measure_generator.py --ckpt $CK/HC-H-3x4.pt --name HC-H-3x4 --latents latents.npz --t 0.5 --out results
python measure_generator.py --ckpt $CK/HC-H-3x4.pt --name HC-H-3x4 --latents latents.npz --t 0.1 0.3 0.7 0.9 --targets output --out results

# panel (c): outputs of 1, 2, 3 passes against 4, for the exit-loss models and their baselines.
# In another folder, because HC-H-3x4 at t = 0.5 already has a result file from panel (a).
# exit loss forked at 800K steps (scored at 850K) and the 800K model
python measure_generator.py --ckpt $CK/HC-H-3x4-exit.pt      --name HC-H-3x4-exit      --latents latents.npz --targets output exits --out results_exits
python measure_generator.py --ckpt $CK/HC-H-3x4.pt           --name HC-H-3x4           --latents latents.npz --targets output exits --out results_exits
# exit loss forked at 400K steps (scored at 450K) and the 450K model without it
python measure_generator.py --ckpt $CK/HC-H-3x4-exit-450K.pt --name HC-H-3x4-exit-450K --latents latents.npz --targets output exits --out results_exits
python measure_generator.py --ckpt $CK/HC-H-3x4-450K.pt      --name HC-H-3x4-450K      --latents latents.npz --targets output exits --out results_exits

python summarise.py results
python summarise.py results_exits
```

The results are stored per `--name` and noise level. A run with the same `--name`, `--t` and `--out` replaces the earlier
file, also when `--targets` differ.

Exported files and checkpoints of `generation/train.py` say which model they hold. For a training checkpoint that does not,
name the architecture with `--arch`:

```bash
python measure_generator.py --ckpt step_0800000.pt --arch HC-H-3x4      --name HC-H-3x4      --latents latents.npz --t 0.5 --out results
python measure_generator.py --ckpt step_0850000.pt --arch HC-H-3x4-exit --name HC-H-3x4-exit --latents latents.npz --targets output exits --out results_exits
```

The files of other training lengths have the architecture of their base name: `--arch HC-H-3x4` for HC-H-3x4-450K,
`--arch HC-H-3x4-exit` for HC-H-3x4-exit-450K.

A run takes about 25 seconds per noise level for an hourglass model and 60 seconds for an isotropic one. `generator.csv` has
95% bootstrap intervals over images; `generator_contrasts.csv` has the paired ratios (pass k over pass 1, k-pass output over
full output) and the differences between noise levels. Expected A50, in percent of the latent grid:

| Model (public name) | loop features, t = 0.5, pass 1 / 2 / 3 / 4 | output, t = 0.1 / 0.3 / 0.5 / 0.7 / 0.9 |
|---|---|---|
| hourglass ConvNeXt (HC-H-3x4) | 12.61 / 16.11 / 18.59 / 22.38 | 2.85 / 5.77 / 11.22 / 15.93 / 17.72 |
| isotropic ConvNeXt (C-H-3x4) | 5.34 / 11.57 / 14.01 / 14.47 | 2.76 / 5.51 / 10.88 / 14.85 / 17.22 |
| hourglass SiT, 6 blocks (HT-H-6x4) | 13.25 / 18.96 / 21.14 / 22.74 | 3.72 / 6.80 / 12.47 / 16.71 / 17.71 |
| isotropic SiT (T-H-3x4) | 10.99 / 16.75 / 18.59 / 17.66 | 3.73 / 7.16 / 12.93 / 16.19 / 17.25 |

| A50 of the k-pass output over the 4-pass output, t = 0.5 | k = 1 | k = 2 | k = 3 |
|---|---|---|---|
| exit loss, forked at 400K, scored at 450K (HC-H-3x4-exit-450K) | 0.66 | 0.84 | 0.93 |
| no exit loss, 450K (HC-H-3x4-450K) | 0.30 | 0.37 | 0.56 |
| exit loss, forked at 800K, scored at 850K (HC-H-3x4-exit) | 0.66 | 0.83 | 0.93 |
| no exit loss, 800K (HC-H-3x4) | 0.28 | 0.35 | 0.54 |

These numbers used latents cached in half precision. `prepare_latents.py` encodes in full precision, which moved x0 by
0.0008 on average; with all 128 images the A50 values of the seven models at t = 0.5 moved by at most 0.011 points (one
latent cell in one of the nine probes).

`summarise.py` also writes one PNG of heat maps per model. They are plain pictures for inspection, not the figures of the
paper, whose drawing code is not included.

## Measuring your own model

Wrap the model in an object with `name`, `taps` and `feature_maps(x)` and hand it to `measure_recognition.measure`:

```python
import torch
from erf.adapters import Tap
from erf.gradients import CallRecorder, freeze, reference_numerics
from erf.images import folder_images
from measure_recognition import measure

class MyLoop:
    name = "mine"
    taps = [Tap(f"pass{k}", 0, k) for k in (1, 2, 3)]      # name, stage (0: only one), pass

    def __init__(self, model):
        self.model = freeze(model)

    def feature_maps(self, x):                             # x: (1, 3, 224, 224), needs gradients
        with CallRecorder(self.model.shared_stage) as rec: # called once per pass
            self.model(x)
        return {t.name: m for t, m in zip(self.taps, rec.outputs)}   # (1, C, h, w) each

reference_numerics()
maps, grids = measure(MyLoop(model.cuda()), folder_images("photos", 100), "cuda")
```

`CallRecorder` keeps what a module returns on every call, so the features come from the model's own forward pass. For token
models, drop the class and register tokens and use `erf.gradients.tokens_to_map`. The full interface is described at the
top of `erf/adapters.py`; the one for denoisers at the top of `../../generation/receptive_field/gen_erf/generators.py`. `tests/test_pipeline.py` has complete
small examples of both.

## Tests

```bash
python tests/run_all.py
```

CPU, under a minute, no weights. The tests compare against closed-form answers: a 3 x 3 box filter applied k times (support
2k + 1, sigma sqrt(4k/3)), uniform attention (flat field), a ConvNeXt-like stack (support equal to the theoretical field),
statistics of uniform, point and block maps, and the stage-1 reach quoted in the paper. They also check the slim format on
small stand-in models, the loader of the generator files, and the growth exponents of the toy script.

## Limits

- The field is a linear sensitivity at the given inputs. It does not say how well a model uses the area, and it does not by
  itself explain accuracy. On the same 14 x 14 grid the looped ViT ends with a wider field than stage 3 of the looped
  ConvNeXt. In both families the two half-mass areas grow with every pass; sigma, which follows the far tail, does not always
  (in the DINO ViT it is flat over the first three passes).
- In theory the looped ViT and ConvNeXt stages 3 and 4 already see the whole image in pass 1. What grows is the measured
  field.
- One trained model per family and setting. The bootstrap covers images only, not noise draws or training runs. The
  recognition figures have no intervals.
- Maps are averaged without scaling each image first, so images with large gradients weigh more. The supervised ViT needs
  many images: its last-pass share is 7.4% with the first 16 images and 19.1% with all 100. Small `--n` is for trying out.
- Summing the channels is one choice of read-out. `--readouts sum random` adds a random projection as a control.
- In the generators a target of the loop is one cell of the loop's own grid (4 x 4 latent cells in the hourglass models,
  2 x 2 in the isotropic ones), so loop values are compared within a model, not between layouts.
- Without the exit loss, stopping after fewer passes gives outputs the model was never trained for. That row only shows what
  the exit loss changes.
- The theoretical field follows the convolutions only. Global response normalisation and the pooled state of the hourglass
  ConvNeXt are global operations, so the strict field is the whole input.

## Origin

The method follows the papers named above; no source file from another project is included.
`erf/fallbacks.py` re-implements the small part of the timm (Apache-2.0) and einops (MIT) interfaces that the ViT code calls
and is used only when these packages are missing. The crop in `prepare_latents.py` is derived from `center_crop_arr`
of openai/guided-diffusion (MIT); see `../../generation/receptive_field/THIRD_PARTY_NOTICES.txt`.

The authors' own code has no licence yet. It is for use inside the lab; do not share it outside.

- W. Luo, Y. Li, R. Urtasun, R. Zemel. Understanding the Effective Receptive Field in Deep Convolutional Neural Networks.
  NeurIPS 2016.
- X. Ding, X. Zhang, J. Han, G. Ding. Scaling Up Your Kernels to 31x31: Revisiting Large Kernel Design in CNNs. CVPR 2022.
