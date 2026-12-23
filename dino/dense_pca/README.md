# PCA pictures of dense features

Code for the dense-feature figures of *ConvNets Beat Transformers in Parameter-Matched Looped Vision Models*: an object mask and part
colours for a set of images of similar objects, from the frozen features of the DINO-trained looped ConvNeXt (Atto, 3.4M
parameters, four stages, each stage's shared blocks applied for 6 passes) and of the looped ViT (ViT-5 Tiny, 3.7M
parameters, trained with 6 passes and read after the fifth). Nothing is trained, no labels are used, and the maps are not
upsampled by a learned model.

## What is computed

1. **Dense maps.** ConvNeXt: the photo is fed at 224x288 and 448x576, shifted by 2 or 4 pixels at a time, plus its
   mirror image; the shifted runs interleave to a grid of 112x144 cells. ViT: token maps at five square input sizes
   (224 to 672; the photo is resized to a square) and the mirror image, interpolated bilinearly at the same cells. Every
   channel is standardised with the mean and standard deviation over 256 ImageNet training images, then sizes and mirror
   images are averaged.
2. **Mask.** PCA over all cells of the first six images; first component, cut at 0; the object is the side that touches
   the image border less.
3. **Colours.** Before a second PCA inside the mask: (a) remove the direction "mean of object cells minus mean of
   background cells" (one per set, from the six images), (b) subtract each image's own mean over its object cells,
   (c) scale every cell to length 1. The three components are shown as red, green and blue.
4. The remaining images (two in the paper) are only projected.

"Two readouts" means that the ConvNeXt is read at two places: the mask comes from stage 4 after 1 pass, entered from
stage 3 after 4 of its 6 passes; the colours come from stage 4 after 3 passes, entered after all 6 passes of stage 3.
The looped ViT is read at one place, after its fifth pass, for the mask and for the colours.

One channel of the ConvNeXt's stage 3 has outsized activations. It is left out wherever stage 3 itself is shown ("Stage 3
only", "Stages 2, 3 and 4", "Spectral graph", and the plain stage-3 row of the ImageNet figure). The two readouts do not
show stage 3; stage 4 receives all channels.

## What you need

- Python 3.9 or newer and `pip install -r requirements.txt`.
- **Model code and checkpoints.** The scripts use the [DINO code](../) by default. To use another
  checkout, pass its DINO directory with `--code` or set `RECOGNITION_CODE`. Pass an exported teacher
  backbone or a full training checkpoint with `--checkpoint`, or set the corresponding variable below.

      export LOOPED_CONVNEXT_DINO=/path/to/dino_convnext_atto_2262_x6.pth
      export LOOPED_VIT_DINO=/path/to/dino_vit_tiny_8_x6.pth

  The file names are examples, the same as in the `receptive_field` package. `--ckpt` is another name for `--checkpoint`.

  To use another network, write an adapter with six members; see the top of `densepca/models.py`.
- **Images.** The photos of the paper are not included; see "The photos of the paper" below. `--images` takes a folder, a
  text list or a JSON list with optional crop boxes:

      [{"id": "horse1", "path": "horse1.jpg", "box": [160, 0, 1600, 1244]}, ...]      box = x0, y0, width, height in px

  Paths are relative to the list file, or to the folder given with `--root`. A JSON file with several lists,
  `{"sets": {"horses": [...], ...}}`, needs `--set horses`. A box may reach over the border (the gap is filled with the
  median colour of that border). Without a box the largest centred window with the aspect ratio 9:7 is used. Order
  matters: the first `--fit` images are fitted. A rotation stored only in a photo's EXIF data is not applied; rotate such
  photos first.
- A GPU is advisable: about 4 s per image for the ConvNeXt and 1 to 2 s for the ViT on a 24 GB card. `--device cpu` works
  (on a many-core machine the ViT took 3 s per image and the ConvNeXt, with 640 forward images per photo, about 85 s).

## Commands

    python tools/fetch_images.py --out photos
    python run_pca.py --model convnext --images photos/horses.json --fit 6 --out out/horses
    python run_pca.py --model vit      --images photos/horses.json --fit 6 --out out/horses_vit

The sets are `birds_and_airplanes`, `elephants`, `horses` and `vehicles`.

| paper item | options of `run_pca.py` |
|---|---|
| main figure, looped ConvNeXt; "Two readouts" in the supplement | `--model convnext` |
| main figure, looped ViT | `--model vit` |
| passes figure, "No early exit" | `--model convnext --readout no-early-exit` |
| passes figure, "Last pass" | `--model convnext --readout last-pass` |
| strategies and remaining-images figures, "Stage 3 only" | `--model convnext --readout stage3` |
| strategies and remaining-images figures, "Stages 2, 3 and 4" | `--model convnext --readout stages-2-3-4` |
| strategies figure, "Spectral graph" | `--model convnext --readout spectral-graph` |
| strategies figure, "Random init." | `--model convnext --random-init 0` |

**ImageNet figure.** `data/imagenet_figure.json` names the eight validation photos of each of the four categories
(`golden_retriever`, `robin`, `airliner`, `sports_car`): six are fitted, two are held out, and three of the eight are shown
in the figure. They are the first eight of the class in file-name order, after leaving out photos in which we saw a face or a
person, and photos in which a DINOv2-L mask covers less than 15% or more than 70% of the picture. This removed photos of golden
retrievers and sports cars only. The file holds names only. `--root` is the validation folder with one sub-folder per class
(`n01558993/...`).

    python run_pca.py --shape 224x224 --crop imagenet --images data/imagenet_figure.json --set robin \
        --root IMAGENET/val --fit 6 --out out/robin

| row | add |
|---|---|
| "ConvNeXt, Two readouts" | nothing |
| "ConvNeXt, Stage 3" | `--readout plain-stage3` |
| "ConvNeXt, Stage 4" | `--readout plain-stage4` |
| "Looped ViT" | `--model vit` |
| "ConvNeXt, Random init." | `--random-init 0` |

The two plain rows are one PCA of the whole picture, without a mask, at one input size and without the mirror image. The
maps have 112x112 cells for stage 3 and 56x56 for stage 4. Their shifted windows see the picture around the crop.

**Spectral graph.** The two PCAs are replaced by eigenvectors of a neighbour graph over the six fitted images, built on the
maps of "Stages 2, 3 and 4". The steps are described at the top of `densepca/graph.py`.

`--random-init 0` still needs the checkpoint, because the architecture is read from it.
`--steps` switches the three steps on and off, e.g. `--steps centre` or `--steps none`.

**Output** per image: `<name>_map.png` (colours, black outside the mask, one pixel per cell) and `<name>_mask.png` (not for
the two plain readouts); per run: `contact_sheet.png` (input, mask, map; held-out images are marked) and `summary.json`
(settings, share of variance, share of cells in the mask).

**Channel statistics.** `stats/` holds the files for the paper's two networks and for the untrained ConvNeXt (seed 0).
They belong to exactly these weights; `run_pca.py` compares a hash and stops if it differs. (Random weights may come out
differently in another torch version; then make new statistics with `--random-init 0`.) For another checkpoint:

    python compute_stats.py --model convnext --images IMAGENET/train --list data/imagenet_train_256.txt --out my_stats.npz
    python run_pca.py --stats my_stats.npz ...

`data/imagenet_train_256.txt` lists the 256 training images used. This took about 1.5 minutes for the ConvNeXt with all
readouts and half a minute for the ViT.

**Test** (no checkpoint, no network, CPU, a few seconds): `python tests/test_cpu.py`

## The photos of the paper

The main figure and the supplementary figures on passes, strategies and remaining images use 32 photos from Wikimedia
Commons, eight per set. We do not redistribute them. `data/paper_images.json` gives for each photo: set, id, role (fitted or
held out), crop box, address of the exact file, its pixel size and MD5 sum, source page, title, author and licence.
The crop boxes are in pixels of that file. For 29 of the 32 photos this is a smaller rendition made by Commons, and the box
does not fit the original.

`tools/fetch_images.py` downloads the files, checks size and MD5 sum, waits between two requests, and writes one list per
set (`photos/horses.json`, ...) for `run_pca.py`. Commons may make a rendition anew. Then the MD5 sum differs although the
picture and its size are the same; `--any-encoding` accepts such files, and the maps may then differ slightly from the paper.
We tested the script with local copies of the 32 files, not with a real download. Wikimedia asks automated clients to name a
contact; if the server refuses the script (HTTP error 403), give your own with `--user-agent "NAME (CONTACT)"`.

**Licences.** The photos do not belong to this package. Each has its own licence: public domain, CC0, CC BY or
CC BY-SA. If you show a CC BY or CC BY-SA photo, or a picture made from it, name the author, the licence and the source page,
and say what you changed (cropping, resizing, colour maps). CC BY-SA adds share-alike: if you pass on an adapted version,
it must be under the same or a compatible licence. 20 of the 32 photos are CC BY-SA, in versions 2.0, 3.0 and 4.0. Whether a
feature map counts as an adaptation of its photo is a legal question that we do not answer here. The table of authors,
licences and sources is in [CREDITS.md](CREDITS.md); it is generated from the same JSON file.

The number plates in D02 to D05 are pixelated in the printed figures only. The networks saw the photos as they are, and
`contact_sheet.png` shows them as they are.

## How closely this reproduces the figures

This is a rewrite of the code that drew the figures. We compared its output with the tiles used there:

- Main figure (all four sets of eight images, both networks): of about 129,000 cells per set, at most 1 changes between
  object and background, and no colour value inside the mask changes by more than 1 of 255. These small changes come
  from recomputing the channel statistics; with the statistics used for the figure every tile is identical.
- Supplement readouts and the untrained network (all four sets): at most 6 cells per set change side, colours by at
  most 1 of 255. The original scripts had stored the maps of the supplement readouts in half precision and, for "No early
  exit" and "Last pass", rounded the images for the statistics as well and divided the variance by N - 1. Imitating this
  (tested on two sets) gives identical tiles.
- "Spectral graph" (all four sets): at most 5 cells per set change side. Colours change by 0.1 of 255 on average and by at
  most 13. The original had rounded the maps to half precision; with those maps our graph code gives the same tiles (one
  colour value differs by 1).
- ImageNet figure (all four categories), rows "Two readouts", "Looped ViT" and "Random init.": at most 2 of about 100,000
  cells per category change side, colours by at most 1 of 255.
- ImageNet figure (all four categories), plain rows: colours change by at most 4 of 255 for stage 3 (0.4 on average) and 1
  for stage 4. The original took its channel statistics from a random subset of the cells, we take all cells. With the
  original statistics (tested on two categories) the difference is at most 1.
- Crop boxes: with the boxes in `data/paper_images.json`, the crops at three sizes are identical to the ones used for the
  figures, for all 32 photos.

These comparisons were run with Python 3.12, torch 2.14, numpy 2.5 and Pillow 13 on one GPU type. Other versions, and
the real timm and einops packages, were not tried.

**Signs.** The sign of a principal component is arbitrary. The entry with the largest absolute value is made positive, so
repeated runs give the same colours. The two plain readouts use another rule, the one of the original script (see
`densepca/pca.py`). The mask does not depend on the sign.

## Limits

- Hues are arbitrary. Compare colours only within one set, one network and one readout.
- The mask assumes similar objects that mostly do not touch the image border, and a set in which the object is the main
  source of variation. Some background stays in the paper's own examples (water, coast, trees), thin parts can break
  off, and smooth surfaces can have holes.
- An untrained network gives object-like maps for some dark or plain objects. A good-looking map alone is no evidence of
  learning; run `--random-init 0` next to it.
- The passes and steps were chosen on 24 photos of cows, dogs and sheep, by looking at the maps and with two screening
  scores (overlap with the masks of DINOv2-L, and agreement of the part colours at marked points); 24 ImageNet
training photos of cars, elephants, birds and airplanes were also looked at before the choice was
  fixed, and single ingredients had been seen on the figure's categories in an earlier analysis. The ViT's pass was chosen on
  the same photos in a smaller search. Neither network is ahead overall.
- The maps show where one trained looped network can be read. They are not evidence that looping produces parts; that would
  need a comparison with the intermediate layers of an unlooped ConvNeXt.
- Stage 1 cannot be read with this sampling (its stride of 4 px is too fine for the 4 px steps of the larger input).
- Not included: the part-colour swatches of the ImageNet figure and the layout scripts of the figures.

## Origin of the code

All files were written for this release. `densepca/compat.py` re-implements the interface of a few functions of timm
(Apache License 2.0) and einops (MIT), used only when those packages are missing. The two-step PCA picture follows the
description in the DINOv2 paper (arXiv 2304.07193); no code was taken from its repository.

The code of this package has no licence yet. It is for use inside the lab; do not share it outside.
