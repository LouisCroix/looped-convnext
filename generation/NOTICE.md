# Licence status and third-party notices

**The authors' own code, the weights, the pictures in `visuals/` and the other files of the authors in this folder and the analysis packages listed below have no
licence yet.** This is an early copy for use inside the lab. Until the authors choose a licence and add their copyright
line, do not share any of it outside the lab. The MIT texts in `generation/LICENSE` and
`receptive_field/THIRD_PARTY_NOTICES.txt` cover only the third-party parts listed below; they are not a licence for the
rest of the code.

Parts taken from or modelled on other projects keep their own terms:

| Where | What | Source and licence |
|---|---|---|
| `generation/looped_gen/models.py`, `generation/looped_gen/hourglass.py` | ConvNeXt V2 block, global response normalisation, patch-to-image reshape, downsampling layer | facebookresearch/ConvNeXt-V2, MIT; notice in `generation/LICENSE` |
| `generation/tools/prepare_latents.py`, `receptive_field/prepare_latents.py` | centre crop | openai/guided-diffusion, MIT; notices in `generation/LICENSE` and `receptive_field/THIRD_PARTY_NOTICES.txt` |
| `generation/looped_gen/models.py`, `generation/tools/fid.py` | timestep features, Inception Score (follow that code) | openai/guided-diffusion, MIT |
| `generation/looped_gen/models.py`, `hourglass.py`, `flow.py` | transformer block, flow-matching path and SDE sampler, written again after the design of DiT and SiT; no source file of either project is included | facebookresearch/DiT: CC BY-NC 4.0 (non-commercial); willisma/SiT: MIT. Whether the DiT licence matters for a public release is for the authors to decide |
| `generation/looped_gen/noise.py` | re-implements the random numbers of PyTorch's CUDA kernel (Philox 4x32-10, Box-Muller); no source file is included | PyTorch: BSD-style licence |
| `../recognition/receptive_field/erf/fallbacks.py`, `../dino/dense_pca/densepca/compat.py` | small stand-ins for parts of the timm and einops interfaces, used only when those packages are missing | timm: Apache 2.0; einops: MIT |
| `../dino/dense_pca/data/paper_images.json`, `../dino/dense_pca/CREDITS.md` | addresses, authors and licences of the 32 photos of the dense-feature figures. The photos themselves are not in this folder | each photo has its own licence: public domain, CC0, CC BY or CC BY-SA |

Models and data used by the code have their own licences: the Stable Diffusion VAE (`stabilityai/sd-vae-ft-ema`), the
Inception network used for FID, and ImageNet. The generator weights were trained on ImageNet.
