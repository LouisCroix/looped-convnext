# Image generation with Looped ConvNeXt

[Paper](https://looped-convnext.github.io/static/paper.pdf) · [Project page](https://looped-convnext.github.io/) · [Samples](visuals/denoising/)

Code for training and sampling Looped ConvNeXt and Looped SiT on ImageNet at 256 × 256.

![Clean image estimates at successive denoising steps for eight pairs of ImageNet samples.](visuals/denoising/denoise_x0_sit_vs_conv.gif)

*Looped SiT (top) and Looped ConvNeXt (bottom) start from the same noise and class label in each column. Both use guidance at w = 3.*

## Setup

```bash
git clone https://github.com/LouisCroix/looped-convnext.git
cd looped-convnext/generation
python -m pip install -r generation/requirements.txt
python generation/tests/test_cpu.py
```

Run all commands from `looped-convnext/generation/`. The CPU tests run without checkpoints or ImageNet.

## Generate images

Place `HC-H-3x4.pt` in `generation/checkpoints/` or set `LOOPED_GEN_CKPTS` to your checkpoint directory. The weights are separate from the code. The sampler downloads the VAE on first use.

```bash
python generation/sample.py --model HC-H-3x4 --out out/samples.png
```

To compare SiT and ConvNeXt with the same class labels and initial noise, add `HT-H-6x4.pt` to the same directory and run

```bash
python generation/sample.py --model HT-H-6x4 HC-H-3x4 \
    --classes 207 263 94 323 --cfg 3 --sampler sde --steps 250 --out out/pair.png
```

For early exits, use `HC-H-3x4-exit.pt` with `--model HC-H-3x4-exit --loops 3`. Run `python generation/sample.py --list` to see all models.

## Training and evaluation

Encode ImageNet with [prepare_latents.py](generation/tools/prepare_latents.py) (about 44 GB), then run [train.py](generation/train.py). Resuming training requires a full checkpoint with optimizer state.

For guided FID-50K, generate the samples with

```bash
python generation/sample.py --model HC-H-3x4 --cfg 1.75 \
    --sampler sde --steps 250 --n 50000 --npz out/hc.npz
```

Add `--compile` to speed up a long sampling job. It uses `torch.compile` for the network and the VAE decoder and spends about a minute at the start. Preliminary measurements on one RTX A5000 (batch 250, guidance 1.75, bfloat16, PyTorch 2.14.1): a sampling step was 1.6× faster for `HC-H-3x4`, 1.9× for `HC-B-3x4`, 1.3× for `C-H-3x4` and 1.8× for `HT-H-3x4`, and the network needed less than half the peak memory. Decoding was 1.4× faster, or 2.1× with `--vae_bf16`.

Compiled samples differ from the default ones by rounding. [test_compile.py](generation/tests/test_compile.py) checks the option.

Evaluate `out/hc.npz` with the ADM evaluator and `VIRTUAL_imagenet256_labeled.npz`. For the training curves and early exits, we use [fid.py](generation/tools/fid.py) with 10,000 samples and a 50-step ODE sampler.
