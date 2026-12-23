# Weights

## Generators (in `generation/checkpoints/`)

23 files, 7361293491 bytes (7.36 GB) in all. Each holds the model name, its configuration, the training step and the EMA weights as
32-bit floats; no optimiser state, no paths, no training options. `python generation/sample.py --list` prints the models;
the results of each are in `generation/README.md` and `generation/models.json`.

| File | Kind | Blocks x passes | Parameters | Training steps | Bytes | SHA-256 |
|---|---|---|---|---|---|---|
| `T-S-12x1.pt` | isotropic unlooped transformer (SiT-style) | 12 x 1 | 32.86M | 400K | 131476993 | `81390f1ddcae5c58e905c263579863176657d57a07938a736c66b0f2f98646de` |
| `C-S-12x1.pt` | isotropic unlooped ConvNeXt V2 | 12 x 1 | 32.11M | 400K | 128463553 | `b7ca207e83609f0777d8a9a40a134ac97b4b81ae2627d3f049e4897679c6cff9` |
| `T-S-3x4.pt` | isotropic looped transformer (SiT-style) | 3 x 4 | 8.92M | 400K | 35695461 | `99aa0d6a53cd872463970cc94e6bcd4ac338ab5b69d3be4328731d02782e13c1` |
| `C-S-3x4.pt` | isotropic looped ConvNeXt V2 | 3 x 4 | 9.01M | 400K | 36062693 | `3cbb7ed85845e9b59f4ef3b6e027973057c65b2f2daa2597634ea812b7cc29e3` |
| `T-B-3x4.pt` | isotropic looped transformer (SiT-style) | 3 x 4 | 34.65M | 400K | 138618213 | `0085e01925315cd981c500ee1611888a13acad1ca4ae31c2d2d34300140c17cd` |
| `C-B-3x4.pt` | isotropic looped ConvNeXt V2 | 3 x 4 | 34.61M | 400K | 138467813 | `a5dd852de9200acdc6ef9577eca74ce4a421ccba83d77646d77f8ece8a2f377d` |
| `T-H-3x4.pt` | isotropic looped transformer (SiT-style) | 3 x 4 | 104.77M | 800K | 419077221 | `0447cab0bd4c751fb5a35c63c31422094b1983f857731d0d92f76635707eae03` |
| `C-H-3x4.pt` | isotropic looped ConvNeXt V2 | 3 x 4 | 104.12M | 800K | 416491493 | `249c0c0aa48ee7aab7b78643ab24f973f7cfd5f6895b8fcd2707ece731c7df40` |
| `T-H-6x4.pt` | isotropic looped transformer (SiT-style) | 6 x 4 | 103.63M | 800K | 414541771 | `69ecc84d53fc832a050668bdb797121d8a7c2ff6920f7554c8d83b96e014b626` |
| `C-H-6x4.pt` | isotropic looped ConvNeXt V2 | 6 x 4 | 102.74M | 800K | 410963467 | `11d9ec20c3447b44d800a3f417d6e88d1988b5a400aa8454d9b827bc9e920fe3` |
| `HC-B-3x4.pt` | hourglass looped ConvNeXt V2 | 3 x 4 | 32.99M | 400K | 132000483 | `33dd037f2601ea693b4c259d99899345b5ae50caee00da35c23e1cb6a28613cd` |
| `HC-H-3x4.pt` | hourglass looped ConvNeXt V2 | 3 x 4 | 103.53M | 800K | 414163299 | `106c2b2c40b145c2ce503fe6c8a60b887407b260ee107b1a87f3ac48a3112c92` |
| `HC-H-6x4.pt` | hourglass looped ConvNeXt V2 | 6 x 4 | 105.76M | 800K | 423101357 | `96a0f01c5013c46894b3c5546ad28a866f23dcf811ddfebccc1538b9e8fe2783` |
| `HC-H-3x8.pt` | hourglass looped ConvNeXt V2 | 3 x 8 | 103.53M | 800K | 414183779 | `35d17fc71875e05a1940aaf315f03f7f4c1e1ca10943a28c576ea0bb7fc9c368` |
| `HC-H-3x4-exit.pt` | hourglass looped ConvNeXt V2, fine-tuned with the exit loss for 50K steps from HC-H-3x4 at 800K | 3 x 4 | 103.53M | 850K | 414164203 | `1cbbfdd164ab42b1f44cab17849f9a8c9d3cf8f23976ebf46af904fd471df3a3` |
| `HT-H-3x4.pt` | hourglass looped transformer (SiT-style) | 3 x 4 | 100.10M | 800K | 400429861 | `519b5f70caba59f13cc1294953f4e96cd8a813636931cbf5bcbb0d0a98be679c` |
| `HT-H-6x4.pt` | hourglass looped transformer (SiT-style) | 6 x 4 | 103.71M | 800K | 414897345 | `d09ee8043e818ea81fe0004b7cb47ae11c814afeae8e8fa6088c60afe0cc6b68` |
| `T-H-3x4-400K.pt` | isotropic looped transformer (SiT-style) | 3 x 4 | 104.77M | 400K | 419078037 | `167832c082195b5eb50a6034114ed1c833e9313d88e36145b423474f4e7cb010` |
| `C-H-3x4-400K.pt` | isotropic looped ConvNeXt V2 | 3 x 4 | 104.12M | 400K | 416492309 | `5a100d802a4b0d1bc8d031e91560db08046389fffacf6f0c1c4ca49efbdde537` |
| `HC-H-3x4-400K.pt` | hourglass looped ConvNeXt V2 | 3 x 4 | 103.53M | 400K | 414164203 | `b6e2d320e4dd391771ebb88b7b106f31d602b25d377d91fcfa99edc81db08128` |
| `HT-H-3x4-400K.pt` | hourglass looped transformer (SiT-style) | 3 x 4 | 100.10M | 400K | 400430691 | `559109ba03ccfcb7851b86843f12d31b4ebc3044278b68bc8a69d3b1bd56b142` |
| `HC-H-3x4-450K.pt` | hourglass looped ConvNeXt V2 | 3 x 4 | 103.53M | 450K | 414164203 | `3d4fdfdb273b290e22c80248bc2d5c66606bf0eece27288d10f3928a8449c1d1` |
| `HC-H-3x4-exit-450K.pt` | hourglass looped ConvNeXt V2, fine-tuned with the exit loss for 50K steps from HC-H-3x4 at 400K | 3 x 4 | 103.53M | 450K | 414165043 | `ac0b2090a1b85aaf3308ddfc58ca80c9aca7d6189eb6c6516440eeb69f5dd7a5` |

Check the files after copying. Run this in the top folder of the release (the folder that holds this file); it takes about a
minute and must print `OK` for all 23 files:

```bash
(cd generation/checkpoints && sha256sum -c ../../checksums_sha256.txt)
```

A name without a suffix is the longest training the paper reports for that model. `-400K` and `-450K` are the same network at
another training length. `HC-H-3x4-exit` is `HC-H-3x4` at 800K steps fine-tuned for 50K steps with the exit loss;
`HC-H-3x4-exit-450K` is the same fine-tune of the 400K checkpoint, and `HC-H-3x4-450K` is its baseline without the exit loss.

Files named like these in an older package (`looped_models_release`) have another format and partly other training lengths.
This code refuses them with a message. Do not mix the two.

## Not included

- **Full training checkpoints** of the generators (raw weights, EMA, optimiser). They are needed only to continue a training
  run, for example the exit-loss fine-tune, and are about 1.7 GB each for the 104M models. `generation/tools/export_checkpoint.py --full` writes
  one without private run options.
- **Other training lengths.** The companion table of the paper also gives 400K values for `T-H-6x4`, `C-H-6x4`, `HT-H-6x4`,
  `HC-H-6x4` and `HC-H-3x8`, and the training curves have many more points. The checkpoints for these values are not here.
- **Recognition checkpoints** for [dense PCA](../dino/dense_pca/README.md) and [receptive fields](../recognition/receptive_field/README.md).
  The model definitions live in `../dino/` and `../recognition/`. Example checkpoint names include
  `convnext_t_3331_x5.pt`, `vit_small_6_x5.pt`, `dino_convnext_atto_2262_x6.pth`, `dino_vit_tiny_8_x6.pth`.
  Training checkpoints of these models store the options of their runs; share only files written by
  `../recognition/receptive_field/tools/export_recognition_checkpoint.py`.
- **The Stable Diffusion VAE** (`stabilityai/sd-vae-ft-ema`, about 335 MB). `diffusers` downloads it on first use; `--vae`
  takes a local folder that holds `config.json` and `diffusion_pytorch_model.safetensors`.
- **Inception weights** for `generation/tools/fid.py` (91 MB, downloaded by torch-fidelity on first use unless `--weights`
  names a local file; the file is `weights-inception-2015-12-05-6726825d.pth` from the v0.2.0 release of torch-fidelity) and
  the ADM evaluator with its ImageNet reference batch `VIRTUAL_imagenet256_labeled.npz`.
