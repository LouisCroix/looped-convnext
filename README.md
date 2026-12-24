# Looped ConvNeXt

**ConvNets Beat Transformers in Parameter-Matched Looped Vision Models**

Chaohao Yang, Jin Hong Moon, and Anand Bhattad · Johns Hopkins University

[Paper](https://arxiv.org/abs/2612.37755) · [Project page](https://looped-convnext.github.io/) · [Model](https://huggingface.co/Looped-ConvNeXt/collections) · [PDF](https://looped-convnext.github.io/static/paper.pdf?v=89ab8193)

Looped ConvNeXt reuses convolutional blocks across depth. At comparable parameter counts, it outperforms the looped Transformers we evaluate in image recognition, DINO self-supervision, and image generation. Sharing blocks reduces ConvNeXt V2-Tiny from 28.6M to 11.9M parameters at the same 4.46 GFLOPs per image.

## Key results

| Task | Looped ConvNeXt | Looped Transformer |
|---|---:|---:|
| ImageNet-1K top-1 accuracy ↑ | **81.53%** | 79.50% (ViT-5) |
| DINO 20-NN accuracy ↑ | **67.72%** | 66.66% (ViT-5) |
| ImageNet 256 × 256 guided FID-50K ↓ | **3.80** | 4.67 (SiT) |

- **Recognition:** four ConvNeXt passes versus six ViT-5 passes, at roughly 10 GFLOPs per image.
- **DINO:** 300 training epochs and six passes; ConvNeXt uses 38% fewer inference FLOPs.
- **Generation:** hourglass ConvNeXt (3 blocks × 4 passes) versus hourglass SiT (6 × 4), roughly 104M parameters and 800K training updates. FID uses 250-step SDE sampling with guidance 1.75.

## Code

- [Recognition](recognition/README.md): image classification and fine-tuning.
- [DINO](dino/README.md): self-supervised learning and dense-feature analysis.
- [Generation](generation/README.md): setup, sampling, training, and evaluation.

## Citation

```bibtex
@misc{yangLoopedConvNeXt,
  title = {ConvNets Beat Transformers in Parameter-Matched Looped Vision Models},
  author = {Yang, Chaohao and Moon, Jin Hong and Bhattad, Anand},
  year = {2026},
  eprint = {2612.37755},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2612.37755}
}
```
