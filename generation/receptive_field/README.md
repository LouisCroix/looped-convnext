# Generator receptive fields

Run these commands here. The generator adapters in `gen_erf/` use the [shared analysis tools](../../recognition/receptive_field/README.md) for gradients, statistics and summaries.

```bash
python -m pip install -r requirements.txt 'diffusers>=0.25'
python prepare_latents.py --val_dir /path/to/imagenet/val --n 128 --out latents.npz
python measure_generator.py --ckpt ../generation/checkpoints/HC-H-3x4.pt --latents latents.npz --t 0.5 --out results
python summarise.py results
```

See the [full measurement protocol](../../recognition/receptive_field/README.md#width-of-the-gradient-field-inside-the-generators-supplementary-figure) for the exit comparisons.
Run `python ../../recognition/receptive_field/tests/run_all.py` for CPU tests.
