# Visuals: how a generation evolves

Animations and strips from the two 104M hourglass generators of the paper at 800K iterations: the hourglass Looped
ConvNeXt (3 blocks x 4 passes) and the hourglass Looped SiT (6 blocks x 4 passes). Both models start from the same
noise and class in every comparison. Guidance scale 3.0, EMA weights. File names carry `class_index` pairs
(ImageNet class number, index of the sample within its batch): 207 golden retriever, 263 corgi, 291 lion, 88 macaw,
22 bald eagle, 94 hummingbird, 323 monarch, 649 megalith. Time runs from t = 1 (noise) to t = 0 (image).
The images were chosen by hand; they are illustrations, not a quality comparison.

The models are `HC-H-3x4` and `HT-H-6x4` of the `generation` package. `generation/tools/visualise.py` makes animations of
this kind for any model and pick (`trajectory` for the first two folders, `interpolate` for the third); its files are
laid out more simply than the ones here and have other names. It does not draw `heat_passes_by_time.png`.

## passes/
`paired_passes_<class>_<index>.gif`: rows = model, columns = the clean-image estimate read out after pass 1, 2, 3
and 4 of the loop at the same noisy state, frames = denoising time (250-step SDE sampler, every tenth step). The
trajectory itself always uses all four passes. The models were trained to give an image only after pass 4, so the
estimates after passes 1 to 3 show what the loop has computed so far; they are not real outputs of the model.
`heat_passes_by_time.png`: root-mean-square difference between the k-pass and the 4-pass estimates (0-255 pixel
scale, mean of the eight images) against denoising time (every fifth step). Early passes differ most at high noise.

## denoising/
`denoise_x0_sit_vs_conv.gif`: the clean-image estimate x_t - t v of the full model over denoising; the last frame is
the final sample. `denoise_xt_sit_vs_conv.gif`: the noisy state x_t itself. Both show every tenth step and then the
final sample. `denoise_strip_*.png`: the clean-image estimate at six time points and
the final sample, one row per image.

## interpolation/
Between two generations: spherical interpolation of the two starting noises and linear interpolation of the two
class embeddings, 100-step Heun ODE sampler, 49 weights; the GIFs show every second one, there and back. `interp_convnext_*` / `interp_sit_*`: one animation per
pair and model; `interp_pair_*.png`: nine weights, both models. Both models interpolate smoothly; we claim no
difference between them here.
