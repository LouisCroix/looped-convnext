# Why the receptive field should grow with looping

This note gives the intuition behind the measurements of this package. It explains a trend. It does not derive the
measured numbers; those are in `README.md` ("Reproducing the figures"), and only they say what the trained models do.

## The picture

A looped stage applies the same local operation again and again. A 7 x 7 convolution lets every cell look three cells to
each side. Think of a message passed along a row of people who can each speak only to the three people on either side.
After n rounds the message can have travelled at most 3n seats. That limit depends on the number of rounds, not on whether
each round uses a new rule. So sharing the weights across passes does not hold the reach back.

How much of the message arrives that far is a second question. At each step it may go left, go right or stay put, so most
of it lingers near where it started.

## Two statements, and they are different

**1. Reach (the theoretical field) grows linearly.** After n applications of a k x k convolution an output cell can depend
on k + (n - 1)(k - 1) input cells per axis. A stage with B shared blocks run for T passes has n = B T, so each pass adds
B (k - 1) cells per axis, half on each side. In pixels, multiply by the stride of the stage.

Counting only the convolutions, the six blocks of stage 3 of the DINO ConvNeXt reach 18 cells to each side in the first
pass and add 36 cells per axis with every further pass. The grid has 14 cells a side, so the whole map is within reach
after the first pass. For this stage, reach alone cannot explain what later passes do. (The global response normalisation
of ConvNeXt V2 adds a dependence on the whole map from the first block on. The formula ignores it.)

**2. Influence (the effective field) spreads like diffusion.** Reach says which inputs can matter, not how much they do.
Take the ideal case: a linear stack, no skip connections, non-negative kernels that sum to one. Follow one unit of
influence backwards from an output cell. At every convolution it hops by a random offset drawn from the kernel. After n
hops its position is a sum of n small independent steps, so by the central limit theorem the influence map approaches a
Gaussian whose variance is n times the variance of one kernel. Luo et al. (2016) derive this, show the same form for the
gradient variance under independent zero-mean weights, find similar shapes in nonlinear networks, and note that the
effective field covers only a fraction of the theoretical one.

In this ideal case the width grows as sqrt(n), and the area that holds half of the influence grows in proportion to n. With
n = B T, the area grows in proportion to the number of passes T and the width as sqrt(T). This is the arithmetic of
diffusion: the influence spreads like a blur applied T times. It is the dependence on the input that spreads in this way.
The features themselves need not be blurred, because learned kernels have mixed signs.

## Corrections that matter in these models

- **Skip connections.** A block computes "keep the input, add a local update". Influence either stays where it is (the
  skip) or hops (the update). After n blocks only a fraction of the possible hops has been taken, and the centre stays
  heavy. By itself this lowers the rate, not the sqrt(T) law.
- **Mixed signs and normalisation.** Two further effects can make the growth slower than sqrt(T). Contributions of long
  paths have mixed signs and partly cancel. And the normalisation inside the block keeps the size of each update fixed while
  the state grows, so later passes change the state, and hence the field, by relatively less.
- **The map is finite** (14 x 14, 7 x 7, or 8 x 8 in the hourglass generators), so the field must saturate in the end. In
  the toy check below this is a small extra effect up to eight passes.
- **Training shapes the field.** The argument is for generic weights. Training can make the field of any pass wider or
  narrower than the argument suggests. Luo et al. report that the field grew during training in their networks; that need
  not hold for others.
- **With a peak at the centre, area and width part ways.** While much of the influence still sits on the centre cell, the
  half-mass area starts at one or a few cells. It can then grow faster than in proportion to T while the root mean squared
  width hardly moves. This is why the README reports both kinds of number.

So for generic weights we expect the field to widen with each pass, with gains that tend to shrink. Once the reach covers
the map, what grows is the weight of distant inputs, not the set of inputs that can be reached. This is an expectation, not
a theorem. A shared kernel that only shifts, a shared filter that changes nothing when it is applied a second time, or a
loop that re-injects its input and converges to a fixed point would stop widening.

## Toy check

`python toy_field_growth.py` (CPU, a few seconds) applies random, shared blocks 1 to 8 times and measures the gradient of
the centre cell with respect to the input of the stage, in absolute values.

| Network | Grid | Cells holding half of the influence after 1 / 2 / 3 / 4 / 6 / 8 passes | Growth exponent: area, width |
|---|---|---|---|
| plain 7 x 7 convolution, positive kernel, no skip | 127 | 19 / 40 / 58 / 76 / 113 / 152 | 0.99, 0.51 (theory: 1, 0.5) |
| ConvNeXt-style block with skip, 2 blocks per pass | 95 | 13 / 23 / 29 / 33 / 41 / 47 | 0.61, 0.31 |
| the same on a 14 x 14 grid | 14 | 13 / 23 / 28 / 32 / 38 / 43 | 0.56, 0.24 |
| one attention block with skip, random tokens, no position code | 14 | 1 / 1 / 27 / 45 / 61 / 69 | not a power law: one cell plus a flat floor, which overtakes the centre at the third pass |

The exponents are fits over 1 to 8 passes with PyTorch's default random weights. They depend on the size of the residual
update and are not laws for trained models. With `--fresh_weights` every pass gets new random blocks. In this toy the
shared blocks do not give a narrower field than fresh ones.

## What the trained models show

All values are in the tables of `README.md`: the smallest area that holds half of the gradient mass, and the centred square
that does.

- In stages 3 and 4 of the supervised and the DINO looped ConvNeXt, both areas grow with every pass. In stage 3 the gains
  get smaller from pass to pass.
- In the hourglass ConvNeXt generator the field of the loop features also grows with every pass (t = 0.5). It does not
  level off within its four passes: the last pass adds the most.

The models use different inputs, grids and architectures, so do not compare these series with each other. There is one
trained model per series. On a 14 x 14 map one cell is 0.5% of the image.

## Two limits of the argument

**It is about the passes of one model.** It does not say that a model trained with more passes ends with a wider field than
a model trained with fewer. Training can change the width of the first pass as well as that of the later ones. A wider
field is also no evidence of better accuracy.

**It is not a contrast with transformers.** Attention can reach every token in one layer, so the reach of a looped ViT
is global from the first pass. Its measured field is not. After the first pass of the DINO looped ViT, half of the
gradient mass lies on about 1% of the image, the area of two of its 196 tokens, and both half-mass areas widen with
every pass here too. A likely reason is the same skip connection: each pass moves more of the influence off the token
itself. The attention row of the toy table has the same pattern. Transformers do not always widen: the isotropic SiT
generator narrows slightly at its last pass. The argument explains why a looped convolution is expected to gain context
with each pass. It gives no reason to think that a looped transformer does not.

## In short

Looping composes the same local operator with itself. Through its convolutions, a stage of B blocks with k x k kernels run
for T passes can reach B T (k - 1) further cells per axis. For an idealised linear stack of convolutions the effective field
tends to a Gaussian whose area grows in proportion to the number of applications (Luo et al., 2016), so in proportion to T.
Real stages have skip connections, normalisation and a finite map. This is therefore a guide to the trend, not a law.

W. Luo, Y. Li, R. Urtasun, R. Zemel. Understanding the Effective Receptive Field in Deep Convolutional Neural Networks.
NeurIPS 2016.
