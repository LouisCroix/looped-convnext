"""Which feature maps are read, and how they are turned into a picture. One entry per figure row of the paper.

mask, colour     routes (see densepca.models) whose maps give the object mask / the part colours; several routes in one
                 tuple are concatenated, each divided by the square root of its number of channels. An empty mask means:
                 no mask, one PCA of the whole picture
steps            normalisation before the colour PCA (see densepca.pca.normalise)
drop             {stage: channels left out}. One channel of the ConvNeXt's stage 3 has outsized activations.
sampling         "shifted"  : shifted input windows (densepca.features.shifted_maps)
                 "bilinear" : the network's token map, interpolated bilinearly
scales           input sizes, as multiples of the base shape
statistics       how the channel statistics were taken: "centre" = one centre crop per image, "shifted" = also
                 that crop shifted by up to 8 px. Both are kept as they were used for the figures.
method           "pca", or "graph" for the neighbour-graph eigenvectors of densepca.graph (no steps)
mirror           also read the mirror image and average
cell             size of a cell of the result in pixels of the base shape
surround         with --crop imagenet: shifted windows see the picture around the crop, not a reflection of the crop
signs            sign rule for the colour components, see densepca.pca.principal_axes"""
from dataclasses import dataclass, field

ALL_STEPS = ("axis", "centre", "unit")


@dataclass(frozen=True)
class Readout:
    mask: tuple
    colour: tuple
    steps: tuple = ALL_STEPS
    drop: dict = field(default_factory=dict)
    sampling: str = "shifted"
    scales: tuple = (1, 2)
    statistics: str = "centre"
    method: str = "pca"
    mirror: bool = True
    cell: int = 2
    surround: bool = False
    signs: str = "largest"
    about: str = ""

    @property
    def routes(self):
        return tuple(dict.fromkeys(self.mask + self.colour))


S2, S3, S4 = (6, 6), (6, 6, 6), (6, 6, 6, 6)
PLAIN = dict(mask=(), steps=(), drop={3: (28,)}, scales=(1,), statistics="shifted", mirror=False, surround=True, signs="skew")
READOUTS = {
    "convnext": {
        "two-readouts": Readout(((6, 6, 4, 1),), ((6, 6, 6, 3),), about="mask: stage 4 pass 1 entered after 4 of 6 "
                                "passes of stage 3; colours: stage 4 pass 3 entered after all 6"),
        "no-early-exit": Readout(((6, 6, 6, 1),), ((6, 6, 6, 3),), about="as two-readouts, but stage 3 runs all six "
                                 "passes for the mask as well"),
        "last-pass": Readout((S4,), (S4,), about="mask and colours from the last pass of stage 4"),
        "stage3": Readout((S3,), (S3,), steps=("centre",), drop={3: (28,)}, statistics="shifted",
                          about="last pass of stage 3, each image's mean object feature subtracted"),
        "stages-2-3-4": Readout((S2, S3, S4), (S2, S3, S4), steps=(), drop={3: (28,)}, statistics="shifted",
                                about="last passes of stages 2, 3 and 4 concatenated, plain PCA"),
        "spectral-graph": Readout((S2, S3, S4), (S2, S3, S4), steps=(), drop={3: (28,)}, statistics="shifted", method="graph",
                                  about="same maps as stages-2-3-4; eigenvectors of a neighbour graph instead of the PCAs"),
        "plain-stage3": Readout(colour=(S3,), **PLAIN, about="last pass of stage 3, one PCA of the whole picture, no mask"),
        "plain-stage4": Readout(colour=(S4,), **PLAIN, cell=4,
                                about="last pass of stage 4, one PCA of the whole picture, no mask"),
    },
    "vit": {
        "pass5": Readout(((5,),), ((5,),), sampling="bilinear", scales=(1, 1.5, 2, 2.5, 3),
                         about="fifth pass, five square input sizes"),
    },
}
DEFAULT = {"convnext": "two-readouts", "vit": "pass5"}


def tag(route):
    return "-".join(map(str, route))
