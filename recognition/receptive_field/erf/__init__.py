"""Effective receptive fields (gradient fields) of looped networks.

stats.py       numbers that describe one gradient map (A50, centred half-mass square, sigma, ...) and the bootstrap
gradients.py   gradient of a feature-map cell with respect to the input, and the hooks that collect a map per loop pass
theory.py      theoretical field: which input pixels can reach a cell at all
images.py      image selection and pre-processing for the recognition models
checkpoints.py safe loading of checkpoint files, and the layouts of the recognition checkpoints
adapters.py    the small interface a looped recognition model must offer, and two ready adapters
fallbacks.py   stand-ins for two small optional dependencies of the recognition model code
storage.py     the .npz result files
heatmap.py     PNG heat maps (Pillow only)
"""
