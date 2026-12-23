# Looped image generators

Run these commands from this directory with the dependencies in `requirements.txt`.

- `python sample.py --list` lists the available models.
- `python tests/test_cpu.py` exercises training, resume, export and sampling on synthetic data.
- See [weights](../WEIGHTS.md) for the checkpoint inventory and [generator receptive fields](../receptive_field/README.md) for analysis.

The tables reproduce reported results from [models.json](models.json) and [expected_values.json](expected_values.json).

## Generation results

FID-50K uses 50,000 samples and 250 SDE steps with EMA weights. IS denotes Inception Score.

| Checkpoint | Blocks x passes | Params | GFLOPs | Steps | FID | sFID | IS | Precision | Recall | Guidance | Guided FID | Guided IS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `T-B-3x4` | 3 x 4 | 34.65M | 23.00 | 400K | 44.54 | 7.02 | 31.8 | 0.480 | 0.629 | 2.5 | 10.05 | 165.3 |
| `C-B-3x4` | 3 x 4 | 34.61M | 22.84 | 400K | 43.75 | 7.66 | 34.2 | 0.518 | 0.593 | 2.5 | 9.76 | 186.8 |
| `T-H-3x4` | 3 x 4 | 104.77M | 68.85 | 800K | 21.86 | 5.70 | 63.6 | 0.611 | 0.641 | 1.75 | 5.11 | 212.7 |
| `C-H-3x4` | 3 x 4 | 104.12M | 69.74 | 800K | 22.34 | 6.02 | 64.2 | 0.631 | 0.621 | 1.75 | 5.19 | 220.4 |
| `T-H-6x4` | 6 x 4 | 103.63M | 71.11 | 800K | 18.49 | 5.35 | 72.1 | 0.632 | 0.638 | 1.75 | 4.52 | 235.6 |
| `C-H-6x4` | 6 x 4 | 102.74M | 72.21 | 800K | 18.65 | 5.65 | 71.6 | 0.654 | 0.622 | 1.75 | 4.71 | 240.5 |
| `HC-B-3x4` | 3 x 4 | 32.99M | 5.57 | 400K | 41.56 | 9.65 | 37.3 | 0.512 | 0.584 | 2.5 | 8.23 | 209.3 |
| `HC-H-3x4` | 3 x 4 | 103.53M | 18.28 | 800K | 18.93 | 7.17 | 77.7 | 0.629 | 0.643 | 1.75 | 3.80 | 273.8 |
| `HC-H-6x4` | 6 x 4 | 105.76M | 18.26 | 800K | 18.68 | 7.35 | 79.0 | 0.624 | 0.638 | 1.75 | 3.82 | 273.5 |
| `HC-H-3x8` | 3 x 8 | 103.53M | 28.47 | 800K | 16.90 | 6.87 | 84.2 | 0.637 | 0.642 | 1.75 | 3.75 | 279.8 |
| `HT-H-3x4` | 3 x 4 | 100.10M | 19.53 | 800K | 24.85 | 6.64 | 60.9 | 0.579 | 0.649 | 1.75 | 4.91 | 215.3 |
| `HT-H-6x4` | 6 x 4 | 103.71M | 19.79 | 800K | 24.97 | 6.99 | 61.2 | 0.575 | 0.641 | 1.75 | 4.67 | 219.0 |
| `T-H-3x4-400K` | 3 x 4 | 104.77M | 68.85 | 400K | 26.94 | 5.54 | 52.2 | 0.583 | 0.627 | 2.25 | 7.48 | 235.0 |
| `C-H-3x4-400K` | 3 x 4 | 104.12M | 69.74 | 400K | 27.29 | 6.11 | 53.8 | 0.607 | 0.609 | 2.0 | 6.72 | 217.8 |
| `HC-H-3x4-400K` | 3 x 4 | 103.53M | 18.28 | 400K | 23.52 | 7.27 | 64.8 | 0.605 | 0.630 | 2.0 | 5.28 | 275.1 |
| `HT-H-3x4-400K` | 3 x 4 | 100.10M | 19.53 | 400K | 32.04 | 6.85 | 47.5 | 0.547 | 0.632 | 2.0 | 6.39 | 199.2 |

### Additional FID-50K values from figure captions

| Checkpoint | Guidance | FID |
|---|---|---|
| `C-S-12x1` | 1.0 | 54.0 |
| `T-S-12x1` | 1.0 | 60.0 |
| `HT-H-3x4` | 1.875 | 4.89 |
| `HC-H-3x4` | 2.0 | 5.13 |

## Training progress

Each cell gives FID-10K / IS for 10,000 samples with EMA weights and 50 Euler steps.

| Model | 400K steps | 800K steps |
|---|---|---|
| `T-H-3x4` | 31.82 / 50.8 | 26.45 / 62.2 |
| `T-H-6x4` | 28.82 / 56.2 | 23.02 / 70.4 |
| `HT-H-3x4` | 37.41 / 45.0 | 30.11 / 58.5 |
| `HT-H-6x4` | 37.35 / 45.4 | 30.06 / 59.9 |
| `C-H-3x4` | 32.03 / 51.5 | 27.12 / 62.9 |
| `C-H-6x4` | 28.63 / 57.6 | 23.09 / 71.9 |
| `HC-H-3x4` | 28.05 / 62.9 | 23.74 / 75.7 |
| `HC-H-3x8` | 26.68 / 66.2 | 21.85 / 79.3 |
| `HC-H-6x4` | 28.94 / 60.7 | 23.58 / 75.9 |
| `T-S-3x4` | 81.71 / 17.2 | - |
| `C-S-3x4` | 78.98 / 19.0 | - |
| `T-B-3x4` | 50.28 / 31.1 | - |
| `C-B-3x4` | 49.33 / 32.9 | - |
| `HC-B-3x4` | 47.53 / 35.8 | - |

## Early exits

Each cell gives FID-10K (IS) after the indicated number of passes.

| Checkpoint | Guidance | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| `HC-H-3x4-450K` | 1.0 | 198.96 (5.5) | 176.34 (7.0) | 121.11 (13.2) | 27.63 (64.7) |
| `HC-H-3x4-exit-450K` | 1.0 | 71.39 (23.9) | 43.32 (42.6) | 31.72 (57.6) | 28.09 (63.8) |
| `HC-H-3x4-450K` | 1.875 | 174.41 (7.5) | 134.46 (12.9) | 49.68 (63.8) | 6.97 (250.9) |
| `HC-H-3x4-exit-450K` | 1.875 | 20.51 (107.6) | 8.94 (196.2) | 7.22 (237.5) | 6.98 (251.8) |
| `HC-H-3x4` | 1.0 | 199.69 (5.2) | 180.70 (6.4) | 126.59 (12.4) | 23.80 (75.6) |
| `HC-H-3x4-exit` | 1.0 | 69.12 (25.1) | 39.43 (49.1) | 27.40 (67.4) | 24.07 (74.8) |
| `HC-H-3x4` | 1.75 | 182.13 (6.5) | 150.69 (9.9) | 63.82 (47.2) | 6.18 (263.1) |
| `HC-H-3x4-exit` | 1.75 | 21.46 (105.2) | 8.34 (202.0) | 6.51 (247.7) | 6.19 (263.0) |
