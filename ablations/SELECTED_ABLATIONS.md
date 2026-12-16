# Selected ablations (for the write-up)

Score = voxel Dice + projection score, max 2 per model, higher is better.
- **Public** (models 1-3): projection is the top view (θ = 0), as in [RESULTS.md](RESULTS.md).
- **Hidden** (models 4-9, the official set): projection is the mean over 13 view directions, as in [RESULTS_HIDDEN.md](RESULTS_HIDDEN.md).

"Official-style" is the leaderboard formula: the mean 1−IoU loss and the mean side-view loss over models 4-9, each divided by our submission's, then summed. Our submission (Rice, 1st) scores exactly 2.000, and lower is better. Seed-to-seed noise on the hidden mean is about ±0.005.

| Ablation | M1 | M2 | M3 | Public mean | Δ public | M4 | M5 | M6 | M7 | M8 | M9 | Hidden mean | Δ hidden | Official-style |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Submitted** | 1.954 | 1.862 | 1.678 | **1.831** | — | 1.927 | 1.826 | 1.753 | 1.693 | 1.838 | 1.226 | **1.710** | — | **2.000** |
| No forward-model calibration (no phase shifts, contrast gain 1) | 1.945 | 1.827 | 1.648 | 1.807 | −0.024 | 1.908 | 1.815 | 1.720 | 1.608 | 1.840 | 1.225 | 1.686 | −0.024 | 2.161 |
| Prior = unit sphere instead of the cylinder-fitted spheroid | 1.953 | 1.581 | 1.681 | 1.738 | −0.092 | 1.860 | 1.831 | 1.755 | 1.716 | 1.834 | 1.237 | 1.705 | −0.005 | 2.041 |
| No fit to the bounding cylinder (no final rescale to radius R) | 1.955 | 1.728 | 1.571 | 1.751 | −0.080 | 1.692 | 1.821 | 1.272 | 1.537 | 1.841 | 1.170 | 1.555 | −0.155 | 3.004 |
| L2 regularization instead of OT (W = 3e-3) | 1.961 | 1.861 | 1.670 | 1.831 | −0.000 | 1.867 | 1.815 | 1.730 | 1.710 | 1.840 | 1.211 | 1.696 | −0.015 | 2.089 |

Notes:
- **Calibration**: almost all of the calibration effect on the hidden set comes from the contrast gain. Gain removed, shifts kept: −0.022. Shifts removed, gain kept: −0.001.
- **Sphere prior**: on the public set the loss comes almost entirely from model 2 (−0.281). On the hidden set it is within noise.
- **Bounding cylinder**: the "sphere prior" row still uses the released radius R for its size. This row instead drops the final xy rescale to R. Model 6, the flat donut, loses 0.48 without it.
- **L2 weight**: W = 3e-3 was the best of a six-point sweep on the public set, where it ties OT. On the hidden set we only ran this one weight.

## Sweeps

Each curve shows the score change relative to the submitted configuration. The circled point is the submission, and the grey band is seed noise.

![OT weight sweep](figures/sweep_ot_lambda.png)

| λ_W | 0 | 0.003 | 0.01 | **0.03** | 0.1 | 0.3 | 1 |
|---|---|---|---|---|---|---|---|
| Δ public | −0.049 | −0.023 | −0.013 | 0 | −0.015 | −0.012 | −0.043 |
| Δ hidden | −0.015 | −0.004 | −0.002 | 0 | −0.010 | −0.011 | −0.032 |

![Facet count sweep](figures/sweep_facets.png)

| Facets | 7 | 16 | 32 | **64** | 128 | 256 | 512 (no quantization) |
|---|---|---|---|---|---|---|---|
| Δ public | −0.112 | −0.030 | −0.009 | 0 | +0.002 | +0.003 | +0.002 |
| Δ hidden | −0.123 | +0.002 | +0.004 | 0 | −0.006 | −0.010 | −0.009 |

To regenerate the figures, run `python ablations/plot_sweeps.py` (needs matplotlib). The 512 point is the code ablation that realizes all 512 grid normals directly, with no quantization.
