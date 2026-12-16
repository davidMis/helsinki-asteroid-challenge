# What mattered for the challenge score (hidden models 4-9)

This file estimates how our leaderboard score and team placement would change if one component of the submission were removed or changed.

**Estimated leaderboard score**: the organizers' formula. For each submission, take the mean over models 4-9 of two losses:
- voxel loss (1 − IoU)
- side-view loss (1 − side-view score)

Divide each by our submission's loss and add the two ratios. Our submission (Rice, 1st) is exactly 2.000, and lower is better.
- Side-view is the twoDmetric averaged over 13 view directions. The official directions were not published, so this is our reconstruction. See [RESULTS_HIDDEN.md](RESULTS_HIDDEN.md) for details and caveats.
- **Placement** is our rank among the 9 teams of the official ranking (each team's best entry), with the other teams' published scores held fixed. The other teams are: Manchester 2.056, DTU 2.164, UNIMORE 2.268, Bremen 2.303, IISC 2.354, PhysicsX 2.448, TKU 2.559, Dortmund 2.586.
- Seed-to-seed noise is about ±0.015 on the estimated score.

| Ablation | Voxel loss ratio | Side-view loss ratio | Estimated score | Placement |
|---|---|---|---|---|
| **Submitted** | 1.000 | 1.000 | **2.000** | **1st** |
| No forward-model calibration (no phase shifts, contrast gain 1) | 1.075 | 1.086 | 2.161 | 2nd, just ahead of DTU (2.164) |
| Prior = unit sphere instead of the ellipsoid fitted to the bounding cylinder | 1.029 | 1.012 | 2.041 | 1st, narrowly ahead of Manchester (2.056) |
| No fit to the bounding cylinder (no final rescale to radius R) | 1.416 | 1.588 | 3.004 | 9th (last) |
| L2 regularization instead of OT (W = 3e-3) | 1.058 | 1.031 | 2.089 | 2nd |

Notes:
- **Calibration**: almost all of the calibration effect comes from the contrast gain. Removing only the gain scores 2.156; removing only the phase shifts scores 2.003.
- **No fit to the bounding cylinder**: the flat donut (model 6) suffers most, with the voxel + side-view total dropping by 0.48.
- **L2 weight**: W = 3e-3 was the best of a six-point sweep on the public models. On the hidden models only this weight was run.

## Sweeps

The y axis is inverted, so up is better. The horizontal lines are the other teams' published scores. Each point is labelled with its estimated score and placement.

![OT weight sweep](figures/sweep_ot_lambda.png)

| λ_W | 0 (no OT) | 0.003 | 0.01 | **0.03** | 0.1 | 0.3 | 1 |
|---|---|---|---|---|---|---|---|
| Estimated score | 2.151 | 2.094 | 2.045 | **2.000** | 2.066 | 2.047 | 2.196 |
| Placement | 2nd | 2nd | 1st | **1st** | 2nd | 1st | 3rd |

![Facet count sweep](figures/sweep_facets.png)

| Facets | 7 | 16 | 32 | **64** | 128 | 256 | 512 (no quantization) |
|---|---|---|---|---|---|---|---|
| Estimated score | 2.795 | 2.020 | 2.003 | **2.000** | 2.032 | 2.065 | 2.036 |
| Placement | 9th | 1st | 1st | **1st** | 1st | 2nd | 1st |

Regenerate with `python ablations/plot_sweeps.py` (needs matplotlib). The 512 point is the code ablation that realizes all 512 grid normals directly, with no quantization.
