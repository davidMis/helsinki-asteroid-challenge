# What mattered for the challenge score (hidden models 4-9)

This file estimates how our leaderboard score and leaderboard placement would change if one component of the submission were removed or changed.

**Estimated leaderboard score**: the organizers' formula. For each submission, take the mean over models 4-9 of two losses:
- voxel loss (1 − IoU)
- side-view loss (1 − side-view score)

Divide each by our submission's loss and add the two ratios. Our submission (Rice, 1st) is exactly 2.000, and lower is better.
- Side-view is the twoDmetric averaged over 13 view directions. The official directions were not published, so this is our reconstruction. See [RESULTS_HIDDEN.md](RESULTS_HIDDEN.md) for details and caveats.
- **Placement** is our rank among all 23 submitted entries on the official leaderboard: our entry is replaced by the variant, and the other 22 entries keep their published scores. The nearest entries are:
  - Manchester_lpd 2.056
  - Manchester_lpd_convex_fallback 2.065
  - Manchester_convex 2.065
  - Manchester_lpd_referee 2.110
  - DTU5 2.164
  - DTU2 2.192
  - DTU7 2.203
  - DTU3 2.243

  The last entry is PhysicsX_baseline at 2.731.
- Seed-to-seed noise is about ±0.015 on the estimated score.

| Ablation | Voxel loss ratio | Side-view loss ratio | Estimated score | Placement |
|---|---|---|---|---|
| **Submitted** | 1.000 | 1.000 | **2.000** | **1st** |
| No forward-model calibration (no phase shifts, contrast gain 1) | 1.075 | 1.086 | 2.161 | 5th of 23, behind the four best Manchester entries and just ahead of DTU5 (2.164) |
| Prior = unit sphere instead of the ellipsoid fitted to the bounding cylinder | 1.029 | 1.012 | 2.041 | 1st of 23, narrowly ahead of Manchester_lpd (2.056) |
| No fit to the bounding cylinder (no final rescale to radius R) | 1.416 | 1.588 | 3.004 | 23rd of 23 (last) |
| L2 regularization instead of OT (W = 3e-3) | 1.058 | 1.031 | 2.089 | 4th of 23 |

Notes:
- **Calibration**: almost all of the calibration effect comes from the contrast gain. Removing only the gain scores 2.156 (5th); removing only the phase shifts scores 2.003 (1st).
- **No fit to the bounding cylinder**: the flat donut (model 6) suffers most, with the voxel + side-view total dropping by 0.48.
- **L2 weight**: W = 3e-3 was the best of a six-point sweep on the public models. On the hidden models only this weight was run.

## Sweeps

The y axis is inverted, so up is better. The horizontal lines are the other submitted entries' published scores. Each point is labelled with its estimated score and its rank among the 23 entries.

![OT weight sweep](figures/sweep_ot_lambda.png)

| λ_W | 0 (no OT) | 0.003 | 0.01 | **0.03** | 0.1 | 0.3 | 1 |
|---|---|---|---|---|---|---|---|
| Estimated score | 2.151 | 2.094 | 2.045 | **2.000** | 2.066 | 2.047 | 2.196 |
| Placement (of 23) | 5th | 4th | 1st | **1st** | 4th | 1st | 7th |

![Facet count sweep](figures/sweep_facets.png)

| Facets | 7 | 16 | 32 | **64** | 128 | 256 | 512 (no quantization) |
|---|---|---|---|---|---|---|---|
| Estimated score | 2.795 | 2.020 | 2.003 | **2.000** | 2.032 | 2.065 | 2.036 |
| Placement (of 23) | 23rd | 1st | 1st | **1st** | 1st | 2nd | 1st |

Regenerate with `python ablations/plot_sweeps.py` (needs matplotlib). The 512 point is the code ablation that realizes all 512 grid normals directly, with no quantization.
