# Ablation results: hidden models 4-10 (released ground truth)

The organizers released the ground-truth meshes of the hidden models on 11.12.2026 ("Objects without stem" Dropbox folder linked from https://fips.fi/?p=2704). These results are out-of-sample: nothing in the submission was tuned on models 4-10. Every ablation here is the same config or code change as in [RESULTS.md](RESULTS.md), rerun on the hidden lightcurves and scored against the released meshes.

## Setup

- **Ground truth**: `object4.stl` … `object10.stl` (ASCII, Gmsh), kept in `data/ground_truth_hidden/`, which git ignores. SHA256:

  | Model | Triangles | Watertight | SHA256 |
  |---|---|---|---|
  | 4 | 524,288 | yes | `8f7949f20966fbd7d1a5dded8275f7f411702dbcba42f490599611802a2df3f0` |
  | 5 | 131,072 | yes | `889c91509f25241a491ff82851639038f6b9a164cbdcd07ed4a8fb25972840b5` |
  | 6 | 9,256,114 (2.6 GB) | no (774 bodies: donut + separate sprinkles) | `a319f479fba563a7d5bf1eb8a9e3ca5243ecf0b68a7586500654bf6a9a8a02eb` |
  | 7 | 482,635 | no (5 bodies: crystal cluster) | `eacb81dd7f47c297ae61e55dbac325f9f0c6ce1701c1588c2e65f0eaa65bebc1` |
  | 8 | 97,728 | yes | `38aa7d2026b0a6aa798da4efd145c15f7a9a0e1819ccc0ea74a3275d816981af` |
  | 9 | 272,384 | yes | `1528cea6bcd26af8c6312f591f4706dceb0462362189265c2bb3ef36da88142c` |
  | 10 | 393,216 | no (2 bodies) | `025cb731a0faf3973a51e54a5bdb4f5c2ddb92b508211bff7b80c3eb7b795d8f` |

  The released meshes are scaled to volume 1 and are already in the challenge frame. Their bounding-cylinder radius after z-normalization matches the released R: 1.475, 1.228, 1.216, 1.236, 0.670 and 3.903, against 1.475, 1.22, 1.205, 1.24, 0.67 and 3.95. `object3.stl` from the same folder is exactly the public `asteroid3.stl` rescaled. Targets are normalized the same way as the public ones: z is translated to [-1, 1] and the mesh is scaled uniformly, with no xy centering.
- **Voxel measure**: the organizers' `metrics.py` (pitch 0.05). We report the score as 1 − measure2, which is Dice, the same as in RESULTS.md. `score_hidden.py` caches each target's voxelization because the meshes have up to about 10M triangles. With `--check-voxel` it also runs the unchanged official function. Run on the submitted meshes for all 7 models, the two agree to within 3e-17.
- **Projection / side-view measure**: the Python port of `twoDmetric.m`, extended to any view direction. The target boundary for each direction is cached and rasterized with a vectorized pixel-centre test. That rasterizer matches the per-triangle port to 5 decimals on models 5, 8 and 9 at θ = 0° and θ = 30°.
  - The organizers say their final side-view measure compared boundary curves "along 13 directions", but they did not say which. We assume the 13 line directions of the cube: 3 axes, 6 face diagonals and 4 body diagonals.
  - **Side-view** below is the mean of the twoDmetric score over these 13 directions. **Top** is the single XY projection used in RESULTS.md (θ = 0).
- **Headline**: mean over models 4-9 (the official set) of voxel Dice + side-view. Model 10 is listed separately: the organizers dropped it because it is two pieces.
- **Official-style** column: the leaderboard formula. Each measure's mean loss over models 4-9 (1 − IoU for voxel, 1 − score for side-view) is divided by the baseline's, and the two ratios are summed. The baseline (= Rice) is exactly 2.000, and lower is better.
- **Runs**: `ablations.py --models 4,5,6,7,8,9,10 --out runs/ablations_hidden --no-score` (39 config ablations + baseline) and `code_ablations.py` (no_rescale, cell_mass, no_quantization, l2_prior=3e-3), then `score_hidden.py` and `summarize_hidden.py`. All 44 runs completed with rc = 0. Each config takes about 9 minutes for 7 models with 6 jobs in parallel.

## Sanity check: submitted meshes

The baseline rerun reproduces `results/AsteroidModel04..10.stl` byte for byte. Raw per-model scores for our submission:

| Model | Voxel Dice | Voxel IoU | Top projection | Side-view (13-dir mean) | Side-view min / max | Total (Dice + side-view) |
|---|---|---|---|---|---|---|
| 4 (lemon) | 0.943 | 0.892 | 0.984 | 0.985 | 0.979 / 0.988 | 1.927 |
| 5 (lumpy) | 0.854 | 0.745 | 0.982 | 0.972 | 0.967 / 0.982 | 1.826 |
| 6 (bitten donut) | 0.804 | 0.672 | 0.937 | 0.949 | 0.931 / 0.972 | 1.753 |
| 7 (crystals) | 0.748 | 0.597 | 0.929 | 0.945 | 0.929 / 0.956 | 1.693 |
| 8 (spiky ball) | 0.861 | 0.757 | 0.963 | 0.977 | 0.963 / 0.980 | 1.838 |
| 9 (cactus) | 0.331 | 0.198 | 0.875 | 0.895 | 0.875 / 0.910 | 1.226 |
| **Mean 4-9** | **0.757** | 0.643 | 0.945 | **0.954** | | **1.710** |
| 10 (two bodies) | 0.318 | 0.189 | 0.727 | 0.778 | 0.727 / 0.937 | 1.096 |
| Mean 4-10 | 0.694 | 0.578 | 0.914 | 0.929 | | 1.623 |

How this compares with the published leaderboard numbers for Rice (= us):
- **Side-view**: our mean side-view loss over models 4-9 is **4.6%** with the 13 cube directions (5.5% from the top view alone). The page reports **4.9%**. That is close, so the assumed direction set is plausible but not confirmed.
- **Voxel**: our mean 1 − IoU is **35.7%** and our mean 1 − Dice is 24.3%. The page reports **45.3%**, which we could not reproduce. We also tried pitch 0.025 (37.0%) and 0.1 (32.8%), the raw volume-1 ground truth against our [-1, 1] meshes (70.4% / 56.0%), both meshes scaled to volume 1 (32.2%), and both scaled to volume 1 and centred (29.6%). None of these gives 45.3%. The organizers must have used some other normalization or variant that they have not published. "Numbers up from 10%" does match our best model: model 4 has 1 − IoU = 10.8%.
- **Ranking**: we cannot check that Rice ranks first, because only renders of the other teams' submissions were published, not their meshes. The official-style column uses ratios to our own baseline, so the unknown voxel convention only matters to the extent that it would change those ratios.

## Run-to-run noise

On the public models the pipeline was bit-for-bit deterministic. On the hidden models, changing the optimizer seed does change the output on 5 of 7 models (models 5, 6, 8, 9 and 10). Effect on the score:
- **Per model**: up to ±0.008 on the total score (model 6: −0.004 / −0.008; model 7: 0 / −0.004; model 10: +0.004).
- **Mean over 4-9**: −0.001 / −0.002.
- **Quantization seed**: no change at all.

So **treat |Δ| ≤ 0.005 on the 4-9 mean as noise**, and give weight to a Δ only when it clearly exceeds its "± SE over models" (the standard error of the six per-model differences). With only 6 shapes, one model can carry the whole mean; the "largest per-model Δ" column shows when that happens.

## Results (headline: mean of voxel Dice + 13-direction side-view over models 4-9)

| Group | Ablation | M4 | M5 | M6 | M7 | M8 | M9 | Mean voxel | Mean side-view | **Mean total (4-9)** | Δ vs baseline | Official-style (Rice=2, lower better) | M10 | Mean total (4-10) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| — | **Baseline (submission config)** | 1.927 | 1.826 | 1.753 | 1.693 | 1.838 | 1.226 | 0.757 | 0.954 | **1.710** | — | 2.000 | 1.096 | 1.623 |
| 1 OT prior | No Sinkhorn prior (lambda_W=0) | 1.884 | 1.810 | 1.734 | 1.678 | 1.769 | 1.297 | 0.746 | 0.950 | 1.696 | -0.015 | 2.151 | 1.092 | 1.609 |
| 1 OT prior | lambda_W=0.003 | 1.883 | 1.811 | 1.742 | 1.684 | 1.826 | 1.294 | 0.756 | 0.950 | 1.707 | -0.004 | 2.094 | 1.093 | 1.619 |
| 1 OT prior | lambda_W=0.01 | 1.908 | 1.819 | 1.747 | 1.667 | 1.844 | 1.264 | 0.756 | 0.952 | 1.708 | -0.002 | 2.045 | 1.097 | 1.621 |
| 1 OT prior | lambda_W=0.1 | 1.899 | 1.815 | 1.732 | 1.712 | 1.837 | 1.205 | 0.748 | 0.952 | 1.700 | -0.010 | 2.066 | 1.079 | 1.611 |
| 1 OT prior | lambda_W=0.3 | 1.923 | 1.802 | 1.733 | 1.700 | 1.845 | 1.191 | 0.746 | 0.953 | 1.699 | -0.011 | 2.047 | 1.083 | 1.611 |
| 1 OT prior | lambda_W=1 | 1.892 | 1.787 | 1.699 | 1.658 | 1.844 | 1.190 | 0.729 | 0.949 | 1.678 | -0.032 | 2.196 | 1.081 | 1.593 |
| 2 Moment penalty | No moment penalty | 1.909 | 1.825 | 1.739 | 1.736 | 1.838 | 1.237 | 0.760 | 0.954 | 1.714 | +0.003 | 1.990 | 1.076 | 1.623 |
| 2 Moment penalty | No OT and no moment penalty | 1.894 | 1.806 | 1.748 | 1.735 | 1.779 | 1.280 | 0.756 | 0.951 | 1.707 | -0.004 | 2.086 | 1.075 | 1.617 |
| 3 Reference shape | Reference = unit sphere (gamma=0) | 1.860 | 1.831 | 1.755 | 1.716 | 1.834 | 1.237 | 0.752 | 0.953 | 1.705 | -0.005 | 2.041 | 1.095 | 1.618 |
| 4 Regularizer swap | OT -> log-density penalty 1e-4 (code default) | 1.914 | 1.816 | 1.743 | 1.708 | 1.834 | 1.259 | 0.760 | 0.953 | 1.712 | +0.002 | 2.020 | 1.079 | 1.622 |
| 4 Regularizer swap | OT -> log-density penalty 1e-2 | 1.919 | 1.801 | 1.752 | 1.691 | 1.846 | 1.191 | 0.749 | 0.951 | 1.700 | -0.010 | 2.079 | 1.072 | 1.610 |
| 4 Regularizer swap | OT -> Sobolev 1e-4 (code default) | 1.882 | 1.811 | 1.735 | 1.682 | 1.764 | 1.298 | 0.746 | 0.949 | 1.695 | -0.015 | 2.158 | 1.089 | 1.609 |
| 4 Regularizer swap | OT -> Sobolev 1e-2 | 1.915 | 1.820 | 1.750 | 1.713 | 1.827 | 1.260 | 0.761 | 0.953 | 1.714 | +0.004 | 2.003 | 1.078 | 1.623 |
| 5 Log-space loss | Add clr curve loss 0.05 (code default) | 1.927 | 1.824 | 1.754 | 1.691 | 1.838 | 1.228 | 0.757 | 0.954 | 1.710 | +0.000 | 2.004 | 1.095 | 1.623 |
| 5 Log-space loss | clr curve loss only (raw=0, clr=1) | 1.919 | 1.824 | 1.758 | 1.707 | 1.838 | 1.240 | 0.759 | 0.955 | 1.714 | +0.004 | 1.966 | 1.095 | 1.626 |
| 6 Resolution | Harmonic degree 4 | 1.903 | 1.781 | 1.741 | 1.756 | 1.836 | 1.197 | 0.751 | 0.951 | 1.702 | -0.008 | 2.080 | 1.117 | 1.619 |
| 6 Resolution | Harmonic degree 8 | 1.910 | 1.810 | 1.746 | 1.675 | 1.841 | 1.201 | 0.747 | 0.950 | 1.697 | -0.013 | 2.118 | 1.096 | 1.611 |
| 6 Resolution | Harmonic degree 10 | 1.925 | 1.813 | 1.754 | 1.639 | 1.853 | 1.196 | 0.747 | 0.950 | 1.697 | -0.014 | 2.110 | 1.083 | 1.609 |
| 6 Resolution | Normal grid n_rows=12 | 1.913 | 1.829 | 1.754 | 1.658 | 1.839 | 1.238 | 0.752 | 0.953 | 1.705 | -0.005 | 2.031 | 1.103 | 1.619 |
| 7 Scattering | Pure Lambert | 1.927 | 1.826 | 1.752 | 1.692 | 1.838 | 1.226 | 0.756 | 0.954 | 1.710 | -0.001 | 2.001 | 1.097 | 1.622 |
| 7 Scattering | Pure Lommel-Seeliger | 1.899 | 1.826 | 1.748 | 1.719 | 1.842 | 1.223 | 0.758 | 0.951 | 1.709 | -0.001 | 2.051 | 1.111 | 1.624 |
| 7 Scattering | Lambert 1 + LS 1 | 1.914 | 1.827 | 1.756 | 1.702 | 1.838 | 1.241 | 0.759 | 0.954 | 1.713 | +0.003 | 1.984 | 1.080 | 1.623 |
| 8 Calibration | No calibration (no shifts, gain 1) | 1.908 | 1.815 | 1.720 | 1.608 | 1.840 | 1.225 | 0.736 | 0.950 | 1.686 | -0.024 | 2.161 | 1.071 | 1.598 |
| 8 Calibration | Phase shifts only (gain 1) | 1.910 | 1.818 | 1.713 | 1.632 | 1.838 | 1.219 | 0.739 | 0.950 | 1.688 | -0.022 | 2.156 | 1.066 | 1.599 |
| 8 Calibration | Gain only (no phase shifts) | 1.933 | 1.836 | 1.750 | 1.663 | 1.836 | 1.239 | 0.756 | 0.954 | 1.709 | -0.001 | 2.003 | 1.100 | 1.622 |
| 9 Views | Horizontal cameras only | 1.910 | 1.788 | 1.744 | 1.707 | 1.840 | 1.235 | 0.752 | 0.952 | 1.704 | -0.007 | 2.069 | 1.073 | 1.614 |
| 9 Views | Top and bottom cameras only | 1.889 | 1.823 | 1.751 | 1.643 | 1.851 | 1.223 | 0.747 | 0.950 | 1.697 | -0.014 | 2.115 | 1.142 | 1.618 |
| 9 Views | Angles 0, 90, 270 only | 1.922 | 1.821 | 1.730 | 1.719 | 1.837 | 1.224 | 0.754 | 0.954 | 1.709 | -0.002 | 1.998 | 1.140 | 1.627 |
| 10 Facets | 7 facets | 1.581 | 1.619 | 1.669 | 1.666 | 1.705 | 1.281 | 0.651 | 0.936 | 1.587 | -0.123 | 2.795 | 0.960 | 1.497 |
| 10 Facets | 16 facets | 1.872 | 1.828 | 1.740 | 1.693 | 1.870 | 1.272 | 0.760 | 0.953 | 1.713 | +0.002 | 2.020 | 1.112 | 1.627 |
| 10 Facets | 32 facets | 1.895 | 1.833 | 1.745 | 1.697 | 1.862 | 1.254 | 0.761 | 0.953 | 1.714 | +0.004 | 2.003 | 1.098 | 1.626 |
| 10 Facets | 128 facets | 1.936 | 1.822 | 1.755 | 1.669 | 1.829 | 1.218 | 0.752 | 0.953 | 1.705 | -0.006 | 2.032 | 1.103 | 1.619 |
| 10 Facets | 256 facets | 1.938 | 1.819 | 1.753 | 1.662 | 1.818 | 1.213 | 0.748 | 0.952 | 1.700 | -0.010 | 2.065 | 1.102 | 1.615 |
| 11 Optimizer | 1 start (spheroid only) | 1.927 | 1.826 | 1.749 | 1.693 | 1.838 | 1.226 | 0.756 | 0.953 | 1.710 | -0.001 | 2.009 | 1.100 | 1.623 |
| 11 Optimizer | No L-BFGS polish | 1.924 | 1.829 | 1.750 | 1.685 | 1.838 | 1.225 | 0.756 | 0.953 | 1.709 | -0.002 | 2.025 | 1.084 | 1.619 |
| 11 Optimizer | 1000 Adam steps | 1.908 | 1.826 | 1.745 | 1.682 | 1.838 | 1.226 | 0.752 | 0.952 | 1.704 | -0.006 | 2.054 | 1.095 | 1.617 |
| 11 Optimizer | Different optimizer seed (+1000) | 1.927 | 1.826 | 1.749 | 1.693 | 1.838 | 1.225 | 0.756 | 0.953 | 1.710 | -0.001 | 2.009 | 1.100 | 1.623 |
| 11 Optimizer | Different optimizer seed (+2000) | 1.927 | 1.826 | 1.746 | 1.689 | 1.838 | 1.226 | 0.755 | 0.953 | 1.708 | -0.002 | 2.014 | 1.100 | 1.622 |
| 11 Optimizer | Different quantization seed | 1.927 | 1.826 | 1.753 | 1.693 | 1.838 | 1.226 | 0.757 | 0.954 | 1.710 | +0.000 | 2.000 | 1.096 | 1.623 |
| Code | No final rescale to cylinder radius R | 1.692 | 1.821 | 1.272 | 1.537 | 1.841 | 1.170 | 0.629 | 0.927 | 1.555 | -0.155 | 3.004 | 1.099 | 1.490 |
| Code | Facet area = cell mass (+ closure fix) | 1.928 | 1.826 | 1.753 | 1.692 | 1.838 | 1.226 | 0.757 | 0.954 | 1.711 | +0.000 | 1.999 | 1.096 | 1.623 |
| Code | No OT quantization (dense 512-normal measure) | 1.938 | 1.821 | 1.762 | 1.660 | 1.814 | 1.213 | 0.748 | 0.953 | 1.701 | -0.009 | 2.036 | 1.102 | 1.616 |
| Code | OT prior -> L2 density prior, W=3e-3 | 1.867 | 1.815 | 1.730 | 1.710 | 1.840 | 1.211 | 0.743 | 0.952 | 1.696 | -0.015 | 2.089 | 1.076 | 1.607 |

Baseline mean 4-10 (side-view total): 1.623; baseline mean 4-9 with top-view projection: 1.702
Baseline losses 4-9: 1-IoU 0.3567, 1-side-view 0.0462

Per-model columns are voxel Dice + side-view for that model. The M10 column and the 4-10 mean use the same total.

## What drove the hidden-set score

Each line gives the cost of removing a component, as the Δ on the 4-9 mean (side-view total) and on the official-style score (baseline 2.000). The list is ordered by impact.

1. **Final anisotropic rescale to the released cylinder radius R: −0.155 (official-style 3.00).** This is by far the most important piece, and it matters twice as much as on the public set (−0.080). Model 6 drops 0.48 without it: the flat donut is badly mis-scaled in xy without R. Models 4 and 7 lose 0.24 and 0.16.
2. **Enough facets (64 rather than 7): −0.123 (2.80).** This finding held up (public −0.112). Anything from 16 to 64 facets scores the same within noise (16: +0.002, 32: +0.004). Going above 64 now hurts slightly (128: −0.006, 256: −0.010), whereas on the public set it helped slightly.
3. **Contrast-gain calibration (gain 0.735): about −0.022 (2.16).** Removing all calibration costs −0.024. Keeping only the phase shifts (gain 1) costs −0.022, but keeping only the gain costs −0.001. So the gain is what matters on the hidden set, mostly on models 7 and 6, and the per-angle phase shifts contribute nothing. On the public set the gain looked unimportant (−0.003).
4. **Sinkhorn/OT prior at λ_W = 0.03: −0.015 without it (2.15).** The effect held up but shrank to a third of the public effect (−0.049), and it is uneven across models: model 9 improves by +0.071 without the prior, while models 4 and 8 lose 0.04–0.07. The submitted λ = 0.03 is still the best value in the sweep: every other λ is negative, and λ = 1 is −0.032. Replacing OT with the best L2 prior (W = 3e-3) costs −0.015, so OT beats L2 on the hidden set although the two tied on the public set. The code-default Sobolev 1e-4 also costs −0.015.
5. **Harmonic degree 6: −0.013 / −0.014 at degree 8 / 10, −0.008 at degree 4.** On the public set these were all flat (±0.001). Degree 6 is the best of the four on the hidden set.
6. **Using all four camera views: −0.014 with top/bottom only, −0.007 with horizontal only.** On the public set top/bottom only came out slightly ahead (+0.004).
7. **Quantizing to 64 atoms rather than realizing the dense 512-normal measure: −0.009 without quantization** (public +0.002). This is near the noise level, but it agrees with the 128- and 256-facet results.
8. **Within noise (|Δ| ≤ 0.005)**:
   - Moment penalty (+0.003 without it) and moment + OT together (−0.004).
   - Spheroid reference (−0.005 with a sphere).
   - Scattering law (pure Lambert −0.001, pure LS −0.001, 1:1 +0.003).
   - The clr/log-space loss.
   - L-BFGS polish (−0.002), number of starts, 1000 Adam steps (−0.006, mostly models 4 and 7), cell-mass areas, quantization seed.

**No ablation improves the hidden score beyond noise** (the best is +0.004). The submitted configuration is at the optimum of every axis we varied, out of sample too.

## Public vs hidden: which findings held

- **Held up**:
  - Cylinder-radius rescale (−0.080 → −0.155, stronger).
  - 7 facets is bad (−0.112 → −0.123).
  - λ_W = 1 is too strong (−0.043 → −0.032).
  - Removing the OT prior hurts (−0.049 → −0.015, weaker).
  - Sobolev 1e-4 is worse than OT (−0.037 → −0.015).
  - Removing all calibration hurts (−0.024 → −0.024).
  - Neutral pieces stayed neutral: cell-mass areas, clr loss, starts, seeds, pure Lambert.
- **Vanished** (big on public, noise on hidden). These public effects came almost entirely from public model 2 and did not generalize:
  - No moment penalty: −0.060 → +0.003.
  - No priors at all: −0.151 → −0.004.
  - Sphere reference: −0.092 → −0.005.
  - Pure Lommel-Seeliger: −0.045 → −0.001.
  - Horizontal cameras only: −0.027 → −0.007.
  - No L-BFGS: −0.019 → −0.002.
  - 16 facets: −0.030 → +0.002.
  - λ_W = 0.003: −0.023 → −0.004.
- **New on hidden** (flat on public, they matter here):
  - The contrast gain (−0.003 → −0.022).
  - Harmonic degree 8/10 (−0.001 → −0.013/−0.014).
  - Top/bottom cameras only (+0.004 → −0.014).
  - No quantization (+0.002 → −0.009).
  - The L2 prior instead of OT (0.000 → −0.015).
- **Reversed sign** (small effects): 128/256 facets (+0.002/+0.003 → −0.006/−0.010), clr-only loss (+0.007 → +0.004, still slightly positive but within noise), 1000 Adam steps (+0.005 → −0.006).

## Model 10 (two bodies, not in the official mean)

The baseline scores 1.096. A convex single-body reconstruction cannot represent two components, so the scores swing more with the config here:
- Best: top/bottom cameras only (1.142) and angles 0/90/270 only (1.140).
- Worst: 7 facets (0.960).

None of this affects the official ranking.

## Full ranked list (Δ on the 4-9 mean)

| Rank | Group | Ablation | Δ total | ± SE over models | Models up/down | Largest per-model Δ | Official-style |
|---|---|---|---|---|---|---|---|
| 1 | Code | No final rescale to cylinder radius R | -0.155 | 0.075 | 1↑ 5↓ | M6 -0.481 | 3.004 |
| 2 | 10 Facets | 7 facets | -0.123 | 0.058 | 1↑ 5↓ | M4 -0.346 | 2.795 |
| 3 | 1 OT prior | lambda_W=1 | -0.032 | 0.008 | 1↑ 5↓ | M6 -0.055 | 2.196 |
| 4 | 8 Calibration | No calibration (no shifts, gain 1) | -0.024 | 0.013 | 1↑ 5↓ | M7 -0.084 | 2.161 |
| 5 | 8 Calibration | Phase shifts only (gain 1) | -0.022 | 0.010 | 0↑ 5↓ | M7 -0.061 | 2.156 |
| 6 | 4 Regularizer swap | OT -> Sobolev 1e-4 (code default) | -0.015 | 0.020 | 1↑ 5↓ | M8 -0.073 | 2.158 |
| 7 | Code | OT prior -> L2 density prior, W=3e-3 | -0.015 | 0.011 | 2↑ 4↓ | M4 -0.061 | 2.089 |
| 8 | 1 OT prior | No Sinkhorn prior (lambda_W=0) | -0.015 | 0.019 | 1↑ 5↓ | M9 +0.071 | 2.151 |
| 9 | 6 Resolution | Harmonic degree 10 | -0.014 | 0.010 | 2↑ 4↓ | M7 -0.053 | 2.110 |
| 10 | 9 Views | Top and bottom cameras only | -0.014 | 0.010 | 1↑ 5↓ | M7 -0.049 | 2.115 |
| 11 | 6 Resolution | Harmonic degree 8 | -0.013 | 0.004 | 1↑ 5↓ | M9 -0.024 | 2.118 |
| 12 | 1 OT prior | lambda_W=0.3 | -0.011 | 0.007 | 2↑ 4↓ | M9 -0.035 | 2.047 |
| 13 | 1 OT prior | lambda_W=0.1 | -0.010 | 0.007 | 1↑ 5↓ | M4 -0.028 | 2.066 |
| 14 | 4 Regularizer swap | OT -> log-density penalty 1e-2 | -0.010 | 0.007 | 1↑ 5↓ | M9 -0.035 | 2.079 |
| 15 | 10 Facets | 256 facets | -0.010 | 0.006 | 1↑ 4↓ | M7 -0.031 | 2.065 |
| 16 | Code | No OT quantization (dense 512-normal measure) | -0.009 | 0.007 | 2↑ 4↓ | M7 -0.032 | 2.036 |
| 17 | 6 Resolution | Harmonic degree 4 | -0.008 | 0.015 | 1↑ 5↓ | M7 +0.063 | 2.080 |
| 18 | 9 Views | Horizontal cameras only | -0.007 | 0.008 | 3↑ 3↓ | M5 -0.038 | 2.069 |
| 19 | 11 Optimizer | 1000 Adam steps | -0.006 | 0.003 | 0↑ 3↓ | M4 -0.020 | 2.054 |
| 20 | 10 Facets | 128 facets | -0.006 | 0.005 | 2↑ 4↓ | M7 -0.024 | 2.032 |
| 21 | 6 Resolution | Normal grid n_rows=12 | -0.005 | 0.007 | 3↑ 2↓ | M7 -0.035 | 2.031 |
| 22 | 3 Reference shape | Reference = unit sphere (gamma=0) | -0.005 | 0.013 | 4↑ 2↓ | M4 -0.067 | 2.041 |
| 23 | 1 OT prior | lambda_W=0.003 | -0.004 | 0.015 | 1↑ 5↓ | M9 +0.069 | 2.094 |
| 24 | 2 Moment penalty | No OT and no moment penalty | -0.004 | 0.018 | 2↑ 4↓ | M8 -0.058 | 2.086 |
| 25 | 1 OT prior | lambda_W=0.01 | -0.002 | 0.009 | 2↑ 4↓ | M9 +0.038 | 2.045 |
| 26 | 11 Optimizer | Different optimizer seed (+2000) | -0.002 | 0.001 | 0↑ 2↓ | M6 -0.008 | 2.014 |
| 27 | 11 Optimizer | No L-BFGS polish | -0.002 | 0.002 | 1↑ 4↓ | M7 -0.008 | 2.025 |
| 28 | 9 Views | Angles 0, 90, 270 only | -0.002 | 0.006 | 1↑ 5↓ | M7 +0.026 | 1.998 |
| 29 | 7 Scattering | Pure Lommel-Seeliger | -0.001 | 0.007 | 2↑ 3↓ | M4 -0.029 | 2.051 |
| 30 | 8 Calibration | Gain only (no phase shifts) | -0.001 | 0.006 | 3↑ 3↓ | M7 -0.030 | 2.003 |
| 31 | 11 Optimizer | Different optimizer seed (+1000) | -0.001 | 0.001 | 0↑ 1↓ | M6 -0.004 | 2.009 |
| 32 | 11 Optimizer | 1 start (spheroid only) | -0.001 | 0.001 | 0↑ 1↓ | M6 -0.004 | 2.009 |
| 33 | 7 Scattering | Pure Lambert | -0.001 | 0.000 | 0↑ 3↓ | M6 -0.002 | 2.001 |
| 34 | 11 Optimizer | Different quantization seed | +0.000 | 0.000 | 0↑ 0↓ | M4 +0.000 | 2.000 |
| 35 | 5 Log-space loss | Add clr curve loss 0.05 (code default) | +0.000 | 0.001 | 2↑ 2↓ | M9 +0.002 | 2.004 |
| 36 | Code | Facet area = cell mass (+ closure fix) | +0.000 | 0.000 | 1↑ 0↓ | M4 +0.001 | 1.999 |
| 37 | 4 Regularizer swap | OT -> log-density penalty 1e-4 (code default) | +0.002 | 0.008 | 2↑ 4↓ | M9 +0.034 | 2.020 |
| 38 | 10 Facets | 16 facets | +0.002 | 0.014 | 3↑ 2↓ | M4 -0.055 | 2.020 |
| 39 | 7 Scattering | Lambert 1 + LS 1 | +0.003 | 0.004 | 4↑ 1↓ | M9 +0.016 | 1.984 |
| 40 | 2 Moment penalty | No moment penalty | +0.003 | 0.009 | 2↑ 3↓ | M7 +0.043 | 1.990 |
| 41 | 4 Regularizer swap | OT -> Sobolev 1e-2 | +0.004 | 0.008 | 2↑ 4↓ | M9 +0.035 | 2.003 |
| 42 | 5 Log-space loss | clr curve loss only (raw=0, clr=1) | +0.004 | 0.004 | 3↑ 2↓ | M7 +0.015 | 1.966 |
| 43 | 10 Facets | 32 facets | +0.004 | 0.009 | 4↑ 2↓ | M4 -0.033 | 2.003 |

## Full public vs hidden table

| Group | Ablation | Δ public (M1-3) | Δ hidden top-view (M4-9) | Δ hidden side-view (M4-9) |
|---|---|---|---|---|
| 1 OT prior | No Sinkhorn prior (lambda_W=0) | -0.049 | -0.013 | -0.015 |
| 1 OT prior | lambda_W=0.003 | -0.023 | -0.002 | -0.004 |
| 1 OT prior | lambda_W=0.01 | -0.013 | -0.002 | -0.002 |
| 1 OT prior | lambda_W=0.1 | -0.015 | -0.011 | -0.010 |
| 1 OT prior | lambda_W=0.3 | -0.012 | -0.011 | -0.011 |
| 1 OT prior | lambda_W=1 | -0.043 | -0.033 | -0.032 |
| 2 Moment penalty | No moment penalty | -0.060 | +0.002 | +0.003 |
| 2 Moment penalty | No OT and no moment penalty | -0.151 | -0.002 | -0.004 |
| 3 Reference shape | Reference = unit sphere (gamma=0) | -0.092 | -0.006 | -0.005 |
| 4 Regularizer swap | OT -> log-density penalty 1e-4 (code default) | -0.012 | +0.002 | +0.002 |
| 4 Regularizer swap | OT -> log-density penalty 1e-2 | -0.015 | -0.013 | -0.010 |
| 4 Regularizer swap | OT -> Sobolev 1e-4 (code default) | -0.037 | -0.014 | -0.015 |
| 4 Regularizer swap | OT -> Sobolev 1e-2 | +0.001 | +0.002 | +0.004 |
| 5 Log-space loss | Add clr curve loss 0.05 (code default) | -0.002 | +0.000 | +0.000 |
| 5 Log-space loss | clr curve loss only (raw=0, clr=1) | +0.007 | +0.002 | +0.004 |
| 6 Resolution | Harmonic degree 4 | +0.001 | -0.008 | -0.008 |
| 6 Resolution | Harmonic degree 8 | -0.001 | -0.014 | -0.013 |
| 6 Resolution | Harmonic degree 10 | -0.001 | -0.013 | -0.014 |
| 6 Resolution | Normal grid n_rows=12 | -0.001 | -0.006 | -0.005 |
| 7 Scattering | Pure Lambert | -0.007 | -0.001 | -0.001 |
| 7 Scattering | Pure Lommel-Seeliger | -0.045 | -0.000 | -0.001 |
| 7 Scattering | Lambert 1 + LS 1 | -0.015 | +0.002 | +0.003 |
| 8 Calibration | No calibration (no shifts, gain 1) | -0.024 | -0.025 | -0.024 |
| 8 Calibration | Phase shifts only (gain 1) | -0.003 | -0.022 | -0.022 |
| 8 Calibration | Gain only (no phase shifts) | -0.002 | -0.002 | -0.001 |
| 9 Views | Horizontal cameras only | -0.027 | -0.006 | -0.007 |
| 9 Views | Top and bottom cameras only | +0.004 | -0.014 | -0.014 |
| 9 Views | Angles 0, 90, 270 only | -0.004 | -0.003 | -0.002 |
| 10 Facets | 7 facets | -0.112 | -0.119 | -0.123 |
| 10 Facets | 16 facets | -0.030 | +0.003 | +0.002 |
| 10 Facets | 32 facets | -0.009 | +0.003 | +0.004 |
| 10 Facets | 128 facets | +0.002 | -0.007 | -0.006 |
| 10 Facets | 256 facets | +0.003 | -0.012 | -0.010 |
| 11 Optimizer | 1 start (spheroid only) | +0.000 | -0.001 | -0.001 |
| 11 Optimizer | No L-BFGS polish | -0.019 | -0.003 | -0.002 |
| 11 Optimizer | 1000 Adam steps | +0.005 | -0.007 | -0.006 |
| 11 Optimizer | Different optimizer seed (+1000) | +0.000 | -0.001 | -0.001 |
| 11 Optimizer | Different optimizer seed (+2000) | +0.000 | -0.003 | -0.002 |
| 11 Optimizer | Different quantization seed | +0.000 | +0.000 | +0.000 |
| Code | No final rescale to cylinder radius R | -0.080 | -0.156 | -0.155 |
| Code | Facet area = cell mass (+ closure fix) | +0.000 | +0.000 | +0.000 |
| Code | No OT quantization (dense 512-normal measure) | +0.002 | -0.012 | -0.009 |
| Code | OT prior -> L2 density prior, W=3e-3 | -0.000 | -0.016 | -0.015 |

The public column uses voxel Dice + top projection on models 1-3, the RESULTS.md metric. The "hidden top-view" column uses the same metric on models 4-9, so it is apples to apples; the side-view column is the headline metric.
