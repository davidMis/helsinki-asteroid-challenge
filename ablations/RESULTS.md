# Ablation results: public models 1-3 (config-only changes)

Score = voxel Dice (official Python, pitch 0.05) + XY projection score (Python port of twoDmetric.m, theta 0). Max 2. Each row changes one thing in configs/submission.json. All 39 runs completed. In-sample: these 3 models were also used to tune the submission.

| Group | Ablation | M1 | M2 | M3 | Mean voxel | Mean proj | Mean total | Δ vs baseline |
|---|---|---|---|---|---|---|---|---|
| — | **Baseline (submission config)** | 1.954 | 1.862 | 1.678 | 0.861 | 0.970 | **1.831** | — |
| 1 OT prior | No Sinkhorn prior (lambda_W=0) | 1.812 | 1.837 | 1.697 | 0.815 | 0.967 | 1.782 | -0.049 |
| 1 OT prior | lambda_W=0.003 | 1.899 | 1.852 | 1.673 | 0.850 | 0.958 | 1.808 | -0.023 |
| 1 OT prior | lambda_W=0.01 | 1.943 | 1.842 | 1.670 | 0.854 | 0.964 | 1.818 | -0.013 |
| 1 OT prior | lambda_W=0.1 | 1.951 | 1.843 | 1.654 | 0.849 | 0.967 | 1.816 | -0.015 |
| 1 OT prior | lambda_W=0.3 | 1.953 | 1.863 | 1.641 | 0.850 | 0.969 | 1.819 | -0.012 |
| 1 OT prior | lambda_W=1 | 1.941 | 1.806 | 1.617 | 0.820 | 0.968 | 1.788 | -0.043 |
| 2 Moment penalty | No moment penalty | 1.943 | 1.686 | 1.683 | 0.799 | 0.972 | 1.770 | -0.060 |
| 2 Moment penalty | No OT and no moment penalty | 1.805 | 1.520 | 1.715 | 0.711 | 0.969 | 1.680 | -0.151 |
| 3 Reference shape | Reference = unit sphere (gamma=0) | 1.953 | 1.581 | 1.681 | 0.771 | 0.967 | 1.738 | -0.092 |
| 4 Regularizer swap | OT -> log-density penalty 1e-4 (code default) | 1.900 | 1.866 | 1.692 | 0.854 | 0.965 | 1.819 | -0.012 |
| 4 Regularizer swap | OT -> log-density penalty 1e-2 | 1.950 | 1.855 | 1.641 | 0.850 | 0.966 | 1.815 | -0.015 |
| 4 Regularizer swap | OT -> Sobolev 1e-4 (code default) | 1.823 | 1.856 | 1.702 | 0.832 | 0.962 | 1.793 | -0.037 |
| 4 Regularizer swap | OT -> Sobolev 1e-2 | 1.930 | 1.872 | 1.694 | 0.863 | 0.968 | 1.832 | +0.001 |
| 5 Log-space loss | Add clr curve loss 0.05 (code default) | 1.945 | 1.862 | 1.679 | 0.866 | 0.963 | 1.829 | -0.002 |
| 5 Log-space loss | clr curve loss only (raw=0, clr=1) | 1.955 | 1.877 | 1.682 | 0.864 | 0.974 | 1.838 | +0.007 |
| 6 Resolution | Harmonic degree 4 | 1.956 | 1.884 | 1.656 | 0.858 | 0.974 | 1.832 | +0.001 |
| 6 Resolution | Harmonic degree 8 | 1.931 | 1.880 | 1.680 | 0.860 | 0.971 | 1.830 | -0.001 |
| 6 Resolution | Harmonic degree 10 | 1.942 | 1.879 | 1.669 | 0.862 | 0.968 | 1.830 | -0.001 |
| 6 Resolution | Normal grid n_rows=12 | 1.946 | 1.864 | 1.681 | 0.862 | 0.968 | 1.830 | -0.001 |
| 7 Scattering | Pure Lambert | 1.954 | 1.841 | 1.675 | 0.858 | 0.966 | 1.823 | -0.007 |
| 7 Scattering | Pure Lommel-Seeliger | 1.938 | 1.752 | 1.669 | 0.822 | 0.964 | 1.786 | -0.045 |
| 7 Scattering | Lambert 1 + LS 1 | 1.954 | 1.815 | 1.679 | 0.843 | 0.973 | 1.816 | -0.015 |
| 8 Calibration | No calibration (no shifts, gain 1) | 1.945 | 1.827 | 1.648 | 0.837 | 0.970 | 1.807 | -0.024 |
| 8 Calibration | Phase shifts only (gain 1) | 1.954 | 1.866 | 1.663 | 0.860 | 0.968 | 1.828 | -0.003 |
| 8 Calibration | Gain only (no phase shifts) | 1.950 | 1.866 | 1.670 | 0.860 | 0.969 | 1.829 | -0.002 |
| 9 Views | Horizontal cameras only | 1.932 | 1.808 | 1.673 | 0.836 | 0.969 | 1.804 | -0.027 |
| 9 Views | Top and bottom cameras only | 1.947 | 1.884 | 1.675 | 0.861 | 0.974 | 1.835 | +0.004 |
| 9 Views | Angles 0, 90, 270 only | 1.962 | 1.839 | 1.681 | 0.853 | 0.975 | 1.827 | -0.004 |
| 10 Facets | 7 facets | 1.588 | 1.859 | 1.709 | 0.770 | 0.948 | 1.719 | -0.112 |
| 10 Facets | 16 facets | 1.836 | 1.874 | 1.692 | 0.834 | 0.966 | 1.800 | -0.030 |
| 10 Facets | 32 facets | 1.892 | 1.867 | 1.709 | 0.849 | 0.973 | 1.822 | -0.009 |
| 10 Facets | 128 facets | 1.970 | 1.862 | 1.666 | 0.861 | 0.971 | 1.833 | +0.002 |
| 10 Facets | 256 facets | 1.980 | 1.862 | 1.661 | 0.862 | 0.972 | 1.834 | +0.003 |
| 11 Optimizer | 1 start (spheroid only) | 1.954 | 1.862 | 1.678 | 0.861 | 0.970 | 1.831 | +0.000 |
| 11 Optimizer | No L-BFGS polish | 1.954 | 1.808 | 1.675 | 0.842 | 0.970 | 1.812 | -0.019 |
| 11 Optimizer | 1000 Adam steps | 1.954 | 1.877 | 1.678 | 0.867 | 0.969 | 1.836 | +0.005 |
| 11 Optimizer | Different optimizer seed (+1000) | 1.954 | 1.862 | 1.678 | 0.861 | 0.970 | 1.831 | +0.000 |
| 11 Optimizer | Different optimizer seed (+2000) | 1.954 | 1.862 | 1.678 | 0.861 | 0.970 | 1.831 | +0.000 |
| 11 Optimizer | Different quantization seed | 1.954 | 1.862 | 1.678 | 0.861 | 0.970 | 1.831 | +0.000 |

## Code-change ablations (applied by runtime patch in ablations/code_ablations.py; repo source untouched)

| Ablation | M1 | M2 | M3 | Mean voxel | Mean proj | Mean total | Δ vs baseline |
|---|---|---|---|---|---|---|---|
| No final rescale to cylinder radius R (z still [-1,1]) | 1.955 | 1.728 | 1.571 | 0.798 | 0.953 | 1.751 | -0.080 |
| Facet area = cell mass (+ least-squares closure fix) instead of resultant length | 1.954 | 1.862 | 1.678 | 0.861 | 0.970 | 1.831 | +0.000 |
| No OT quantization: realize the dense 512-normal measure directly (1e-8 mass floor) | 1.979 | 1.862 | 1.660 | 0.862 | 0.971 | 1.833 | +0.002 |

Without rescaling, the fitted shapes' radii were 1.123 / 1.787 / 1.004 vs released R 1.12 / 1.42 / 0.88.
Without quantization, Models 1 and 3 keep all 512 facets; Model 2's dense measure is already sparse (467 of 512 normals carry < 1e-8 of the area), so the floor leaves the same 45 facets as the submission. Realizing Model 2 with the near-zero facets included fails in the Minkowski solver.
Cell-mass areas leave a closure gap of only 8e-4 / 7e-11 / 5e-4 and need a <0.13% area correction, so the resultant-length trick is about exact closure for the Minkowski solver, not about score.

Website check (2026-12-08): results are out (Rice 1st), but the secret ground-truth STLs are not in the Dropbox release; secret folders hold only lightcurves. Organizers' final side-view measure used 13 directions, not the single XY projection used here.

## L2 prior instead of OT (same spheroid reference, same moment penalty)

`code_ablations.py l2_prior=W` replaces the Sinkhorn term by W * 0.5 * sum_i (p_i - r_i)^2 / q_i
(squared L2 distance between area densities on the sphere; q = grid quadrature weights).
At the baseline solution, the L2 energy is about 30x the OT energy on Models 1 and 3 (170x on Model 2),
so lambda_W = 0.03 corresponds roughly to W = 1e-3. Swept W over half-decades:

| L2 weight W | M1 | M2 | M3 | Mean voxel | Mean proj | Mean total | Δ vs baseline |
|---|---|---|---|---|---|---|---|
| 1e-4 | 1.897 | 1.835 | 1.689 | 0.846 | 0.961 | 1.807 | -0.024 |
| 3e-4 | 1.939 | 1.836 | 1.679 | 0.849 | 0.969 | 1.818 | -0.013 |
| 1e-3 | 1.951 | 1.815 | 1.685 | 0.848 | 0.968 | 1.817 | -0.014 |
| 3e-3 | 1.961 | 1.861 | 1.670 | 0.855 | 0.975 | 1.831 | +0.000 |
| 1e-2 | 1.951 | 1.829 | 1.647 | 0.839 | 0.970 | 1.809 | -0.022 |
| 3e-2 | 1.949 | 1.801 | 1.635 | 0.825 | 0.970 | 1.795 | -0.036 |

For comparison, the OT weight sweep (lambda_W 0.003 to 1) spans 1.788 to 1.831, with the best at the submitted 0.03.
