# Ablation study tooling

Analysis code added after submission (the submitted code is tagged `submitted-version`).
Nothing here changes the reconstruction source in `src/`.

- `score.py RUN_DIR` scores public models 1-3: the organizers' Python voxel metric (unchanged,
  checksum verified) plus a Python port of `twoDmetric.m`, since MATLAB isn't required.
  The released data folder (public STLs + `Evaluation_measures`) is read from `HAC_RELEASE_DIR`.
- `validate_port.py` compares the projection port with saved native MATLAB scores (dev repo).
  It agrees to about 1e-4 on 50 of 54 cases.
- `ablations.py [--jobs N] [names]` runs the 39 config-only variants of `configs/submission.json`
  into `runs/ablations/<name>/` (ignored by git), then scores them.
- `code_ablations.py {no_rescale|cell_mass} OUT_DIR` runs the two variants that need code changes by
  patching functions at runtime.
- `summarize.py` prints the markdown table for the config ablations.
- `RESULTS.md` has the results from 2026-12-07/08 (baseline reproduced at 1.83095).
- Hidden models 4-10 (ground truth released 11.12.2026): put `object4..10.stl` in
  `data/ground_truth_hidden/` (or set `HAC_GT_DIR`), run
  `ablations.py --models 4,5,6,7,8,9,10 --out runs/ablations_hidden --no-score` and the code ablations,
  then `score_hidden.py RUN_DIR...` (voxel + top + 13-direction side-view; `--check-voxel` re-runs the
  official function) and `summarize_hidden.py`. Results in `RESULTS_HIDDEN.md`.

Setup: `pip install '.[evaluation]' scikit-image opencv-python-headless`, and import the data with
`scripts/prepare_data.py`. Models 1-3 take about 3.5 minutes per config.
