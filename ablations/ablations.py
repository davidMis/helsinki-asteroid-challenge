#!/usr/bin/env python3
"""Config-only ablations of configs/submission.json.

Writes <out>/<name>/{config.json,run/,log.txt,run/scores.json}.
Usage: ablations.py [--jobs N] [--models 1,2,3] [--out runs/ablations] [--no-score] [names...]
Hidden models: ablations.py --models 4,5,6,7,8,9,10 --out runs/ablations_hidden --no-score,
then score with score_hidden.py.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BASE = json.loads((REPO / "configs/submission.json").read_text())
OUT = REPO / "runs/ablations"
PY = str(REPO / ".venv/bin/python")

OBJ = "phase1.objective."
SHP = "phase1.shape."
OPT = "phase1.optimizer."
ACQ = "acquisition."

ABLATIONS: dict[str, tuple[str, str, dict]] = {
    "baseline": ("—", "Baseline (submission config)", {}),
    # group, description, overrides
    "lambdaW_0": ("1 OT prior", "No Sinkhorn prior (lambda_W=0)", {OBJ + "surface_wasserstein_weight": 0.0}),
    "lambdaW_0.003": ("1 OT prior", "lambda_W=0.003", {OBJ + "surface_wasserstein_weight": 0.003}),
    "lambdaW_0.01": ("1 OT prior", "lambda_W=0.01", {OBJ + "surface_wasserstein_weight": 0.01}),
    "lambdaW_0.1": ("1 OT prior", "lambda_W=0.1", {OBJ + "surface_wasserstein_weight": 0.1}),
    "lambdaW_0.3": ("1 OT prior", "lambda_W=0.3", {OBJ + "surface_wasserstein_weight": 0.3}),
    "lambdaW_1": ("1 OT prior", "lambda_W=1", {OBJ + "surface_wasserstein_weight": 1.0}),
    "moment_0": ("2 Moment penalty", "No moment penalty", {OBJ + "surface_moment_weight": 0.0}),
    "no_priors": ("2 Moment penalty", "No OT and no moment penalty", {OBJ + "surface_wasserstein_weight": 0.0, OBJ + "surface_moment_weight": 0.0}),
    "ref_sphere": ("3 Reference shape", "Reference = unit sphere (gamma=0)", {SHP + "reference_spheroid_gamma": 0.0}),
    "bhs_1e-4": ("4 Regularizer swap", "OT -> log-density penalty 1e-4 (code default)", {OBJ + "surface_wasserstein_weight": 0.0, OBJ + "surface_bhs_weight": 1e-4}),
    "bhs_1e-2": ("4 Regularizer swap", "OT -> log-density penalty 1e-2", {OBJ + "surface_wasserstein_weight": 0.0, OBJ + "surface_bhs_weight": 1e-2}),
    "sobolev_1e-4": ("4 Regularizer swap", "OT -> Sobolev 1e-4 (code default)", {OBJ + "surface_wasserstein_weight": 0.0, OBJ + "sobolev_weight": 1e-4}),
    "sobolev_1e-2": ("4 Regularizer swap", "OT -> Sobolev 1e-2", {OBJ + "surface_wasserstein_weight": 0.0, OBJ + "sobolev_weight": 1e-2}),
    "logloss_add": ("5 Log-space loss", "Add clr curve loss 0.05 (code default)", {OBJ + "lightcurve_bhs_weight": 0.05}),
    "logloss_only": ("5 Log-space loss", "clr curve loss only (raw=0, clr=1)", {OBJ + "raw_weight": 0.0, OBJ + "lightcurve_bhs_weight": 1.0}),
    "lmax_4": ("6 Resolution", "Harmonic degree 4", {SHP + "l_max": 4, SHP + "m_max": 4}),
    "lmax_8": ("6 Resolution", "Harmonic degree 8", {SHP + "l_max": 8, SHP + "m_max": 8}),
    "lmax_10": ("6 Resolution", "Harmonic degree 10", {SHP + "l_max": 10, SHP + "m_max": 10}),
    "grid_12": ("6 Resolution", "Normal grid n_rows=12", {SHP + "n_rows": 12}),
    "pure_lambert": ("7 Scattering", "Pure Lambert", {SHP + "lommel_seeliger_coefficient": 0.0}),
    "pure_ls": ("7 Scattering", "Pure Lommel-Seeliger", {SHP + "lambert_coefficient": 0.0}),
    "lambert_ls_1_1": ("7 Scattering", "Lambert 1 + LS 1", {SHP + "lambert_coefficient": 1.0}),
    "calib_none": ("8 Calibration", "No calibration (no shifts, gain 1)", {ACQ + "calibration_mode": "none"}),
    "calib_no_gain": ("8 Calibration", "Phase shifts only (gain 1)", {ACQ + "baseline.contrast_gain": 1.0}),
    "calib_no_shifts": ("8 Calibration", "Gain only (no phase shifts)", {ACQ + "baseline.angle_phase_shifts_degrees": {}}),
    "views_horizontal": ("9 Views", "Horizontal cameras only", {ACQ + "view_labels": ["horizontal_1", "horizontal_2"]}),
    "views_topbottom": ("9 Views", "Top and bottom cameras only", {ACQ + "view_labels": ["top", "bottom"]}),
    "angles_0_90_270": ("9 Views", "Angles 0, 90, 270 only", {ACQ + "angles_degrees": [0, 90, 270]}),
    "facets_7": ("10 Facets", "7 facets", {"quantization.requested_facets": 7}),
    "facets_16": ("10 Facets", "16 facets", {"quantization.requested_facets": 16}),
    "facets_32": ("10 Facets", "32 facets", {"quantization.requested_facets": 32}),
    "facets_128": ("10 Facets", "128 facets", {"quantization.requested_facets": 128}),
    "facets_256": ("10 Facets", "256 facets", {"quantization.requested_facets": 256}),
    "starts_1": ("11 Optimizer", "1 start (spheroid only)", {OPT + "starts": 1}),
    "no_lbfgs": ("11 Optimizer", "No L-BFGS polish", {OPT + "lbfgs_iterations": 0}),
    "adam_1000": ("11 Optimizer", "1000 Adam steps", {OPT + "steps": 1000}),
    "seed_a": ("11 Optimizer", "Different optimizer seed (+1000)", {OPT + "seed": 20260820 + 1000}),
    "seed_b": ("11 Optimizer", "Different optimizer seed (+2000)", {OPT + "seed": 20260820 + 2000}),
    "seed_qa": ("11 Optimizer", "Different quantization seed", {"quantization.config.seed": 112459118 + 1}),
}


def make_config(overrides: dict) -> dict:
    cfg = copy.deepcopy(BASE)
    for path, value in overrides.items():
        node = cfg
        keys = path.split(".")
        for k in keys[:-1]:
            node = node[k]
        if keys[-1] not in node:
            raise KeyError(path)
        node[keys[-1]] = value
    return cfg


MODELS = "1,2,3"
SCORE = True


def run(name: str) -> str:
    _, _, overrides = ABLATIONS[name]
    d = OUT / name
    if (d / "run/scores.json").exists() or (d / "done").exists():
        return f"{name}: cached"
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps(make_config(overrides), indent=2))
    env = dict(os.environ)
    with open(d / "log.txt", "w") as log:
        rc = subprocess.call(
            [PY, "-m", "hac_forward.reconstruct", "--data-dir", str(REPO / "data"), "--models", MODELS,
             "--config", str(d / "config.json"), "--output-dir", str(d / "run")],
            cwd=REPO, stdout=log, stderr=subprocess.STDOUT, env=env,
        )
    if rc != 0 and not (d / "run").exists():
        return f"{name}: FAILED rc={rc}"
    (d / "done").write_text(str(rc))
    if not SCORE:
        return f"{name}: rc={rc}"
    with open(d / "score_log.txt", "w") as log:
        subprocess.call([PY, str(REPO / "ablations/score.py"), str(d / "run")], cwd=REPO,
                        stdout=log, stderr=subprocess.STDOUT)
    return f"{name}: rc={rc}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--models", default="1,2,3")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--no-score", action="store_true")
    ap.add_argument("names", nargs="*")
    a = ap.parse_args()
    MODELS, OUT, SCORE = a.models, a.out.resolve(), not a.no_score
    names = a.names or [n for n in ABLATIONS if n != "baseline"]
    for n in names:
        make_config(ABLATIONS[n][2])  # validate paths up front
    with ThreadPoolExecutor(a.jobs) as ex:
        for msg in ex.map(run, names):
            print(msg, flush=True)
