#!/usr/bin/env python3
"""Code-change ablations applied by patching at runtime (repo source untouched).

  no_rescale : skip the final anisotropic x/y scaling to the released cylinder
               radius (z is still normalized to [-1, 1]).
  cell_mass  : quantized facet area = mass of its Lloyd cell instead of the
               length of the cell's resultant vector. That measure is not closed,
               so it is projected to the nearest closed measure (least squares,
               a_i = m_i - n_i . lam) and renormalized; the closure gap and the
               size of the correction are logged.

Usage: code_ablations.py VARIANT OUTPUT_DIR [models]
"""
from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

from hac_forward import reconstruct as R
from hac_forward import stl

variant, out = sys.argv[1], Path(sys.argv[2])
models = sys.argv[3] if len(sys.argv) > 3 else "1,2,3"
REPO = Path(__file__).resolve().parents[1]
LOG = []

if variant == "no_rescale":
    orig_norm = R.normalize_submission_frame
    orig_val = R.validate_submission_stl

    def normalize(tris, model_id, match_radius=True):
        return orig_norm(tris, model_id=model_id, match_radius=False)

    def validate(path, cylinder_radius):
        pts = stl.load_stl_triangles(path).reshape(-1, 3)
        actual = float(np.max(np.linalg.norm(pts[:, :2], axis=1)))
        LOG.append({"file": str(path), "released_R": cylinder_radius, "actual_radius": actual})
        return orig_val(path, cylinder_radius=actual)

    R.normalize_submission_frame = normalize
    R.validate_submission_stl = validate

elif variant == "cell_mass":
    orig_q = R.semidiscrete_ot_quantize

    def quantize(masses, normals, count, config):
        q = orig_q(masses, normals, count, config=config)
        m = np.asarray(q.cluster_source_masses, dtype=float)
        m = m / m.sum()
        n = np.asarray(q.normals)
        gap = float(np.linalg.norm(m @ n))
        lam = np.linalg.solve(n.T @ n, n.T @ m)
        a = m - n @ lam
        if np.any(a <= 0):
            raise RuntimeError("closure projection produced non-positive area")
        a = a / a.sum()
        LOG.append({
            "facets": int(len(a)),
            "cell_mass_closure_gap": gap,
            "resultant_vs_cell_mass_rel_l1": float(np.abs(q.masses - m).sum()),
            "projection_rel_l1_change": float(np.abs(a - m).sum()),
            "closure_after": float(np.linalg.norm(a @ n)),
        })
        return dataclasses.replace(q, masses=a)

    R.semidiscrete_ot_quantize = quantize
else:
    raise SystemExit(f"unknown variant {variant}")

rc = R.main(["--data-dir", str(REPO / "data"), "--models", models,
             "--config", str(REPO / "configs/submission.json"), "--output-dir", str(out)])
(out / "ablation_patch_log.json").write_text(json.dumps({"variant": variant, "log": LOG}, indent=2))
sys.exit(rc)
