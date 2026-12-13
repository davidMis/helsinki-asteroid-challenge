#!/usr/bin/env python3
"""Code-change ablations applied by patching at runtime (repo source untouched).

  no_rescale : skip the final anisotropic x/y scaling to the released cylinder
               radius (z is still normalized to [-1, 1]).
  no_quantization : skip the OT reduction; realize all dense grid normals/areas directly.
  l2_prior=W : same spheroid reference, OT penalty replaced by weight W times an L2
               distance between area densities.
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
CONFIG = REPO / "configs/submission.json"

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
elif variant == "no_quantization":
    orig_q = R.semidiscrete_ot_quantize

    def quantize(masses, normals, count, config):
        q = orig_q(masses, normals, count, config=config)  # run only to keep diagnostics valid
        m = np.asarray(masses, dtype=float)
        m = m / m.sum()
        n = np.asarray(normals, dtype=float)
        # Same normalized mass floor the pipeline applies after quantization (1e-8):
        # drop numerically-empty grid normals, then restore exact closure by least squares.
        floor = config.normalized_output_mass_floor
        keep = m >= floor
        dropped = float(m[~keep].sum())
        m, n = m[keep], n[keep]
        lam = np.linalg.solve(n.T @ n, n.T @ m)
        m2 = m - n @ lam
        if np.any(m2 <= 0):
            raise RuntimeError("closure fix produced non-positive area")
        change = float(np.abs(m2 - m).sum())
        m = m2 / m2.sum()
        LOG.append({"facets": int(len(m)), "dropped_mass": dropped, "closure_fix_l1": change,
                    "closure_after": float(np.linalg.norm(m @ n)),
                    "min_mass": float(m.min()), "max_mass": float(m.max())})
        return dataclasses.replace(q, masses=m, normals=n, assignments=np.arange(len(m)),
                                   cluster_source_masses=m)

    R.semidiscrete_ot_quantize = quantize
elif variant.startswith("l2_prior="):
    # Same spheroid reference, but the Sinkhorn/OT penalty is replaced by a squared L2
    # distance between area densities on the sphere: 0.5 * sum_i q_i ((p_i - r_i) / q_i)^2,
    # q = grid quadrature masses. The weight goes in surface_wasserstein_weight.
    import jax.numpy as jnp
    from hac_forward import gaussian_bhs_inversion as G
    from hac_forward.bhs_phase1 import quadrature_masses

    weight = float(variant.split("=", 1)[1])

    def l2_energy(masses, config, **_):
        values = jnp.asarray(masses)
        ref = jnp.asarray(G.surface_reference_masses(config), dtype=values.dtype)
        q = jnp.asarray(quadrature_masses(config), dtype=values.dtype)
        return 0.5 * jnp.sum((values - ref) ** 2 / q)

    G.surface_wasserstein2_energy_jax = l2_energy
    cfg = json.loads(CONFIG.read_text())
    cfg["phase1"]["objective"]["surface_wasserstein_weight"] = weight
    out.parent.mkdir(parents=True, exist_ok=True)
    CONFIG = out.parent / f"config_{out.name}.json"
    CONFIG.write_text(json.dumps(cfg, indent=2))
    LOG.append({"l2_weight": weight})
else:
    raise SystemExit(f"unknown variant {variant}")

rc = R.main(["--data-dir", str(REPO / "data"), "--models", models,
             "--config", str(CONFIG), "--output-dir", str(out)])
(out / "ablation_patch_log.json").write_text(json.dumps({"variant": variant, "log": LOG}, indent=2))
sys.exit(rc)
