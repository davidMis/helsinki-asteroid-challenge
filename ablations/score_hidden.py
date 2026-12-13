#!/usr/bin/env python3
"""Score run directories against the released ground truth of hidden models 4-10.

Ground truth: the organizers' "Objects without stem" release of 11.12.2026 (object4..10.stl),
read from HAC_GT_DIR (default data/ground_truth_hidden, git-ignored). Each target is normalized
like the public ones (translate z to [-1, 1], uniform scale, no xy centering).

Voxel measure: the organizers' metrics.py semantics (pitch 0.05, subdivide-voxelize, fill holes,
measure2 = 1 - Dice is the reported loss), but the target's voxelization is cached because the
targets have up to ~10M triangles. `--check-voxel` compares the cache against the unchanged
official function (it agrees exactly on every model we checked; see RESULTS_HIDDEN.md).

Projection measure: the Python port of twoDmetric.m from score.py, generalized to any view
direction. The target boundary per direction is cached and rasterized with a vectorized
pixel-centre-in-triangle test (the targets are too large for a per-triangle loop).
  top      : theta = 0 (XY projection, what RESULTS.md reports for models 1-3)
  side13   : the 13 line directions of the cube (3 axes, 6 face diagonals, 4 body diagonals).
             The organizers say they used "13 directions" but did not publish them; this set is
             our assumption.

Usage: score_hidden.py [--models 4,...,10] [--check-voxel] RUN_DIR [RUN_DIR ...]
Writes RUN_DIR/scores_hidden.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).parent))
import score as S  # noqa: E402  (two_d_metric helpers, official voxel evaluator loader)

REPO = Path(__file__).resolve().parents[1]
GT_DIR = Path(os.environ.get("HAC_GT_DIR", REPO / "data/ground_truth_hidden"))
CACHE = REPO / "runs/ablations_hidden/targets"
PITCH = 0.05
MODELS = (4, 5, 6, 7, 8, 9, 10)


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


SIDE13 = [_unit(d) for d in (
    (1, 0, 0), (0, 1, 0), (0, 0, 1),
    (1, 1, 0), (1, -1, 0), (1, 0, 1), (1, 0, -1), (0, 1, 1), (0, 1, -1),
    (1, 1, 1), (1, 1, -1), (1, -1, 1), (1, -1, -1),
)]


def view_rotation(d: np.ndarray) -> np.ndarray:
    """Rows e1, e2, e3: e3 = view direction, e2 = world z projected (z up in the image)."""
    d = _unit(d)
    if abs(d[2]) > 0.999:
        return np.eye(3)
    e2 = _unit(np.array([0.0, 0.0, 1.0]) - d[2] * d)
    e1 = np.cross(e2, d)
    return np.stack([e1, e2, d])


# ---------------------------------------------------------------- targets

def target_mesh(m: int) -> tuple[np.ndarray, np.ndarray]:
    """Normalized target (vertices, faces), cached as npz."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"object{m}_normalized.npz"
    if path.exists():
        z = np.load(path)
        return z["vertices"], z["faces"]
    import meshio  # same reader as the official metrics.py

    raw = meshio.read(GT_DIR / f"object{m}.stl")
    v = np.asarray(raw.points, float)
    f = np.asarray(raw.cells_dict["triangle"], np.int64)
    lo, hi = v.min(0), v.max(0)
    mid, half = (lo[2] + hi[2]) / 2, (hi[2] - lo[2]) / 2
    v = (v - [0.0, 0.0, mid]) / half
    np.savez(path, vertices=v, faces=f, z_offset=mid, z_half_extent=half)
    return v, f


def _surface_index(vertices, faces) -> np.ndarray:
    """Absolute voxel indices hit by trimesh's voxelize_subdivide (round(v / pitch))."""
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    g = mesh.voxelized(PITCH, method="subdivide")
    origin = np.round(g.transform[:3, 3] / PITCH).astype(int)
    return np.argwhere(g.encoding.dense) + origin


def _fill(surface: np.ndarray) -> np.ndarray:
    """binary_fill_holes of the voxel set inside its bounding box + 1 voxel margin."""
    from scipy import ndimage

    lo = surface.min(0) - 1
    shape = surface.max(0) - lo + 2
    grid = np.zeros(shape, bool)
    s = surface - lo
    grid[s[:, 0], s[:, 1], s[:, 2]] = True
    return np.argwhere(ndimage.binary_fill_holes(grid)) + lo


def target_voxels(m: int) -> np.ndarray:
    path = CACHE / f"object{m}_voxels_p{PITCH}.npy"
    if path.exists():
        return np.load(path)
    v, f = target_mesh(m)
    filled = _fill(_surface_index(v, f))
    np.save(path, filled)
    return filled


def _key(ix: np.ndarray) -> np.ndarray:
    ix = ix.astype(np.int64) + 2**20
    return (ix[:, 0] << 42) | (ix[:, 1] << 21) | ix[:, 2]


def voxel_losses(m: int, cand_v: np.ndarray, cand_f: np.ndarray) -> tuple[float, float]:
    """(measure1, measure2) of metrics.relative_volume_difference_voxelized(target, cand, 0.05)."""
    tv, tf = target_mesh(m)
    lo = np.minimum(tv.min(0), cand_v.min(0))
    hi = np.maximum(tv.max(0), cand_v.max(0))
    ghost = []
    for c in (lo, hi):  # the two pitch-sized "ghost" boxes metrics.py adds to both meshes
        b = trimesh.creation.box(extents=[PITCH] * 3)
        b.apply_translation(c)
        ghost.append(_surface_index(b.vertices, b.faces))
    ghost = np.concatenate(ghost)
    a = np.union1d(_key(target_voxels(m)), _key(ghost))
    b = np.union1d(_key(_fill(np.concatenate([_surface_index(cand_v, cand_f), ghost]))), _key(ghost))
    inter = np.intersect1d(a, b, assume_unique=True).size
    union = a.size + b.size - inter
    return 1 - inter / union, (a.size + b.size - 2 * inter) / (a.size + b.size)


# ---------------------------------------------------------------- projection

def _mask_fast(tri_px: np.ndarray, size: int) -> np.ndarray:
    """Union of triangles (MATLAB pixel coords, x=col, y=row, 1-based) -> mask, then
    imfill holes + largest component, as score._mask but vectorized for huge meshes."""
    from scipy import ndimage

    rc = np.stack([tri_px[..., 1] - 1, tri_px[..., 0] - 1], -1)  # (T, 3, 2) row, col
    bw = np.zeros((size, size), bool)
    lo = np.ceil(rc.min(1)).astype(int)
    hi = np.floor(rc.max(1)).astype(int)
    nr, nc = hi[:, 0] - lo[:, 0] + 1, hi[:, 1] - lo[:, 1] + 1
    ok = (nr > 0) & (nc > 0)
    a, b, c = rc[:, 0], rc[:, 1], rc[:, 2]
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    ok &= np.abs(area) > 1e-12
    big = ok & (nr * nc > 64)
    for t in np.flatnonzero(big):  # few large triangles: exact polygon2mask
        bw |= S._mask_single(tri_px[t], size)
    small = np.flatnonzero(ok & ~big)
    eps = 1e-9
    for dr in range(int(nr[small].max(initial=0))):
        for dc in range(int(nc[small].max(initial=0))):
            s = small[(nr[small] > dr) & (nc[small] > dc)]
            if not s.size:
                continue
            p = lo[s] + [dr, dc]
            pa, pb, pc = a[s], b[s], c[s]
            sg = np.sign(area[s])

            def edge(u, w):
                return ((w[:, 0] - u[:, 0]) * (p[:, 1] - u[:, 1]) - (w[:, 1] - u[:, 1]) * (p[:, 0] - u[:, 0])) * sg

            inside = (edge(pa, pb) >= -eps) & (edge(pb, pc) >= -eps) & (edge(pc, pa) >= -eps)
            q = p[inside]
            q = q[(q[:, 0] >= 0) & (q[:, 0] < size) & (q[:, 1] >= 0) & (q[:, 1] < size)]
            bw[q[:, 0], q[:, 1]] = True
    bw = ndimage.binary_fill_holes(bw)
    lab, n = ndimage.label(bw, structure=np.ones((3, 3)))
    if n > 1:
        sizes = ndimage.sum(bw, lab, range(1, n + 1))
        bw = lab == (1 + int(np.argmax(sizes)))
    return bw


IMG, NPTS = 500, 1000


def _projected(vertices, faces, rot):
    """stlread merges duplicate vertices -> centre on the unique-vertex mean, rotate, take x, y."""
    u = np.unique(vertices, axis=0)
    v = (vertices - u.mean(0)) @ rot.T
    return v[:, :2][faces]


def target_boundary(m: int, name: str, rot: np.ndarray) -> dict:
    path = CACHE / f"object{m}_proj_{name}.npz"
    if path.exists():
        return dict(np.load(path))
    v, f = target_mesh(m)
    gt = _projected(v, f, rot)
    pts = gt.reshape(-1, 2)
    xmin, ymin = pts.min(0)
    xmax, ymax = pts.max(0)
    diag = np.hypot(xmax - xmin, ymax - ymin)
    margin = 0.05 * diag
    xmin, xmax, ymin, ymax = xmin - margin, xmax + margin, ymin - margin, ymax + margin
    rng = max(xmax - xmin, ymax - ymin)
    out = {"xmin": xmin, "ymin": ymin, "rng": rng, "diag_px": diag / rng * (IMG - 1)}
    px = np.stack([(gt[..., 0] - xmin) / rng * (IMG - 1) + 1, (gt[..., 1] - ymin) / rng * (IMG - 1) + 1], -1)
    out["boundary"] = S._resample(S._boundary(_mask_fast(px, IMG)), NPTS)
    np.savez(path, **out)
    return out


def projection_score(m: int, name: str, rot: np.ndarray, cand_v, cand_f) -> float:
    t = target_boundary(m, name, rot)
    rec = _projected(cand_v, cand_f, rot)
    px = np.stack([(rec[..., 0] - t["xmin"]) / t["rng"] * (IMG - 1) + 1,
                   (rec[..., 1] - t["ymin"]) / t["rng"] * (IMG - 1) + 1], -1)
    rec_new = S._resample(S._boundary(S._mask(px, IMG)), NPTS)
    gt_new = t["boundary"]
    d = np.sqrt(((rec_new[:, None, :] - gt_new[None, :, :]) ** 2).sum(-1))
    rms = np.sqrt(np.mean(np.concatenate([d.min(1) ** 2, d.min(0) ** 2])))
    return float(max(0.0, 1 - rms / float(t["diag_px"])))


# ---------------------------------------------------------------- driver

def load_candidate(path: Path):
    tris = trimesh.load(path, force="mesh", process=False)
    return np.asarray(tris.vertices, float), np.asarray(tris.faces, np.int64)


def candidate_path(run_dir: Path, m: int) -> Path:
    for p in (run_dir / f"model{m:02d}" / "submission_shape.stl", run_dir / f"AsteroidModel{m:02d}.stl"):
        if p.exists():
            return p
    return run_dir / f"model{m:02d}" / "submission_shape.stl"


def score_run(run_dir: Path, models=MODELS, check_voxel=False) -> dict:
    result = {"run_dir": str(run_dir), "pitch": PITCH, "models": {}}
    voxel_module = S.ep.load_voxel_evaluator(S.EVAL_DIR) if check_voxel else None
    for m in models:
        cand = candidate_path(run_dir, m)
        if not cand.exists():
            continue
        cv, cf = load_candidate(cand)
        m1, m2 = voxel_losses(m, cv, cf)
        row = {"voxel": 1 - m2, "voxel_iou": 1 - m1}
        if voxel_module is not None:
            t0 = time.time()
            tv, tf = target_mesh(m)
            o1, o2 = voxel_module.relative_volume_difference_voxelized(
                str(cand.resolve()), trimesh.Trimesh(vertices=tv, faces=tf), pitch=PITCH)
            row["official_voxel_check"] = {"measure1": float(o1), "measure2": float(o2),
                                           "abs_diff": abs(float(o2) - m2), "seconds": time.time() - t0}
        row["proj_top"] = projection_score(m, "top", np.eye(3), cv, cf)
        side = [projection_score(m, f"side13_{i:02d}", view_rotation(d), cv, cf) for i, d in enumerate(SIDE13)]
        row["proj_side13_each"] = side
        row["proj_side13"] = float(np.mean(side))
        row["total_side13"] = row["voxel"] + row["proj_side13"]
        row["total_top"] = row["voxel"] + row["proj_top"]
        result["models"][m] = row
    for label, ms in (("mean_4_9", [4, 5, 6, 7, 8, 9]), ("mean_4_10", list(MODELS))):
        rows = [result["models"][m] for m in ms if m in result["models"]]
        if len(rows) == len(ms):
            result[label] = {k: float(np.mean([r[k] for r in rows]))
                             for k in ("voxel", "voxel_iou", "proj_top", "proj_side13", "total_side13", "total_top")}
    (run_dir / "scores_hidden.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(map(str, MODELS)))
    ap.add_argument("--check-voxel", action="store_true")
    ap.add_argument("runs", nargs="+", type=Path)
    a = ap.parse_args()
    ms = tuple(int(x) for x in a.models.split(","))
    for r in a.runs:
        out = score_run(r, ms, a.check_voxel)
        print(r, json.dumps({k: v for k, v in out.items() if k.startswith("mean")}), flush=True)
