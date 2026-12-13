#!/usr/bin/env python3
"""Score a run directory against public targets.

Voxel: the organizers' released Python metric (unchanged, checksum verified).
Projection: a Python port of twoDmetric.m (no MATLAB on this machine).
  poly2mask -> pixel-centre-in-triangle rasterization (skimage polygon2mask)
  imfill holes + largest component -> scipy.ndimage
  bwboundaries -> OpenCV border following (pixel-centre boundary chain)
Usage: score.py RUN_DIR [RUN_DIR ...]  (writes RUN_DIR/scores.json)
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage
from skimage.draw import polygon2mask

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "evaluation"))
import evaluate_public as ep  # noqa: E402
from hac_forward import stl  # noqa: E402

DEV_DATA = Path(os.environ.get("HAC_RELEASE_DIR", Path.home() / "Projects/helsinki-asteroid-challenge-dev/outputs/data_refresh/20260907/data"))
EVAL_DIR = DEV_DATA / "Evaluation_measures"
TARGET_DIR = REPO / "runs/ablations/targets"
PITCH = 0.05


def targets() -> dict[int, Path]:
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for m in (1, 2, 3):
        path = TARGET_DIR / f"asteroid{m}_normalized.stl"
        if not path.exists():
            raw = DEV_DATA / f"AsteroidModel0{m}_shape_public/asteroid{m}.stl"
            ep.normalize_target(raw, path, m)
        out[m] = path
    return out


def _mask_single(tri: np.ndarray, size: int) -> np.ndarray:
    """poly2mask of one triangle (no hole filling), as used inside _mask."""
    return _mask(tri[None], size, post=False)


def _mask(tri_xy: np.ndarray, size: int, post: bool = True) -> np.ndarray:
    bw = np.zeros((size, size), dtype=bool)
    for tri in tri_xy:
        # MATLAB (x=col, y=row), 1-based -> skimage (row, col), 0-based
        poly = np.stack([tri[:, 1] - 1, tri[:, 0] - 1], axis=1)
        lo = np.floor(poly.min(0)).astype(int)
        hi = np.ceil(poly.max(0)).astype(int) + 1
        lo = np.clip(lo, 0, size)
        hi = np.clip(hi, 0, size)
        if (hi - lo).min() <= 0:
            continue
        sub = polygon2mask(tuple(hi - lo), poly - lo)
        bw[lo[0]:hi[0], lo[1]:hi[1]] |= sub
    if not post:
        return bw
    bw = ndimage.binary_fill_holes(bw)
    lab, n = ndimage.label(bw, structure=np.ones((3, 3)))
    if n > 1:
        sizes = ndimage.sum(bw, lab, range(1, n + 1))
        bw = lab == (1 + int(np.argmax(sizes)))
    return bw


def _boundary(bw: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(bw.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(contours, key=len)[:, 0, :].astype(float) + 1  # (x, y), 1-based
    return np.vstack([c, c[:1]])


def _resample(curve: np.ndarray, n: int) -> np.ndarray:
    d = np.sqrt((np.diff(curve, axis=0) ** 2).sum(1))
    s = np.concatenate([[0], np.cumsum(d)])
    s_new = np.linspace(0, s[-1], n)
    return np.stack([np.interp(s_new, s, curve[:, 0]), np.interp(s_new, s, curve[:, 1])], 1)


def two_d_metric(target: Path, candidate: Path, theta: float = 0.0) -> float:
    img, n = 500, 1000
    t = np.deg2rad(theta)
    rz = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])

    def load(path):
        tris = stl.load_stl_triangles(path)
        verts, inv = np.unique(tris.reshape(-1, 3), axis=0, return_inverse=True)
        verts = verts - verts.mean(0)  # stlread merges duplicate vertices
        return (rz @ verts.T).T[:, :2][inv.reshape(-1, 3)]

    gt, rec = load(target), load(candidate)
    pts = gt.reshape(-1, 2)
    xmin, ymin = pts.min(0)
    xmax, ymax = pts.max(0)
    diag = np.hypot(xmax - xmin, ymax - ymin)
    margin = 0.05 * diag
    xmin, xmax, ymin, ymax = xmin - margin, xmax + margin, ymin - margin, ymax + margin
    rng = max(xmax - xmin, ymax - ymin)

    def to_px(p):
        return np.stack([(p[..., 0] - xmin) / rng * (img - 1) + 1, (p[..., 1] - ymin) / rng * (img - 1) + 1], -1)

    gt_new = _resample(_boundary(_mask(to_px(gt), img)), n)
    rec_new = _resample(_boundary(_mask(to_px(rec), img)), n)
    diag_px = diag / rng * (img - 1)
    d = np.sqrt(((rec_new[:, None, :] - gt_new[None, :, :]) ** 2).sum(-1))
    rms = np.sqrt(np.mean(np.concatenate([d.min(1) ** 2, d.min(0) ** 2])))
    return float(max(0.0, 1 - rms / diag_px))


def score_run(run_dir: Path) -> dict:
    voxel_module = ep.load_voxel_evaluator(EVAL_DIR)
    result = {"run_dir": str(run_dir), "pitch": PITCH, "theta": 0, "models": {}}
    for m, target in targets().items():
        cand = run_dir / f"model{m:02d}" / "submission_shape.stl"
        if not cand.exists():
            continue
        vox = ep.voxel_scores(voxel_module, target, cand, PITCH)["voxel_score"]
        proj = two_d_metric(target, cand, 0.0)
        result["models"][m] = {"voxel": vox, "projection": proj, "total": vox + proj}
    ms = result["models"].values()
    if ms:
        result["mean"] = {k: float(np.mean([v[k] for v in ms])) for k in ("voxel", "projection", "total")}
    (run_dir / "scores.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        print(json.dumps(score_run(Path(arg)), indent=2))
