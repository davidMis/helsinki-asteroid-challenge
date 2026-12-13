#!/usr/bin/env python3
"""Collect runs/ablations/*/run/scores.json into a markdown table."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from ablations import ABLATIONS  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
base = json.loads((REPO / "runs/baseline/scores.json").read_text())
bm = base["mean"]["total"]
rows = []
lines = [
    "| Group | Ablation | M1 | M2 | M3 | Mean voxel | Mean proj | Mean total | Δ vs baseline |",
    "|---|---|---|---|---|---|---|---|---|",
    f"| — | **Baseline (submission config)** | {base['models']['1']['total']:.3f} | {base['models']['2']['total']:.3f} | "
    f"{base['models']['3']['total']:.3f} | {base['mean']['voxel']:.3f} | {base['mean']['projection']:.3f} | **{bm:.3f}** | — |",
]
failed = []
for name, (group, desc, _) in ABLATIONS.items():
    if name == "baseline":
        continue
    p = REPO / "runs/ablations" / name / "run/scores.json"
    s = json.loads(p.read_text()) if p.exists() else None
    if not s or len(s["models"]) < 3:
        got = sorted(s["models"]) if s else []
        failed.append((name, desc, got))
        if not s or not s["models"]:
            lines.append(f"| {group} | {desc} | failed | | | | | | |")
            continue
    m = s["models"]
    cell = lambda k: f"{m[k]['total']:.3f}" if k in m else "fail"
    if len(m) == 3:
        mean = s["mean"]
        d = mean["total"] - bm
        lines.append(f"| {group} | {desc} | {cell('1')} | {cell('2')} | {cell('3')} | {mean['voxel']:.3f} | "
                     f"{mean['projection']:.3f} | {mean['total']:.3f} | {d:+.3f} |")
    else:
        lines.append(f"| {group} | {desc} | {cell('1')} | {cell('2')} | {cell('3')} | | | partial | |")
print("\n".join(lines))
if failed:
    print("\nIncomplete:", failed)
