#!/usr/bin/env python3
"""Tables for the hidden-model ablations (runs/ablations_hidden/*/run/scores_hidden.json).

Prints markdown: the main table (headline = voxel Dice + 13-direction side-view, mean over models
4-9), the official-style normalized score, a ranked list, and the public-vs-hidden comparison
(the comparison uses voxel + top-view projection on both sets, the metric of RESULTS.md).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from ablations import ABLATIONS  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
HID = REPO / "runs/ablations_hidden"
PUB = REPO / "runs/ablations"
OFFICIAL = [4, 5, 6, 7, 8, 9]

CODE = {
    "code_no_rescale": ("Code", "No final rescale to cylinder radius R", PUB / "no_rescale/run/scores.json"),
    "code_cell_mass": ("Code", "Facet area = cell mass (+ closure fix)", PUB / "cell_mass/run/scores.json"),
    "code_no_quantization": ("Code", "No OT quantization (dense 512-normal measure)", PUB / "no_quantization/run/scores.json"),
    "code_l2_prior_3e-3": ("Code", "OT prior -> L2 density prior, W=3e-3", PUB / "l2_prior/w3e-3/scores.json"),
}


def entries():
    yield "baseline", "—", "**Baseline (submission config)**", PUB.parent / "baseline/scores.json"
    for name, (group, desc, _) in ABLATIONS.items():
        if name != "baseline":
            yield name, group, desc, PUB / name / "run/scores.json"
    for name, (group, desc, pub) in CODE.items():
        yield name, group, desc, pub


def load(name):
    p = HID / name / "run/scores_hidden.json"
    return json.loads(p.read_text()) if p.exists() else None


def stats(s, ms, proj="proj_side13"):
    rows = [s["models"].get(str(m)) for m in ms]
    if any(r is None for r in rows):
        return None
    vox = np.mean([r["voxel"] for r in rows])
    pr = np.mean([r[proj] for r in rows])
    iou_loss = np.mean([1 - r["voxel_iou"] for r in rows])
    side_loss = np.mean([1 - r["proj_side13"] for r in rows])
    return {"voxel": vox, "proj": pr, "total": vox + pr, "iou_loss": iou_loss, "side_loss": side_loss}


def main():
    base = load("baseline")
    b = stats(base, OFFICIAL)
    b_top = stats(base, OFFICIAL, "proj_top")
    b10 = stats(base, OFFICIAL + [10])
    pub_base = json.loads((PUB.parent / "baseline/scores.json").read_text())["mean"]["total"]
    out = []
    out.append("| Group | Ablation | M4 | M5 | M6 | M7 | M8 | M9 | Mean voxel | Mean side-view | **Mean total (4-9)** | Δ vs baseline | Official-style (Rice=2, lower better) | M10 | Mean total (4-10) |")
    out.append("|---|---|" + "---|" * 13)
    ranked, compare, missing = [], [], []
    for name, group, desc, pub_path in entries():
        s = load(name)
        if s is None:
            missing.append(name)
            out.append(f"| {group} | {desc} | not run |" + " |" * 12)
            continue
        st = stats(s, OFFICIAL)
        cells = [f"{s['models'][str(m)]['total_side13']:.3f}" if str(m) in s["models"] else "fail" for m in OFFICIAL]
        m10 = s["models"].get("10")
        m10c = f"{m10['total_side13']:.3f}" if m10 else "fail"
        st10 = stats(s, OFFICIAL + [10])
        if st is None:
            missing.append(name)
            out.append(f"| {group} | {desc} | " + " | ".join(cells) + " | | | partial | | | " + m10c + " | |")
            continue
        d = st["total"] - b["total"]
        off = st["iou_loss"] / b["iou_loss"] + st["side_loss"] / b["side_loss"]
        tot = f"**{st['total']:.3f}**" if name == "baseline" else f"{st['total']:.3f}"
        out.append(f"| {group} | {desc} | " + " | ".join(cells) +
                   f" | {st['voxel']:.3f} | {st['proj']:.3f} | {tot} | {'—' if name == 'baseline' else f'{d:+.3f}'} | {off:.3f} | {m10c} | "
                   + (f"{st10['total']:.3f}" if st10 else "") + " |")
        if name == "baseline":
            continue
        per = np.array([s["models"][str(m)]["total_side13"] - base["models"][str(m)]["total_side13"] for m in OFFICIAL])
        se = per.std(ddof=1) / np.sqrt(len(per))
        signs = f"{int((per > 0.0005).sum())}↑ {int((per < -0.0005).sum())}↓"
        worst = OFFICIAL[int(np.argmax(np.abs(per)))]
        ranked.append((d, group, desc, off, se, signs, f"M{worst} {per.max() if per.max() > -per.min() else per.min():+.3f}"))
        st_top = stats(s, OFFICIAL, "proj_top")
        d_top = st_top["total"] - b_top["total"]
        pub = json.loads(pub_path.read_text()) if pub_path.exists() else None
        d_pub = pub["mean"]["total"] - pub_base if pub and len(pub.get("models", {})) == 3 else None
        compare.append((group, desc, d_pub, d_top, d))
    print("\n".join(out))
    print(f"\nBaseline mean 4-10 (side-view total): {b10['total']:.3f}; baseline mean 4-9 with top-view projection: {b_top['total']:.3f}")
    print(f"Baseline losses 4-9: 1-IoU {b['iou_loss']:.4f}, 1-side-view {b['side_loss']:.4f}")
    print("\n## Ranked by Δ (mean total 4-9)\n")
    print("| Rank | Group | Ablation | Δ total | ± SE over models | Models up/down | Largest per-model Δ | Official-style |")
    print("|---|---|---|---|---|---|---|---|")
    for i, (d, g, desc, off, se, signs, big) in enumerate(sorted(ranked, key=lambda r: r[0]), 1):
        print(f"| {i} | {g} | {desc} | {d:+.3f} | {se:.3f} | {signs} | {big} | {off:.3f} |")
    print("\n## Public vs hidden (same metric: voxel Dice + top-view projection)\n")
    print("| Group | Ablation | Δ public (M1-3) | Δ hidden top-view (M4-9) | Δ hidden side-view (M4-9) |")
    print("|---|---|---|---|---|")
    for g, desc, dp, dt, ds in compare:
        print(f"| {g} | {desc} | {'' if dp is None else f'{dp:+.3f}'} | {dt:+.3f} | {ds:+.3f} |")
    if missing:
        print("\nMissing/partial:", missing)


if __name__ == "__main__":
    main()
