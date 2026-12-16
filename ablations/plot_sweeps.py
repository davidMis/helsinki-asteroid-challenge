#!/usr/bin/env python3
"""Plot the OT-weight and facet-count sweeps: score change vs the submitted config,
public models 1-3 and hidden models 4-9. Reads runs/ablations*/; writes ablations/figures/.

Score = voxel Dice + projection (public: top view, as RESULTS.md; hidden: 13-direction
side-view, as RESULTS_HIDDEN.md). Needs matplotlib.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
PUB, HID = REPO / "runs/ablations", REPO / "runs/ablations_hidden"
OUT = REPO / "ablations/figures"
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
NOISE = 0.005  # seed-to-seed spread of the hidden 4-9 mean (RESULTS_HIDDEN.md)


def pub_total(path):
    return json.loads(Path(path).read_text())["mean"]["total"]


def hid_total(name):
    s = json.loads((HID / name / "run/scores_hidden.json").read_text())
    return s["mean_4_9"]["total_side13"]


PB, HB = pub_total(REPO / "runs/baseline/scores.json"), hid_total("baseline")


def series(points):
    """points: list of (x, public-run path, hidden-run name) -> x, Δpublic, Δhidden"""
    x = np.array([p[0] for p in points], float)
    dp = np.array([pub_total(p[1]) - PB for p in points])
    dh = np.array([hid_total(p[2]) - HB for p in points])
    return x, dp, dh


def style(ax, xlabel):
    ax.axhline(0, color=INK2, lw=1, zorder=1)
    ax.axhspan(-NOISE, NOISE, color="#f0f0f0", zorder=0)
    ax.text(0.01, NOISE + 0.001, "seed noise (±0.005)", transform=ax.get_yaxis_transform(),
            ha="left", va="bottom", fontsize=8, color=INK2)
    ax.grid(axis="y", color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.set_xlabel(xlabel, color=INK, fontsize=10)
    ax.set_ylabel("Score change vs submitted (higher is better)", color=INK, fontsize=10)


def line(ax, x, y, color, label, base_x):
    ax.plot(x, y, color=color, lw=2, marker="o", ms=7, mec="white", mew=1.5, zorder=3)
    ax.annotate(label, (x[-1], y[-1]), xytext=(8, 0), textcoords="offset points",
                va="center", fontsize=9, color=INK)
    i = int(np.argmin(np.abs(x - base_x)))
    ax.plot([x[i]], [y[i]], marker="o", ms=11, mfc="none", mec=INK, mew=1.5, zorder=4)


def lam_plot():
    lams = [(0.0, "lambdaW_0"), (0.003, "lambdaW_0.003"), (0.01, "lambdaW_0.01"), (0.03, None),
            (0.1, "lambdaW_0.1"), (0.3, "lambdaW_0.3"), (1.0, "lambdaW_1")]
    pts = [(lv, REPO / "runs/baseline/scores.json" if n is None else PUB / n / "run/scores.json",
            "baseline" if n is None else n) for lv, n in lams]
    x, dp, dh = series(pts)
    xp = np.where(x == 0, 0.001, x)  # λ=0 drawn at the left edge of the log axis
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=200)
    style(ax, "OT regularization weight λ_W (log scale)")
    ax.set_xscale("log")
    line(ax, xp, dp, BLUE, "Public 1-3", 0.03)
    line(ax, xp, dh, ORANGE, "Hidden 4-9", 0.03)
    ax.set_xticks([0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1])
    ax.set_xticklabels(["0\n(no OT)", "0.003", "0.01", "0.03\n(submitted)", "0.1", "0.3", "1"])
    ax.axvline(0.0017, color=INK2, lw=0.8, ls=(0, (2, 3)))
    ax.set_xlim(0.0007, 2.2)
    ax.set_title("OT prior weight: 0.03 is best on both sets", loc="left", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "sweep_ot_lambda.png")
    return x, dp, dh


def facet_plot():
    fac = [(7, "facets_7"), (16, "facets_16"), (32, "facets_32"), (64, None), (128, "facets_128"),
           (256, "facets_256")]
    pts = [(k, REPO / "runs/baseline/scores.json" if n is None else PUB / n / "run/scores.json",
            "baseline" if n is None else n) for k, n in fac]
    x, dp, dh = series(pts)
    # unquantized: all 512 grid normals realized directly (code ablation)
    dense_p = pub_total(PUB / "no_quantization/run/scores.json") - PB
    dense_h = hid_total("code_no_quantization") - HB
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=200)
    style(ax, "Facets kept after OT quantization (log scale)")
    ax.set_xscale("log", base=2)
    line(ax, np.append(x, 512), np.append(dp, dense_p), BLUE, "Public 1-3", 64)
    line(ax, np.append(x, 512), np.append(dh, dense_h), ORANGE, "Hidden 4-9", 64)
    ax.set_xticks([7, 16, 32, 64, 128, 256, 512])
    ax.set_xticklabels(["7", "16", "32", "64\n(submitted)", "128", "256", "512\n(no quantization)"])
    ax.set_xlim(5.5, 900)
    ax.set_title("Facet count: 7 is far too few; 32 to 512 all within 0.01", loc="left", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "sweep_facets.png")
    return np.append(x, 512), np.append(dp, dense_p), np.append(dh, dense_h)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name, (x, dp, dh) in (("lambda", lam_plot()), ("facets", facet_plot())):
        print(name)
        for a, b, c in zip(x, dp, dh):
            print(f"  {a:g}\tpublic {b:+.3f}\thidden {c:+.3f}")
