#!/usr/bin/env python3
"""Hidden-model (4-9) sweeps of the OT weight and the facet count, drawn as the estimated
leaderboard score against the official team ranking. Reads runs/ablations_hidden/; writes
ablations/figures/ and prints the numbers.

Estimated leaderboard score = the organizers' formula with our submission as the normalizer:
mean(1 - voxel IoU) / submitted + mean(1 - side-view) / submitted over models 4-9 (side-view =
13-direction twoDmetric mean, see RESULTS_HIDDEN.md). Submitted = 2.000, lower is better.
Placement = rank among the 23 submitted entries of the official leaderboard (our entry replaced
by the variant), with the other 22 entries' published scores held fixed. Needs matplotlib.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
HID = REPO / "runs/ablations_hidden"
OUT = REPO / "ablations/figures"
OFFICIAL = ["4", "5", "6", "7", "8", "9"]
# official leaderboard (2.11.2026): the 22 other submitted entries; Rice (= us) is 2.000
ENTRIES = [("Manchester_lpd", 2.056), ("Manchester_lpd_convex_fallback", 2.065), ("Manchester_convex", 2.065),
           ("Manchester_lpd_referee", 2.110), ("DTU5", 2.164), ("DTU2", 2.192), ("DTU7", 2.203),
           ("DTU3", 2.243), ("DTU1", 2.263), ("UNIMORE0", 2.268), ("Manchester_depth_lpd_flow", 2.285),
           ("Bremen_DL", 2.303), ("UNIMORE1", 2.334), ("iisc", 2.354), ("DTU4", 2.398),
           ("Bremen_FACETSUM", 2.400), ("PhysicsX", 2.448), ("DTU6", 2.558), ("TKU", 2.559),
           ("Dortmund", 2.586), ("Bremen_MAIN", 2.673), ("PhysicsX_baseline", 2.731)]
ORANGE, INK, INK2, GRID = "#f47230", "#191919", "#666666", "#e6e6e6"


def losses(name):
    m = json.loads((HID / name / "run/scores_hidden.json").read_text())["models"]
    return (np.mean([1 - m[k]["voxel_iou"] for k in OFFICIAL]),
            np.mean([1 - m[k]["proj_side13"] for k in OFFICIAL]))


BV, BS = losses("baseline")


def board(name):
    v, s = losses(name)
    return v / BV + s / BS


def place(score):
    return 1 + sum(t < score for _, t in ENTRIES)


def plot(xs, names, ticks, ticklabels, xlabel, title, fname, log_base, base_x, xlim):
    y = np.array([board(n) for n in names])
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=200)
    if log_base == 10:
        ax.set_xscale("log")
    else:
        ax.set_xscale("log", base=log_base)
    ax.set_xlim(*xlim)
    # other entries' published scores (rank shown); identical scores share one label
    top_lim = max(y.max(), 2.0) + 0.06
    min_gap = 0.03 * (top_lim - 1.97)
    last = 2.0
    for rank, (name, s) in enumerate(ENTRIES, start=2):
        if s > top_lim:
            break
        ax.axhline(s, color="#d6d6d6", lw=0.8, zorder=1)
        same = [n for n, t in ENTRIES if t == s]
        if name != same[0] or s - last < min_gap:
            continue
        label = f"#{rank} {' / '.join(same) if len(same) < 3 else name} {s:.3f}"
        ax.text(1.01, s, label, transform=ax.get_yaxis_transform(), va="center", fontsize=7, color=INK2)
        last = s
    ax.axhline(2.0, color=INK2, lw=1, ls=(0, (3, 3)), zorder=1)
    ax.text(1.01, 2.0, "#1 Rice (submitted) 2.000", transform=ax.get_yaxis_transform(),
            va="center", fontsize=8, color=INK)
    ax.plot(xs, y, color=ORANGE, lw=2, marker="o", ms=7, mec="white", mew=1.5, zorder=3)
    i = int(np.argmin(np.abs(np.asarray(xs) - base_x)))
    ax.plot([xs[i]], [y[i]], marker="o", ms=11, mfc="none", mec=INK, mew=1.5, zorder=4)
    for x, v in zip(xs, y):
        worst = v == y.max()
        ax.annotate(f"{v:.3f}\n#{place(v)}", (x, v), xytext=(0, 9 if worst else -10),
                    textcoords="offset points", ha="center", va="bottom" if worst else "top",
                    fontsize=7.5, color=INK)
    top = max(y.max(), 2.0) + 0.06
    ax.set_ylim(top, 2.0 - 0.03 * (top - 2.0) - 0.01)  # inverted: up = better
    ax.set_xticks(ticks)
    ax.set_xticklabels(ticklabels)
    ax.grid(False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.set_xlabel(xlabel, color=INK, fontsize=10)
    ax.set_ylabel("Estimated leaderboard score (lower is better)", color=INK, fontsize=10)
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    fig.text(0.01, 0.01, "Hidden models 4-9. Point labels: estimated score and rank among the 23 submitted entries (others fixed).",
             fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / fname)
    return list(zip(xs, y))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    lam = plot([0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0],
               ["lambdaW_0", "lambdaW_0.003", "lambdaW_0.01", "baseline", "lambdaW_0.1", "lambdaW_0.3", "lambdaW_1"],
               [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1], ["0\n(no OT)", "0.003", "0.01", "0.03\n(submitted)", "0.1", "0.3", "1"],
               "OT regularization weight λ_W (log scale)", "OT prior weight: only 0.03 reaches 2.000",
               "sweep_ot_lambda.png", 10, 0.03, (0.0007, 1.5))
    fac = plot([7, 16, 32, 64, 128, 256, 512],
               ["facets_7", "facets_16", "facets_32", "baseline", "facets_128", "facets_256", "code_no_quantization"],
               [7, 16, 32, 64, 128, 256, 512], ["7", "16", "32", "64\n(submitted)", "128", "256", "512\n(no quantization)"],
               "Facets kept after OT quantization (log scale)", "Facet count: 16-128 all stay 1st; 7 facets drops us to last",
               "sweep_facets.png", 2, 64, (5.5, 700))
    for name, rows in (("lambda", lam), ("facets", fac)):
        print(name)
        for x, v in rows:
            print(f"  {x:g}\t{v:.3f}\t#{place(v)}")
