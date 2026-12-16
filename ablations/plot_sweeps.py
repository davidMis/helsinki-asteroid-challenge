#!/usr/bin/env python3
"""Hidden-model (4-9) sweeps of the OT weight and the facet count, drawn as the estimated
leaderboard score against the official team ranking. Reads runs/ablations_hidden/; writes
ablations/figures/ and prints the numbers.

Estimated leaderboard score = the organizers' formula with our submission as the normalizer:
mean(1 - voxel IoU) / submitted + mean(1 - side-view) / submitted over models 4-9 (side-view =
13-direction twoDmetric mean, see RESULTS_HIDDEN.md). Submitted = 2.000, lower is better.
Placement = rank among the 9 teams of the official leaderboard (each team's best entry), with
the other teams' published scores held fixed. Needs matplotlib.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
HID = REPO / "runs/ablations_hidden"
OUT = REPO / "ablations/figures"
OFFICIAL = ["4", "5", "6", "7", "8", "9"]
# official leaderboard (2.11.2026), best entry per team; Rice = our submission
TEAMS = [("Manchester", 2.056), ("DTU", 2.164), ("UNIMORE", 2.268), ("Bremen", 2.303),
         ("IISC", 2.354), ("PhysicsX", 2.448), ("TKU", 2.559), ("Dortmund", 2.586)]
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
    return 1 + sum(t < score for _, t in TEAMS)


def plot(xs, names, ticks, ticklabels, xlabel, title, fname, log_base, base_x, xlim):
    y = np.array([board(n) for n in names])
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=200)
    if log_base == 10:
        ax.set_xscale("log")
    else:
        ax.set_xscale("log", base=log_base)
    ax.set_xlim(*xlim)
    # other teams' published scores; the line is the score you must beat to pass them
    for team, s in TEAMS:
        ax.axhline(s, color=GRID if s > y.max() + 0.05 else "#d0d0d0", lw=1, zorder=1)
        if s <= max(y.max() + 0.05, 2.2):
            ax.text(1.01, s, f"{team} {s:.3f}", transform=ax.get_yaxis_transform(),
                    va="center", fontsize=8, color=INK2)
    ax.axhline(2.0, color=INK2, lw=1, ls=(0, (3, 3)), zorder=1)
    ax.text(1.01, 2.0, "Rice (submitted) 2.000", transform=ax.get_yaxis_transform(),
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
    fig.text(0.01, 0.01, "Hidden models 4-9. Labels: score and team placement (#) with other teams fixed.",
             fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / fname)
    return list(zip(xs, y))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    lam = plot([0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0],
               ["lambdaW_0", "lambdaW_0.003", "lambdaW_0.01", "baseline", "lambdaW_0.1", "lambdaW_0.3", "lambdaW_1"],
               [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1], ["0\n(no OT)", "0.003", "0.01", "0.03\n(submitted)", "0.1", "0.3", "1"],
               "OT regularization weight λ_W (log scale)", "OT prior weight: 0.03 wins; too weak or too strong costs places",
               "sweep_ot_lambda.png", 10, 0.03, (0.0007, 1.5))
    fac = plot([7, 16, 32, 64, 128, 256, 512],
               ["facets_7", "facets_16", "facets_32", "baseline", "facets_128", "facets_256", "code_no_quantization"],
               [7, 16, 32, 64, 128, 256, 512], ["7", "16", "32", "64\n(submitted)", "128", "256", "512\n(no quantization)"],
               "Facets kept after OT quantization (log scale)", "Facet count: 16-64 all win; 7 facets drops us to last",
               "sweep_facets.png", 2, 64, (5.5, 700))
    for name, rows in (("lambda", lam), ("facets", fac)):
        print(name)
        for x, v in rows:
            print(f"  {x:g}\t{v:.3f}\t#{place(v)}")
