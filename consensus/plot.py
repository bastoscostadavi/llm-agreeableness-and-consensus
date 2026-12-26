"""Regenerate the pilot figure from the analysis files, with no LLM calls."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def plot(folder):
    colors = ["#176783", "#d46027"]
    ink = "#162f42"
    plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": ink, "ytick.color": ink, "axes.edgecolor": "#9baab4",
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, (left, mid, right) = plt.subplots(1, 3, figsize=(14, 4.8))
    fig.subplots_adjust(left=.058, right=.985, wspace=.52, top=.76, bottom=.22)
    fig.text(.058, .92, "Can the same agreement shift explain individual updates and consensus?",
             fontsize=18, weight="bold")
    fig.text(.058, .845, "Luna pilot    /    3 agents per society, 24 exchanges, 2 training and 2 test societies per geometry",
             fontsize=11)
    names = ["original", "agreeableness", "scaled_original", "scaled_agreeableness",
             "persistence", "imitation"]
    for j, (folder_name, label) in enumerate([("axes_fit", "Independent tests"),
                                            ("sphere_fit", "Random directions")]):
        results = folder/folder_name
        fit = json.loads((results/"summary.json").read_text())
        profile = rows(results/"profile.csv")
        x = np.array([float(r["a"]) for r in profile])
        rmse = 100*np.sqrt([float(r["train_mse"]) for r in profile])
        minimum = np.argmin(rmse)
        left.plot(x, rmse, color=colors[j], lw=2, label=f"{label}  ({x[minimum]:+.2f})")
        left.scatter(x[minimum], rmse[minimum], color=colors[j], s=32, zorder=4)
        y = np.arange(len(names)) + .10*(2*j-1)
        mid.scatter([fit["test"][name]["joint_rmse_pp"] for name in names], y, s=44,
                    color=colors[j], marker=["o", "s"][j], label=label, zorder=4)
    left.axvline(0, color="#a0acb2", ls="--", lw=1)
    left.set(xlabel="Agreement shift  a", ylabel="Joint RMSE (percentage points)")
    left.set_title("A    Training error", loc="left", pad=10, weight="bold")
    left.legend(frameon=False, fontsize=9)
    left.grid(axis="y", alpha=.18)
    mid.set_title("B    Held-out error", loc="left", pad=10, weight="bold")
    mid.set_yticks(np.arange(len(names)), ["Original", "Fitted a", "Scaled original",
                                           "Scaled a", "No change", "Imitation"])
    mid.set_ylim(len(names)+.85, -.6)
    mid.set_xlim(left=0)
    mid.set_xlabel("Joint RMSE (percentage points)")
    mid.grid(axis="x", alpha=.23)
    mid.legend(frameon=False, loc="lower left", fontsize=9, handletextpad=.2, borderpad=0)
    right.set_title("C    Simulated full consensus", loc="left", pad=10, weight="bold")
    data = rows(folder/"sphere.csv")
    for step, color in zip((600, 1200, 6000), ("#a9a2be", "#65749a", "#147968")):
        subset = [r for r in data if int(r["step"]) == step]
        x = [float(r["a"]) for r in subset]
        y = np.array([float(r["full_consensus"]) for r in subset])
        se = np.array([float(r["full_consensus_se"]) for r in subset])
        right.plot(x, y, "o-", ms=4, lw=2, color=color, label=f"{step:,} exchanges")
        right.fill_between(x, np.maximum(0,y-se), np.minimum(1,y+se), color=color, alpha=.14)
    right.set(xlabel="Agreement shift  a", ylim=(-.04, 1.06))
    right.yaxis.set_major_formatter(PercentFormatter(1))
    right.legend(frameon=False, fontsize=9, loc="upper left", handlelength=1)
    right.grid(axis="y", alpha=.18)
    fig.text(.058, .048, "A–B   Points on the training curves mark fitted shifts. Lower errors are better.", fontsize=9)
    fig.text(.64, .048, "C   12 agents, 6 issues, 128 seeds. Bands show ±1 SE.", fontsize=9)
    fig.savefig(folder/"overview.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("pilot/results"))
    plot(parser.parse_args().folder)
