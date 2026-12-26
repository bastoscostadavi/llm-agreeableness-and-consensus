"""Offline replay and plot of the two opinion-only experiments."""
import argparse
import json
from pathlib import Path

from .fit import write_csv
from .opinion_fit import evaluate
from .opinion_recovery import recovery


def plot(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    colors = ["#126782", "#b84c22"]
    ink = "#142f43"
    plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": ink, "ytick.color": ink, "axes.edgecolor": "#acbac4",
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.65), gridspec_kw={"width_ratios": [1, 1, 1.25]})
    fig.subplots_adjust(left=.18, right=.956, bottom=.24, top=.72, wspace=.30)
    fig.text(.04, .91, "Does an agreement shift predict later opinions?", fontsize=19, weight="bold")
    fig.text(.04, .842, "Luna   /   18 listeners per task   /   16 distinct choices each   /   only opinions and peer votes observed",
             fontsize=11)
    models = ["original", "nonnegative", "scaled_original", "scaled_nonnegative",
              "static", "personal_step", "personal_imitation"]
    labels = ["Original", "Fitted shift", "Fitted rates", "Rates and shift",
              "Fixed trust", "Personal step", "Personal imitation"]
    for j, (name, title) in enumerate([("preferences", "Personal preference"),
                                        ("forecast", "Majority forecast")]):
        report = json.loads((out/name/"summary.json").read_text())
        vals = np.array([report["models"][m]["test_rmse_pp"] for m in models])
        pos = np.arange(len(vals))
        ax[j].barh(pos, vals, color=colors[j], alpha=.87, height=.6)
        ax[j].set_yticks(pos, labels if j == 0 else [])
        ax[j].invert_yaxis()
        ax[j].set_xlim(0, max(vals)*1.28)
        ax[j].set_xlabel("Test RMSE (points)")
        ax[j].set_title(title, loc="left", weight="bold", pad=12)
        ax[j].grid(axis="x", color=ink, alpha=.10)
        for y, score in enumerate(vals):
            ax[j].text(score+max(vals)*.03, y, f"{score:.2f}", va="center", size=9)
        effects = report["early_history_contrast_all"]
        low, high = effects["paired_bootstrap_95_pp"]
        diff = effects["difference_pp"]
        ax[2].errorbar(diff, 1-j, xerr=[[diff-low],[high-diff]], fmt="o", ms=8,
                       lw=2, color=colors[j], capsize=4)
        ax[2].text(.02, .90-j*.48, f"{title}    {diff:+.2f}", transform=ax[2].transAxes,
                   weight="bold", size=10, color=colors[j], bbox=dict(facecolor="white", edgecolor="none", pad=2))
    ax[2].set_ylim(-.50, 1.55)
    ax[2].axvline(0, color="#8797a3", ls="--", lw=1, zorder=-1)
    ax[2].set_yticks([])
    ax[2].set_xlabel("Extra movement toward peer (points)")
    ax[2].set_title("Effect of earlier agreement", loc="left", weight="bold", pad=12)
    ax[2].spines["left"].set_visible(False)
    fig.text(.04, .078, "Left    Errors on 72 later votes per task from nine held-out listeners. Lower is better.", size=9)
    fig.text(.04, .032, "Right   Earlier agreement on three vs. one of four votes. Mean paired difference across all listeners with a 95% bootstrap interval.", size=9)
    fig.savefig(out/"overview.png", dpi=155)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=Path("opinions"), type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()
    out = args.out or args.root/"results"
    if not args.plot_only:
        for name, source in [("preferences", "luna"), ("forecast", "forecast")]:
            print(f"Fitting {name}", flush=True)
            evaluate(args.root/source, out/name)
            write_csv(out/name/"recovery.csv", recovery(args.root/source))
    plot(out)


if __name__ == "__main__":
    main()
