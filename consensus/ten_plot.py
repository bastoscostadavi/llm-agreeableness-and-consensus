"""Horizon calibration with observables and latent order shown separately."""
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator, PercentFormatter
import numpy as np

from .ten import ROOT


def draw(folder=ROOT/"results"):
    with (folder/"horizon.csv").open() as f:
        data = list(csv.DictReader(f))
    plan = json.loads((folder/"horizon.json").read_text())
    horizon = plan["sweeps"]
    colors = {"symmetric": "#65686d", "Luna": "#14726a", "Haiku": "#aa4926"}
    with plt.rc_context({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#aaa", "axes.labelcolor": "#323234",
                         "xtick.color": "#454545", "ytick.color": "#454545", "pdf.fonttype": 42}):
        fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.75))
        fig.subplots_adjust(bottom=.24, left=.05, right=.983, top=.76, wspace=.24)
        headers = [r"Opinion overlap  $C_w$", r"Opinion–trust alignment  $R_{w,\mu}$",
                   "Sustained unanimity"]
        for ax, title, field in zip(axes, headers, ("C_w", "R_w_mu", "stable")):
            ax.set_title(title, loc="left", fontsize=10.5, pad=9)
            ax.set_xscale("log", base=2)
            ax.set_xlim(4, 16384)
            ax.set_ylim(-.035, 1.04)
            ax.set_yticks(np.arange(0, 1.01, .25))
            ax.grid(axis="y", color="#e6e6e6", lw=.65)
            ax.xaxis.set_major_locator(FixedLocator([4, 32, 256, 2048, 8192]))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda val,pos:f"{val:,.0f}"))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.tick_params(axis="both", labelsize=8, length=2.5, pad=4)
            ax.axvline(horizon, color="#787878", lw=.85, ls=":")
            for name in ("symmetric", "Luna", "Haiku", "Haiku_half_gains"):
                rows = [r for r in data if r["model"] == name and int(r["sweeps"]) >= 4 and
                        (field != "stable" or int(r["sweeps"]) >= 10)]
                x = [int(r["sweeps"]) for r in rows]
                y = [float(r[field])/(int(r["seeds"]) if field == "stable" else 1) for r in rows]
                ax.plot(x, y, color=colors[name.split("_")[0]], lw=1.9,
                        ls="--" if name.endswith("gains") else "-")
            if field == "stable":
                ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
                ax.axhline(plan["target"], color="#555", lw=.8, ls=":")
                ax.text(5, .90, "95% target", va="top", fontsize=8, color="#555")
        fig.legend(handles=axes[0].lines[1:5],
                   labels=["Symmetric model", "Luna fit", "Haiku fit", "Haiku fit, half rates"],
                   loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(.5,1.01))
        fig.text(.5,.09,"Sweeps per society   (10 sequential exchanges per sweep)",
                 ha="center", fontsize=9.5)
        fig.text(.5,.018,f"Theory only    •    {plan['replicates']} matched seeds    •    Dotted vertical line at {horizon:,} sweeps",
                 ha="center", fontsize=8.5, color="#555")
        fig.savefig(folder/"horizon.png", dpi=170, bbox_inches="tight")
        fig.savefig(folder/"horizon.pdf", metadata={"CreationDate":None}, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    draw()
