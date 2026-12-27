"""Show the posterior on two finite-time phase diagrams for unprompted Luna."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, patheffects as pe
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter, FuncFormatter
import numpy as np
from scipy.interpolate import RegularGridInterpolator

from .map_surface import OUT, PREVIOUS

INK = "#162f46"
GRAY = "#455d70"
GOLD = "#ffbf3f"
LINE = "#f57d38"
COLORS = LinearSegmentedColormap.from_list(
    "fraction", ["#f5f2e9", "#c3e4d5", "#64bfb2", "#267d8a", "#123456"])


def read_table(file):
    return np.genfromtxt(file, delimiter=",", names=True, dtype=None, encoding="utf8")


def posterior(out):
    with np.load(PREVIOUS/"marginals.npz") as previous:
        x, y, free = (previous[key] for key in ("center", "a", "a_center"))
    q = read_table(out/"joint.csv")
    q = q[q["model"] == "diagram"]
    original = np.zeros_like(free)
    original[np.searchsorted(y, q["a"]), np.searchsorted(x, q["mean_mu"])] = q["mass"]
    return x, y, original, free


def cutoff(p):
    mass = np.sort(p.ravel())[::-1]
    return mass[np.searchsorted(np.cumsum(mass), 0.95*mass.sum())]


def background(ax, rows):
    x, y = np.unique(rows["mean_mu"]), np.unique(rows["a"])
    grid = np.full((len(y),len(x)), np.nan)
    grid[np.searchsorted(y,rows["a"]), np.searchsorted(x,rows["mean_mu"])] = rows["consensus"]
    if not np.isfinite(grid).all():
        raise ValueError("Incomplete surface")
    xx, yy = np.meshgrid(np.linspace(-1.5,.8,461),np.linspace(-.25,1.5,351))
    z = RegularGridInterpolator((y,x), grid)((yy,xx))
    im = ax.imshow(z, origin="lower", extent=(-1.5,.8,-.25,1.5), aspect="auto",
                   cmap=COLORS, vmin=0, vmax=1, interpolation_stage="data", interpolation="bilinear")
    ax.contour(xx,yy,z,levels=[.5],colors=[LINE],linewidths=2.2)
    return im


def plot(out=OUT):
    summary = json.loads((out/"updating.json").read_text())
    x, y, original, free = posterior(out)
    plt.rcParams.update({"font.size":11, "font.family":"DejaVu Sans", "text.color":INK,
                         "axes.labelcolor":INK, "xtick.color":GRAY, "ytick.color":GRAY})
    fig = plt.figure(figsize=(12.2,7.15), facecolor="white")
    fig.text(.073,.932,"Where unprompted Luna falls on the phase diagram",
             fontsize=20,weight="bold")
    fig.text(.073,.882,"Fits use the same 12 Luna triads. Color shows how often 12-agent model societies reach consensus.",
             fontsize=11.6,color=GRAY)
    for i, (label, key, table, mass) in enumerate([
            ("Original spread", "diagram", "surface", original),
            ("Estimated spread", "free_width", "narrow", free)]):
        left = .073 + .434*i
        h = summary[key]
        b, a, d = (h[v]["mean"] for v in ("center","a","width"))
        np.testing.assert_allclose([mass.sum(),mass.sum(0)@x,mass.sum(1)@y],[1,b,a],atol=1e-8)
        fig.text(left,.807, f"{label}   $d = {d:.2f}$", fontsize=14, weight="bold")
        fig.text(left,.765, rf"Initial distrust  $U[{b-d:.2f}, {b+d:.2f}]$",color=GRAY)
        ax = fig.add_axes((left,.263,.401,.47))
        im = background(ax,read_table(out/(table+".csv")))
        for ref in (ax.axhline,ax.axvline):
            ref(0,color="white",lw=1.15,ls=(0,(4,3)),alpha=.93,
                path_effects=[pe.withStroke(linewidth=2,foreground="#44657688")])
        boundary = ax.contour(x,y,mass,levels=[cutoff(mass)],colors=["white"],linewidths=1.9)
        boundary.set_path_effects([pe.withStroke(linewidth=4.2,foreground=INK)])
        ax.scatter(b,a,marker="o",s=93,c=GOLD,edgecolor=INK,lw=1.3,zorder=5)
        ax.set(xlim=(-1.5,.8),ylim=(-.25,1.5),xticks=[-1.5,-1,-.5,0,.5],
               yticks=np.arange(-.25,1.51,.25),xlabel=r"Mean initial distrust  $\bar{\mu}_0$")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_: f"{v:g}".replace("-","−")))
        if not i:
            ax.set_ylabel(r"Agreeableness  $a$")
        else:
            ax.tick_params(labelleft=False)
        for spine in ax.spines.values():
            spine.set_color("#c5cfd5")
        ax.tick_params(length=3,color="#9aadb7")
        ax.text(.04,.89,rf"$\bar{{\mu}}_0 = {b:.2f}$    $a = {a:.2f}$", transform=ax.transAxes,
                fontsize=11.5,color="white",bbox=dict(boxstyle="round,pad=.32",fc=INK,ec="none"))
    cb = fig.colorbar(im,cax=fig.add_axes([.93,.263,.014,.47]),ticks=[0,.25,.5,.75,1],
                      format=PercentFormatter(1))
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0,pad=5,labelsize=10)
    handles = [Line2D([],[],marker="o",ls="",markersize=9,mec=INK,mfc=GOLD),
               Line2D([],[],color="white",lw=1.8,path_effects=[pe.withStroke(linewidth=4,foreground=INK)]),
               Line2D([],[],color=LINE,lw=2.4)]
    fig.legend(handles,["Posterior mean","95% joint credible region","50% consensus contour"],
               ncol=3,loc="center",bbox_to_anchor=(.49,.127),frameon=False,columnspacing=3)
    fig.text(.073,.071,"Negative distrust means trust. Model societies face six issues and average 2,000 updates per agent.",
             color=GRAY,fontsize=10.6)
    fig.text(.073,.034,"Right panel uses the fitted mean half-width for the colors and integrates over half-width for the outline.",
             color=GRAY,fontsize=10.6)
    fig.savefig(out/"phase.png",dpi=135, pil_kwargs={"optimize":True})
    plt.close(fig)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,default=OUT)
    plot(cli.parse_args().out)
