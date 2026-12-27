"""Plot both matched populations and the simulated opinion and trust profiles."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, patheffects as pe
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle
from matplotlib.ticker import FormatStrFormatter
import numpy as np
from scipy.interpolate import RegularGridInterpolator

from .map_surface import OUT
from .phase_fit import PhaseGrid
from .phase_populations import RESULTS as HAIKU

INK = "#162f46"
GRAY = "#455d70"
BLUE = "#175fa0"
COLORS = LinearSegmentedColormap.from_list(
    "overlap", ["#f5f2e9", "#c3e4d5", "#64bfb2", "#267d8a", "#123456"])
EXTENT = (-2.4, .8, -.25, 3.)


def read_table(file):
    return np.genfromtxt(file, delimiter=",", names=True, dtype=None, encoding="utf8")


def posterior(out):
    y, _, x, _ = PhaseGrid().axes
    q = read_table(out/"joint.csv")
    q = q[q["model"]=="both"]
    mass = np.zeros((len(y),len(x)))
    mass[np.searchsorted(y,q["a"]),np.searchsorted(x,q["mean_mu"])] = q["mass"]
    return x,y,mass


def field(rows, key, extent=EXTENT):
    x, y = np.unique(rows["mean_mu"]), np.unique(rows["a"])
    grid = np.full((len(y),len(x)), np.nan)
    grid[np.searchsorted(y,rows["a"]), np.searchsorted(x,rows["mean_mu"])] = rows[key]
    if not np.isfinite(grid).all():
        raise ValueError("Incomplete surface")
    left, right, low, high = extent
    xx, yy = np.meshgrid(np.linspace(left, right, 921), np.linspace(low, high, 701))
    z = RegularGridInterpolator((y,x), grid)((yy,xx))
    return xx, yy, z


def background(ax, rows, key="rho", *, low=-1/11):
    _, _, z = field(rows, key)
    if z.min() < low - 1e-8 or z.max() > 1+1e-8:
        raise ValueError(f"Color range would clip {key}")
    return ax.imshow(z, origin="lower", extent=EXTENT, aspect="auto", cmap=COLORS,
                     vmin=low, vmax=1, interpolation="bilinear")


def scale(fig, ax, box, size=11):
    bar = fig.colorbar(ax.images[0], cax=fig.add_axes(box), orientation="horizontal",
                       ticks=np.linspace(0, 1, 5), format=FormatStrFormatter("%g"))
    bar.ax.tick_params(labelsize=size, length=3, pad=3, colors=INK)
    bar.outline.set_linewidth(.6)
    bar.ax.set_title(r"Mean opinion overlap  $C_w$", fontsize=size+1, pad=5)


def project(vectors):
    """Uncentered rank-two projection, with no stretching of the projected rays."""
    matrix = np.asarray(vectors, dtype=float)
    lengths = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.all(np.isfinite(lengths) & (lengths > 0)):
        raise ValueError("Each agent must have a finite, nonzero vector")
    unit = matrix / lengths
    _, _, axes = np.linalg.svd(unit, full_matrices=False)
    xy = unit @ axes[:2].T
    # SVD signs are arbitrary. Point the majority right and fix the vertical reflection.
    if xy[:,0].sum() < 0:
        xy[:,0] *= -1
    if xy[np.argmax(abs(xy[:,1])),1] < 0:
        xy[:,1] *= -1
    return xy


def rays(ax, xy, color):
    ax.set(xlim=(-1.055,1.055), ylim=(-1.055,1.055), aspect="equal")
    ax.axis("off")
    ax.add_patch(Circle((0,0),1,facecolor="#f8fafc",edgecolor="#aabdc7",
                        linewidth=1.05,linestyle=(0,(2,2))))
    lines = np.stack([np.zeros_like(xy), xy], axis=1)
    ax.add_collection(LineCollection(lines, colors=color, alpha=.48, linewidths=.85))
    ax.scatter(*xy.T, s=8, color=color, linewidths=0, zorder=3)
    ax.scatter(0,0, s=15, color=INK, linewidths=0, zorder=4)


def profiles(fig, data):
    # Paired runs are stored in order [fitted, symmetric].
    for x, k, title, color in ((.633, 1, "I. Polarization", INK),
                               (.869, 0, "II. Consensus", BLUE)):
        fig.text(x,.927,title,weight="bold",ha="center",va="center",color=color,fontsize=14)
        for y, key, label in ((.667,"directions","Opinion"), (.229,"signed_trust","Trust")):
            if k == 1:
                fig.text(.499,y,label,rotation=90,va="center",ha="center",fontsize=14)
            panel = fig.add_axes([x-.101,y-.212,.202,.424])
            rays(panel, project(data[key][k]), color)


def phase_map(ax, luna, haiku, label):
    rows = read_table(haiku/"surface.csv")
    background(ax, rows)
    xx, yy, overlap = field(rows, "R_w_mu")
    iso = ax.contour(xx, yy, overlap, levels=[.7], colors="white", linewidths=1, linestyles="--")
    iso.set_path_effects([pe.withStroke(linewidth=2, foreground=INK)])
    ax.set(xticks=[-2, -1.5, -1, -.5, 0, .5], yticks=np.arange(0, 3.1, .5))
    ax.set_xlabel(r"Initial distrust $\bar{\mu}_0$", fontsize=14, labelpad=3)
    ax.set_ylabel(r"Agreeableness $a$", fontsize=14, labelpad=4)
    ax.tick_params(length=4, width=1, pad=4, labelsize=12)
    ax.text(-.83, 2.79, r"$R_{w,\mu}=0.7$", color="white", ha="center", va="center",
            fontsize=11.5, bbox={"facecolor": "#246374", "edgecolor": "none", "pad": 1.8})
    for text, x, y in (("I", .36, .32), ("II", -1.81, 1.34)):
        ax.text(x, y, text, ha="center", va="center", color=INK if text=="I" else "white",
                fontsize=20)
    for name, folder, marker in ((label, luna, "o"), ("Haiku", haiku, "D")):
        x, y, mass = posterior(folder)
        stats = json.loads((folder/"updating.json").read_text())["both"]
        b, a = stats["center"]["mean"], stats["a"]["mean"]
        np.testing.assert_allclose([mass.sum(), mass.sum(0)@x, mass.sum(1)@y], [1,b,a], atol=1e-8)
        # Trapezoid endpoints carry half the weight. Rank by density,
        # accumulate by mass and close the contour exactly at the prior limit.
        density = mass.copy()
        density[[0, -1], :] *= 2
        density[:, [0, -1]] *= 2
        order = np.argsort(-density.ravel())
        k = np.searchsorted(np.cumsum(mass.ravel()[order]), .95*mass.sum())
        level = density.ravel()[order[k]]
        border = np.r_[y[0]-1e-6, y, y[-1]+1e-6]
        closed = np.pad(density, ((1, 1), (0, 0)))
        contour = ax.contour(x, border, closed, levels=[level], colors="white", linewidths=1.45)
        contour.set_path_effects([pe.withStroke(linewidth=3, foreground=INK)])
        ax.scatter(b, a, marker=marker, s=67, color="#f58740", edgecolors=INK, lw=1, zorder=5)
        tag = ax.annotate(name, (b, a), xytext=(0, -26 if name=="Haiku" else 25),
                            textcoords="offset points", ha="center", weight="bold",
                            fontsize=13, color="white")
        tag.set_path_effects([pe.withStroke(linewidth=2.7, foreground=INK)])
    ax.set(xlim=EXTENT[:2], ylim=EXTENT[2:])


def components(out, haiku):
    """Display each observable separately, with identical normalization."""
    rows = read_table(haiku/"surface.csv")
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True)
    fig.subplots_adjust(left=.07, right=.925, top=.86, bottom=.20, wspace=.12)
    for ax, key, title in zip(axes, ("rho", "trust", "R_w_mu"),
                              (r"Opinion overlap  $C_w$", r"Mean trust  $T$",
                               r"Opinion–trust overlap  $R_{w,\mu}$")):
        im = background(ax, rows, key, low=-.3)
        ax.set(xticks=[-2, -1, 0], yticks=np.arange(4), xlabel=r"$\bar{\mu}_0$")
        ax.set_title(title, fontsize=12)
    axes[0].set_ylabel(r"$a$", rotation=0, labelpad=10, fontsize=14)
    fig.colorbar(im, cax=fig.add_axes([.94, .2, .014, .66]), ticks=[-.3, 0., .5, 1.])
    fig.savefig(out/"orders.pdf", dpi=140, metadata={"CreationDate": None})
    plt.close(fig)


def plot(out=OUT, label="Luna", haiku=HAIKU):
    with plt.rc_context({"font.family":"DejaVu Serif", "mathtext.fontset":"dejavuserif",
                         "text.color":INK, "axes.labelcolor":"black", "pdf.fonttype":42}):
        meta = {"Creator":"consensus.phase_plot", "CreationDate":None}
        components(out, haiku)
        for combined in (True, False):
            fig = plt.figure(figsize=(10.5 if combined else 5.4, 5), facecolor="white")
            left, width = (.079, .37) if combined else (.155, .80)
            ax = fig.add_axes([left, .145, width, .678])
            phase_map(ax, out, haiku, label)
            scale(fig, ax, [left+.04*width, .91, .92*width, .023])
            if combined:
                data = json.loads((out/"profiles.json").read_text())
                with plt.rc_context({"font.family":"DejaVu Sans"}):
                    profiles(fig, data)
                fig.savefig(out/"phase.png", dpi=160, metadata=meta)
            fig.savefig(out/("phase.pdf" if combined else "placement.pdf"), dpi=145, metadata=meta)
            plt.close(fig)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,default=OUT)
    cli.add_argument("--label",default="Luna")
    cli.add_argument("--haiku",type=Path,default=HAIKU)
    args=cli.parse_args()
    plot(args.out,args.label,args.haiku)
