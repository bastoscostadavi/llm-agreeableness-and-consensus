"""Draw two phases and their simulated profiles, with a separate population overlay."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, patheffects as pe
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle
import numpy as np
from scipy.interpolate import RegularGridInterpolator

from .map_surface import OUT
from .phase_fit import PhaseGrid

INK = "#162f46"
GRAY = "#455d70"
BLUE = "#175fa0"
COLORS = LinearSegmentedColormap.from_list(
    "consensus", ["#230b29", "#610d64", "#92208b", "#cd295c", "#f87c73"])
# Display only the part of the simulation grid encompassing the transition.
EXTENT = (-1.5, .8, -.25, 1.5)


def read_table(file):
    return np.genfromtxt(file, delimiter=",", names=True, dtype=None, encoding="utf8")


def posterior(out):
    y, _, x, _ = PhaseGrid().axes
    q = read_table(out/"joint.csv")
    q = q[q["model"]=="both"]
    mass = np.zeros((len(y),len(x)))
    mass[np.searchsorted(y,q["a"]),np.searchsorted(x,q["mean_mu"])] = q["mass"]
    return x,y,mass


def cutoff(p):
    mass = np.sort(p.ravel())[::-1]
    return mass[np.searchsorted(np.cumsum(mass), 0.95*mass.sum())]


def background(ax, rows):
    x, y = np.unique(rows["mean_mu"]), np.unique(rows["a"])
    grid = np.full((len(y),len(x)), np.nan)
    grid[np.searchsorted(y,rows["a"]), np.searchsorted(x,rows["mean_mu"])] = rows["consensus"]
    if not np.isfinite(grid).all():
        raise ValueError("Incomplete surface")
    left, right, low, high = EXTENT
    xx, yy = np.meshgrid(np.linspace(left, right, 921), np.linspace(low, high, 701))
    z = RegularGridInterpolator((y,x), grid)((yy,xx))
    return ax.imshow(z, origin="lower", extent=EXTENT, aspect="auto", cmap=COLORS,
                     vmin=0, vmax=1, interpolation="bilinear")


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


def phase_map(ax, rows, *, regions=True):
    background(ax,rows)
    ax.set(xticks=[-1.5,-1,-.5,0,.5], yticks=[0,.5,1,1.5])
    ax.set_xlabel(r"$\bar{\mu}_0$", fontsize=19, labelpad=2)
    ax.set_ylabel(r"$a$", rotation=0, fontsize=19, labelpad=13)
    ax.tick_params(length=5, width=1.15, pad=6, labelsize=13.5)
    for spine in ax.spines.values():
        spine.set_linewidth(1.15)
    if not regions:
        return
    for text, x, y in (("I",.35,.23), ("II",-.92,.96)):
        t = ax.text(x,y,text,ha="center",va="center",color="white",
                    fontfamily="DejaVu Serif",fontsize=20)
        t.set_path_effects([pe.withStroke(linewidth=1.5,foreground="#231629")])


def overlay(ax, out, data, label):
    """Keep the fitted coordinates and joint uncertainty available outside Figure 1."""
    b, a = data["center"], data["a"]
    x, y, mass = posterior(out)
    np.testing.assert_allclose([mass.sum(),mass.sum(0)@x,mass.sum(1)@y],[1,b,a],atol=1e-8)
    if not (EXTENT[0]<b<EXTENT[1] and EXTENT[2]<a<EXTENT[3]):
        raise ValueError("Extend the displayed simulation grid to include this fit")
    region = ax.contour(x,y,mass,levels=[cutoff(mass)],colors=["white"],linewidths=1.65)
    region.set_path_effects([pe.withStroke(linewidth=3.1,foreground=INK)])
    ax.scatter(b,a,s=65,color=INK,edgecolor="white",lw=1.2,zorder=5)
    ax.annotate(label,(b,a),xytext=(0,33),textcoords="offset points",ha="center",
                weight="bold",fontsize=13,color=INK)
    ax.set(xlim=EXTENT[:2],ylim=EXTENT[2:])


def plot(out=OUT, label="Luna"):
    data = json.loads((out/"profiles.json").read_text())
    rows = read_table(out/"surface.csv")
    with plt.rc_context({"font.family":"DejaVu Serif","mathtext.fontset":"dejavuserif",
                         "text.color":INK,"axes.labelcolor":"black","pdf.fonttype":42}):
        fig = plt.figure(figsize=(10.5,5),facecolor="white")
        ax = fig.add_axes([.084,.162,.376,.7896])
        phase_map(ax, rows)
        with plt.rc_context({"font.family":"DejaVu Sans"}):
            profiles(fig,data)
        meta = {"Creator":"consensus.phase_plot","CreationDate":None}
        for ext in ("png","pdf"):
            fig.savefig(out/("phase."+ext),dpi=160,metadata=meta)
        plt.close(fig)
        fig = plt.figure(figsize=(5.4,5),facecolor="white")
        ax = fig.add_axes([.177,.162,.731,.7896])
        phase_map(ax,rows,regions=False)
        overlay(ax,out,data,label)
        fig.savefig(out/"placement.pdf",metadata=meta)
        plt.close(fig)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,default=OUT)
    cli.add_argument("--label",default="Luna")
    args=cli.parse_args()
    plot(args.out,args.label)
