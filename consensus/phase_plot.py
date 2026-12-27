"""Locate the fitted population and show matched agent profiles in both regimes."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, patheffects as pe
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle
from matplotlib.ticker import PercentFormatter
import numpy as np
from scipy.interpolate import RegularGridInterpolator

from .map_surface import OUT
from .phase_fit import PhaseGrid

INK = "#162f46"
GRAY = "#455d70"
GOLD = "#ffbf3f"
LINE = "#f57d38"
COLORS = LinearSegmentedColormap.from_list(
    "fraction", ["#f5f2e9", "#c3e4d5", "#64bfb2", "#267d8a", "#123456"])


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
    xx, yy = np.meshgrid(np.linspace(-1.5,.8,461),np.linspace(-.25,1.5,351))
    z = RegularGridInterpolator((y,x), grid)((yy,xx))
    im = ax.imshow(z, origin="lower", extent=(-1.5,.8,-.25,1.5), aspect="auto",
                   cmap=COLORS, vmin=0, vmax=1, interpolation_stage="data", interpolation="bilinear")
    ax.contour(xx,yy,z,levels=[.5],colors=[LINE],linewidths=2.2)
    return im


def profiles(fig, data):
    w=np.array(data["directions"])
    unit=w/np.linalg.norm(w,axis=-1,keepdims=True)
    # Use one shared, uncentered projection and orient it deterministically.
    _,_,v=np.linalg.svd(unit.reshape(-1,3),full_matrices=False)
    xy=unit@v[:2].T
    xy*=np.where(xy[0].mean(0)<0,-1.,1.)
    trust=np.array(data["trust"])
    palette=LinearSegmentedColormap.from_list("trust",["#b34634","#fcf5ea","#146772"])
    fig.text(.660,.96,"Opinion vectors",ha="center",weight="bold")
    fig.text(.875,.96,"Directed trust",ha="center",weight="bold")
    for k,(title,bottom) in enumerate([("B   Consensus",.562),("C   Polarization",.145)]):
        fig.text(.572,bottom+.312,title,fontsize=11.6,weight="bold")
        panel=fig.add_axes([.573,bottom,.176,.285])
        panel.set(xlim=(-.5,3.5),ylim=(-.53,2.53),aspect="equal")
        panel.axis("off")
        for j,(u,v) in enumerate(xy[k]):
            x,y=j%4,2-j//4
            panel.add_patch(Circle((x,y),.448,color="#eaf1f4"))
            panel.arrow(x-.33*u,y-.33*v,.66*u,.66*v,head_width=.29,
                        head_length=.265,width=.085,length_includes_head=True,
                        color=INK if u>0 else "#ac482d",lw=0)
        matrix=fig.add_axes([.79,bottom,.17,.285])
        matrix.axis("off")
        np.fill_diagonal(trust[k],np.nan)
        im=matrix.imshow(trust[k],vmin=0,vmax=1,cmap=palette,interpolation="nearest")
    cbar=fig.colorbar(im,cax=fig.add_axes([.716,.075,.23,.021]),
                      orientation="horizontal", ticks=[0,.5,1])
    cbar.ax.set_xticklabels(["Distrust","Neutral","Trust"])
    cbar.ax.tick_params(length=0,pad=3,labelsize=10)
    cbar.outline.set_visible(False)


def plot(out=OUT,label="Luna"):
    data=json.loads((out/"profiles.json").read_text())
    b,a=data["center"],data["a"]
    x,y,mass=posterior(out)
    np.testing.assert_allclose([mass.sum(),mass.sum(0)@x,mass.sum(1)@y],[1,b,a],atol=1e-8)
    if not (-1.5<b<.8 and -.25<a<1.5):
        raise ValueError("Extend the displayed simulation grid to include this fit")
    plt.rcParams.update({"font.size":11.3,"font.family":"DejaVu Sans","text.color":INK,
        "axes.labelcolor":INK,"xtick.color":GRAY,"ytick.color":GRAY,"pdf.fonttype":42})
    fig=plt.figure(figsize=(10.7,5.0),facecolor="white")
    fig.text(.074,.96,"A   Probability of consensus",weight="bold",fontsize=12)
    ax=fig.add_axes([.075,.266,.45,.649])
    im=background(ax,read_table(OUT/"surface.csv"))
    for ref in (ax.axhline,ax.axvline):
        ref(0,color="#627d88",lw=.9,ls=(0,(4,3)))
    region=ax.contour(x,y,mass,levels=[cutoff(mass)],colors=["white"],linewidths=1.45)
    region.set_path_effects([pe.withStroke(linewidth=3.6,foreground=INK)])
    ax.scatter(b,a,s=99,color=GOLD,edgecolor=INK,lw=1.2,zorder=5)
    ax.scatter(0,0,s=64,color=INK,edgecolor="white",lw=1.2,marker="s",zorder=5)
    ax.annotate("B   "+label+" fit",(b,a),xytext=(-1.40,1.27),fontsize=11.5,
                color="white",weight="bold",arrowprops=dict(arrowstyle="-",color="white",lw=1.1))
    ax.annotate("C   Symmetric",(0,0),xytext=(-.13,.28),fontsize=11.3,
                color=INK,weight="bold",arrowprops=dict(arrowstyle="-",color=INK,lw=1.1))
    ax.set(xlim=(-1.5,.8),ylim=(-.25,1.5),xticks=[-1.5,-1,-.5,0,.5],
           yticks=np.arange(0,1.51,.5),xlabel=r"Mean initial distrust  $\bar{\mu}_0$",
           ylabel=r"Agreeableness  $a$")
    for spine in ax.spines.values():
        spine.set_color("#c5cfd5")
    ax.tick_params(length=3,color="#9aadb7")
    cb=fig.colorbar(im,cax=fig.add_axes([.075,.075,.45,.021]),orientation="horizontal",
                    ticks=[0,.25,.5,.75,1],format=PercentFormatter(1))
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0,pad=3,labelsize=10)
    profiles(fig,data)
    for ext in ("png","pdf"):
        fig.savefig(out/("phase."+ext),dpi=155,metadata={"Creator":"consensus.phase_plot"})
    plt.close(fig)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,default=OUT)
    cli.add_argument("--label",default="Luna")
    args=cli.parse_args()
    plot(args.out,args.label)
