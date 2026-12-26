"""Figures from the saved tables. No new model or simulation calls."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from .triads import NAMES

INK,TEAL,RED,GREY="#182f42","#007878","#ad4525","#8a9aae"
plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,
    "axes.edgecolor":"#bccbd3","text.color":INK,"xtick.color":INK,"ytick.color":INK,
    "axes.labelcolor":INK,"axes.titlecolor":INK,"font.size":10})


def phase(root):
    with (root/"curves.csv").open() as f:
        curves=[r for r in csv.DictReader(f) if r["updates_per_agent"]=="2000" and
                r["half_width"]=="1.0" and r["n"]=="12"]
    with (root/"thresholds.csv").open() as f:
        table=[r for r in csv.DictReader(f) if r["updates_per_agent"]=="2000"]
    fig,(ax,bx)=plt.subplots(1,2,figsize=(12,5.3),gridspec_kw={"width_ratios":[1.12,1]})
    fig.subplots_adjust(left=.072,right=.975,bottom=.21,top=.72,wspace=.26)
    fig.text(.034,.9,"Positive initial trust can produce consensus at a = 0",size=18,weight="bold")
    fig.text(.034,.826,"Six issues in three dimensions    /    2,000 updates per agent    /    More negative mean distrust indicates higher trust",size=11)
    def vals(rows,key):
        return np.array([float(r[key]) for r in rows])
    x=vals(curves,"mean_mu")
    for key,label,col in [("polarized","Two opposing camps",RED),("consensus","Full consensus",TEAL),
                          ("other","Other",GREY)]:
        ax.plot(x,vals(curves,key),label=label,color=col,lw=2.3)
    ax.set_title("Outcomes in 12-agent societies",weight="bold",loc="left",pad=12)
    ax.set_xlim(-1.25,0)
    ax.set_ylim(-.02,1.03)
    ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ax.set_ylabel("Share of 1,024 runs")
    ax.set_xlabel("Mean initial distrust")
    ax.legend(frameon=False,ncol=1,loc="center left",bbox_to_anchor=(0,.41),fontsize=9)
    ref=next(float(r["mean_mu50"]) for r in table if r["n"]=="12" and r["half_width"]=="1.0")
    ax.plot([ref,ref,0],[0,.5,.5],color=INK,lw=1,ls="--",alpha=.63)
    ax.scatter([ref],[.5],s=55,c=INK,zorder=5)
    ax.text(ref,.80,f"{ref:.3f}",weight="bold",ha="center",size=11)
    for width,label,col,mark in [("1.0","Shifted uniform",TEAL,"o"),("0.0","Same for every pair",RED,"s")]:
        rows=sorted([r for r in table if r["half_width"]==width],key=lambda row:int(row["n"]))
        y=vals(rows,"mean_mu50")
        n=vals(rows,"n")
        bx.errorbar(n,y,yerr=[y-vals(rows,"mu_low"),vals(rows,"mu_high")-y],label=label,
                    color=col,marker=mark,markersize=5,capsize=3,lw=1.8)
    bx.set_xscale("log",base=2)
    bx.set_xticks(n,[str(int(z)) for z in n])
    bx.set_xlim(n[0]*.83,n[-1]*1.2)
    bx.legend(frameon=False,loc="upper left",fontsize=9.5)
    bx.set_xlabel("Number of agents")
    bx.set_ylabel("Mean initial distrust at 50% consensus")
    bx.set_title("Crossover by population size",loc="left",weight="bold",pad=12)
    for panel in (ax,bx):
        panel.grid(axis="y",alpha=.18)
        panel.set_axisbelow(True)
    fig.text(.034,.047,"Each point on the right marks the 50% crossing. Bars show 95% bootstrap intervals across simulation seeds.",fontsize=9)
    fig.savefig(root/"transition.png",dpi=160)
    plt.close(fig)


def matrices(root):
    values=np.full((12,3,3),np.nan)
    with (root/"triads_edges.csv").open() as f:
        for r in csv.DictReader(f):
            values[int(r["group"])-1,NAMES.index(r["listener"]),NAMES.index(r["speaker"])]=float(r["q0_limit_1"])
    fig,axes=plt.subplots(3,4,figsize=(9,8.6))
    fig.subplots_adjust(left=.07,right=.82,bottom=.09,top=.81,hspace=.51,wspace=.46)
    fig.text(.04,.925,"First-contact estimates for 12 Luna groups",weight="bold",size=18)
    fig.text(.04,.878,"Rows are listeners. Columns are speakers. Cells give model-implied reliability in percent.",size=10.5)
    for j,(ax,q) in enumerate(zip(axes.flat,values)):
        ax.set_facecolor("#eff3f6")
        img=ax.imshow(q*100,vmin=23,vmax=77,cmap="BrBG")
        ax.set_xticks(range(3),list(NAMES))
        ax.set_yticks(range(3),list(NAMES))
        ax.set_title(f"Group {j+1}",weight="bold",size=11)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for r,e in np.ndindex(3,3):
            if r!=e:
                ax.text(e,r,f"{100*q[r,e]:.0f}",ha="center",va="center",weight="bold",
                        color=INK if abs(q[r,e]-.5)<.16 else "white")
    cb=fig.colorbar(img,cax=fig.add_axes([.875,.235,.023,.45]),ticks=[25,35,50,65,75])
    cb.ax.set_title("Trust",size=10)
    fig.text(.04,.027,"50 is neutral. Each estimate uses one response with a = 0 and initial distrust bounded by ±1. Blank cells are self-pairs.",size=9)
    fig.savefig(root/"matrices.png",dpi=150)
    plt.close(fig)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=Path("initial_trust/results"))
    args=ap.parse_args()
    phase(args.root)
    matrices(args.root)
