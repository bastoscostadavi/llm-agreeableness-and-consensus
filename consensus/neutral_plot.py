"""Figures comparing the theoretical phase surface and conditional LLM fits."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

INK,TEAL,RED,BLUE="#132f46","#00736d","#b04826","#375a9e"
plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,
    "axes.edgecolor":"#bccbd3","text.color":INK,"xtick.color":INK,"ytick.color":INK,
    "axes.labelcolor":INK,"axes.titlecolor":INK,"font.size":10})


def table(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def surface(root):
    fig,axes=plt.subplots(1,3,figsize=(12,5.3))
    fig.subplots_adjust(left=.072,right=.894,bottom=.215,top=.716,wspace=.16)
    fig.text(.04,.895,"Two routes to consensus in the uniform model",size=19,weight="bold")
    fig.text(.04,.81,"Each cell shows the fraction of societies unanimous on all six issues after 2,000 updates per agent.",size=11)
    palette=LinearSegmentedColormap.from_list("scale",["#f2f3eb","#b9dcd4","#56b4a9","#186879","#102e52"])
    data=table(root/"surface.csv")
    for i,(n,ax) in enumerate(zip((12,48,96),axes)):
        sub=[r for r in data if int(r["n"])==n and r["updates_per_agent"]=="2000"]
        x=np.array(sorted(set(float(r["mean_mu"]) for r in sub)))
        y=np.array(sorted(set(float(r["a"]) for r in sub)))
        z=np.array([float(r["consensus"]) for r in sub]).reshape(len(y),len(x))[:,::-1]
        img=ax.pcolormesh(x,y,z,cmap=palette,shading="nearest",vmin=0,vmax=1)
        ax.contour(x,y,z,levels=[.5],colors=[RED],linewidths=1.65)
        ax.axvline(0,color=INK,lw=1,ls="--")
        ax.axhline(0,color=INK,lw=1,ls="--")
        ax.set_title(f"{n} agents",loc="left",size=13,weight="bold",pad=10)
        ax.set_xlim(-.85,.85)
        ax.set_ylim(-.3,3.05)
        ax.set_xticks([-.8,-.4,0,.4,.8])
        ax.set_yticks([0,.5,1,1.5,2,2.5,3])
        if i:
            ax.tick_params(labelleft=False)
        ax.set_xlabel("Mean initial distrust")
    axes[0].set_ylabel("Agreement shift  a")
    fig.colorbar(img,cax=fig.add_axes([.918,.215,.015,.501]),format=PercentFormatter(1))
    fig.text(.04,.055,"Orange contours trace 50% consensus. Dashed lines mark zero average distrust and zero shift. Negative distrust means greater trust.",size=9)
    fig.savefig(root/"phase.png",dpi=160)
    plt.close(fig)


def experiments(root,arms):
    fig,(ax,bx)=plt.subplots(1,2,figsize=(12,5.3))
    fig.subplots_adjust(left=.17,right=.955,bottom=.218,top=.714,wspace=.25)
    fig.text(.035,.895,"Did the prompts change initial trust and the value of a?",size=17,weight="bold")
    fig.text(.035,.81,"Each condition uses the same 12 schedules. Positive improvement means lower held-out error with a fitted shift.",size=10.5)
    ax.axvspan(-.10,.10,color="#dbece4",zorder=-3)
    labels={"unprompted":"Unprompted","main":"One-time estimates","equal":"Even odds",
            "paired":"Paired directions","adjusted":"Adjusted records"}
    names=[labels.get(k,k) for k in arms]
    for j,arm in enumerate(arms):
        data=json.loads((root/arm/"summary.json").read_text())
        first=data["initial"]
        fit=data["models"]["primary"]
        for axis,center,interval in [(ax,first["mean_mu"],first["ci95"]),
                                     (bx,fit["improvement"],fit["ci95_improvement"])]:
            y=len(names)-1-j
            low,high=interval
            col=TEAL if axis==ax else BLUE
            axis.hlines(y,low,high,lw=2,color=col)
            axis.vlines([low,high],y-.07,y+.07,color=col,lw=1.4)
            axis.scatter(center,y,s=50,c=col,zorder=4)
            axis.annotate(f"{center:+.2f}",(center,y),xytext=(0,11),
                          textcoords="offset points",ha="center",weight="bold",color=col)
    for axis in (ax,bx):
        axis.axvline(0,color=INK,lw=.9,ls="--")
        axis.set_ylim(-.55,len(names)-.35)
        axis.set_yticks(np.arange(len(names)),names[::-1] if axis==ax else [])
        axis.spines["left"].set_visible(False)
        axis.tick_params(axis="y",length=0,pad=8)
        axis.margins(x=.10)
        axis.grid(axis="x",alpha=.13)
    ax.set_title("Mean initial distrust",loc="left",weight="bold",pad=12)
    bx.set_title("Predictive improvement from a ≥ 0",loc="left",weight="bold",pad=12)
    ax.set_xlabel("Inferred from the first report per peer")
    bx.set_xlabel("Reduction in RMSE (points)")
    fig.text(.035,.055,"Bars show 95% group bootstrap intervals. Green marks the target range of −0.10 to +0.10. All fits here use the original update rates.",size=9)
    fig.savefig(root/"prompts.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=Path("neutral/results"))
    ap.add_argument("--arms",nargs="*",default=["unprompted","main","equal","paired","adjusted"])
    args=ap.parse_args()
    surface(args.root)
    if args.arms:
        experiments(args.root,args.arms)
