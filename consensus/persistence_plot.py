"""Visualize the actual Luna forecasts with common sign and time axes."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
import numpy as np

from .continuation import END, FIRST, WINDOW
from .initial_trust import signs
from .persistence import LABELS, RESULTS, states, summaries
from .triads import NAMES

INK = "#142c43"
TEAL, BLUE, RED = "#007e75", "#3758aa", "#c94c28"
GRAY = "#657788"
COLORS = (BLUE,RED,TEAL)
plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,
    "axes.edgecolor":"#bdc9cf","text.color":INK,"xtick.color":INK,"ytick.color":INK,
    "axes.labelcolor":INK,"axes.titlecolor":INK,"font.size":10})


def backdrop(ax):
    ax.axvspan(END-WINDOW,END,color="#eef2f4",zorder=-3)
    ax.axvline(FIRST,color=GRAY,ls=(0,(3,3)),lw=.9,zorder=-1)
    ax.set_xlim(0,END+.3)
    ax.set_xticks([0,9,21,33,45,57])


def overview(p,ties,out):
    stats=summaries(p,signs(p,ties[:,None]))
    fig=plt.figure(figsize=(12,7.6))
    layout=fig.add_gridspec(2,2,left=.09,right=.965,bottom=.15,top=.78,
                            height_ratios=[1.35,1],hspace=.52,wspace=.28)
    fig.text(.046,.925,"Do the same agents end up on opposite sides?",fontsize=20,weight="bold")
    fig.text(.046,.866,"Each row follows one Luna group. Polarization requires the same two camps to disagree on all three issues.",size=11)
    ax=fig.add_subplot(layout[0,:])
    colors=("#dae4ef",TEAL,RED)
    ax.imshow(stats["phase"],cmap=ListedColormap(colors),vmin=-.5,vmax=2.5,
              interpolation="nearest",aspect="auto")
    ax.hlines(np.arange(.5,11),-.5,END+.5,color="white",lw=1.1)
    ax.set_yticks(range(12),[f"G{i:02d}" for i in range(1,13)],fontsize=8)
    ax.tick_params(length=0,pad=5)
    ax.set_xticks([0,9,21,33,45,57])
    ax.axvline(9.5,color=INK,ls="--",lw=1.1)
    ax.set_title("Group outcomes by round",loc="left",size=12,weight="bold",pad=11)
    ax.legend(handles=[Patch(color=c,label=l) for c,l in zip(colors,
              ("Mixed","Full consensus","Two opposing camps"))],
              ncol=3,frameon=False,loc="lower right",bbox_to_anchor=(1,1),borderaxespad=0)
    for i,(metric,title,color) in enumerate((
            (stats["unanimous"].sum(0),"Unanimous issues out of 36",TEAL),
            (stats["mean_gap"].mean(0),"Mean gap between agents in percentage points",BLUE))):
        bx=fig.add_subplot(layout[1,i])
        backdrop(bx)
        bx.set_title(title,loc="left",fontsize=11,weight="bold",pad=12)
        bx.set_xlabel("Round")
        bx.grid(axis="y",alpha=.24)
        bx.plot(range(END+1),metric,lw=2,color=color)
        bx.set_ylim(0,max(5,metric.max()*1.32))
        for k in (FIRST,END):
            bx.scatter(k,metric[k],c=color,s=36,clip_on=False,zorder=4)
            bx.annotate(f"{metric[k]:.1f}" if i else f"{int(metric[k])}",
                        (k,metric[k]),xytext=(0,9),textcoords="offset points",
                        color=color,ha="center",weight="bold")
    fig.text(.046,.035,"The dashed line marks the end of the original study. Shading in the lower panels marks the final 18 rounds used to check stability.",fontsize=9.5)
    fig.savefig(out/"overview.png",dpi=155)
    plt.close(fig)


def predicted(p,ties,out):
    with (out/"model_counts.csv").open() as source:
        data=[r for r in csv.DictReader(source) if r["errors"]=="student"]
    actual=summaries(p,signs(p,ties[:,None]))["phase"]
    fig,axes=plt.subplots(1,3,figsize=(12,4.6),sharey=True)
    fig.subplots_adjust(left=.072,right=.965,top=.70,bottom=.22,wspace=.17)
    fig.text(.04,.89,"How far do the round-9 forecasts carry?",size=18,weight="bold")
    fig.text(.04,.815,"The model starts with the same opinions and hears the same sequence of speakers as the Luna groups.",size=11)
    for j,(k,ax) in enumerate(zip(LABELS,axes)):
        ax.set_title(("Mixed","Full consensus","Two opposing camps")[j],size=12,weight="bold")
        for noisy in (False,True):
            rows=[r for r in data if r["phase"]==k and r["innovation_feedback"]==str(noisy)]
            t,mean,lo,hi=np.array([[r[q] for q in ("round","mean_count","lo","hi")]
                                  for r in rows],float).T
            if not noisy:
                ax.fill_between(t,lo,hi,color="#dce4f7",label="Model 95% interval")
            ax.plot(t,mean,c=RED if noisy else BLUE,lw=2,ls="--" if noisy else "-",
                    label="Model with noise" if noisy else "Model mean")
        observed=(actual[:,FIRST:]==j).sum(0)
        ax.step(t,observed,lw=2.2,c=INK,where="post",label="Observed Luna groups")
        ax.scatter(END,observed[-1],color=INK,s=30,clip_on=False,zorder=5)
        ax.set(ylim=(-.25,12.5),xlim=(FIRST,END+.3),xticks=[9,21,33,45,57],
               yticks=range(0,13,3),xlabel="Round")
        ax.grid(axis="y",alpha=.2)
    axes[0].set_ylabel("Groups out of 12")
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend([handles[j] for j in (3,1,0,2)],[labels[j] for j in (3,1,0,2)],
               loc="lower center",ncol=4,frameon=False,bbox_to_anchor=(.5,.015))
    fig.savefig(out/"comparison.png",dpi=150)
    plt.close(fig)


def paths(p,out):
    fig,axes=plt.subplots(12,3,figsize=(11.8,17),sharex=True,sharey=True)
    fig.subplots_adjust(left=.124,right=.966,top=.903,bottom=.048,hspace=.23,wspace=.12)
    fig.text(.043,.962,"How the three forecasts changed in each group",size=19,weight="bold")
    fig.text(.043,.938,"Each panel tracks the chance of the same option winning, after undoing the randomized option order.",size=11)
    handles=[Line2D([],[],lw=2.4,c=color,label=f"Agent {actor}") for actor,color in zip(NAMES,COLORS)]
    fig.legend(handles=handles,loc="upper right",bbox_to_anchor=(.965,.990),ncol=3,frameon=False,fontsize=10)
    for g,row in enumerate(axes):
        for i,ax in enumerate(row):
            backdrop(ax)
            ax.axhline(.5,color="#a6afb4",lw=.8,ls="--",zorder=-2)
            for j,color in enumerate(COLORS):
                ax.step(np.arange(END+1),p[g,:,j,i],where="post",lw=1.35,color=color,alpha=.92)
                ax.scatter(END,p[g,-1,j,i],s=10,c=color,clip_on=False,zorder=5)
            ax.set_ylim(-.025,1.025)
            ax.set_yticks([0,.5,1.])
            ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
            ax.tick_params(length=0,labelsize=8,pad=3)
            if not g:
                ax.set_title(f"Question {i+1}",fontweight="bold",size=12,pad=8)
            if not i:
                ax.set_ylabel(f"G{g+1:02d}",size=10,weight="bold",rotation=0,labelpad=16,va="center")
            if g==11:
                ax.set_xlabel("Round",size=9)
    fig.text(.043,.009,"Vertical dashes mark round 9. The shaded interval covers the last 18 rounds. Horizontal dashes mark the 50% vote boundary.",size=9.5)
    fig.savefig(out/"paths.png",dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,default=RESULTS)
    args=ap.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    p,ties = states()
    paths(p,args.out)
    overview(p,ties,args.out)
    predicted(p,ties,args.out)
