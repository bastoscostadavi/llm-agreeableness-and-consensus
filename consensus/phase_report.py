"""Compare chronological predictions and draw trajectories and group-level forecasts."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from .fit import write_csv
from .phase_fit import DEFAULT, OUT, population
from .phase_plot import read_table, INK, GRAY
from .phase_time import unanimous

TEAL="#007e79"
RUST="#b95432"


def summary(out=OUT):
    trajectory, groups, ratings = [read_table(out/f"time_{k}.csv")
                                    for k in ("trajectory","groups","ratings")]
    rows = []
    for cut in (3,6):
        def take(t,name):
            return t[(t["cut"]==cut)&(t["model"]==name)]
        both=take(groups,"both")
        indices=np.random.default_rng(2114).integers(len(both),size=(50000,len(both)))
        for rec in trajectory[(trajectory["cut"]==cut)&(trajectory["round"]==9)]:
            model=rec["model"]
            g=take(groups,model)
            r=take(ratings,model)
            np.testing.assert_array_equal(g["group"],both["group"])
            delta=g["group_brier"]-both["group_brier"]
            low,high=np.quantile(delta[indices].mean(1),[.025,.975])
            rows.append(dict(cut=cut,model=model,count=rec["consensus"],
                             brier=rec["group_brier"],issue_brier=rec["issue_brier"],
                             strict_count=rec["strict_consensus"],
                             strict_brier=np.mean((g["strict_predicted"]-g["strict_observed"])**2),
                             resolved=rec["resolved"],rmse_pp=np.mean(
                                 (r["prediction_pp"]-r["observed_pp"])**2)**.5,
                             brier_minus_both=delta.mean(),p025=low,p975=high))
    write_csv(out/"time_summary.csv",rows)


def plot(out=OUT, root=DEFAULT):
    import json
    panel, meta = population(root)
    if json.loads((out/"time_fit.json").read_text())["population"]!=meta:
        raise ValueError("Use data from the matching population")
    rows = read_table(out/"time_trajectory.csv")
    groups = read_table(out/"time_groups.csv")
    state=panel["state"]
    observed=unanimous(state,panel["ties"][:,None]).all(-1)
    plt.rcParams.update({"font.size":11,"font.family":"DejaVu Sans","text.color":INK,
                         "axes.labelcolor":INK,"xtick.color":GRAY,"ytick.color":GRAY,"pdf.fonttype":42})
    fig,(left,right)=plt.subplots(1,2,figsize=(10.3,3.57),gridspec_kw={"width_ratios":[1.1,1]})
    fig.subplots_adjust(left=.068,right=.977,top=.866,bottom=.207,wspace=.32)
    for ax in (left,right):
        ax.spines[["left","top","right"]].set_visible(False)
        ax.spines["bottom"].set_color("#a8b9c0")
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#dfebef")
        ax.tick_params(length=0,pad=5)
    left.set_title("A   Groups in consensus",loc="left",weight="bold",fontsize=12.5,pad=10)
    left.plot(range(10),observed.sum(0),"-o",ms=4.5,color=INK,lw=2.2,label="Observed",zorder=4)
    for cut,color,marker,style in ((3,TEAL,"s","--"),(6,RUST,"^",":")):
        r=rows[(rows["model"]=="both")&(rows["cut"]==cut)]
        left.plot(np.r_[cut,r["round"]],np.r_[observed[:,cut].sum(),r["consensus"]],
                  color=color,marker=marker,ls=style,ms=5,lw=2,label=f"Fit through round {cut}")
    left.set(xlim=(-.2,9.25),xticks=range(10),xlabel="Round",ylabel="Number of groups",
             ylim=(0,5.25),yticks=range(6))
    left.legend(frameon=False,loc="upper left",fontsize=9.4,handlelength=2.7)
    subset=groups[(groups["model"]=="both")&(groups["cut"]==3)]
    idx=np.argsort(-subset["predicted"],kind="stable")
    y=subset["predicted"][idx]
    labels=subset["group"][idx]
    color=np.where(subset["observed"][idx],TEAL,"#adbdc8")
    right.set_title("B   Round 9 forecast from round 3",loc="left",weight="bold",fontsize=12.5,pad=10)
    right.bar(np.arange(len(idx)),y,color=color,width=.68)
    right.scatter(np.arange(len(idx)),y,color=color,s=15,zorder=3)
    right.set(xticks=np.arange(len(idx)),xticklabels=labels,xlabel="Group",
              ylabel="Probability of consensus",ylim=(-.02,1.07),yticks=[0,.25,.5,.75,1])
    right.yaxis.set_major_formatter(PercentFormatter(1))
    for col,label in [(TEAL,"Reached consensus"),("#adbdc8","Remained divided")]:
        right.plot([],[],ls="",marker="s",ms=8,color=col,label=label)
    right.legend(frameon=False,loc="upper right",fontsize=9.4,handlelength=1.2)
    fig.savefig(out/"forecast.pdf",metadata={"Creator":"consensus.phase_report"})
    plt.close(fig)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,default=OUT)
    cli.add_argument("--groups",type=Path,default=DEFAULT)
    args=cli.parse_args()
    summary(args.out)
    plot(args.out,args.groups)
