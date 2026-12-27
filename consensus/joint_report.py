"""Summaries, posterior predictive checks and plots from the saved joint draws."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ndtr, stdtr

from .fit import write_csv
from .initial_trust import roll
from .joint import CONDITIONS, ROOT, cohort, quantiles

NAMES = ("Unprompted", "One-time estimates", "Even odds", "Paired directions",
         "Adjusted records")
INK, BLUE, RUST = "#152c44", "#345f9c", "#b14824"


def positive_bf(a, mass, scale):
    """BF for the point null against a positive half-normal of a given scale."""
    # Undo the original signed prior (including its trapezoid endpoint).
    x = a[a >= 0]
    likelihood = mass[a >= 0]*np.exp(.5*x**2)
    likelihood[-1] *= 2
    prior = np.exp(-.5*(x/scale)**2)
    prior[[0,-1]] *= .5
    return likelihood[0]/(likelihood@prior/prior.sum())


def summaries(root):
    """Consolidated results. Width is the half-width of the population uniform."""
    rows = []
    for name in (*CONDITIONS, *("student/"+c for c in CONDITIONS)):
        data = json.loads((root/name/"summary.json").read_text())
        h, sample = data["joint"], data["sample"]
        row = dict(arm=name)
        for label, x in (("center",h["center"]),("realized",sample["mean_initial"]),
                         ("width",h["width"]),("a",h["a"]),("scale",h["sigma"])):
            row[label] = x["mean"]
            row[label+"_lo"], row[label+"_hi"] = x["quantiles"][::4]
        row.update(p_positive=h["p_positive"], p_neutral=h["p_center_near_zero"],
                   p_realized_neutral=sample["p_realized_near_zero"],
                   p_match=h["p_center_and_width"], correlation=h["correlation"])
        # Preserve correlations when conditioning on the near-zero population band.
        with np.load(root/name/"marginals.npz") as d:
            a,b = d["a"], d["center"]
            band = np.where(abs(b)<.1-1e-9, 1., .5*np.isclose(abs(b),.1))
            local = d["a_center"]@band
            np.testing.assert_allclose(local.sum(), row["p_neutral"], atol=1e-12)
            local /= local.sum()
            row["near_zero_a"] = a@local
            row["near_zero_a_lo"], row["near_zero_a_hi"] = quantiles(a, local, (.025,.975))
            row["near_zero_p_positive"] = local[a>0].sum()+.5*local[a==0].sum()
            for scale in (.1, .25, .5):
                row[f"bf_zero_positive_scale_{scale}"] = positive_bf(a,d["a_center"].sum(1),scale)
            np.testing.assert_allclose(positive_bf(a,d["a_center"].sum(1),1.),
                                       np.exp(-data["evidence"]["free"]["log_bf_positive_vs_zero"]))
        for key in ("free","center_zero","original"):
            shift = (h if key == "free" else data["sensitivity"][key])["a"]
            row[key+"_a"] = shift["mean"]
            row[key+"_lo"], row[key+"_hi"] = shift["quantiles"][::4]
            row[key+"_bf_zero_positive"] = np.exp(-data["evidence"][key]["log_bf_positive_vs_zero"])
            pred = data["predictive"][key]
            row[key+"_delta"] = pred["positive"]["gain"]
            row[key+"_se"] = pred["positive"]["se"]
            if key == "free":
                for model, stats in pred.items():
                    row[model+"_rmse"] = stats["rmse_pp"]
                    row[model+"_log_score"] = stats["log_score"]
        rows.append(row)
    write_csv(root/"comparison.csv", rows)
    return rows


def predictive_check(root, name):
    """Check movements with votes and observed pre-opinions conditioned on throughout."""
    data = cohort(name.split("/")[-1])
    with np.load(root/name/"draws.npz") as saved:
        mus = saved["mu_index"]*saved["step"]
        a, sigma = saved["a"], saved["sigma"]
    student = name.startswith("student/")
    signed = data["vote"]
    moves = np.rint(100*signed*(data["post"]-data["pre"]))
    expected = np.zeros((*moves.shape, 3))
    for batch in np.array_split(np.arange(len(a)), 8):
        pred = roll(data, 0., a=a[batch], noise=mus[batch])
        m = 100*signed*(pred-data["pre"])
        scale = sigma[batch,None,None,None]
        def cdf(threshold):
            x = (threshold-m)/scale
            return stdtr(4,x) if student else ndtr(x)
        less, more = cdf(-.5), cdf(.5)
        expected += np.stack([less, more-less, cdf(-9.5)+1-cdf(9.5)], -1).sum(0)/len(a)
    rows = []
    for period, early in (("first", True), ("later", False)):
        keep = data["shown"] & ((np.arange(9)<3)[None,:,None]==early)
        v = moves[keep]
        for j, (label, mask) in enumerate((("away",v<0),("no_change",v==0),("large",abs(v)>=10))):
            rows.append(dict(arm=name,period=period,event=label,n=len(v),observed=mask.sum(),
                             expected=expected[keep][:,j].sum()))
    return rows


def plot(rows, path):
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,
        "axes.spines.left":False,"axes.edgecolor":"#b8c5ce","text.color":INK,
        "xtick.color":INK,"ytick.color":INK,"axes.labelcolor":INK,"axes.titlecolor":INK})
    fig, axes = plt.subplots(1,2,figsize=(12.5,6.4))
    fig.subplots_adjust(left=.18, right=.97, top=.722,bottom=.156,wspace=.2)
    fig.text(.036,.90,"Initial distrust and agreeableness inferred together",size=19,weight="bold")
    fig.text(.036,.828,"●   Gaussian errors",size=11,weight="bold",color=BLUE)
    fig.text(.235,.828,"◆   Student t errors",size=11,weight="bold",color=RUST)
    fig.text(.461,.828,"Posterior means and 95% credible intervals",size=11)
    for j,(key,title,limits,ticks) in enumerate((
            ("center","Population mean distrust",(-1.92,.63),[-1.5,-1,-.5,0]),
            ("a","Agreement shift  a",(-.43,1.39),[-.25,0,.25,.5,.75,1.]))):
        ax = axes[j]
        if not j:
            ax.axvspan(-.1,.1,color="#deeee7",zorder=-4)
        ax.axvline(0,color=INK,lw=.95,ls="--",zorder=-2)
        for line in (.5,1.5,2.5,3.5):
            ax.axhline(line,color="#dce3e8",lw=.75,zorder=-2)
        for i,r in enumerate(rows):
            student = i >= len(NAMES)
            y = len(NAMES)-1-i%len(NAMES)+(-.155 if student else .155)
            color = RUST if student else BLUE
            x = r[key]
            lo,hi = r[key+"_lo"],r[key+"_hi"]
            ax.hlines(y,lo,hi,lw=2.2,color=color)
            ax.vlines([lo,hi],y-.075,y+.075,lw=1.5,color=color)
            ax.scatter(x,y,c=color,s=45,marker="D" if student else "o",zorder=3,edgecolors="white",linewidths=.8)
            ax.text(limits[1],y,f"{x:+.2f}",ha="right",va="center",
                    color=color,weight="bold",size=10)
        ax.set_title(title, loc="left",pad=10,weight="bold",size=13)
        ax.set_ylim(-.51,4.49)
        ax.set_xlim(*limits)
        ax.set_yticks(range(len(NAMES)),NAMES[::-1] if not j else [])
        ax.tick_params(axis="y",length=0,pad=10,labelsize=10.5)
        ax.set_xticks(ticks)
        ax.grid(axis="x",alpha=.14)
    fig.text(.036,.042,"Green marks the target range of −0.10 to +0.10. Negative distrust means greater trust. Both fits use the original learning rates.",size=9.6)
    fig.savefig(path,dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT/"joint/results")
    root = ap.parse_args().root
    rows = summaries(root)
    write_csv(root/"predictive_check.csv",[r for row in rows for r in predictive_check(root,row["arm"])])
    plot(rows, root/"comparison.png")
