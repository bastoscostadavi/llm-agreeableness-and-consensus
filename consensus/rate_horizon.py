"""Longer theory-only projections under the original uniform initial population."""
import argparse
from pathlib import Path

import numpy as np

from .continuation import END, FIRST, WINDOW
from .fit import write_csv
from .initial_trust import signs, roll
from .joint import Grid, Kernel, cohort
from .persistence import LABELS, classify, states
from .persistence_model import panel
from .update_rates import OUT, describe, fit_rates, samples

TIMES = FIRST+(END-FIRST)*np.array([1,2,4,8,16])


def longer_panel():
    """After 57, use fresh balanced six-round blocks as in the Luna protocol."""
    data=panel()
    n=len(data["state"])
    blocks=(TIMES[-1]-END)//6
    rng=np.random.default_rng(73181)
    who=np.arange(3)
    first=(who+rng.integers(1,3,size=(n,blocks,3,3)))%3
    extra=np.concatenate([first,3-who-first],axis=2).reshape(n,-1,3)
    data["speaker"]=np.concatenate([data["speaker"],extra],axis=1)
    data["shown"]=np.concatenate([data["shown"],np.ones_like(extra,bool)],axis=1)
    return data


def extrapolate(data, draws, trust, noisy, batch=64):
    a,sigma,mu=draws
    rng=np.random.default_rng(56123)
    phases=[]
    for start in range(0,len(a),batch):
        sl=slice(start,start+batch)
        error=None
        if noisy:
            shape=(len(a[sl]),len(data["state"]),TIMES[-1]-FIRST,3)
            error=rng.standard_t(4,size=shape)*sigma[sl,None,None,None]/100
        path=roll(data,0.,a=a[sl],learn=trust,noise=mu[sl],warmup=FIRST,
                  autonomous=True,innovations=error)[:,:,TIMES]
        if not np.isfinite(path).all():
            raise ArithmeticError("Nonfinite projected opinion")
        phases.append(classify(signs(path,data["ties"][None,:,None])))
    return np.concatenate(phases)


def observed_history():
    """Condition each forecast on the actual pre-round opinion and speaker vote."""
    data=panel()
    p,ties=states()
    t=np.arange(END)
    pre=p[:,t,:,t%3].transpose(1,0,2)
    post=p[:,t+1,:,t%3].transpose(1,0,2)
    side=signs(pre,ties[:,:,t%3].transpose(0,2,1))
    votes=np.take_along_axis(side,data["speaker"],axis=2)
    for key,values in (("pre",pre),("post",post),("vote",votes)):
        np.testing.assert_allclose(data[key],values[:,:FIRST])
        data[key]=values
    return data


def conditional(data,draws,trust,batch=128):
    """Score a fixed mixture of one-step predictions, without reweighting the draws."""
    a,sigma,mu=draws
    actual=100*data["post"][:,FIRST:]
    mean=np.zeros_like(actual)
    density=np.zeros_like(actual)
    for start in range(0,len(a),batch):
        sl=slice(start,start+batch)
        pred=100*roll(data,0.,a=a[sl],learn=trust,noise=mu[sl])[:,:,FIRST:]
        scale=sigma[sl,None,None,None]
        mean+=pred.sum(0)/len(a)
        density+=(.375/scale*(1+.25*((pred-actual)/scale)**2)**-2.5).sum(0)/len(a)
    return np.log(density),mean-actual


def plot(table,out):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    ink="#142c43"
    fig,axes=plt.subplots(1,2,figsize=(11,4.9),sharey=True)
    fig.subplots_adjust(top=.71,bottom=.24,left=.09,right=.965,wspace=.1)
    fig.text(.045,.9,"How long would agreement take?",weight="bold",size=18,color=ink)
    fig.text(.045,.819,"Both fits use the original uniform population and full opinion updates. Only the diamond is a Luna observation.",size=11,color=ink)
    for ax,noisy in zip(axes,[False,True]):
        ax.set_title("With continuing noise" if noisy else "Without added noise",
                     weight="bold",color=ink,pad=9)
        for rate,color,label in [(.0625,"#00796e","Trust rate 1/16"),(0.,"#b44625","Fixed trust")]:
            ys=[row["mean_count"] for row in table if row["noise"]==noisy
                and row["trust"]==rate and row["phase"]=="consensus"]
            ax.plot(TIMES,ys,"o-",lw=2,ms=5,c=color,label=label)
        ax.scatter(END,2,c=ink,marker="D",s=54,label="Observed at round 57",zorder=4)
        ax.set(xticks=TIMES,yticks=np.arange(0,13,3),ylim=(-.25,12.5),xlabel="Round")
        ax.grid(axis="y",alpha=.22)
        ax.spines[["top","right"]].set_visible(False)
        ax.spines[["bottom","left"]].set_color("#b3c3cc")
    axes[0].set_ylabel("Consensus groups out of 12")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=3,frameon=False,
               bbox_to_anchor=(.5,.025))
    fig.savefig(out/"horizon.png",dpi=145)
    plt.close(fig)


def run(out=OUT):
    kernel,data=Kernel(),cohort("adjusted")
    design=longer_panel()
    table=[]
    observed=observed_history()
    scores=[]
    for trust in (1.,.125,.0625,0.):
        print("Projecting trust rate",trust,flush=True)
        # Only b=0 and d=1 enter this calculation. No larger support is needed.
        fit=fit_rates(kernel,data,1.,trust,Grid(bound=1.))
        params=describe(fit,"original")
        logp,err=conditional(observed,samples(fit,"original",4096),trust)
        for i in range(len(logp)):
            scores.append(dict(trust=trust,group=i+1,reports=logp[i].size,
                log_score=logp[i].sum(),rmse_pp=np.sqrt((err[i]**2).mean()),
                late_log_score=logp[i,-WINDOW:].sum()))
        draws=samples(fit,"original",512)
        for noisy in (False,True):
            phases=extrapolate(design,draws,trust,noisy)
            for j,t in enumerate(TIMES):
                for k,label in enumerate(LABELS):
                    counts=(phases[:,:,j]==k).sum(1)
                    lo,hi=np.quantile(counts,[.025,.975])
                    table.append(dict(trust=trust,noise=noisy,draws=len(counts),
                        a=params["a"],log_evidence=params["log_evidence"],
                        round=t,phase=label,mean_count=counts.mean(),lo=lo,hi=hi))
        write_csv(out/"horizons.csv", table)
        write_csv(out/"one_step.csv",scores)
    plot(table,out)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    run(args.out)
