"""Refit early Luna data at different opinion and trust rates, then forecast forward."""
import argparse
import csv
from pathlib import Path

import numpy as np

from .continuation import FIRST, END, WINDOW, ROOT
from .fit import write_csv
from .initial_trust import roll, signs
from .joint import Fit, Grid, Kernel, cohort, draw_pairs, matrices, select_nodes, summarize
from .persistence import LABELS, states, summaries
from .persistence_model import panel

RATES = (1., .75, .5, .375, .25, .125, .0625)
OUT = ROOT/"persistence/rates"
GRID = Grid(.1, .1, 31)
PRIORS = {"free": {}, "original": dict(center=0., width=1.)}


def fit_rates(kernel, data, opinion, trust, grid=GRID):
    return Fit(kernel, data, grid, robust=True, learn=trust, opinion_gain=opinion, folds=False)


def describe(fit, prior):
    posterior, log_evidence = fit.posterior(**PRIORS[prior])
    info = summarize(fit.grid, posterior)
    return dict(prior=prior, opinion=fit.opinion_gain, trust=fit.learn,
                log_evidence=log_evidence,
                **{k:info[k]["mean"] for k in ("a","sigma","center","width")},
                width_boundary=info["width"]["boundary"],
                a_low=info["a"]["quantiles"][0], a_high=info["a"]["quantiles"][-1])


def scan(kernel, data, out):
    rows=[]
    for opinion in RATES:
        for trust in (*RATES, 0.):
            fit=fit_rates(kernel, data, opinion, trust)
            for prior in PRIORS:
                rows.append(describe(fit, prior))
    write_csv(out/"calibration.csv", rows)
    return rows


def selected(rows, prior):
    """Compare unit gains, a shared gain, and independent gains on the same grid."""
    available = [r for r in rows if r["prior"]==prior]
    shared = [r for r in available if r["opinion"]==r["trust"]]
    pick = lambda options: max(options, key=lambda row: row["log_evidence"])
    return dict(unit=next(r for r in shared if r["trust"]==1.),
                shared=pick(shared), independent=pick(available))


def measures(p, ties):
    """One row per trajectory draw, with the same 48 forecasts per agent."""
    p = p[:,:,FIRST:]
    side = signs(p, ties[None,:,None])
    metrics = summaries(p,side)
    # Only one issue per listener can move at each step. Do not average
    # over the two unchanged issues when estimating the size of a revision.
    moves = np.abs(np.diff(p,axis=2)).sum(-1)*100
    flips = np.diff(side,axis=2) != 0
    distance = moves.sum((1,2,3))
    net = np.abs(p[:,:,-1]-p[:,:,0]).sum((1,2,3))*100
    return dict(move_pp=moves.mean((1,2,3)), early_move_pp=moves[:,:,:6].mean((1,2,3)),
        late_move_pp=moves[:,:,-WINDOW:].mean((1,2,3)),
        net_fraction=np.divide(net,distance,out=np.zeros_like(net),where=distance>0),
        reversals=flips.sum((1,2,3,4)), late_reversals=flips[:,:,-WINDOW:].sum((1,2,3,4)),
        stable=(~flips[:,:,-WINDOW:].any((2,3,4))).sum(1),
        gap_pp=metrics["mean_gap"][:,:,-1].mean(1),
        **{str(k):(metrics["phase"][:,:,-1]==j).sum(1) for j,k in enumerate(LABELS)})


def project(data, a, sigma, start_mu, opinion, trust, noisy, batch=128):
    rng = np.random.default_rng(73214)
    samples = []
    for i in range(0,len(a),batch):
        sl = slice(i,i+batch)
        errors = None
        if noisy:
            shape=(len(a[sl]),len(data["state"]),END-FIRST,3)
            errors = rng.standard_t(4,size=shape)*sigma[sl,None,None,None]/100
        path = roll(data, 0., a=a[sl], learn=trust, opinion_gain=opinion, noise=start_mu[sl],
                    warmup=FIRST, autonomous=True, innovations=errors)
        samples.append(measures(path,data["ties"]))
    return {k:np.concatenate([r[k] for r in samples]) for k in samples[0]}


def samples(fit, prior, n):
    rng = np.random.default_rng(56212)
    posterior,_ = fit.posterior(**PRIORS[prior])
    nodes = select_nodes(posterior,n,rng)
    starts = matrices(draw_pairs(fit,nodes,rng), fit.peers)
    return fit.grid.axes[0][nodes[:,0]],fit.grid.axes[1][nodes[:,1]],starts


def report(out, data, kernel, rows, n):
    schedule = panel()
    p,ties=states()
    observed=measures(p[None],ties)
    table=[dict(prior="Luna",rule="observed",draws=1,
                **{k:v[0] for k,v in observed.items()})]
    intervals=[]
    choices = {prior:selected(rows,prior) for prior in PRIORS}
    pairs = sorted({(r["opinion"],r["trust"]) for picks in choices.values()
                    for r in picks.values()},reverse=True)
    for opinion,trust in pairs:
        print("Refining",opinion,trust,flush=True)
        fit=fit_rates(kernel,data,opinion,trust,Grid())
        for prior,picks in choices.items():
            for rule,r in picks.items():
                if (opinion,trust)!=(r["opinion"],r["trust"]):
                    continue
                params=describe(fit,prior)
                if prior=="free" and rule=="unit":
                    # Preserve the exact benchmark and seeds from the preceding analysis.
                    with np.load(ROOT/"joint/results/student/adjusted/draws.npz") as f:
                        draws=f["a"],f["sigma"],f["mu_index"]*f["step"]
                else:
                    draws=samples(fit,prior,n)
                for noisy in (False,True):
                    result=project(schedule,*draws,opinion,trust,noisy)
                    key=dict(prior=prior,rule=rule,noise=noisy,draws=len(result["mixed"]))
                    table.append(dict(**params,rule=rule,noise=noisy,draws=key["draws"],
                                      **{k:v.mean() for k,v in result.items()}))
                    for metric,values in result.items():
                        lo,hi=np.quantile(values,[.025,.975])
                        intervals.append(dict(**key,metric=metric,lo=lo,hi=hi,
                            mean=values.mean(),actual=observed[metric][0],
                            at_least_observed=(values>=observed[metric][0]).mean()))
        write_csv(out/"forecast.csv", table)
        write_csv(out/"intervals.csv",intervals)
        del fit


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--reuse-scan",action="store_true")
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    kernel,data=Kernel(),cohort("adjusted")
    if args.reuse_scan:
        with (args.out/"calibration.csv").open() as source:
            rows=[{k:v if k=="prior" else float(v) for k,v in row.items()}
                  for row in csv.DictReader(source)]
    else:
        rows=scan(kernel,data,args.out)
    report(args.out,data,kernel,rows,4096)
