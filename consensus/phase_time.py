"""Fit every society only through a common cutoff and project all subsequent votes."""
import argparse
import json
from pathlib import Path

import numpy as np

from .fit import write_csv
from .initial_trust import roll, signs
from .joint import Fit, Kernel, draw_pairs, matrices
from .phase_fit import DEFAULT, OUT, PhaseGrid, estimates, nodes, population, posterior, priors


class PrefixKernel(Kernel):
    """Keep the existing quadrature, omitting every likelihood factor after the split."""
    def __init__(self, cut):
        if cut not in (3, 6):
            raise ValueError("Use a complete three-issue cycle and leave future rounds")
        super().__init__()
        self.cut = cut

    def residuals(self, *args, **kwargs):
        r = super().residuals(*args, **kwargs)
        # The one withheld vote per receiver is in the first three rounds.
        # Zero residuals have unit kernel weight for all possible initial pairs.
        r[..., self.cut-1:] = 0.
        return r

    def evaluate(self, errors, grid, robust=False):
        result = super().evaluate(errors, grid, robust)
        normalizer = np.log((.375 if robust else 1/np.sqrt(2*np.pi))/grid.axes[1])
        missing = 3*(9-self.cut)*normalizer[:,None,None]
        result[0] -= len(errors)*missing
        result[1:] += missing
        return result


def redact(panel, cut):
    """Future questions, speakers, visibility and fixed tie conventions are public."""
    data = {k:v.copy() for k,v in panel.items()}
    data["state"][:,cut+1:] = .5
    for key in ("pre","post","vote"):
        data[key][:,cut:] = 1 if key=="vote" else .5
    return data


def copy_fraction(data, cut):
    shown = data["shown"][:,:cut]
    p = data["pre"][:,:cut][shown]
    dx = (1+data["vote"][:,:cut][shown])/2-p
    dy = data["post"][:,:cut][shown]-p
    return float(np.clip(dx@dy / max(dx@dx,1e-15),0,1))


def forecasts(data, cut, grid, count, summaries):
    """All data passed to this function have already been redacted."""
    opts = dict(autonomous=True,warmup=cut)
    rate = copy_fraction(data, cut)
    summaries["copy_fraction"] = rate
    yield "persistence", roll(data,0.,copy_rate=0.,**opts)
    yield "copy", roll(data,0.,copy_rate=rate,**opts)
    kernel, prior = PrefixKernel(cut), priors(grid)
    for learn in (1.,0.):
        fit = Fit(kernel,data,grid,robust=True,learn=learn,folds=False)
        use = prior if learn else {"both":prior["both"]}
        results = estimates(fit,use)
        for key,weight in use.items():
            label = key if learn else "fixed_trust"
            summaries[label] = results[key]
            prob,_ = posterior(fit,weight)
            rng = np.random.default_rng([81249,cut])
            nd = nodes(prob,grid,count,rng)
            initial = matrices(draw_pairs(fit,nd,rng),fit.peers)
            shift = grid.axes[0][nd[:,0]]
            opts_model = dict(a=shift,learn=learn,noise=initial,**opts)
            yield label, roll(data,0.,**opts_model)
            # Sensitivity to interpreting rating residuals as innovations in the state.
            sigma = grid.axes[1][nd[:,1]]
            eps = rng.standard_t(4,(count,len(fit.design),9-cut,3))*sigma[:,None,None,None]/100
            yield label+"_noise", roll(data,0.,innovations=eps,**opts_model)
        del fit


def unanimous(prob,ties):
    side = signs(prob,ties)
    return (side==side[...,:1,:]).all(-2)


def strict_consensus(prob):
    """Require three strictly concordant ratings per issue, leaving the relay unchanged."""
    return (((prob>.5).all(-2)) | ((prob<.5).all(-2))).all(-1)


def evaluate(panel, cut, key, path, *, score=True):
    """Summarize paths first. Only a completed experiment can supply observed values."""
    ties = panel["ties"]
    start = unanimous(panel["state"][:,cut],ties)
    rows, groups, issues, ratings = [], [], [], []
    mean = path.mean(0)
    for t in range(cut+1,10):
        i = (t-1)%3
        sim = unanimous(path[:,:,t],ties)
        strict = strict_consensus(path[:,:,t]).mean(0)
        q, f = sim.mean(0), sim.all(2).mean(0)
        counts = sim.all(2).sum(1)
        row = dict(cut=cut,model=key,round=t,consensus=f.sum(),
                   count_p025=np.quantile(counts,.025,method="inverted_cdf"),
                   count_p975=np.quantile(counts,.975,method="inverted_cdf"),
                   unanimous=q.sum(),divided=(~start).sum(),resolved=q[~start].sum(),
                   strict_consensus=strict.sum())
        if score:
            actual = panel["state"][:,t]
            y = unanimous(actual,ties)
            strict_y = strict_consensus(actual)
            err = 100*(mean[:,t,:,i]-actual[:,:,i])
            row.update(observed_consensus=y.all(1).sum(),observed_strict=strict_y.sum(),
                       group_brier=np.mean((f-y.all(1))**2),issue_brier=np.mean((q-y)**2),
                       observed_unanimous=y.sum(),observed_resolved=y[~start].sum(),
                       divided_brier=np.mean((q[~start]-y[~start])**2) if (~start).any() else None,
                       rmse_pp=np.sqrt(np.mean(err**2)))
        rows.append(row)
        for g in range(len(f)):
            for r in range(3):
                rating=dict(cut=cut,model=key,round=t,group=g+1,listener="JKL"[r],
                            prediction_pp=100*mean[g,t,r,i])
                if score:
                    rating.update(observed_pp=100*actual[g,r,i])
                ratings.append(rating)
            if t==9:
                group=dict(cut=cut,model=key,group=g+1,predicted=f[g],strict_predicted=strict[g])
                if score:
                    group.update(observed=int(y[g].all()),group_brier=(f[g]-y[g].all())**2,
                                 issue_brier=np.mean((q[g]-y[g])**2),strict_observed=int(strict_y[g]))
                groups.append(group)
                for j in range(3):
                    issue=dict(cut=cut,model=key,group=g+1,issue=j+1,
                               initial=int(start[g,j]),predicted=q[g,j])
                    if score:
                        issue.update(observed=int(y[g,j]))
                    issues.append(issue)
    return rows,groups,issues,ratings


def run(out=OUT, root=DEFAULT, count=4096, *, forecast_only=None):
    panel,meta = population(root,through=forecast_only)
    score = forecast_only is None
    out.mkdir(parents=True,exist_ok=score)
    outputs = {name:[] for name in ("trajectory","groups","issues","ratings")}
    summary = dict(population=meta,draws=count)
    for cut in ((3,6) if score else (forecast_only,)):
        train = redact(panel,cut)
        stats = {}
        summary[str(cut)] = stats
        for key,path in forecasts(train,cut,PhaseGrid(),count,stats):
            values = evaluate(panel,cut,key,path,score=score)
            for entries,block in zip(outputs.values(),values,strict=True):
                entries.extend(block)
            print(cut,key,values[0][-1],flush=True)
    for name,rows in outputs.items():
        write_csv(out/("time_"+name+".csv"),rows)
    (out/"time_fit.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--groups",type=Path,default=DEFAULT)
    cli.add_argument("--out",type=Path,default=OUT)
    cli.add_argument("--forecast-only",type=int,choices=(3,6),
                     help="Require logs paused at this round and save unscored predictions in a new directory")
    args = cli.parse_args()
    if args.groups.resolve()!=DEFAULT.resolve() and args.out.resolve()==OUT.resolve():
        cli.error("Give each population a separate --out")
    if args.forecast_only is not None and args.out.exists():
        cli.error("Use a new --out directory to preserve previous forecasts")
    run(args.out,args.groups,forecast_only=args.forecast_only)
