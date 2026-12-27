"""Estimate the two coordinates of a population with unit uniform half-width."""
import argparse
import json
from functools import cached_property
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from .fit import write_csv
from .initial_trust import panels, signs
from .joint import Fit, Grid, Kernel, ROOT, forecast_draws, select_nodes, summarize
from .map_surface import OUT
from .triads import NAMES

DEFAULT = ROOT/"initial_trust/groups"
MODELS = dict(symmetric=dict(center=0., shift="zero"), trust=dict(shift="zero"),
              agreement=dict(center=0.), both={})


class PhaseGrid(Grid):
    """The integration kernel requires all smaller squares to evaluate the unit square."""
    @cached_property
    def axes(self):
        a, scale, b, w = super().axes
        j = np.flatnonzero(np.isclose(w, 1.))
        if len(j) != 1:
            raise ValueError("The quadrature must contain d=1")
        return a, scale, b, w[:j[0]+1]


def priors(grid):
    # Retain only the d=1 likelihood and nuisance scale in every comparison.
    return {key: grid.prior(width=1., **constraints)[..., -1].copy()
            for key, constraints in MODELS.items()}


def posterior(fit, prior, group=None):
    score = fit.full[..., -1]+prior
    if group is not None:
        score += fit.diff[group, ..., -1]
    z = float(logsumexp(score))
    return np.exp(score-z), z


def nodes(p, grid, n, rng):
    indices = select_nodes(p, n, rng)
    return np.column_stack([indices, np.full(n, grid.shape[-1]-1, np.int32)])


def estimates(fit, prior, out=None):
    grid = fit.grid
    results, mass = {}, []
    for name, weight in prior.items():
        p, z = posterior(fit, weight)
        padded = np.zeros(grid.shape)
        padded[..., -1] = p
        s = summarize(grid, padded)
        del padded
        stats = {k:s[k] for k in ("a","center","sigma","correlation","p_center_near_zero")}
        stats["p_positive"] = s["p_positive"] if "shift" not in MODELS[name] else 0.
        stats["log_evidence"] = z
        results[name] = stats
        if out is not None:
            joint = p.sum(1)
            for ia, ib in zip(*np.where(joint > 1e-12)):
                mass.append(dict(model=name, a=grid.axes[0][ia],
                                 mean_mu=grid.axes[2][ib], mass=joint[ia,ib]))
    if out is not None:
        write_csv(out/"joint.csv", mass)
    return results


def predict(fit, g, nd, autonomous):
    rng = np.random.default_rng([54231,g,2])
    parts = [forecast_draws(fit, g, block, rng, autonomous=autonomous)
             for block in np.array_split(nd, 4)]
    return np.concatenate(parts)


def score(fit, prior, results, mode):
    rows, details, collective = [], [], []
    for g in range(len(fit.design)):
        actual = fit.data["post"][g,3:]
        group = fit.data["state"][g]
        ties = fit.data["ties"][g]
        def unanimous(prob):
            side = signs(prob, ties)
            return (side == side[..., :1, :]).all(-2)
        initial, final = unanimous(group[3]), unanimous(group[-1])
        for name, weight in prior.items():
            if mode == "fixed" and name != "both":
                continue
            p, z = posterior(fit, weight, g)
            nd = nodes(p, fit.grid, 4096, np.random.default_rng([11783,g,2]))
            pred = predict(fit, g, nd, False).mean(0)
            future = unanimous(predict(fit, g, nd, True))
            prob = future.mean(0)
            key = name if mode == "updating" else "fixed_trust"
            rows.append(dict(group=g+1, model=key,
                log_score=results[name]["log_evidence"]-z,
                mse_pp2=np.mean((100*(pred-actual))**2),
                issue_brier=np.mean((prob-final)**2),
                full_probability=future.all(1).mean(), observed_full=int(final.all())))
            for i in range(3):
                collective.append(dict(group=g+1,model=key,issue=i+1,
                    unanimous_r3=int(initial[i]),unanimous_r9=int(final[i]),predicted=prob[i]))
            for t,r in np.ndindex(actual.shape):
                details.append(dict(group=g+1,model=key,round=t+4,listener=NAMES[r],
                    observed_pp=100*actual[t,r],prediction_pp=100*pred[t,r]))
    return rows, details, collective


def compare(rows):
    def vals(name,key):
        return np.array([r[key] for r in rows if r["model"] == name])
    report = {}
    for key in (*MODELS, "fixed_trust"):
        delta = vals("both","log_score")-vals(key,"log_score")
        report[key] = dict(log_score=vals(key,"log_score").sum(),
            rmse_pp=np.sqrt(vals(key,"mse_pp2").mean()),
            expected_consensus=vals(key,"full_probability").sum(),
            issue_brier=vals(key,"issue_brier").mean(),
            both_minus_model=delta.sum(), se=delta.std(ddof=1)*np.sqrt(len(delta)),
            wins_for_both=int((delta > 0).sum()))
    return report


def population(root, *, through=None):
    paths = sorted(root.glob("g[0-9]*"))
    designs = [json.loads((path/"design.json").read_text()) for path in paths]
    if len(designs)<2 or len({d["seed"] for d in designs}) != len(paths):
        raise ValueError("Use at least two distinct group seeds")
    sources = {d["source"] for d in designs}
    if len(sources)!=1 or any("briefing" in d for d in designs):
        raise ValueError("Use a single unprompted population")
    return panels(root,through=through), dict(source=sources.pop(), groups=len(paths),
                                             half_width=1, seeds=[d["seed"] for d in designs])


def run(out=OUT, root=DEFAULT):
    data, meta = population(root)
    out.mkdir(parents=True, exist_ok=True)
    grid = PhaseGrid()
    prior = priors(grid)
    kernel = Kernel()
    rows, details, collective = [], [], []
    for mode, learn in (("updating",1.), ("fixed",0.)):
        print("Fitting", mode, meta["source"], flush=True)
        fit = Fit(kernel, data, grid, robust=True, learn=learn)
        stats = estimates(fit, prior, out if learn else None)
        (out/(mode+".json")).write_text(json.dumps(stats,indent=2,allow_nan=False)+"\n")
        folds, preds, outcomes = score(fit,prior,stats,mode)
        del fit
        rows.extend(folds)
        details.extend(preds)
        collective.extend(outcomes)
    write_csv(out/"folds.csv",rows)
    write_csv(out/"predictions.csv",details)
    write_csv(out/"collective.csv",collective)
    summary = compare(rows)
    for name, value in (("comparison",summary),("population",meta)):
        (out/(name+".json")).write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
    print(summary,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--groups",type=Path,default=DEFAULT)
    ap.add_argument("--out",type=Path)
    args=ap.parse_args()
    if args.groups.resolve()!=DEFAULT.resolve() and (not args.out or args.out.resolve()==OUT.resolve()):
        ap.error("Use a separate --out directory for a new population")
    run(args.out or OUT,args.groups)
