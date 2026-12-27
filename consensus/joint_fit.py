"""Reanalyze all five Luna protocols, including whole-group predictive comparisons."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from .fit import write_csv
from .triads import NAMES
from .joint import (ROOT, CONDITIONS, Kernel, Fit, Grid, cohort, summarize,
                    select_nodes, draw_pairs, matrices, forecast_draws)

RESTRICTIONS = ("free", "center_zero", "width_one", "original")
SHIFTS = ("signed", "zero", "positive")


def discrete_masses(grid, joint):
    """Nested model marginals from a single joint integral, using the same nuisance priors."""
    a, _, b, w = grid.axes
    abw = joint.sum(1)
    center = len(b)//2
    one = np.flatnonzero(np.isclose(w, 1.))[0]
    by_shift = np.stack([abw.sum((1, 2)), abw[:, center].sum(1),
                         abw[:, :, one].sum(1), abw[:, center, one]])
    mid = len(a)//2
    return np.column_stack([by_shift.sum(1), by_shift[:, mid],
                            by_shift[:, mid+1:].sum(1)+.5*by_shift[:, mid]])


def evidence_table(grid, p, z, prior_mass):
    masses = discrete_masses(grid, p)
    if np.any(masses == 0):
        raise ArithmeticError("Model mass underflow")
    return z+np.log(masses/prior_mass)


def draw_shift(p, shift, grid, n, rng):
    """Condition hyperparameter draws on a point null or the positive half space."""
    mid = grid.shape[0]//2
    if shift == "zero":
        nodes = select_nodes(p[mid:mid+1], n, rng)
        nodes[:, 0] = mid
        return nodes
    if shift == "positive":
        p[mid] *= .5
        try:
            nodes = select_nodes(p[mid:], n, rng)
            nodes[:, 0] += mid
            return nodes
        finally:
            p[mid] *= 2
    return select_nodes(p, n, rng)


def predictive(fit, out, evidence, prior_mass, n, seed):
    """The ratio of integrated likelihoods gives the joint predictive log density."""
    grid, data = fit.grid, fit.data
    n_groups = len(fit.design)
    scores, rows, preds = [], [], []
    errors = np.empty((n_groups, 3))
    for g in range(n_groups):
        # Subtract the likelihood of the complete held-out group before using
        # its initial reports. The stored difference also restores these reports.
        prob, z = fit.posterior(group=g)
        score = evidence-evidence_table(grid, prob, z, prior_mass)
        scores.append(score)
        for j, shift in enumerate(SHIFTS):
            rng = np.random.default_rng([seed, g, j])
            nodes = draw_shift(prob, shift, grid, n, rng)
            # Split for bounded memory. Nodes are sorted, so aggregate before scoring.
            pred = np.zeros((6, 3))
            for block in np.array_split(nodes, max(1, n//1024)):
                pred += forecast_draws(fit, g, block, rng).sum(0)/n
            true = data["post"][g, 3:]
            errors[g, j] = np.mean((100*(true-pred))**2)
            for (t, r), y in np.ndenumerate(true):
                preds.append(dict(group=g+1, round=t+4, listener=NAMES[r], model=shift,
                                  observed_pp=100*y, prediction_pp=100*pred[t, r]))
            for i, family in enumerate(RESTRICTIONS):
                rows.append(dict(group=g+1, family=family, shift=shift,
                                 log_score=score[i, j], gain_vs_zero=score[i, j]-score[i, 1],
                                 rmse_pp=np.sqrt(errors[g, j]) if i == 0 else None))
        del prob
    scores = np.array(scores)
    write_csv(out/"folds.csv", rows)
    write_csv(out/"predictions.csv", preds)
    results = {}
    for i, family in enumerate(RESTRICTIONS):
        res = {}
        for j, shift in enumerate(SHIFTS):
            delta = scores[:, i, j]-scores[:, i, 1]
            res[shift] = dict(log_score=scores[:, i, j].sum(), gain=delta.sum(),
                              se=np.std(delta, ddof=1)*np.sqrt(n_groups),
                              improved=int((delta>0).sum()))
            if i == 0:
                res[shift]["rmse_pp"] = np.sqrt(errors[:, j].mean())
        results[family] = res
    return results


def empirical(x):
    return dict(mean=x.mean(), sd=x.std(), quantiles=np.percentile(x, [2.5,5,50,95,97.5]).tolist())


def matrices_report(fit, p, out, draws, seed):
    rng = np.random.default_rng(seed)
    grid = fit.grid
    nodes = select_nodes(p, draws, rng)
    ordered = draw_pairs(fit, nodes, rng)
    mu = matrices(ordered, fit.peers)
    # Store integer lattice coordinates with a scale, preserving every joint draw.
    np.savez_compressed(out/"draws.npz", mu_index=np.rint(mu/grid.step).astype(np.int16),
                        step=grid.step, **{k: x[nodes[:, j]] for j, (k, x) in
                        enumerate(zip(("a","sigma","center","width"), grid.axes))})
    rows = []
    for g in range(len(fit.design)):
        for r in range(3):
            for e in range(3):
                if r == e:
                    continue
                x = mu[:, g, r, e]
                lo, hi = np.percentile(x, [2.5, 97.5])
                rows.append(dict(group=g+1, listener=NAMES[r], speaker=NAMES[e],
                                 mean=x.mean(), sd=x.std(), lo=lo, hi=hi,
                                 p_trusting=np.mean(x<0)+.5*np.mean(x==0),
                                 mean_reliability=ndtr(-x/np.sqrt(2)).mean()))
    write_csv(out/"edges.csv", rows)
    sample = ordered.mean((1,2,3))
    return dict(mean_initial=empirical(sample), sd_initial=empirical(ordered.std((1,2,3))),
                p_realized_near_zero=np.mean(np.abs(sample)<=.1),
                edges_excluding_zero=sum(int(r["lo"]>0 or r["hi"]<0) for r in rows))


def report(fit, out, draws=4096, predictive_draws=4096, seed=56212):
    out.mkdir(parents=True, exist_ok=True)
    grid = fit.grid
    prior_mass = discrete_masses(grid, np.exp(grid.prior()))
    p, z = fit.posterior()
    result = dict(shape=grid.shape, draws=draws, predictive_draws=predictive_draws, seed=seed,
                  joint=summarize(grid, p))
    result["sample"] = matrices_report(fit, p, out, draws, seed)
    evidence = evidence_table(grid, p, z, prior_mass)
    result["evidence"] = {family:dict(log_bf_positive_vs_zero=row[2]-row[1],
            log_bf_signed_vs_zero=row[0]-row[1], log_bf_vs_free_signed=row[0]-evidence[0,0])
            for family, row in zip(RESTRICTIONS, evidence)}
    a, s, b, w = grid.axes
    np.savez_compressed(out/"marginals.npz", a=a, sigma=s, center=b, width=w,
                        a_center=p.sum((1,3)), center_width=p.sum((0,1)),
                        a_width=p.sum((1,2)), sigma_mass=p.sum((0,2,3)))
    del p
    result["predictive"] = predictive(fit, out, evidence, prior_mass, predictive_draws, seed+1)
    checks = dict(center_zero=dict(center=0), width_one=dict(width=1),
                  original=dict(center=0, width=1), skeptical=dict(scale=.5),
                  flat=dict(scale=np.inf, spread=np.inf))
    result["sensitivity"] = {}
    for key, model in checks.items():
        post, _ = fit.posterior(**model)
        result["sensitivity"][key] = summarize(grid, post)
        del post
    (out/"summary.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT/"joint/results")
    ap.add_argument("--conditions", nargs="+", default=CONDITIONS, choices=CONDITIONS)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--student", action="store_true", help="Fit Student t(4) innovations in a separate subdirectory")
    ap.add_argument("--draws", type=int, default=4096)
    ap.add_argument("--predictive-draws", type=int, default=4096)
    args = ap.parse_args()
    kernel = Kernel()
    for name in args.conditions:
        fit = Fit(kernel, cohort(name), workers=args.workers, robust=args.student)
        dest = args.out/"student" if args.student else args.out
        res = report(fit, dest/name, args.draws, args.predictive_draws)
        print(name, res["joint"], res["predictive"]["free"], flush=True)
        del fit


if __name__=="__main__":
    main()
