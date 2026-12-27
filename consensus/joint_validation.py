"""Parameter recovery with noisy, interacting triads and known initial trust distributions."""
import argparse
from pathlib import Path

import numpy as np

from .fit import write_csv
from .initial_trust import signs, roll
from .joint import ROOT, Fit, Kernel, Grid, cohort, summarize

# Each row gives the population center, uniform half-width, shift and noise in points.
CASES = [(0., 1., 0., 6.), (0., 1., .6, 6.), (-.4, 1., 0., 3.),
         (-.4, 1., .6, 3.), (0., 0., 0., 3.), (0., 1., -.6, 6.)]


def synthetic(data, center, width, a, sigma, rng):
    """Simulate from the conditional update law, feeding noisy opinions into later votes."""
    panel = {k: v.copy() for k, v in data.items()}
    state, pre, post = panel["state"], panel["pre"], panel["post"]
    mu = rng.uniform(center-width, center+width, size=(len(state), 3, 3))
    clipped = 0
    for t in range(9):
        i = t%3
        pre[:, t] = state[:, t, :, i]
        side = signs(pre[:, t], panel["ties"][:, :, i])
        panel["vote"][:, t] = np.take_along_axis(side, panel["speaker"][:, t], axis=1)
        p = roll(panel, 0., a=a, noise=mu)[0, :, t]
        p += panel["shown"][:, t]*rng.normal(0, sigma/100, size=p.shape)
        # Natural censoring at 0 and 100 is rare. Count it explicitly.
        clipped += int(np.count_nonzero((p<0)|(p>1)))
        post[:, t] = np.clip(p, 0., 1.)
        state[:, t+1] = state[:, t]
        state[:, t+1, :, i] = post[:, t]
    return panel, mu, clipped


def recovery(kernel, out, repeats=24, workers=3):
    data = cohort("unprompted")
    rows = []
    grid = Grid(.1, .1, 35, 1.5)
    for rep in range(repeats):
        for c, (center, width, a, sigma) in enumerate(CASES):
            # Same raw uniform and Gaussian draws across settings within a replicate.
            rng = np.random.default_rng([121735, rep])
            panel, mu, clips = synthetic(data, center, width, a, sigma, rng)
            fit = Fit(kernel, panel, grid, workers=workers, folds=False)
            r = summarize(grid, fit.posterior()[0])
            row = dict(case=c, replicate=rep, true_center=center, true_width=width, true_a=a,
                       true_sigma=sigma, sample_mu=mu[:, ~np.eye(3, dtype=bool)].mean(),
                       clips=clips, p_positive=r["p_positive"],
                       p_near_zero=r["p_center_near_zero"], p_narrow=r["p_width_below_point2"])
            for k in ("center", "a", "width", "sigma"):
                row[k] = r[k]["mean"]
                row[k+"_lo"], row[k+"_hi"] = r[k]["quantiles"][::4]
            rows.append(row)
        if rep%4 == 3:
            print("Replicates", rep+1, flush=True)
    write_csv(out/"recovery.csv", rows)
    summary = []
    for c, case in enumerate(CASES):
        part = [row for row in rows if row["case"]==c]
        row = dict(case=c, runs=len(part), clips=sum(r["clips"] for r in part))
        for k in ("center", "width", "a", "sigma"):
            val = part[0]["true_"+k]
            row["true_"+k] = val
            row[k] = np.mean([r[k] for r in part])
            row[k+"_mae"] = np.mean([abs(r[k]-val) for r in part])
            row[k+"_covered"] = sum(int(r[k+"_lo"]<=val<=r[k+"_hi"]) for r in part)
        row["positive_95"] = sum(int(r["p_positive"]>.95) for r in part)
        row["mean_p_narrow"] = np.mean([r["p_narrow"] for r in part])
        summary.append(row)
    write_csv(out/"recovery_summary.csv", summary)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT/"joint/results")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=24)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    recovery(Kernel(), args.out, args.repeats, args.workers)
