"""Sensitivity to residual tails, trust dynamics, prior support and grid spacing."""
import argparse
from functools import cached_property
from pathlib import Path

import numpy as np

from .fit import write_csv
from .joint import ROOT, Kernel, Grid, Fit, cohort, summarize
from .joint_fit import discrete_masses, evidence_table


class Local(Grid):
    """High resolution near the primary modes. For numerical checks only."""
    @cached_property
    def axes(self):
        if self.step == .025:
            return (np.arange(-24,25)*self.da, np.geomspace(3.6,9.,self.ns),
                    np.arange(-30,31)*self.step, np.arange(69)*self.step)
        return (np.arange(-10,29)*self.da, np.geomspace(1.32,2.8,self.ns),
                np.arange(-48,49)*self.step, np.arange(65)*self.step)


def compare(kernel, out, workers):
    rows = []
    coarse = Grid(.1, .05, 45, 2.4)
    for arm in ("adjusted", "paired", "equal", "main", "unprompted"):
        models = [("coarse", coarse, {}), ("student4", coarse, {"robust":True}),
                  ("half_trust_rate", coarse, {"learn":.5}), ("static", coarse, {"learn":0.})]
        if arm in ("adjusted", "paired"):
            models.append(("local_refinement", Local(.025,.025,37), {}))
        if arm == "equal":
            models.append(("local_refinement", Local(.0125,.0125,37), {}))
        if arm == "unprompted":
            models.append(("wider", Grid(.1,.05,45,3.), {}))
        for name, grid, kwargs in models:
            fit = Fit(kernel, cohort(arm), grid, workers=workers, **kwargs)
            p, z = fit.posterior()
            stats = summarize(grid, p)
            row = dict(arm=arm, check=name, a=stats["a"]["mean"], sd_a=stats["a"]["sd"],
                       p_positive=stats["p_positive"], center=stats["center"]["mean"],
                       width=stats["width"]["mean"], p_neutral=stats["p_center_near_zero"])
            if name != "local_refinement":
                prior = discrete_masses(grid, np.exp(grid.prior()))
                e = evidence_table(grid, p, z, prior)
                row["log_bf_positive_zero"] = e[0,2]-e[0,1]
                scores = []
                for g in range(len(fit.design)):
                    test, lz = fit.posterior(g)
                    scores.append(e-evidence_table(grid, test, lz, prior))
                scores = np.array(scores)
                row["signed_score"] = scores[:,0,0].sum()
                row["positive_vs_zero"] = (scores[:,0,2]-scores[:,0,1]).sum()
            rows.append(row)
            print(arm, name, round(row["center"],3), round(row["a"],3), flush=True)
            del fit, p
        write_csv(out/"sensitivity.csv", rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT/"joint/results")
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    compare(Kernel(), args.out, args.workers)
