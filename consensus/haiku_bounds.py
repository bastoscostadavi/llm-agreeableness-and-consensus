"""Check how the agreement limit and residual scale floor affect nine-round fits."""
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from tempfile import TemporaryDirectory
from functools import cached_property
from types import SimpleNamespace

import numpy as np

from .fit import write_csv
from .threshold import compile_kernel, inputs, run
from .joint import Fit, Kernel, ROOT
from .phase_fit import PhaseGrid, estimates, population, posterior, priors


@dataclass(frozen=True)
class WiderGrid(PhaseGrid):
    lower: float = .25

    @cached_property
    def axes(self):
        _, _, b, w = super().axes
        # Include all three floors as exact quadrature nodes, with denser
        # sampling near 1 where the original posterior touches its boundary.
        sigma = np.r_[np.geomspace(.25, .5, 31)[:-1], np.geomspace(.5, 1., 31)[:-1],
                      np.geomspace(1., 1.25, 25)[:-1], np.geomspace(1.25, 14., 61)]
        return np.arange(-90, 91)*.05, sigma[sigma >= self.lower], b, w


def scale_prior(grid):
    sigma = grid.axes[1]
    # Standard prior already halves the two endpoints. Reweight the
    # nonuniform log-scale spacing, preserving the prior's normalization.
    widths = np.gradient(np.log(sigma))
    weights = widths.copy()
    weights[[0, -1]] *= .5
    adjust = np.log(widths*(len(sigma)-1)/weights.sum())
    return priors(grid)["both"]+adjust[None, :, None]


def projection(configs):
    """Use the same new societies as phase_transfer, changing only the parameter draws."""
    with TemporaryDirectory() as tmp:
        kernel = compile_kernel(tmp)
        def simulate(j):
            return run(kernel, inputs(12, 85000+j, 24000), [24000], configs[j])[0, :, :2]
        with ThreadPoolExecutor(max_workers=4) as pool:
            return np.stack(list(pool.map(simulate, range(len(configs)))))


def check(root=ROOT/"haiku"):
    data, _ = population(root/"groups")
    grid = WiderGrid()
    fit = Fit(Kernel(), data, grid, robust=True, folds=False)
    results = {}
    draws, marginal = [], []
    for lower in (1., .5, .25):
        sub = WiderGrid(lower=lower)
        sigma = sub.axes[1]
        np.testing.assert_array_equal(sigma, grid.axes[1][-len(sigma):])
        part = SimpleNamespace(grid=sub, full=fit.full[:, -len(sigma):])
        prior = scale_prior(sub)
        stats = estimates(part, {"both": prior})["both"]
        results[str(lower)] = stats
        mass = posterior(part, prior)[0].sum(1)
        a, _, b, _ = sub.axes
        for shift, value in zip(a, mass.sum(1), strict=True):
            marginal.append(dict(floor=lower, a=shift, mass=value))
        rng = np.random.default_rng(76104)
        picks = rng.choice(mass.size, size=512, p=mass.ravel()/mass.sum())
        i, j = np.unravel_index(picks, mass.shape)
        draws.append(np.column_stack([np.ones(512), -b[j], a[i]]))
    samples = projection(np.stack(draws, axis=1))
    for stats, outcomes in zip(results.values(), samples.transpose(1, 0, 2), strict=True):
        consensus, polarized = outcomes.mean(0)
        stats["projection"] = dict(seeds=len(outcomes), consensus=consensus,
                                   polarization=polarized, mixed=1-consensus-polarized)
    write_csv(root/"results/shift_marginals.csv", marginal)
    (root/"results/bounds.json").write_text(json.dumps(results, indent=2)+"\n")


if __name__ == "__main__":
    check()
