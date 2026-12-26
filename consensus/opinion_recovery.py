"""Conditional simulation check using the actual prior opinions and binary votes."""
import argparse
from pathlib import Path

import numpy as np

from .fit import write_csv
from .latent import candidates, dataset, families, grid_scores, rmse, select, simulate


def recovery(root, repeats=30, seed=20261226):
    """Original rates, continuous random initial means, zero or two-point report noise."""
    _, train, p, votes, _ = dataset(root)
    pars = candidates(rates=(1.,))
    eligible = families(pars)
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(repeats):
        m = rng.uniform(-1, 1, size=(1, len(p), 1))
        errors = rng.normal(size=p.shape)
        for truth in (-.5, 0., .5):
            observed = simulate(p, votes, np.array([[truth, 1, 1]]), m)[0, :, 0]
            for sigma in (0., 2.):
                y = np.clip(observed+errors*sigma/100, 0, 1)
                losses, starts = grid_scores(p, votes, y, pars)
                tr = losses[:, train].mean(axis=1)
                signed, null, pos = [select(tr, eligible[name]) for name in
                                     ("signed", "original", "nonnegative")]
                test = np.repeat(~train, 2)
                rows.append(dict(replicate=r, true_a=truth, noise_sd_pp=sigma,
                                 fitted_a=pars[signed, 0], nonnegative_a=pars[pos, 0],
                                 initial_mu_rmse=np.sqrt(np.mean((starts[signed, test]-m[0, test, 0])**2)),
                                 improvement_pp=rmse(losses[null, ~train])-rmse(losses[pos, ~train])))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=30)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Use at least one replicate")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows = recovery(args.root, args.repeats)
    write_csv(args.out, rows)
    for sd in (0., 2.):
        for truth in (-.5, 0., .5):
            sample = [r for r in rows if r["noise_sd_pp"] == sd and r["true_a"] == truth]
            est = np.array([r["fitted_a"] for r in sample])
            err = np.mean([r["initial_mu_rmse"] for r in sample])
            print(f"Noise {sd:.1f} pp, a={truth:+.1f}: median a {np.median(est):+.2f}, "
                  f"mean absolute error {np.mean(abs(est-truth)):.3f}, initial mu RMSE {err:.3f}")


if __name__ == "__main__":
    main()
