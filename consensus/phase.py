"""Monte Carlo phase scan. Common initial states and schedules within each seed."""
import argparse
from pathlib import Path

import numpy as np

from .fit import write_csv
from .model import METRICS, Society, metrics
from .protocol import design


def sweep(values, seeds, n, k, p, steps, geometry, checkpoints, batch_size=32):
    values = np.asarray(values, dtype=float)
    if len(seeds) < 2 or batch_size < 1 or not np.all(np.isfinite(values)):
        raise ValueError("Use >=2 seeds, positive batch size and finite shifts")
    if len(np.unique(values)) != len(values) or 0 not in values:
        raise ValueError("Use distinct parameter values and include a=0 for paired differences")
    if not checkpoints or min(checkpoints) < 0 or max(checkpoints) > steps:
        raise ValueError("Checkpoints must lie within the simulation horizon")
    checkpoints = sorted(set([0, *checkpoints, steps]))
    outputs = []
    for start in range(0, len(seeds), batch_size):
        block = seeds[start:start+batch_size]
        designs = [design(seed, n, k, p, steps, geometry) for seed in block]
        schedule = np.array([d["schedule"] for d in designs])
        # Row order is replicate, then a. Reuse every random draw across a.
        sims = Society([d for d in designs for _ in values], np.tile(values, len(block)))
        rows = []
        for t in range(steps+1):
            if t in checkpoints:
                m = metrics(sims.positive()).reshape(len(block), len(values), -1)
                rows.append(m)
            if t != steps:
                sims.step(*np.repeat(schedule[:, t], len(values), axis=0).T)
        outputs.append(np.stack(rows, axis=1))
    # Each seed contributes exactly one observation at each (time, a).
    array = np.concatenate(outputs)
    paired = array - array[:, :, [np.where(values == 0)[0][0]]]
    result = []
    for t, time in enumerate(checkpoints):
        for j, a in enumerate(values):
            row = dict(geometry=geometry, n=n, k=k, p=p, step=time,
                       updates_per_agent=time/n, a=a, replicates=len(seeds),
                       first_seed=seeds[0])
            for m, label in enumerate(METRICS):
                for prefix, data in (("", array), ("delta_", paired)):
                    vals = data[:, t, j, m]
                    row[prefix+label] = float(vals.mean())
                    row[prefix+label+"_se"] = float(vals.std(ddof=1)/np.sqrt(len(vals)))
            result.append(row)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--grid", nargs="+", type=float,
                    default=[-1, -.5, -.25, 0, .1, .25, .5, 1, 1.5, 2])
    ap.add_argument("--geometry", choices=["axes", "sphere"], default="sphere")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--p", type=int, default=6)
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--checkpoints", nargs="+", type=int)
    ap.add_argument("--replicates", type=int, default=64)
    ap.add_argument("--first-seed", type=int, default=10000)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()
    times = args.checkpoints or [args.steps//10, args.steps//2, args.steps]
    seeds = list(range(args.first_seed, args.first_seed+args.replicates))
    summary = sweep(args.grid, seeds, args.n, args.k, args.p, args.steps,
                    args.geometry, times, args.batch_size)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.out, summary)
    for r in summary:
        if r["step"] == args.steps:
            print(f"a={r['a']:+.3f}   pair={r['pair_agreement']:.3f}   "
                  f"unanimous issues={r['unanimous_fraction']:.3f}   "
                  f"full consensus={r['full_consensus']:.3f}")


if __name__ == "__main__":
    main()
