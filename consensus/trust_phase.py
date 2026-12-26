"""Paired finite-time consensus experiment with shifted initial distrust."""
import argparse
from copy import copy
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from .fit import write_csv
from .model import METRICS, Society, metrics
from .protocol import design


def scan(seeds=range(10000, 10128), n=12, k=3, p=6, steps=6000,
         checkpoints=(0, 96, 600, 1200, 3000, 6000),
         centers=(0., .125, .25, .375, .50, .625, .75, 1., 1.5),
         shifts=(0., .1, .25, .5, 1., 1.5), widths=(1., 0.), batch=32):
    """Use exactly the reference sphere designs. d>0 sets E[mu_0] = -d."""
    configs = np.array([(w,d,a) for w in widths for d in centers for a in shifts])
    if len(seeds) < 2 or max(checkpoints)>steps or not {0,steps}.issubset(checkpoints):
        raise ValueError("Include both endpoints and at least two draws")
    if 0 not in centers or 0 not in shifts:
        raise ValueError("Need unshifted reference")
    count = len(configs)
    all_scores, starts = [], []
    off = ~np.eye(n, dtype=bool)
    for j in range(0, len(seeds), batch):
        block = seeds[j:j+batch]
        base = [design(seed,n,k,p,steps,"sphere") for seed in block]
        schedule = np.array([d["schedule"] for d in base])
        base_sim = Society(base)
        # Expand only after solving for w once per seed.
        sim = copy(base_sim)
        for key in ("x", "w", "C", "V", "mu"):
            setattr(sim, key, np.repeat(getattr(base_sim, key), count, axis=0))
        spread, center, sim.a = np.tile(configs,(len(block),1)).T
        sim.batch = np.arange(len(sim.w))
        sim.b = np.zeros_like(sim.a)
        sim.mu = spread[:,None,None]*sim.mu-center[:,None,None]
        sim.mu[:,~off] = 0
        starts.append(ndtr(-sim.mu[:,off]/np.sqrt(2)).mean(1).reshape(len(block),count))
        hist = []
        for t in range(steps+1):
            if t in checkpoints:
                hist.append(metrics(sim.positive()).reshape(len(block),count,-1))
            if t<steps:
                sim.step(*np.repeat(schedule[:,t],count,axis=0).T)
        all_scores.append(np.stack(hist,axis=1))
    scores = np.concatenate(all_scores)
    reliability = np.concatenate(starts).mean(0)
    output = []
    for t, step in enumerate(sorted(set(checkpoints))):
        for j,(width,center,a) in enumerate(configs):
            baseline = np.flatnonzero((configs == [width,0.,0.]).all(1))[0]
            vals = scores[:,t,j]
            row = dict(n=n,k=k,p=p,replicates=len(seeds),first_seed=seeds[0],step=step,
                       half_width=width,center=center,a=a,mean_q0=reliability[j],
                       full_count=int(vals[:,2].sum()))
            for m, key in enumerate(METRICS):
                diff=vals[:,m]-scores[:,t,baseline,m]
                row[key]=vals[:,m].mean()
                row["delta_"+key]=diff.mean()
                row["delta_"+key+"_se"]=diff.std(ddof=1)/np.sqrt(len(diff))
            output.append(row)
    return output


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=Path("initial_trust/results/phase.csv"), type=Path)
    args=ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.out,scan())
