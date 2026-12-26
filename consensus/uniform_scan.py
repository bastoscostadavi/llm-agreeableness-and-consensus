"""Paired phase surface, retaining independent U[mean-1,mean+1] initial distrust."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .fit import write_csv
from .threshold import compile_kernel, inputs, run
from .threshold_fit import crossing

SIZES = {12:256, 48:128, 96:96}
TIMES = np.array([100, 500, 1000, 2000], dtype=np.int32)
SHIFTS = [-.25, 0, .05, .1, .2, .3, .4, .5, .6, .75, 1., 1.25, 1.5, 2., 2.5, 3.]
CENTERS = np.arange(-8,9)/10
CONFIGS = np.array([(1.,d,a) for a in SHIFTS for d in CENTERS])


def collect(out, sizes, workers):
    with TemporaryDirectory() as tmp:
        kernel = compile_kernel(tmp)
        for n in sizes:
            def one(seed):
                return run(kernel, inputs(n, seed, n*int(TIMES[-1])), TIMES*n, CONFIGS)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                y = np.stack(list(pool.map(one,range(50000,50000+SIZES[n]))))
            np.savez_compressed(out/f"surface_{n}.npz", n=n, first_seed=50000,
                configs=CONFIGS, times=TIMES, outcomes=y[...,:2].astype(np.uint8),
                pairs=np.rint(y[...,2]*n*(n-1)*6).astype(np.uint32))
            print(f"Completed N={n}",flush=True)
            summarize(out)


def summarize(out):
    rows, transitions = [], []
    for path in sorted(out.glob("surface_*.npz")):
        with np.load(path) as data:
            n = int(data["n"])
            cfg, t = data["configs"], data["times"]
            z = data["outcomes"]
            pairs = data["pairs"].mean(0)/(n*(n-1)*6)
        size = len(z)
        rng = np.random.default_rng(129+n)
        weights = rng.multinomial(size,np.full(size,1/size),size=2000)/size
        for ti,updates in enumerate(t):
            meta = dict(n=n,replicates=size,updates_per_agent=updates)
            for j,(_,d,a) in enumerate(cfg):
                cons, pol = z[:,ti,j].mean(0)
                rows.append(dict(**meta,mean_mu=-d,a=a,consensus=cons,polarization=pol,
                                 pair_agreement=pairs[ti,j]))
            # Estimate only the rising branch. Large a can slow consensus.
            for axis,mask,idx in [("a_at_zero_mu",(cfg[:,1]==0)&(cfg[:,2]>=0)&(cfg[:,2]<=1.5),2),
                                  ("minus_mu_at_zero_a",cfg[:,2]==0,1)]:
                x=cfg[mask,idx]
                if len(x) < 2:
                    continue
                y=z[:,ti,mask,0]
                estimates=np.array([crossing(x,b) for b in weights@y])
                valid=estimates[np.isfinite(estimates)]
                lo,hi=np.percentile(valid,[2.5,97.5]) if len(valid) else (np.nan,np.nan)
                transitions.append(dict(**meta,axis=axis,threshold=crossing(x,y.mean(0)),
                                        lo=lo,hi=hi,in_range=len(valid)))
    if not rows:
        raise ValueError("No simulations found")
    write_csv(out/"surface.csv",rows)
    write_csv(out/"crossings.csv",transitions)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,default=Path("neutral/results"))
    ap.add_argument("--workers",type=int,default=4)
    ap.add_argument("--sizes",type=int,nargs="+",choices=list(SIZES),default=list(SIZES))
    ap.add_argument("--replay",action="store_true")
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.replay:
        summarize(args.out)
    else:
        collect(args.out,args.sizes,args.workers)
