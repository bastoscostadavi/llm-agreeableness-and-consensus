"""Extend matched zero-mean trajectories to separate the finite-time crossover from delay."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .threshold import compile_kernel, inputs, run
from .uniform_scan import summarize


def extend(root, workers=4):
    out=root/"long"
    out.mkdir(exist_ok=True)
    with TemporaryDirectory() as tmp:
        kernel=compile_kernel(tmp)
        for path in sorted(root.glob("surface_*.npz")):
            with np.load(path) as src:
                n,first=int(src["n"]),int(src["first_seed"])
                cfg=src["configs"]
                take=cfg[:,1]==0
                cfg=cfg[take]
                orig=src["outcomes"][:,-1][:,take]
            times=np.array([2000,4000,8000],dtype=np.int32)
            def one(seed):
                x,w,noise,steps=inputs(n,seed,n*2000)
                extra=inputs(n,seed+180000,n*6000)[-1]
                return run(kernel,(x,w,noise,np.concatenate([steps,extra])),times*n,cfg)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                y=np.stack(list(pool.map(one,range(first,first+len(orig)))))
            np.testing.assert_array_equal(orig,y[:,0,:,:2])
            np.savez_compressed(out/path.name,n=n,first_seed=first,configs=cfg,times=times,
                outcomes=y[...,:2].astype(np.uint8),
                pairs=np.rint(y[...,2]*n*(n-1)*6).astype(np.uint32))
    summarize(out)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=Path("neutral/results"))
    ap.add_argument("--workers",type=int,default=4)
    args=ap.parse_args()
    extend(args.root,args.workers)
