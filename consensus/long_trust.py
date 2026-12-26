"""Extend a matched subset of the N=192 scan to diagnose finite-horizon effects."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from .threshold import compile_kernel, inputs, run
from .threshold_fit import summarize


def extend(root,workers=5):
    n=192
    with np.load(root/"threshold_n192.npz") as base:
        allcfg=base["configs"]
        mask=np.isin(allcfg[:,1],[0,.2,.225,.25,.275,.3,.325,.35,.375,1.])
        configs=allcfg[mask]
        original=base["outcomes"][:,-1][:,mask]
        first=int(base["first_seed"])
    times=np.array([0,2000,4000,8000])
    with TemporaryDirectory() as tmp:
        kernel=compile_kernel(tmp)
        def one(seed):
            x,w,noise,prior=inputs(n,seed,n*2000)
            # Keep the full 2,000-sweep prefix. Only future ordered pairs change.
            continuation=inputs(n,seed+100000,n*6000)[3]
            data=(x,w,noise,np.concatenate((prior,continuation)))
            return run(kernel,data,times*n,configs)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            y=np.stack(list(pool.map(one,range(first,first+len(original)))))
    np.testing.assert_array_equal(y[:,1,:,:2],original)
    out=root/"long"
    out.mkdir(exist_ok=True)
    np.savez_compressed(out/"threshold_n192.npz",configs=configs,times=times,
       first_seed=first,outcomes=y[...,:2].astype(np.uint8),
       pairs=np.rint(y[...,2]*n*(n-1)*6).astype(np.uint32))
    summarize(out,out)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=Path("initial_trust/results"))
    ap.add_argument("--workers",type=int,default=5)
    args=ap.parse_args()
    extend(args.root,args.workers)
