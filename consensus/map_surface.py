"""Extend the original N=12 mean-distrust axis, reusing the same 256 random seeds."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .fit import write_csv
from .joint import ROOT
from .threshold import compile_kernel, inputs, run
from .uniform_scan import SHIFTS, TIMES

OUT=ROOT/"phase_fit/results"
PREVIOUS=ROOT/"joint/results/student/unprompted"


def narrower(out=OUT):
    """Second slice, using the estimated population half-width for the background."""
    out.mkdir(parents=True,exist_ok=True)
    with np.load(PREVIOUS/"marginals.npz") as data:
        width=float(data["a_width"].sum(0)@data["width"])
    configs=np.array([(width,d/10,a) for a in SHIFTS if a<=1.5 for d in range(15,-9,-1)])
    with TemporaryDirectory() as tmp:
        kernel=compile_kernel(tmp)
        def one(seed):
            return run(kernel,inputs(12,seed,24000),[24000],configs)[0,:,:2]
        with ThreadPoolExecutor(max_workers=4) as pool:
            y=np.stack(list(pool.map(one,range(50000,50128))))
    write_csv(out/"narrow.csv",[
        dict(mean_mu=-d,a=a,consensus=c,polarization=p,replicates=len(y),width=w)
        for (w,d,a),(c,p) in zip(configs,y.mean(0),strict=True)])


def extend(out=OUT):
    out.mkdir(parents=True,exist_ok=True)
    with np.load(ROOT/"neutral/results/surface_12.npz") as data:
        original=data["outcomes"][:,-1]
        cfg=data["configs"]
        start=int(data["first_seed"])
        assert data["times"][-1]==TIMES[-1]==2000
    # Include one overlap point per shift for an exact per-seed cross-check.
    extra=np.array([(1.,m/10,a) for a in SHIFTS for m in range(8,16)])
    with TemporaryDirectory() as tmp:
        kernel=compile_kernel(tmp)
        def simulate(seed):
            steps=12*int(TIMES[-1])
            return run(kernel,inputs(12,seed,steps),[steps],extra)[0,:,:2]
        with ThreadPoolExecutor(max_workers=4) as pool:
            new=np.stack(list(pool.map(simulate,range(start,start+len(original))))).astype(np.uint8)
    np.testing.assert_array_equal(original[:,cfg[:,1]==.8],new[:,extra[:,1]==.8])
    take=extra[:,1]>.8
    configs=np.concatenate([cfg,extra[take]])
    outcomes=np.concatenate([original,new[:,take]],axis=1)
    rows=[]
    for (_,d,a),(c,p) in zip(configs,outcomes.mean(0),strict=True):
        rows.append(dict(mean_mu=-d,a=a,consensus=c,polarization=p,replicates=len(new)))
    write_csv(out/"surface.csv",sorted(rows,key=lambda r:(r["a"],r["mean_mu"])))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,default=OUT)
    args=cli.parse_args()
    extend(args.out)
    narrower(args.out)
