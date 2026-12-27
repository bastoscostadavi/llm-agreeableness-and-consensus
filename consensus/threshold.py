"""Estimate finite-time consensus thresholds at a=0 for the spherical model."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


# Readouts after this many updates per agent, not per directed edge.
TIMES = np.array([0, 100, 250, 500, 1000, 2000], dtype=np.int32)
CENTERS = np.unique(np.r_[0, .05, np.arange(4, 37)/40, 1., 1.25, 1.5])
CONFIGS = np.array([(w,c) for w in (1.,0.) for c in CENTERS])
SIZES = {12:1024, 6:512, 24:512, 48:384, 96:256, 192:192}


def compile_kernel(tmp):
    target=Path(tmp)/"threshold.so"
    src=Path(__file__).with_suffix(".cpp")
    subprocess.run(["c++","-O3","-std=c++17","-fPIC","-shared",str(src),"-o",str(target)],check=True)
    func=ctypes.CDLL(str(target)).sweep3
    dbl=np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    integer=np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    func.argtypes=[ctypes.c_int]*4+[dbl,dbl,dbl,integer,dbl,integer,dbl,ctypes.c_int,ctypes.c_int]
    func.restype=ctypes.c_int
    return func


def inputs(n, seed, steps, p=6):
    rng=np.random.default_rng([seed,n])
    x=rng.normal(size=(p,3))
    x/=np.linalg.norm(x,axis=1,keepdims=True)
    w=rng.normal(size=(n,3))
    noise=rng.uniform(-1,1,size=(n,n))
    e=rng.integers(n,size=steps)
    r=rng.integers(n-1,size=steps)
    schedule=np.column_stack([e,r+(r>=e),rng.integers(p,size=steps)]).astype(np.int32)
    return x,w,noise,schedule


def run(kernel, data, times, configs=CONFIGS, *, order=False):
    x,w,noise,schedule=data
    n=len(w)
    times=np.ascontiguousarray(times,dtype=np.int32)
    configs=np.ascontiguousarray(configs,dtype=np.float64)
    if configs.ndim == 2 and configs.shape[1] == 2:
        configs = np.column_stack([configs, np.zeros(len(configs))])
    if (len(times)<1 or min(times)<0 or max(times)>len(schedule) or np.any(np.diff(times)<0)
        or x.shape!=(len(x),3) or len(x)==0 or w.shape!=(n,3) or n<2 or noise.shape!=(n,n)
        or configs.ndim != 2 or configs.shape[1] not in (3, 5) or not np.isfinite(configs).all()
        or np.any(configs[:,3:] < 0) or np.any(configs[:,3:] > 1)
        or schedule.shape!=(len(schedule),3)
        or np.any(schedule<0) or np.any(schedule>=[n,n,len(x)])):
        raise ValueError("Invalid state dimensions, schedule or checkpoints")
    fields=9 if order else 3
    out=np.zeros((len(times),len(configs),fields))
    if kernel(n,len(x),len(configs),len(times),x,w,noise,schedule,configs,times,out,fields,configs.shape[1]):
        raise FloatingPointError("Non-finite update or zero evidence")
    return out


def sample(kernel,n,count,workers,first=30000):
    def one(seed):
        return run(kernel,inputs(n,seed,n*int(TIMES[-1])),TIMES*n)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return np.stack(list(pool.map(one,range(first,first+count))))


def collect(out,workers,sizes):
    out.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory() as tmp:
        kernel=compile_kernel(tmp)
        for n in sizes:
            count=SIZES[n]
            print(f"Simulating N={n} over {count} seeds",flush=True)
            y=sample(kernel,n,count,workers)
            # Exact number of ordered pairs agreeing, plus the two binary outcomes.
            np.savez_compressed(out/f"threshold_n{n}.npz", configs=CONFIGS, times=TIMES,
                first_seed=30000, outcomes=y[...,:2].astype(np.uint8),
                pairs=np.rint(y[...,2]*n*(n-1)*6).astype(np.uint32))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,default=Path("initial_trust/results"))
    ap.add_argument("--workers",type=int,default=5)
    ap.add_argument("--sizes",type=int,nargs="+",choices=list(SIZES),default=list(SIZES))
    args=ap.parse_args()
    collect(args.out,args.workers,args.sizes)
