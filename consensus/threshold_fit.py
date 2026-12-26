"""Compute monotone 50% crossover estimates and resample entire matched seeds."""
import argparse
from pathlib import Path

import numpy as np
from scipy.special import ndtr
from scipy.optimize import isotonic_regression

from .fit import write_csv


def expected_q(center, width):
    """Population mean of Phi(-mu_0/sqrt(2)) under a shifted uniform distribution."""
    if width == 0:
        return ndtr(center/np.sqrt(2))
    def integral(z):
        return z*ndtr(z/np.sqrt(2))+np.exp(-z*z/4)/np.sqrt(np.pi)
    return (integral(center+width)-integral(center-width))/(2*width)


def crossing(x, y, level=.5):
    p=isotonic_regression(y).x
    if p[0] > level or p[-1] < level:
        return np.nan
    equal=x[p==level]
    if len(equal):
        return .5*(equal[0]+equal[-1])
    return np.interp(level,p,x)


def summarize(root, out, draws=2000):
    curves, estimates=[], []
    for path in sorted(root.glob("threshold_n*.npz")):
        n=int(path.stem.split("_n")[1])
        with np.load(path) as data:
            cfg,times=data["configs"],data["times"]
            raw=data["outcomes"].astype(float)
            pairs=data["pairs"]/(6*n*(n-1))
        size=len(raw)
        rng=np.random.default_rng(1085+n)
        weights=rng.multinomial(size,np.full(size,1/size),size=draws)/size
        for width in (1.,0.):
            mask=cfg[:,0]==width
            x=cfg[mask,1]
            for i,t in enumerate(times):
                y=raw[:,i][:,mask]
                p,pol=y.mean(axis=0).T
                vals=pairs[:,i][:,mask].mean(axis=0)
                near=(pairs[:,i][:,mask]>=.9).mean(axis=0)
                other=(1-y.sum(axis=-1)).mean(0)
                meta=dict(n=n,runs=size,updates_per_agent=int(t),half_width=width)
                for j,c in enumerate(x):
                    curves.append(dict(**meta,mean_mu=-c,q=expected_q(c,width),
                                       consensus=p[j],polarized=pol[j],other=other[j],
                                       pair_agreement=vals[j],near_consensus=near[j]))
                if t==0:
                    continue
                # Secondary crossover compares two fully specified outcomes.
                threshold=crossing(x,p)
                estimates_boot=np.array([crossing(x,boot) for boot in weights@y[:,:,0]])
                valid=estimates_boot[np.isfinite(estimates_boot)]
                lo,hi=np.percentile(valid,[2.5,97.5]) if len(valid) else (np.nan,np.nan)
                estimates.append(dict(**meta,mean_mu50=-threshold,mu_low=-hi,mu_high=-lo,
                                      q50=expected_q(threshold,width),bootstrap_in_range=len(valid),
                                      mean_mu10=-crossing(x,p,.1),mean_mu90=-crossing(x,p,.9),
                                      mean_mu_near=-crossing(x,near),
                                      mean_mu_equal_camps=-crossing(x,p-pol,0.),
                                      polarized_at_neutral=pol[0],consensus_at_neutral=p[0],
                                      polarized_at_crossing=np.interp(threshold,x,pol),
                                      consensus_at_mu_minus_one=p[x==1][0]))
    if not curves:
        raise ValueError("No threshold samples found")
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/"curves.csv",curves)
    write_csv(out/"thresholds.csv",estimates)
    return curves,estimates


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=Path("initial_trust/results"))
    ap.add_argument("--out",type=Path)
    args=ap.parse_args()
    _,rows=summarize(args.root,args.out or args.root)
    for row in rows:
        if row["updates_per_agent"] in (500,2000):
            print(row)
