"""Continuous full-history trust-rate inference for the adjusted Luna cohort."""
import argparse
import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata

from .continuation import ROOT
from .fit import write_csv
from .rate_horizon import observed_history


OUT = ROOT/"persistence/trust_rate"
KEYS = ("rate", "a", "sigma", "opinion", "center", "width", "loglik","zero_weight")
SETTINGS = {
    "uniform": (0,False,True),
    "centered": (1,False,True),
    "free": (2,False,True),
    "uniform_gain": (0,True,True),
    "free_gain": (2,True,True),
    "gaussian": (0,False,False),
    "wider": (2,False,True),
    "positive": (0,False,True),
}


def design(data):
    """Return visible rows grouped by listener, with peers sorted by identity."""
    n,t,r = data["shown"].shape
    if r!=3 or not np.all(data["shown"].sum(1)==t-1):
        raise ValueError("Expected a triad with one withheld turn per listener")
    e=data["speaker"]
    if np.any(e==np.arange(3)):
        raise ValueError("Invalid speaker")
    peer=e-(e>np.arange(3))
    z=ndtri(np.clip(data["pre"],1e-6,1-1e-6))
    issues=np.broadcast_to(np.arange(t)[None,:,None]%3,e.shape)
    x=np.stack([z,data["vote"],100*data["post"],peer,issues],axis=-1)
    return np.ascontiguousarray(x.transpose(0,2,1,3)[data["shown"].transpose(0,2,1)]
                                 .reshape(n*3,t-1,5))


class Kernel:
    def __init__(self):
        with TemporaryDirectory() as tmp:
            target=Path(tmp)/"rate.so"
            subprocess.run(["c++","-std=c++17","-shared","-fPIC","-O3",
                            str(Path(__file__).with_suffix(".cpp")),"-o",str(target)],check=True)
            self.lib=ct.CDLL(str(target))
        arr=np.ctypeslib.ndpointer(np.float64,flags="C_CONTIGUOUS")
        self.lib.check_score.argtypes=[arr,ct.c_int]+[ct.c_double]*6+[ct.c_int]
        self.lib.check_score.restype=ct.c_double
        self.lib.run_chain.argtypes=[arr]+[ct.c_int]*8+[ct.c_double]*2+[ct.c_int,arr,arr]
        self.lib.run_chain.restype=ct.c_int

    def chain(self,x,setting,j,steps,thin=5,fixed=-1.):
        pop,gain,student=SETTINGS[setting]
        initial=np.array([(.001,.03,.07,.15)[j],(-.4,.2,.75,1.2)[j],3.5,
                          (.5,.65,.8,.95)[j],(.0,-.2,.25,-.35)[j] if pop==2 else 0.,
                          (.8,1.,1.5,2.)[j] if pop else 1.])
        out=np.empty((steps//thin,len(KEYS)+2*len(x)))
        seed=680031+100*list(SETTINGS).index(setting)+j
        bound=4. if setting=="wider" else 2.4
        code=self.lib.run_chain(x,len(x),x.shape[1],steps,thin,seed,pop,gain,student,
                                fixed,bound,setting=="positive",initial,out)
        if code or not np.isfinite(out).all():
            raise ArithmeticError("Invalid chain")
        return out


def chains(kernel,x,setting,steps,thin=5,fixed=-1.):
    with ThreadPoolExecutor(max_workers=4) as pool:
        return np.array(list(pool.map(lambda j:kernel.chain(x,setting,j,steps,thin,fixed),
                                      range(4))))


def diagnostic(values):
    """Rank-normalized split and folded R-hat, and bulk ESS via paired autocorrelations."""
    if np.ptp(values)<1e-12:
        return None,None
    x=values.reshape(2*len(values),-1)
    m,n=x.shape
    def normalized(x):
        z=ndtri((rankdata(x)-.375)/(x.size+.25)).reshape(m,n)
        within=z.var(axis=1,ddof=1).mean()
        var=(n-1)/n*within+z.mean(1).var(ddof=1)
        return np.sqrt(var/within),z,within,var
    r,z,within,var=normalized(x)
    folded,*_=normalized(abs(x-np.median(x)))
    freq=np.fft.rfft(z-z.mean(1,keepdims=True),n=2*n,axis=1)
    acov=np.fft.irfft(abs(freq)**2,axis=1)[:,:n].mean(0)/n
    rho=1-(within-acov)/var
    rho[0]=1.
    pair=rho.reshape(-1,2).sum(1)
    pair=pair[:np.flatnonzero(np.r_[pair<=0,True])[0]]
    tau=max(1.,2*np.minimum.accumulate(pair).sum()-1)
    return float(max(r,folded)),float(m*n/tau)


def stats(v):
    lo,median,hi=np.quantile(v,[.025,.5,.975])
    rhat,ess=diagnostic(v)
    return dict(mean=float(v.mean()),median=float(median),lo=float(lo),hi=float(hi),
                upper95=float(np.quantile(v,.95)),
                rhat=rhat,ess=ess)


def summary(draws,setting):
    vals={k:draws[:,:,i] for i,k in enumerate(KEYS)}
    mu=draws[:,:,len(KEYS):]
    vals["sample_mean"]=mu.mean(-1)
    rate=vals["rate"]
    report={k:stats(x) for k,x in vals.items() if k!="zero_weight"}
    # Under a U[0,1] continuous prior, averaging 1(eta <= h) L(0)/[h L(eta)]
    # over draws integrates out the nuisance parameters and gives BF(0 vs free).
    bf={str(h):float(np.mean((rate<=h)*vals["zero_weight"])/h)
        for h in (.00025,.0005,.001)}
    report.update(p_rate_below_01=float(np.mean(rate<.01)),
                  p_center_in_band=float(np.mean(abs(vals["center"])<=.1)),
                  p_sample_in_band=float(np.mean(abs(vals["sample_mean"])<=.1)),
                  p_positive_a=float(np.mean(vals["a"]>0)),
                  bf_zero_vs_uniform=bf,
                  bf_zero_vs_narrow=bf["0.001"]*.01/float(np.mean(rate<=.01)),
                  chain_means=rate.mean(1).tolist())
    edges=[]
    for g in range(12):
        for i,(r,e) in enumerate(zip(*np.where(~np.eye(3,dtype=bool)))):
            edges.append(dict(setting=setting,group=g+1,listener="JKL"[r],speaker="JKL"[e],
                              **stats(mu[:,:,6*g+i])))
    report["max_edge_rhat"]=max(r["rhat"] for r in edges)
    report["min_edge_ess"]=min(r["ess"] for r in edges)
    return report,edges


def run(out=OUT):
    out.mkdir(parents=True,exist_ok=True)
    x=design(observed_history())
    kernel=Kernel()
    results={}
    edges=[]
    density=[]
    for name in SETTINGS:
        print(name,flush=True)
        burn=40000 if name=="wider" else 10000
        y=chains(kernel,x,name,burn+30000)[:,burn//5:]
        if y.shape!=(4,6000,80):
            raise ValueError("Unexpected chain shape")
        results[name],rows=summary(y,name)
        edges.extend(rows)
        hist,bins=np.histogram(y[:,:,0],bins=np.linspace(0,.03,61))
        for left,right,count in zip(bins[:-1],bins[1:],hist):
            density.append(dict(setting=name,low=left,high=right,mass=count/y[:,:,0].size))
        density.append(dict(setting=name,low=.03,high=1.,mass=1-hist.sum()/y[:,:,0].size))
    write_csv(out/"edges.csv",edges)
    write_csv(out/"rates.csv",density)
    (out/"summary.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,default=OUT)
    args=cli.parse_args()
    run(args.out)
