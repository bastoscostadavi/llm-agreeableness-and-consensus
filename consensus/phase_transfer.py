"""Propagate unprompted parameter uncertainty to new theoretical societies."""
import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .fit import write_csv
from .initial_trust import roll, signs
from .phase_fit import DEFAULT, population
from .map_surface import OUT
from .persistence import LABELS, classify
from .threshold import compile_kernel, inputs, run


def configs(out, count=4096):
    """Return [draw, model, (half-width, minus center, shift)] for matched seeds."""
    rng=np.random.default_rng(76104)
    with (out/"joint.csv").open() as f:
        rows=list(csv.DictReader(f))
    def sample(key):
        triples=np.array([[float(r[k]) for k in ("mean_mu","a","mass")]
                          for r in rows if r["model"]==key])
        density=triples[:,2]
        assert abs(density.sum()-1)<1e-8
        picks=rng.choice(len(density),size=count,p=density/density.sum())
        return np.column_stack([np.ones(count),-triples[picks,0],triples[picks,1]])
    fitted=sample("both")
    trust=fitted.copy()
    trust[:,2]=0.
    agreement=fitted.copy()
    agreement[:,1]=0.
    return dict(both=fitted, remove_a=trust, remove_trust=agreement,
                trust=sample("trust"), agreement=sample("agreement"), symmetric=sample("symmetric"))


def short_simulations(models,root=DEFAULT):
    """Replicate the task geometry at fresh uniform starting draws."""
    data,_=population(root)
    rng=np.random.default_rng(76105)
    perturb=rng.uniform(-1,1,(len(models["both"]),len(data["state"]),3,3))
    def metrics(name,p):
        s=signs(p,data["ties"])
        phase=classify(s)
        return dict(model=name,replicates=len(phase),
                    **{str(k):(phase==j).sum(1).mean() for j,k in enumerate(LABELS)},
                    unanimous_issues=(s==s[:,:,:1,:]).all(2).sum((1,2)).mean())
    rows=[metrics("observed",data["state"][None,:,-1])]
    for name,values in models.items():
        w,negative_center,a=values.T
        path=roll(data,negative_center,a=a,noise=w[:,None,None,None]*perturb,autonomous=True)
        rows.append(metrics(name,path[:,:,-1]))
    return rows


def transfer(out=OUT,root=DEFAULT):
    if json.loads((out/"population.json").read_text()) != population(root)[1]:
        raise ValueError("Use the same population as the fit")
    models=configs(out)
    write_csv(out/"short.csv",short_simulations(models,root))
    rows=[]
    paired=np.stack(list(models.values()),axis=1)
    with TemporaryDirectory() as tmp:
        kernel=compile_kernel(tmp)
        for n in (12,48,96):
            def one(i):
                steps=n*2000
                return run(kernel,inputs(n,85000+i,steps),[steps],paired[i])[0,:,:2]
            with ThreadPoolExecutor(max_workers=3) as pool:
                y=np.stack(list(pool.map(one,range(512))))
            for j,name in enumerate(models):
                c,p=y[:,j].mean(0)
                rows.append(dict(agents=n,model=name,seeds=len(y),updates_per_agent=2000,
                                 consensus=c,polarization=p,mixed=1-c-p,
                                 mc_se=y[:,j,0].std(ddof=1)/np.sqrt(len(y))))
            print(n,rows[-4:],flush=True)
    write_csv(out/"transfer.csv",rows)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,default=OUT)
    cli.add_argument("--groups",type=Path,default=DEFAULT)
    args=cli.parse_args()
    transfer(args.out,args.groups)
