"""Conditional parameter recovery and a check against the earlier nine-round fit."""
import numpy as np

from .initial_trust import roll
from .joint import cohort
from .trust_rate import OUT, Kernel, chains, design, observed_history, stats, write_csv


def simulated(data,rate,seed=51029):
    """Keep real vote and pre-opinion covariates fixed. Simulate only the response."""
    rng=np.random.default_rng(seed)
    mu=rng.uniform(-1,1,size=(12,3,3))
    pred=roll(data,0.,a=.5,learn=rate,noise=mu)[0]
    return dict(data,post=pred+.03*rng.standard_t(4,size=pred.shape))


def run(out=OUT):
    out.mkdir(exist_ok=True,parents=True)
    k=Kernel()
    data=observed_history()
    rows=[]
    for label,panel,fixed in [
            ("earlier_grid_check",cohort("adjusted"),.0625),
            ("synthetic_0",simulated(data,0.),-1.),
            ("synthetic_1_16",simulated(data,.0625),-1.)]:
        y=chains(k,design(panel),"uniform",30000,fixed=fixed)[:,2000:]
        for j,key in enumerate(("rate","a","sigma")):
            rows.append(dict(check=label,parameter=key,**stats(y[:,:,j])))
        print(label,rows[-3:],flush=True)
    write_csv(out/"validation.csv",rows)


if __name__=="__main__":
    run()
