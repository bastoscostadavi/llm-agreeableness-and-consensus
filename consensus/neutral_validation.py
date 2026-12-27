"""Check that the short triad design can distinguish shifts under its own assumptions."""
import argparse
from pathlib import Path
import numpy as np

from .fit import write_csv
from .initial_trust import panels, roll, signs
from .neutral_fit import SHIFTS, errors, forecast, invert
from .latent import select


def trial(data,mu,a,rng,noise):
    """Generate autonomous reports. Independent reporting noise does not change latent feedback."""
    h=roll(data,0.,a=a,noise=mu,autonomous=True)[0]
    ix=np.arange(9)
    pre=np.stack([h[:,t,:,t%3] for t in ix],axis=1)
    orientation=data["ties"].transpose(0,2,1)[:,ix%3]
    vote=np.take_along_axis(signs(pre,orientation),data["speaker"],axis=-1)
    revised=np.stack([h[:,t+1,:,t%3] for t in ix],axis=1)
    post=np.clip(revised+rng.normal(0,noise/100,size=pre.shape),0.,1.)
    sim=dict(data,pre=pre,post=post,vote=vote)
    g,t,r=np.nonzero(sim["shown"][:,:3])
    e=sim["speaker"][g,t,r]
    initial=np.zeros_like(mu)
    initial[g,r,e]=invert(pre[g,t,r],vote[g,t,r],post[g,t,r])[0]
    pars=np.column_stack([SHIFTS,np.ones((len(SHIFTS),2))])
    loss=errors(forecast(sim,pars,initial),sim).mean((1,2,3))
    oracle=errors(forecast(sim,pars,mu),sim).mean((1,2,3))
    keep=np.ones(len(loss),bool)
    return dict(fitted_a=SHIFTS[select(loss,keep)],oracle_a=SHIFTS[select(oracle,keep)],
                mean_mu=initial[g,r,e].mean(),mu_mae=np.mean(abs(initial[g,r,e]-mu[g,r,e])))


def recovery(root,out,repeats=40):
    data=panels(root)
    rng=np.random.default_rng(7134)
    rows=[]
    for j in range(repeats):
        for width in (0.,1.):
            mu=rng.uniform(-width,width,(len(data["pre"]),3,3))
            for a in (-.6,0.,.6,1.5):
                for noise in (0.,2.):
                    result=trial(data,mu,a,rng,noise)
                    rows.append(dict(replicate=j,width=width,true_a=a,noise=noise,**result))
    write_csv(out/"recovery.csv",rows)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=Path("initial_trust/groups"))
    ap.add_argument("--out",type=Path,default=Path("neutral/results"))
    args=ap.parse_args()
    recovery(args.root,args.out)
