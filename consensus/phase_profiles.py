"""Paired model realizations for the opinion and signed trust projections."""
import json
import numpy as np
from scipy.special import ndtr

from .map_surface import OUT
from .model import Society
from .threshold import inputs


def snapshot(center, a, seed=50012, n=48, updates=2000):
    x,w,u,schedule=inputs(n,seed,n*updates)
    base = dict(x=x, opinions=ndtr(w@x.T/np.sqrt(2)), reliability=ndtr(-u/np.sqrt(2)))
    sim = Society([base,base],a=[a,0.])
    sim.w[:]=w
    sim.mu[:]=u
    sim.mu[0]+=center
    for sender,listener,issue in schedule:
        sim.step(sender,listener,issue)
    votes=sim.positive()
    if not (votes[0]==votes[0,0]).all():
        raise ValueError("First simulation did not reach consensus")
    same=(votes[1]==votes[1,0]).all(1)
    if same.all() or not (votes[1,~same]!=votes[1,0]).all():
        raise ValueError("Second simulation did not polarize")
    order=np.argsort(~same,kind="stable")
    # Rows describe how a listener evaluates every speaker. No self-reports occur.
    trust=2*ndtr(-sim.mu/np.sqrt(1+sim.V))-1
    trust[:,np.arange(n),np.arange(n)]=0
    return dict(seed=seed,agents=n,updates_per_agent=updates,
                order=order.tolist(),directions=sim.w[:,order].tolist(),
                signed_trust=trust[:,order][:,:,order].tolist(),votes=votes[:,order].astype(int).tolist(),
                center=center,a=a)


def run(out=OUT):
    fit=json.loads((out/"updating.json").read_text())["both"]
    data=snapshot(fit["center"]["mean"],fit["a"]["mean"])
    (out/"profiles.json").write_text(json.dumps(data,indent=2)+"\n")


if __name__=="__main__":
    run()
