"""Matched theoretical populations for the insets of the phase diagram."""
import json
import numpy as np
from scipy.special import ndtr

from .map_surface import OUT
from .model import Society
from .threshold import inputs


def snapshot(center,a,seed=50000):
    x,w,u,schedule=inputs(12,seed,24000)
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
    trust=ndtr(-sim.mu/np.sqrt(1+sim.V))
    return dict(seed=seed,order=order.tolist(),directions=sim.w[:,order].tolist(),
                trust=trust[:,order][:,:,order].tolist(),votes=votes[:,order].astype(int).tolist(),
                center=center,a=a)


def run(out=OUT):
    fit=json.loads((out/"updating.json").read_text())["both"]
    data=snapshot(fit["center"]["mean"],fit["a"]["mean"])
    (out/"profiles.json").write_text(json.dumps(data,indent=2)+"\n")


if __name__=="__main__":
    run()
