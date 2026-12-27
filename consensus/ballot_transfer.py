"""Forecast a new panel from the first no-poll fit and its own ten openings only."""
import json
import numpy as np
from .ballot_fit import BASE, N, NAMES, PARAMS, prefix, metrics, update
from .ten_ballot import H, SCALE, PLANES, coords, agenda


def transfer(draws=4096):
    spec, rows = prefix(BASE/"repeat", 0)
    pars = json.loads((BASE/"results/sensitivity.json").read_text())["free1"]
    point = np.array([pars[k]["mean"] for k in PARAMS])
    rng = np.random.default_rng(7772)
    fixed = rng.random((draws,N)) < .5
    iid = rng.random((draws,40)) < 19/40
    noise = rng.uniform(-1,1,(draws,N))
    results = {}
    for label, rate, persistent in (("fixed",0.,True),("estimated",point[3],True),
                                    ("unit",1.,True),("iid",point[3],False)):
        p = point.copy()
        p[3] = rate
        # One and only one directed source per receiver throughout this experiment.
        mu = p[1]+noise
        v = np.ones_like(mu)
        c = np.broadcast_to(np.eye(3),(draws,N,3,3)).copy()
        w = np.broadcast_to(coords([r["after"] for r in rows]),(draws,N,3)).copy()
        moved = np.zeros_like(mu)
        for t,(e,r,i) in enumerate(agenda(spec,40)):
            x = PLANES[i]
            s = np.where(w[:,e]@x >= -1e-12,1,-1)
            act = fixed[:,r] if persistent else iid[:,t]
            moved[act,r] += 1
            dw, c[act,r], mu[act,r], v[act,r] = update(
                c[act,r],mu[act,r],v[act,r],w[act,r],x,s[act],p)
            w[act,r] += dw
        shares = np.round(25+w@H.T*(100/SCALE),10)
        results[label] = dict(mean_shares=shares.mean(0).tolist(),trust_rate=float(rate),
            mixed_listeners=float(((moved>0)&(moved<4)).sum(1).mean()),
            expected_moves=float(moved.sum(1).mean()),outside=float((shares<0).any(axis=(-1,-2)).mean()),
            **{k:float(val.mean()) for k,val in metrics(shares).items()})
    return results


if __name__ == "__main__":
    with (BASE/"repeat_forecast.json").open("x") as f:
        f.write(json.dumps(transfer(),indent=2)+"\n")
