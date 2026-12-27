"""Conditional synthetic recovery at the actual revision pattern and issue exposures.

This fixes observed pre-states, votes and response indicators as design variables.
Generate synthetic contrast targets only. Never use them as subsequent LLM states.
"""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import numpy as np

from .ballot_fit import BASE, PANELS, PARAMS, infer, prefix, update
from .fit import write_csv
from .ten import N, NAMES
from .ten_ballot import PLANES, H, SCALE, coords


def simulate(events, truth, seed):
    rng = np.random.default_rng(seed)
    c = np.tile(np.eye(3),(N,1,1))
    mu = truth[1]+rng.uniform(-1,1,(N,N))
    v = np.ones((N,N))
    targets = []
    for event in events:
        if event["before"] == event["after"]:
            targets.append(event)
            continue
        r, e = (NAMES.index(event[key]) for key in ("listener","speaker"))
        x = PLANES[event["issue"]]
        w = coords(event["before"])
        delta, c[r], mu[r,e], v[r,e] = update(c[r],mu[r,e],v[r,e],w,x,event["vote"],truth)
        noise = truth[4]*rng.normal(size=3)/np.sqrt(rng.chisquare(4)/4)
        y = event["before"]+(100/SCALE*delta+noise)@H.T
        targets.append(dict(event,after=y.tolist()))
    return targets


def recovery(setting):
    arm, shift, rate, j = setting
    _, rows = prefix(PANELS[arm],40)
    truth = np.array([shift,-.85,.8,rate,1.])
    # Common random numbers across shifts and rates within the same design.
    simulated = simulate(rows[N:],truth,63400+j)
    result = infer(simulated,power=11,inner=5,seed=6100+j)[0]
    return dict(panel=arm,a_true=shift,trust_true=rate,replicate=j,
                **{key:result[key]["mean"] for key in PARAMS},
                positive=result["p_a_positive"],ess=result["effective_draws"])


def run():
    settings = product(("free","repeat"),(-.89,.89),(0.,1.),range(16))
    with ProcessPoolExecutor(max_workers=3) as pool:
        records = list(pool.map(recovery,settings))
    rows = []
    for arm,shift,rate in product(("free","repeat"),(-.89,.89),(0.,1.)):
        group = [r for r in records if (r["panel"],r["a_true"],r["trust_true"])==(arm,shift,rate)]
        rows.append(dict(panel=arm,a_true=shift,trust_true=rate,n=len(group),
                         **{p:np.mean([r[p] for r in group]) for p in PARAMS},
                         correct_sign=sum((r["a"]>0)==(shift>0) for r in group),
                         strong_correct=sum((r["positive"] if shift>0 else 1-r["positive"])>.975
                                            for r in group)))
    out = BASE/"results"
    out.mkdir(exist_ok=True,parents=True)
    write_csv(out/"recovery_draws.csv",records)
    write_csv(out/"recovery.csv",rows)


if __name__ == "__main__":
    run()
