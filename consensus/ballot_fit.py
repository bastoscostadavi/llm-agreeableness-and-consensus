"""Conditional microscopic fits and forward forecasts for a ten-person ballot.

When a listener revises, score the three orthonormal share contrasts in percentage
points. Marginalize the nine latent initial directed distrusts jointly per listener.
Exact repetitions have a separate likelihood, independent of the four gains/fields.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp, ndtr, ndtri
from scipy.stats import qmc

from .model import responses
from .ten import N, NAMES, ROOT
from .ten_ballot import H, PLANES, PAIRS, SCALE, VARIANTS, agenda, coords
from .ten_run import read, replay

BASE = ROOT/"calibration"
PANELS = {"free": BASE/"free", "poll": ROOT/"pilot"/"ballot", "repeat": BASE/"repeat"}
MODELS = ("full", "a_zero", "mu_zero", "fixed_trust")
PARAMS = ("a", "mean_mu", "opinion_rate", "trust_rate", "scale_pp")


def design(power, seed, model, limits=(-2., 3., -1.5, 1.), floor=1.):
    u = qmc.Sobol(5, scramble=True, seed=seed).random_base2(power)
    for i,(left,right) in enumerate((limits[:2], limits[2:])):
        u[:,i] = left+(right-left)*u[:,i]
    # Log-uniform noise scale. The Student-t normalizer is common to all fits.
    u[:,4] = floor*(5/floor)**u[:,4]
    if model != "full":
        u[:,{"a_zero":0, "mu_zero":1, "fixed_trust":3}[model]] = 0
    return u


def update(c, mu, v, w, x, s, pars):
    """All four increments use the same pre-report state. Last two dimensions of c are 3x3."""
    u = c @ x
    gc = np.sqrt(1+u@x)
    gv = np.sqrt(1+v)
    h = s*(w@x)/gc+pars[...,0]
    fw, fm, fc, fv = responses(h, mu/gv)
    dw = (s*pars[...,2]*fw/gc)[...,None]*u
    dc = (pars[...,2]*fc/gc**2)[...,None,None]*u[...,None]*u[...,None,:]
    return dw, c+dc, mu+pars[...,3]*v*fm/gv, v+pars[...,3]*v**2*fv/gv**2


def history(events, listener, pars, edges, mode="skip"):
    """Conditional on observed pre-states. No use of ranks or future states as fit targets."""
    mu = pars[:,None,1,None]+edges[None,:,:]
    v = np.ones_like(mu)
    c = np.broadcast_to(np.eye(3), (*mu.shape[:2],3,3))
    logp = np.zeros(mu.shape[:2])
    for event in events:
        if event["listener"] != listener:
            continue
        moved = event["before"] != event["after"]
        if not moved and mode == "skip":
            continue
        e = NAMES.index(event["speaker"])
        x = PLANES[event["issue"]]
        dm, c, mu[...,e], v[...,e] = update(
            c, mu[...,e], v[...,e], coords(event["before"]), x, event["vote"], pars[:,None,:])
        if moved or mode == "continuous":
            observed = (np.array(event["after"])-event["before"]) @ H
            diff = observed-dm*(100/SCALE)
            scale = pars[:,4,None]
            logp -= 3*np.log(scale)+3.5*np.log1p((diff**2).sum(-1)/(4*scale**2))
    return logp, c, mu, v


def quantiles(values, weights):
    idx = np.argsort(values)
    cum = np.cumsum(weights[idx])
    return dict(mean=float(values@weights),
                interval=np.interp([.025,.5,.975],cum,values[idx]).tolist())


def informative_repeats(events, mode):
    seen, n = set(), 0
    for event in events:
        edge = (event["speaker"], event["listener"])
        moved = event["after"] != event["before"]
        n += int(edge in seen and (moved or mode == "continuous"))
        if moved or mode != "skip":
            seen.add(edge)
    return n


def proposal(pars, weights, seed, limits, floor):
    """Independent truncated-normal proposals mixed with the original uniform priors."""
    u = qmc.Sobol(5, scramble=True, seed=seed).random_base2(int(np.log2(len(pars))))
    q = np.empty_like(pars)
    correction = np.zeros(len(q))
    bounds = [limits[:2],limits[2:],(0,1),(0,1),(np.log(floor),np.log(5))]
    for j,(lo,hi) in enumerate(bounds):
        x = np.log(pars[:,j]) if j==4 else pars[:,j]
        if np.ptp(x) == 0 or j == 3:
            q[:,j] = x[0] if np.ptp(x) == 0 else u[:,j]
            continue
        loc = x@weights
        scale = max(1.5*np.sqrt((x-loc)**2 @ weights),.09*(hi-lo))
        a, b = ndtr((np.array([lo,hi])-loc)/scale)
        z = u[:,j]
        y = np.where(z < .2, lo+(hi-lo)*z/.2,
                     loc+scale*ndtri(a+(b-a)*np.clip((z-.2)/.8,0,1)))
        ratio = (hi-lo)*np.exp(-.5*((y-loc)/scale)**2)/(np.sqrt(2*np.pi)*scale*(b-a))
        correction -= np.log(.2+.8*ratio)
        q[:,j] = np.exp(y) if j == 4 else y
    return q, correction


def integrate(events, pars, inner, seed, mode):
    ll = np.zeros(len(pars))
    edges = []
    for i, name in enumerate(NAMES):
        z = 2*qmc.Sobol(N, scramble=True, seed=seed+101+i).random_base2(inner)-1
        edges.append(z)
        if not any(ev["listener"] == name and
                   (mode == "continuous" or ev["after"] != ev["before"]) for ev in events):
            continue
        for start in range(0,len(pars),512):
            sl = slice(start, start+512)
            score = history(events, name, pars[sl], z, mode)[0]
            ll[sl] += logsumexp(score, axis=1)-np.log(len(z))
    return ll, edges


def infer(events, model="full", power=13, inner=6, seed=27009, mode="skip",
          limits=(-2., 3., -1.5, 1.), floor=1.):
    if mode not in ("skip","silent","continuous") or not 0 < floor < 5:
        raise ValueError("Check the repeat model and scale bounds")
    pars = design(power,seed,model,limits,floor)
    ll, edges = integrate(events, pars, inner, seed, mode)
    weights = np.exp(ll-logsumexp(ll))
    if weights@weights > 20/len(weights):
        pars, correction = proposal(pars, weights, seed+91, limits, floor)
        ll, edges = integrate(events, pars, inner, seed+3, mode)
        ll += correction
    weights = np.exp(ll-logsumexp(ll))
    stats = {p:quantiles(pars[:,i],weights) for i,p in enumerate(PARAMS)}
    stats.update(log_integral=float(logsumexp(ll)-np.log(len(ll))),
                 effective_draws=float(1/(weights@weights)),
                 p_a_positive=float(weights[pars[:,0] > 0].sum()))
    repeats = informative_repeats(events, mode)
    stats["informative_repeats"] = repeats
    if repeats == 0 and model != "fixed_trust":
        # Exact marginal: the scored changes depend only on fresh edges. Avoid
        # finite Sobol correlations with the entirely unobserved learning rate.
        stats["trust_rate"] = dict(mean=.5, interval=[.025,.5,.975], prior_only=True)
        pars[:,3] = np.nan
    return stats, (pars, weights, edges)


def metrics(shares):
    """Include both strict and tie-broken consensus. A tie contributes zero to signed overlap."""
    votes = np.stack([np.sign(shares[...,i]-shares[...,j]) for i,j in PAIRS], axis=-1)
    strict = (abs(votes.sum(-2)) == N).all(-1)
    rank = ((votes >= 0) == (votes[...,:1,:] >= 0)).all(axis=(-1,-2))
    ties = (votes == 0).sum(axis=(-1,-2))
    q = (votes.sum(-2)**2-(votes**2).sum(-2)).mean(-1)/(N*(N-1))
    return dict(strict=strict, ranked=rank, ties=ties, overlap=q)


def persistent_gate(events, draws, rng):
    """Use the first received answer for each participant. Infer prevalence from seen listeners."""
    first = {}
    for ev in events:
        first.setdefault(ev["listener"], ev["before"] != ev["after"])
    k = sum(first.values())
    q = rng.beta(1+k, 1+len(first)-k, draws)
    result = rng.random((draws,N)) < q[:,None]
    for name, moved in first.items():
        result[:,NAMES.index(name)] = moved
    return result


def predict(spec, rows, horizon, sample, draws=2048, seed=81267, persistent=False):
    """Warm-start from sampled conditional hidden states, then generate every future vote."""
    pars, weights, edges = sample
    rng = np.random.default_rng(seed)
    p = pars[rng.choice(len(pars), size=draws, p=weights)]
    if np.isnan(p[:,3]).all():
        p[:,3] = np.random.default_rng(seed+1).random(draws)
    events = rows[N:]
    w = coords(replay(spec, rows).w)
    w = np.broadcast_to(w,(draws,N,3)).copy()
    cs, ms, vs = [], [], []
    for i,name in enumerate(NAMES):
        score, c, m, v = history(events, name, p, edges[i])
        probs = np.exp(score-logsumexp(score,axis=1,keepdims=True))
        index = (np.arange(draws), (np.cumsum(probs,axis=1) < rng.random((draws,1))).sum(1))
        cs.append(c[index])
        ms.append(m[index])
        vs.append(v[index])
    c, mu, v = [np.stack(z,axis=1) for z in (cs, ms, vs)]
    moves = sum(ev["after"] != ev["before"] for ev in events)
    prob = rng.beta(1+moves,1+len(events)-moves,draws)
    gate = persistent_gate(events, draws, rng) if persistent else None
    n = np.zeros(draws,int)
    out = {}
    for t,(e,r,i) in enumerate(agenda(spec,horizon)[len(events):],len(events)+1):
        x = PLANES[i]
        # Signed margins are proportional to differences of shares. Round-off is
        # immaterial except for true ties, which follow the stored list order.
        s = np.where(w[:,e] @ x >= -1e-12,1,-1)
        act = gate[:,r] if persistent else rng.random(draws) < prob
        n += act
        dw, c[act,r], mu[act,r,e], v[act,r,e] = update(
            c[act,r], mu[act,r,e], v[act,r,e], w[act,r], x, s[act], p[act])
        w[act,r] += dw
        if t == horizon or t % N == 0:
            shares = np.round(25+(100/SCALE)*w@H.T, 10)
            results = metrics(shares)
            out[str(t)] = dict(moves=float(n.mean()), move_range=np.quantile(n,[.025,.975]).tolist(),
                               outside=float((shares<0).any(axis=(-1,-2)).mean()),
                               mean_shares=shares.mean(0).tolist(),
                               **{k:float(val.mean()) for k,val in results.items()})
    return out


def prefix(path, cut):
    spec = json.loads((path/"design.json").read_text())
    with (path/"events.jsonl").open() as f:
        data = [json.loads(next(f)) for _ in range(N+cut)]
    if spec["variant"] not in VARIANTS:
        raise ValueError("Expected a ballot")
    replay(spec,data)
    return spec, data


def forecast(path, cut=20, horizon=40, **opts):
    if cut < 1 or horizon <= cut:
        raise ValueError("Choose a nonempty training prefix and a later horizon")
    spec, rows = prefix(path, cut)
    result = dict(cut=cut,horizon=horizon,variant=spec["variant"],seed=spec["seed"],
                  prefix_sha256=hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
                  moves=sum(e["before"]!=e["after"] for e in rows[N:]), models={})
    for model in MODELS:
        stats, sample = infer(rows[N:], model, **opts)
        result["models"][model] = dict(stats=stats,forecast=predict(spec,rows,horizon,sample))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path",type=Path)
    ap.add_argument("out",type=Path)
    ap.add_argument("--cut",type=int,default=20)
    ap.add_argument("--horizon",type=int,default=40)
    args = ap.parse_args()
    result = forecast(args.path,args.cut,args.horizon)
    with args.out.open("x") as f:
        f.write(json.dumps(result,indent=2)+"\n")
    print(result["variant"], result["moves"], result["models"]["full"]["stats"])
