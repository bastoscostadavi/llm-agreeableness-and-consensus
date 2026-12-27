"""Transcript, identification and held-out forecast checks for the ten-agent ballots."""
from itertools import combinations
import json

import numpy as np
import pytest

from consensus.ballot_controls import analyze
from consensus.ballot_fit import (BASE, PANELS, N, NAMES, design, history, infer, metrics, predict,
                                  prefix, persistent_gate, update)
from consensus.ballot_recovery import simulate
from consensus.ballot_report import consistent_probability, score, summarize
from consensus.ballot_transfer import transfer
from consensus.model import responses
from consensus.ten_ballot import H, PLANES, SCALE, agenda, coords
from consensus.ten_run import manifest, read, replay


def test_order_ties():
    shares = np.ones((10,4))*25
    results = metrics(shares)
    assert results["ties"] == 60
    assert results["overlap"] == 0
    assert results["ranked"] and not results["strict"]


def test_fresh_identity_and_alternating_orthogonal_reports():
    spec, _ = read(PANELS["repeat"])
    seq = agenda(spec,40)
    np.testing.assert_array_equal(agenda(spec,23),seq[:23])
    for i in range(N):
        events = seq[seq[:,1] == i]
        assert len(events) == 4 and len(set(events[:,0])) == 1 and i not in events[:,0]
        a,b,c,d = events[:,2]
        assert a==c and b==d and abs(PLANES[a]@PLANES[b]) < 1e-14
    a,b = (read(PANELS[key])[0] for key in ("poll","free"))
    np.testing.assert_array_equal(agenda(a,40),agenda(b,40))


@pytest.mark.parametrize("name,n", [("poll",1),("free",19),("repeat",8)])
def test_actual_panels(name,n):
    spec, rows = read(PANELS[name])
    activity, individuals, events, path = summarize(name,spec,rows)
    assert len(rows) == 50
    assert activity["matches_first"] == activity["later_decisions"] == 30
    assert activity["moves"] == n and activity["mixed"] == 0
    assert not any(r["strict"] or r["ranked"] for r in path)
    assert all(r["signed_change"] > 0 for r in events if r["moved"])
    if name == "free":
        assert path[0]["C_w"] is None
        assert path[-1]["overlap"] == pytest.approx(.6777777778)
        assert sum(r["moves"]>0 for r in individuals)==5
    sim = replay(spec,rows[:N+1],50)
    assert len(sim.w)==N
    with pytest.raises(ValueError):
        replay(spec,rows[:N]+[dict(rows[N],tie=not rows[N]["tie"])])


def test_fixed_contrast_mapping():
    w = np.array([20,25,35,20])
    np.testing.assert_allclose(coords(w)@H.T*100/SCALE+25,w)
    c = np.eye(3)
    shift = np.array([.7,0.,.8,.2,1.])
    x = PLANES[0]
    delta, post, u, v = update(c, -.4, 1., coords(w),x,1,shift)
    fw,fm,fc,fv = responses(coords(w)@x/np.sqrt(2)+.7,-.4/np.sqrt(2))
    np.testing.assert_allclose(delta,.8*fw*x/np.sqrt(2))
    np.testing.assert_allclose(post,c+.8*fc*np.outer(x,x)/2)
    np.testing.assert_allclose(u,-.4+.2*fm/np.sqrt(2))
    np.testing.assert_allclose(v,1+.2*fv/2)


def test_prior_when_no_informative_repeat():
    spec, rows = prefix(PANELS["free"],20)
    pars = design(5,1,"full")
    edges = np.random.default_rng(3).uniform(-1,1,(16,N))
    one = history(rows[N:],"B",pars,edges)[0]
    pars[:,3] = 0.
    np.testing.assert_array_equal(one,history(rows[N:],"B",pars,edges)[0])
    stats, sample = infer(rows[N:], power=7, inner=4)
    assert stats["trust_rate"]["prior_only"] and stats["informative_repeats"] == 0
    out = predict(spec,rows,40,sample,draws=24)
    assert 0 <= out["40"]["moves"] <= 20
    assert np.isfinite(out["40"]["mean_shares"]).all()
    assert predict(spec,rows,40,sample,draws=24) == out
    gate = persistent_gate(rows[N:],100,np.random.default_rng(420))
    assert gate[:,1].all() and not gate[:,3].any()


def test_conditional_probability_by_enumeration():
    sizes = [1,2,2,3]
    listeners = np.repeat(np.arange(len(sizes)),sizes)
    for m in range(len(listeners)+1):
        counts = []
        for index in combinations(range(len(listeners)),m):
            moved = np.bincount(listeners[list(index)],minlength=len(sizes))
            counts.append(((moved==0)|(moved==sizes)).all())
        assert consistent_probability(sizes,m) == pytest.approx(np.mean(counts))


def test_controls_and_synthetic_recovery():
    records = [json.loads(line) for line in (BASE/"controls.jsonl").read_text().splitlines()]
    controls = analyze(records)
    assert len(controls) == 30 and sum(r["moved"] for r in controls)==15
    for r in controls:
        if "none" in r["arm"]:
            assert r["moved"] == 0
    _, rows = prefix(PANELS["repeat"],40)
    synthetic = simulate(rows[N:],np.array([.7,-.9,.8,1.,1.]),631)
    assert sum(e["before"]!=e["after"] for e in synthetic)==8
    for e in synthetic:
        assert sum(e["after"])==pytest.approx(100)
    stats,_=infer(synthetic, power=7, inner=4)
    assert stats["informative_repeats"] == 6


def test_locked_second_forecast_and_scores():
    stored = json.loads((BASE/"repeat_forecast.json").read_text())
    rerun = transfer()
    for name, row in rerun.items():
        np.testing.assert_allclose(row["mean_shares"],stored[name]["mean_shares"],atol=1e-10)
    s, rows = read(PANELS["repeat"])
    data = score("repeat",s,rows)
    assert min(data,key=lambda r:r["rmse_pp"])["model"] == "persistence"
    assert all(x["observed_moves"]==8 for x in data)
    assert s == manifest(271004,"gpt-6-luna","repeat","relay",effort="low")
