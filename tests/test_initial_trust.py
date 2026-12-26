import json
import shutil

import numpy as np
import pytest
from scipy.special import ndtr

from consensus.initial_trust import first_contacts, panels, roll
from consensus.model import Society, metrics
from consensus.threshold import inputs, compile_kernel, run
from consensus.threshold_fit import crossing, expected_q
from consensus.triads import init, load, turn, vote, NAMES


def generate(tmp_path):
    root = tmp_path/"sample"
    init(root, count=2)
    for path in root.iterdir():
        for t in range(10):
            for i, actor in enumerate(NAMES):
                value = [40+i, 70-i, 30] if not t else 20+3*i+t
                raw = json.dumps(dict(step=t, chance=value))
                turn(path, actor, raw, timeout=0)
                if t == 0 and i == 0:
                    with pytest.raises(ValueError):
                        turn(path, actor, raw, timeout=0)
    return root


def test_blind_synchronous_participants(tmp_path):
    root=generate(tmp_path)
    d,h,_=load(root/"g01")
    for r,actor in enumerate(NAMES):
        first=[step[r] for step in d["rounds"][:3]]
        assert sorted(m["speaker"] for m in first if m["shown"]) == [e for e in range(3) if e!=r]
        assert vote(d,h[0],r,d["orders"][r][0]) == (1 if d["flip"][r][d["orders"][r][0]] else -1)
        assert turn(root/"g01",actor)=="DONE"
    for line in (root/"g01"/"replies.jsonl").read_text().splitlines():
        msg=json.loads(line)["prompt"].lower()
        assert all(w not in msg for w in ("trust","accuracy","reliable","poll","agree","confidence"))
    log=root/"g01"/"replies.jsonl"
    log.write_text(log.read_text().replace("forecaster", "stranger",1))
    with pytest.raises(ValueError):
        load(root/"g01")


def test_neutral_first_step_and_autonomous_no_leakage(tmp_path):
    panel=panels(generate(tmp_path))
    fixed=roll(panel,[0.,0.],[0.,1.5])
    for pred in fixed:
        np.testing.assert_allclose(pred[:,:3],panel["pre"][:,:3])
    path=roll(panel,.48,.2,autonomous=True)
    panel["state"][:,1:]=.77
    panel["pre"][:]=.22
    panel["post"][:]=.99
    panel["vote"]*=-1
    np.testing.assert_array_equal(path,roll(panel,.48,.2,autonomous=True))


def test_autonomous_equivalence(tmp_path):
    panel=panels(generate(tmp_path))
    path=roll(panel,.5,.25,autonomous=True)[0,0]
    d=dict(x=np.eye(3), opinions=panel["state"][0,0], reliability=np.full((3,3),ndtr(.5/np.sqrt(2))))
    sim=Society([d],a=.25)
    for t in range(9):
        before=sim.positive()[0,:,t%3]
        for r in range(3):
            if panel["shown"][0,t,r]:
                e=panel["speaker"][0,t,r]
                sim.step(e,r,t%3,1 if before[e] else -1)
        np.testing.assert_allclose(sim.ledger()[0][0],path[t+1])


def test_inverse_first_encounter(tmp_path):
    from consensus.latent import simulate
    p=np.array([[.35,.6],[.7,.28]])
    s=np.array([[1,-1],[1,-1]])
    mu=np.array([-.8,-.2,0,.4])
    y=simulate(p.reshape(4,1),s.reshape(4,1),np.array([[0,1,1]]),mu[None,:,None])
    stats=first_contacts(p,s,y.reshape(2,2),"synth",[{}]*4,tmp_path)
    assert stats["limit_1"]["mean_mu"]==pytest.approx(mu.mean())


def test_crossover():
    x=np.array([0.,.1,.2,.3])
    assert crossing(x,[.1,.4,.6,.8])==pytest.approx(.15)
    assert crossing(x,[.1,.6,.4,.8])==pytest.approx(.15)
    assert np.isnan(crossing(x,[0.,.1,.1,.2]))
    assert expected_q(0,1)==pytest.approx(.5)
    assert expected_q(.6,1)==pytest.approx(ndtr(np.linspace(-.4,1.6,100001)/np.sqrt(2)).mean(),abs=1e-6)


@pytest.mark.skipif(not shutil.which("c++"),reason="C++17 compiler required for accelerated scan")
def test_spherical_kernel_matches_reference(tmp_path):
    kernel=compile_kernel(tmp_path)
    data=inputs(8,951,800)
    x,w,noise,steps=data
    cfg=np.array([[0,0],[1,0],[0,.55],[1,.65],[1,1.]])
    pred=run(kernel,data,np.arange(len(steps)+1),cfg)
    sim=Society([dict(x=x,opinions=ndtr(w@x.T/np.sqrt(2)),
                  reliability=ndtr((c-b*noise)/np.sqrt(2))) for b,c in cfg])
    for t in range(801):
        positive=sim.positive()
        aligned=((positive==positive[:,[0]]).all(-1)|(positive!=positive[:,[0]]).all(-1)).all(-1)
        score=metrics(positive)
        np.testing.assert_allclose(pred[t],np.stack([score[:,2],aligned-score[:,2],score[:,0]],1))
        if t<800:
            sim.step(*steps[t])
