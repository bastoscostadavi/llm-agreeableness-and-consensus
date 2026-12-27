import json
import shutil
import numpy as np
import pytest
from scipy.special import ndtr

from consensus.initial_trust import panels, roll
from consensus.neutral import encounters, invert
from consensus.neutral_fit import matrix, weights, evaluate
from consensus.triads import design, briefing_text, init, load, turn, NAMES
from consensus.threshold import inputs, compile_kernel, run
from consensus.model import Society, metrics


def test_balanced_information():
    d=design(12,dict(offset=.25,equal=False,pilot=False))
    base=design(12)
    for key in ("orders","flip","items","rounds"):
        assert d[key]==base[key]
    mu=np.array(d["assigned_mu"],float)
    assert np.nanmean(mu)==pytest.approx(.25)
    x=np.sort(mu[~np.eye(3,dtype=bool)]-.25)
    assert np.allclose(x,-x[::-1])
    assert np.array_equal(np.floor(3*x),np.arange(-3,3))
    assert not briefing_text(base,2)
    assert "50.0%" in briefing_text(design(32,dict(offset=0,equal=True,pilot=False)),0)


def test_zero_shift_start_inversion():
    p=np.array([.2,.4,.6,.8])
    s=np.array([1,-1,1,-1])
    a=[-1.,0.,1.]
    np.testing.assert_array_equal(invert(p,s,p,a),np.zeros((3,4)))


def test_heldout_exclusion():
    pars=np.array([[0,1,1],[-.1,1,1],[.1,1,1]])
    loss=np.array([[1.,1.,1.],[.5,1,1],[0,0,1.]])
    copy=loss.copy()
    copy[:,0]=[0,2,55]
    w=weights(3,100)
    a,f=evaluate(loss,pars,w)
    b,g=evaluate(copy,pars,w)
    assert f[0]==g[0]
    assert a["fitted_a"]!=b["fitted_a"]
    assert all(t["positive"] in (0,2) for t in g)


@pytest.mark.parametrize("pilot",[True,False])
def test_briefing_once_and_warmup(tmp_path,pilot):
    root=tmp_path/"arms"
    init(root,2,briefings=[dict(pilot=pilot,equal=False,offset=0)]*2)
    for path in root.iterdir():
        for t in range(4 if pilot else 10):
            for j,actor in enumerate(NAMES):
                val=[45,60,40] if t==0 else 40+j+t
                raw=json.dumps(dict(step=t,chance=val))
                turn(path,actor,raw,timeout=0)
        _,hist,_=load(path)
        assert len(hist)==(4 if pilot else 10)
        assert (path/"replies.jsonl").read_text().count("uncertain starting estimates")==3
    rows=encounters(root)
    prior=matrix(rows,[r["assigned_mu"] for r in rows])
    np.testing.assert_allclose(prior.sum(axis=(-1,-2)),0,atol=1e-12)
    if pilot:
        return
    data=panels(root)
    def later():
        return roll(data,0.,a=.4,autonomous=True,warmup=3,noise=prior)
    path=later()
    np.testing.assert_allclose(path[0,:,:4],data["state"][:,:4])
    data["pre"][:,3:]=.8
    data["post"][:,3:]=.6
    data["state"][:,4:]=.1
    data["vote"][:,3:]*=-1
    np.testing.assert_array_equal(path,later())


@pytest.mark.skipif(not shutil.which("c++"),reason="C++17 compiler required")
def test_nonzero_shift_kernel(tmp_path):
    data=inputs(6,1234,450)
    x,w,u,schedule=data
    cfg=np.array([[1,0,-.25],[1,-.3,1.3],[1,.1,.6],[1,.7,2.5]])
    expected=run(compile_kernel(tmp_path),data,np.arange(451),cfg)
    sim=Society([dict(x=x,opinions=ndtr(w@x.T/np.sqrt(2)),
                 reliability=ndtr((d-u)/np.sqrt(2))) for _,d,a in cfg],a=cfg[:,2])
    for t in range(451):
        m=metrics(sim.positive())
        np.testing.assert_allclose(expected[t][:,[0,2]],m[:,[2,0]])
        if t<450:
            sim.step(*schedule[t])


def test_equal_prompt_only_on_first_contact():
    from consensus.triads import prompt
    d=design(12000,dict(offset=0.,equal=True,pilot=False))
    for r in range(3):
        intro=[]
        for t in range(1,10):
            msg=prompt(d,np.full((3,3),60),r,t)
            if "50.0%" in msg:
                e=d["rounds"][t-1][r]
                assert t<=3 and e["shown"]
                intro.append(e["speaker"])
        assert len(set(intro))==2


def test_full_recovery_without_noise():
    from consensus.neutral_validation import trial
    from pathlib import Path
    data=panels(Path(__file__).resolve().parents[1]/"initial_trust"/"groups")
    rng=np.random.default_rng(451)
    for a in (0.,-.6,.6):
        row=trial(data,np.zeros((12,3,3)),a,rng,0.)
        assert row["oracle_a"]==row["fitted_a"]==a


def test_paired_source_symmetry_and_repeated_cue():
    from consensus.triads import prompt
    d=design(12101,dict(offset=0.,equal=False,pilot=False,paired=True,timing="legacy"))
    scores=np.array(d["assigned_mu"],float)
    np.testing.assert_allclose(np.nansum(scores,axis=1),0)
    for r in range(3):
        for t in range(1,10):
            event=d["rounds"][t-1][r]
            msg=prompt(d,np.full((3,3),60),r,t)
            assert ("original record" in msg)==event["shown"]
            if event["shown"]:
                mu=scores[r,event["speaker"]]
                assert ("opposite to" in msg)==(mu>0)
                assert f"{100*ndtr(abs(mu)/np.sqrt(2)):.1f}%" in msg


def test_matched_schedule_bootstrap():
    from consensus.neutral_fit import contrasts
    b=dict(seeds=[1,2,3],initial=dict(group_means=[-.1,-.4,-.2]))
    c=dict(seeds=[1,2,3],initial=dict(group_means=[.2,-.1,.1]))
    result=contrasts({"unprompted":b,"new":c})[0]
    for name in ("mean_change","lo","hi"):
        assert result[name]==pytest.approx(.3)
    with pytest.raises(ValueError):
        contrasts({"unprompted":b,"new":dict(c,seeds=[3,2,1])})


def test_adjusted_reuses_pairing():
    for seed in range(12101,12113):
        def assigned(b):
            d=design(seed,dict(offset=b,equal=False,pilot=False,paired=True))
            return np.array(d["assigned_mu"],float)
        np.testing.assert_allclose(assigned(.49),assigned(0)+.49,equal_nan=True)
        np.testing.assert_allclose(np.nanmean(assigned(.49),axis=1),.49)


def test_agreement_channels():
    from pathlib import Path
    data=panels(Path(__file__).resolve().parents[1]/"initial_trust"/"groups")
    for channel in ("opinion_only","trust_only"):
        np.testing.assert_array_equal(roll(data,.3),roll(data,.3,shift_channel=channel))
    full=roll(data,.3,a=.65)
    baseline=roll(data,.3)
    opinion=roll(data,.3,a=.65,shift_channel="opinion_only")
    trust=roll(data,.3,a=.65,shift_channel="trust_only")
    np.testing.assert_array_equal(full[:,:,:3],opinion[:,:,:3])
    np.testing.assert_array_equal(baseline[:,:,:3],trust[:,:,:3])
    assert not np.allclose(trust[:,:,3:],baseline[:,:,3:])
    assert not np.allclose(opinion[:,:,3:],full[:,:,3:])


def test_fixed_record_and_repeated_step():
    from pathlib import Path
    from consensus.neutral_fit import match_controls
    src=Path(__file__).resolve().parents[1]/"neutral"/"paired"
    rows=encounters(src)
    data=panels(src)
    u=np.array([x["assigned_mu"] for x in rows])
    steps=.01+.12*(2*ndtr(-u/np.sqrt(2))-1)
    for row,step in zip(rows,steps):
        row["toward"]=100*step
    moves=matrix(rows,steps)[0]
    g,_,r=np.ogrid[:len(moves),:6,:3]
    data["pre"][:,3:]=.5
    data["post"][:,3:]=.5+data["vote"][:,3:]*moves[g,r,data["speaker"][:,3:]]
    result=match_controls(data,rows)
    assert result["fixed_record"]<1e-12
    assert result["repeat_first"]<1e-12


def test_movement_summaries():
    from pathlib import Path
    from consensus.neutral_fit import movement
    src=Path(__file__).resolve().parents[1]/"neutral"/"paired"
    rows=encounters(src)
    summary={(r["record"],r["period"]):r for r in movement(panels(src),rows)}
    first=summary["all","first"]
    assert first["n"]==len(rows)
    assert first["toward"]==sum(x["toward"]>0 for x in rows)
    assert first["away"]==sum(x["toward"]<0 for x in rows)
    assert summary["all","later"]["n"]==3*len(rows)
    for key in ("below_chance","above_chance"):
        assert summary[key,"first"]["n"]==len(rows)//2
