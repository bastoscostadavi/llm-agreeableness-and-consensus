import json
import numpy as np
import pytest

from consensus.continuation import FIRST, EXTRA, SOURCE, init, replay, turn
from consensus.persistence import classify, ambiguity, aggregate, WINDOW
from consensus.triads import NAMES, load, vote


def test_extension_balance_and_replay(tmp_path):
    init(tmp_path/"groups")
    path=tmp_path/"groups"/"g01"
    d,h,_=replay(path, complete=False)
    assert h==load(SOURCE/"g01")[1]
    assert len(h)==FIRST+1
    for t in range(FIRST, FIRST+EXTRA,6):
        for r in range(3):
            for i in range(3):
                pair = [d["rounds"][t+i+k][r] for k in (0,3)]
                assert all(x["shown"] and x["issue"]==i for x in pair)
                assert {x["speaker"] for x in pair}==set(range(3))-{r}
    for t in range(FIRST+1, FIRST+7):
        for actor in NAMES:
            raw=json.dumps(dict(step=t,chance=25+t))
            turn(path,actor,raw,timeout=0)
    _,states,pending=replay(path,complete=False)
    assert not pending and len(states)==FIRST+7
    for t in range(FIRST+1, FIRST+7):
        for r in range(3):
            i=(t-1)%3
            assert states[t][r][i]==(75-t if d["flip"][r][i] else 25+t)
    with pytest.raises(ValueError):
        replay(path)
    filename=path/"replies.jsonl"
    filename.write_text(filename.read_text().replace("original record","modified record",1))
    with pytest.raises(ValueError):
        replay(path, complete=False)


def test_two_camps_are_opposite_on_every_issue():
    signs=np.array([[[1,-1,1]]*3,[[1,-1,1],[-1,1,-1],[-1,1,-1]],
                    [[1,-1,1],[-1,1,-1],[-1,-1,1]],
                    [[1,-1,1],[-1,-1,1],[-1,-1,1]]])
    np.testing.assert_array_equal(classify(signs),[1,2,0,0])
    np.testing.assert_array_equal(classify(-signs[:,::-1]),classify(signs))


def test_ambiguous_ties():
    p=np.full((1,3,3),.7)
    p[0,1,2]=.5
    r=ambiguity(p)[0]
    assert r["possible"]=="mixed,consensus" and not r["certain"]
    np.testing.assert_equal(ambiguity(np.full_like(p,.5))[0]["possible"],"mixed,consensus,polarized")


def test_reversals_count_against_stability():
    s=np.ones((3,58,3,3),int)
    s[0,-WINDOW-1,0,0]=-1
    s[1,:,0,:]=-1
    s[2,:,0,:]=-1
    s[2,-6:]*=-1
    result,rows,groups=aggregate(.5+.1*s,s)
    assert result["counts"]["consensus"]["final"]==1
    assert result["counts"]["consensus"]["stable_configuration"]==0
    assert result["counts"]["polarized"]["continuous_class"]==2
    assert result["counts"]["polarized"]["stable_configuration"]==1
    assert not groups[2]["unchanged_signs"] and groups[1]["unchanged_signs"]


def test_identical_prefix_and_hidden_future():
    from consensus.initial_trust import roll
    from consensus.persistence_model import panel
    from consensus.joint import cohort
    data = panel()
    original=cohort("adjusted")
    rng=np.random.default_rng(7123)
    start=rng.uniform(-1,1,(2,12,3,3))
    a=np.array([0.,.4])
    def forecast(err=None):
        return roll(data,0.,a=a,noise=start,autonomous=True,warmup=FIRST,innovations=err)
    clean=forecast()
    np.testing.assert_allclose(clean[:,:,:FIRST+1],np.broadcast_to(original["state"],clean[:,:,:FIRST+1].shape))
    np.testing.assert_array_equal(clean,forecast(np.zeros((2,12,EXTRA,3))))
    shifted=forecast(np.full((2,12,EXTRA,3),.02))
    np.testing.assert_array_equal(shifted[:,:,:FIRST+1],clean[:,:,:FIRST+1])
    assert np.any(shifted[:,:,FIRST+1]!=clean[:,:,FIRST+1])
    np.testing.assert_allclose(clean[:,:,:FIRST+1],
        roll(original,0.,a=a,noise=start,autonomous=True,warmup=FIRST))


def test_every_full_phase_matches_model_rule():
    from itertools import product
    x=np.array(list(product((-1,1),repeat=9))).reshape(-1,3,3)
    for side,label in zip(x,classify(x)):
        if len(set(map(tuple,side)))==1:
            assert label==1
        else:
            candidates=[i for i in range(3) if np.all(side[(i+1)%3]==-side[i])
                        and np.all(side[(i+2)%3]==-side[i])]
            assert label==(2 if candidates else 0)
