import json
import numpy as np
import pytest

from consensus.continuation import FIRST, EXTRA, SOURCE, init, replay, turn
from consensus.persistence import classify, ambiguity, aggregate, initial_means, WINDOW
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


def test_stable_split_and_revision_denominators():
    p=np.full((1,58,3,3),.75)
    p[:,10:,0,0]=.25
    p[:,-1,1,2]=.55
    result,rows,groups=aggregate(p,np.sign(p-.5))
    assert rows[9]["unanimous_issues"]==3
    assert rows[10]["mean_gap_pp"]==pytest.approx(100/9)
    assert rows[-1]["issues_separated"]==1
    assert rows[-1]["stable_groups"]==1
    assert groups[0]["last_flip"]==10
    assert result["issues"]["unanimous_to_split"]==1
    assert result["issues"]["stable_split"]==1
    assert result["issues"]["stable_unanimous"]==2
    assert result["late"]["unchanged"]==3*WINDOW-1
    assert result["late"]["absolute_revision_pp"]==pytest.approx(20/(3*WINDOW))
    assert result["late"]["sign_reversals"]==0
    assert result["gap_change_pp"]["groups_increased"]==1
    # The final 20-point move also widens the gap with each of the two other agents.
    np.testing.assert_allclose(result["gap_change_pp"]["paired_bootstrap_95"],[140/9]*2)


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


def test_group_means_match_original_directed_edges():
    import csv
    from consensus.continuation import ROOT
    for family,path in (("student","student/adjusted"),("gaussian","adjusted")):
        with (ROOT/"joint/results"/path/"edges.csv").open() as source:
            edges=list(csv.DictReader(source))
        group_means=[np.mean([float(e["mean"]) for e in edges if int(e["group"])==g])
                     for g in range(1,13)]
        np.testing.assert_allclose(initial_means(family).mean(0),group_means)


def test_archived_sessions_and_projection_join(tmp_path):
    import csv
    from consensus.continuation import END
    from consensus.persistence import analyze, RESULTS, LABELS
    from consensus.persistence_model import panel
    result=analyze(tmp_path)
    with (tmp_path/"trajectory.csv").open() as source:
        history=list(csv.DictReader(source))
    assert len(history)==END+1
    assert result["groups"]==12
    assert result["final"]["visible_per_listener"]==56
    assert sum(c["final"] for c in result["counts"].values())==12
    data=panel()
    for g in range(12):
        for actor in range(3):
            shown=data["shown"][g,:,actor]
            received=data["speaker"][g,shown,actor]
            np.testing.assert_array_equal(np.bincount(received,minlength=3),
                                          [0 if j==actor else 28 for j in range(3)])
    with (RESULTS/"model_counts.csv").open() as source:
        records=list(csv.DictReader(source))
    assert len(records)==4*len(LABELS)*(EXTRA+1)
    for row in records:
        counts=np.array([int(row[f"n_{k}"]) for k in range(13)])
        assert counts.sum()==int(row["draws"])
        assert counts@np.arange(13)==pytest.approx(float(row["mean_count"])*counts.sum())
        if int(row["round"])==FIRST:
            observed=int(history[FIRST][row["phase"]])
            assert counts[observed]==counts.sum()
