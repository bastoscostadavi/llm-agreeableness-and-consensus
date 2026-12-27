import json
import numpy as np
import pytest

from consensus.continuation import DEST, replay
from consensus.initial_only import HORIZON, initialize
from consensus.triads import NAMES, design, load, prompt, record_text


def test_new_paired_design_defaults_to_initial_only():
    d=design(12101,dict(paired=True,offset=.8,pilot=False,equal=False))
    assert d["briefing"]["timing"]=="initial"
    assert prompt(d,None,0,0).count("pre-session")==2
    for t in range(1,10):
        assert "record" not in prompt(d,np.full((3,3),50),0,t)


def test_every_matched_agent_and_turn(tmp_path):
    path=tmp_path/"groups"
    initialize(path)
    with pytest.raises(FileExistsError):
        initialize(path)
    for i in range(1,13):
        key=f"g{i:02d}"
        d,_,_=load(path/key,complete=False)
        old,h,_=replay(DEST/key)
        assert d["rounds"]==old["rounds"][:HORIZON]
        for field in ("seed","items","orders","flip","assigned_mu"):
            assert d[field]==old[field]
        unprompted=design(d["seed"])
        unprompted["rounds"]=old["rounds"]
        for r in range(3):
            first=prompt(d,None,r,0)
            counts=[0,0,0]
            for e in range(3):
                if r!=e:
                    assert first.count(record_text(old,r,e))==1
            for t in range(1,HORIZON+1):
                event=d["rounds"][t-1][r]
                counts[event["speaker"]]+=int(event["shown"])
                # This also checks withheld turns and first contacts.
                assert prompt(d,h[t-1],r,t)==prompt(unprompted,h[t-1],r,t)
            assert counts==[0 if e==r else 10 for e in range(3)]


def test_replay_rejects_accidental_reminder(tmp_path):
    initialize(tmp_path/"groups")
    path=tmp_path/"groups"/"g01"
    d,_,_=load(path,complete=False)
    log=[dict(actor=actor,prompt=prompt(d,None,r,0),
              raw=json.dumps(dict(step=0,chance=[50,50,50])))
         for r,actor in enumerate(NAMES)]
    msg=prompt(d,[[50]*3]*3,0,1)
    log.append(dict(actor="J",prompt=record_text(d,0,1)+"\n"+msg,
                    raw=json.dumps(dict(step=1,chance=52))))
    (path/"replies.jsonl").write_text("".join(json.dumps(r)+"\n" for r in log))
    with pytest.raises(ValueError,match="invalid turn"):
        load(path,complete=False)
