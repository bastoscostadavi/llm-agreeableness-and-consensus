import json

import numpy as np
import pytest

from consensus.collect import turn
from consensus.fit import analyze
from consensus.phase import sweep
from consensus.protocol import design, load, name, parse, save_design
from consensus.run import experiment


@pytest.mark.parametrize("a", [-.65, 0., .6])
def test_recovery(tmp_path, a):
    paths = [tmp_path/str(i) for i in range(4)]
    for i, path in enumerate(paths):
        d = design(i, n=4, k=3, p=6, steps=40, geometry="sphere", source=f"synthetic:{a}")
        assert experiment(path, d, teacher_a=a) == 40
        assert experiment(path, d, teacher_a=a) == 0
    result = analyze(paths[:2], paths[2:], tmp_path/"analysis", draws=10)
    assert result["test"]["agreeableness"]["a"] == pytest.approx(a)
    assert result["test"]["agreeableness"]["joint_rmse_pp"] < 1e-9
    assert result["diagnostics"]["other_agreeableness_rmse_pp"] < 1e-9
    assert result["autonomous"]["agreeableness"]["mae_pair_agreement"] == 0
    with pytest.raises(ValueError, match="Repeated seed"):
        analyze(paths[:2], paths[1:], tmp_path/"analysis")


def test_relay_and_resume(tmp_path):
    d = design(9, steps=2)
    path = tmp_path/"society"
    save_design(path, d)
    e, r, i = d["schedule"][0]
    assert turn(path, name(e)) == "WAIT"
    assert f"assessor {name(r)}" in turn(path, name(r))
    answer = '{"step":1,"p":[30,60,50],"q":49}'
    with pytest.raises(ValueError):
        turn(path, name(e), answer)
    turn(path, name(r), answer)
    with pytest.raises(ValueError):
        turn(path, answer=answer)
    with pytest.raises(ValueError, match="invalid response"):
        experiment(path, d, ask=lambda msg: "malformed")
    assert len(load(path)[1]) == 1
    assert experiment(path, d, ask=lambda msg: '{"step":2,"p":[1,2,3],"q":45}') == 1
    assert turn(path) == "DONE"
    assert len(load(path, complete=True)[1]) == 2
    with pytest.raises(ValueError, match="backend changed"):
        experiment(path, dict(d, source="other"))
    log = path/"events.jsonl"
    log.write_text(log.read_text().replace("anonymous", "named", 1))
    with pytest.raises(ValueError, match="mismatch"):
        load(path)


@pytest.mark.parametrize("bad", [True, -2, 101, float("nan"), "31"])
def test_invalid_percentage(bad):
    with pytest.raises(ValueError):
        parse(json.dumps(dict(step=1, p=[10, 20, 30], q=bad)), 0, 3)


def test_common_random_numbers_and_batching():
    args = ([-.2, 0., .5], [11, 12, 13, 14], 4, 2, 4, 30, "sphere", [10])
    a = sweep(*args, batch_size=3)
    assert a == sweep(*args, batch_size=1)
    for row in a:
        if row["step"] == 0 or row["a"] == 0:
            assert row["delta_pair_agreement"] == row["delta_full_consensus"] == 0
    assert np.allclose([row["pair_agreement"] for row in a[:3]], a[0]["pair_agreement"])


def test_real_backend_prompt_contract(tmp_path):
    # No live account required. Verify realistic custom responses, restart and prompt privacy.
    calls = []
    d = design(14, n=5, steps=4, k=2, p=4, geometry="sphere", source="mock")
    def answer(prompt):
        calls.append(prompt)
        assert "agreeableness" not in prompt.lower()
        assert "consensus" not in prompt.lower()
        assert "schedule" not in prompt.lower()
        return json.dumps({"step": len(calls), "p": [0, 100, 49, 51], "q": 50})
    experiment(tmp_path/"run", d, answer)
    experiment(tmp_path/"run", d, answer)
    assert len(calls) == 4
    assert [r["prompt"] for r in load(tmp_path/"run", complete=True)[1]] == calls


def test_single_issue_and_held_out_data_do_not_change_fit(tmp_path):
    paths = [tmp_path/str(i) for i in range(3)]
    for i, path in enumerate(paths):
        d = design(40+i, n=4, k=1, p=1, steps=15, source="controlled")
        experiment(path, d, teacher_a=[.35, -1., 1.][i])
    a, b = [analyze(paths[:1], [path], tmp_path/"results") for path in paths[1:]]
    assert a["train"] == b["train"]
    assert a["test"]["agreeableness"]["a"] == b["test"]["agreeableness"]["a"]
    assert a["bootstrap_95"] is None
    assert "other_original_rmse_pp" not in a["diagnostics"]
