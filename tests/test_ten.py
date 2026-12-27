"""The prospective N=10 benchmark has no external dependencies during replay."""
import json
import csv
import numpy as np
import pytest
from scipy.special import ndtr

from consensus.ten import (N, P, PILOT_SEED, ROOT, design, display, frame, schedule,
                           theory_inputs, vote, world)
from consensus.ten_run import (DEFAULT_SWEEPS, WINDOW, Society, collect, manifest,
                                parse, read, replay)
from consensus.ten_check import analyze, order, probes
from consensus.ten_source import analyze as sources, expected
from consensus.ten_horizon import measure
from consensus.threshold import compile_kernel, run


def test_paired_schedule():
    x, w, noise, events = theory_inputs(PILOT_SEED, 500)
    assert w.shape == (N, 3) and x.shape == (P, 3)
    assert np.max(abs(noise)) <= 1
    np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1.)
    assert (events[:, 0] != events[:, 1]).all()
    np.testing.assert_array_equal(events[:40], schedule(PILOT_SEED, 40))
    assert vote([0]*3, x[0]) == 1


@pytest.mark.parametrize("flip", [True, False])
def test_local_frames(flip):
    d = design(103)
    for normal in d["x"]:
        basis = frame(normal, flip)
        np.testing.assert_allclose(basis@basis.T, np.eye(3), atol=1e-12)
        for w in d["w"]:
            local = display(w, normal, flip)
            assert world(w, normal, local, flip) == w
            shift = [.3, -.2, .5]
            changed = world(w, normal, np.array(local)+shift, flip)
            np.testing.assert_allclose(basis @ (np.array(changed)-w), shift)


@pytest.mark.parametrize("raw", ["{}", "[false,1,2]", "[NaN,0,1]", "[1,2]", "[1e309,0,0]"])
def test_rejections(raw):
    with pytest.raises(ValueError):
        parse(raw)


def test_manual_resume_and_integrity(tmp_path):
    s = manifest(9021, "test", "plain", "relay")
    cur = collect(tmp_path, s, 3)
    with pytest.raises(ValueError):
        collect(tmp_path, s, 3, step=2, reply="[1,2,3]")
    with pytest.raises(ValueError):
        collect(tmp_path, s, 3, step=1, reply="not JSON")
    assert read(tmp_path)[1] == []
    assert (tmp_path/"rejected.jsonl").is_file()
    collect(tmp_path, s, 3, step=1, reply="[1,2,3]")
    sim = replay(*read(tmp_path), events=10)
    assert sim.w["ABCDEFGHIJ".index(cur["listener"])] == [1,2,3]
    assert sum(a != b for a,b in zip(s["w"],sim.w)) == 1
    with pytest.raises(ValueError):
        collect(tmp_path, dict(s, model="new"), 3)
    spec, rows = read(tmp_path)
    rows[0]["vote"] *= -1
    with pytest.raises(ValueError):
        replay(spec, rows)


@pytest.mark.parametrize("variant", ["plain", "dot", "local", "mirror"])
def test_private_http_history_and_replay(variant, tmp_path):
    spec = manifest(501, "test", variant, "http")
    seen = {}
    calls = []

    def answer(_, msgs):
        who = msgs[0]["content"].split()[3].strip(".")
        previous = seen.setdefault(who, [])
        assert [m["content"] for m in msgs[1::2]] == previous[-WINDOW:]
        assert sum(m["content"].startswith("You are") for m in msgs) == 1
        calls.append(who)
        val = json.dumps([len(calls)/100, .1, .2])
        previous.append(val)
        return val

    collect(tmp_path, spec, 200, ask=answer)
    collect(tmp_path, spec, 500, ask=answer)
    assert len(calls) == 500 and max(map(len,seen.values())) > WINDOW
    assert replay(*read(tmp_path)).index == 500


def test_pilots_and_controls(tmp_path):
    for variant, moved in [("dot",12),("plain",8)]:
        spec, rows = read(ROOT/"pilot"/variant)
        summary, series, changes = analyze(spec, rows)
        assert summary["moves"] == moved and len(changes) == 40
        assert sum(c["first"] for c in changes) == N
        assert series[-1]["status"] == "mixed"
    checks = probes(spec, rows, ROOT/"pilot"/"probes.jsonl")
    assert len(checks) == N and sum(r["gap"] > 1e-6 for r in checks) == 3
    results = sources(ROOT/"pilot"/"source.jsonl", tmp_path)
    assert len(results) == 10 and all(c["same"] == c["new"] == 40 for c in results)


def test_prediction_at_zero_perceived_agreement():
    for a in (-.5, 0., .889, 2.446):
        for mu in [-1., 0., .8]:
            assert abs(expected(100*ndtr(-a), a, mu)["effect"]) < 1e-12
            assert expected(20, a, mu, trust_rate=0)["effect"] == 0
    assert expected(10, .889, -.849)["effect"] < 0 < expected(50, .889, -.849)["effect"]


def test_kernel_gains_and_consensus_window(tmp_path):
    kernel = compile_kernel(tmp_path)
    checks = np.array([0, 1, 9, 10, 100])
    data = theory_inputs(45, N*checks[-1])
    old = run(kernel, data, checks*N, [[1,.85,.89]], order=True)
    y = measure(kernel, 45, [[1,.85,.89,1,1],[1,.85,.89,0,0]], checks)
    np.testing.assert_array_equal(y[:,0,:9], old[:,0])
    np.testing.assert_array_equal(y[:,1,:9], np.tile(y[0,1,:9],(len(checks),1)))
    assert not y[:3,:,-1].any()
    assert old[0,0,3] == pytest.approx(order(data[1], data[0])["C_w"])
    with pytest.raises(ValueError):
        run(kernel, data, checks*N, [[1,0,0,1,-.1]])


def test_planning_budget():
    doc = json.loads((ROOT/"results/horizon.json").read_text())
    with (ROOT/"results/horizon.csv").open() as f:
        rows = list(csv.DictReader(f))
    for name, t in doc["sustained_from"].items():
        checks = [r for r in rows if r["model"] == name]
        selected = next((int(r["sweeps"]) for k,r in enumerate(checks)
                         if all(int(s["stable"])/int(s["seeds"]) >= doc["target"]
                                for s in checks[k:])), None)
        assert t == selected
    assert DEFAULT_SWEEPS*N == doc["events"] == 81920


def test_ballot_geometry_and_logs(tmp_path):
    from consensus.ten_ballot import PAIRS, PLANES, coords, H
    from consensus.ten_check import ballot_report
    path = ROOT/"pilot"/"ballot"
    s, rows = read(path)
    assert len(rows) == 50
    np.testing.assert_allclose(H.T@H, np.eye(3))
    np.testing.assert_allclose(np.linalg.norm(PLANES, axis=1), 1.)
    for row in rows:
        v = row["after"]
        assert np.isclose(sum(v), 100.)
        assert np.array_equal(coords(v)@PLANES.T >= 0, [v[i]>=v[j] for i,j in PAIRS])
    result = ballot_report(path, tmp_path)
    assert result["moves"] == 1 and result["disagreements"] == 23
    with pytest.raises(ValueError):
        replay(s, [dict(rows[0], raw="[20,20,20,20]")])
    sim = replay(s, rows[:N], events=N+1)
    assert sim.current()["speaker"] == "A"
    assert sim.current()["listener"] == "C"
    assert sim.current()["prompt"] == rows[N]["prompt"]


def test_ballot_bounded_context(tmp_path):
    spec = manifest(200, "test", "ballot", "http")
    calls = []
    def reply(_, messages):
        assert messages[0]["content"].startswith("You are forecaster")
        assert len(messages) <= 1+2*(1+WINDOW)
        calls.append(len(messages))
        return "[20,20,35,25]"
    collect(tmp_path, spec, 90, ask=reply)
    collect(tmp_path, spec, 510, ask=reply)
    assert len(calls) == 510 and calls.count(1) == N
    assert replay(*read(tmp_path)).index == 510


def test_matched_activity_and_geometry():
    from consensus.ten_check import ballot_activity, geometry
    samples = ballot_activity(*read(ROOT/"pilot"/"ballot"), count=16)
    assert len(samples) == 8 and all(r["observed"] == 1 for r in samples)
    assert all(r["updates"] == 16*40 for r in samples)
    matches = geometry(*read(ROOT/"pilot"/"plain"), count=16)
    assert sum(m["near"] for m in matches if m["sample"] != "Luna_triads"
               and m["tolerance_km"] == .001) == 16
