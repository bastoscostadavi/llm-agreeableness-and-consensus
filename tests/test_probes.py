import json
from itertools import product

import numpy as np
import pytest

from consensus.model import Society
from consensus.probes import design, parse, submit, initialize, read, W, MU
from consensus.response import theoretical, invert, forward, probabilities, training, analyze


def test_balanced_blinded_design():
    packets = design()
    for split in ["train", "test"]:
        cells = []
        controls = 0
        for key, p in packets.items():
            if p["split"] != split or p["arm"] != "m":
                continue
            assert p["rows"] == packets["p"+key[1:]]["rows"]
            assert "agreeableness" not in p["prompt"]
            active = [(r["w"]*r["vote"], r["mu"], r["vote"]) for r in p["rows"] if r["vote"]]
            assert len({row[:2] for row in active}) == len(active)
            cells.extend(active)
            controls += len(p["rows"])-len(active)
        assert sorted(cells) == sorted(product(W, MU, [-1, 1]))
        assert controls == 10


@pytest.mark.parametrize("a", [-1., 0., .4])
def test_moment_recovery_and_zero_skill(a):
    cases = np.array(list(product(W, MU, [-1, 1])))
    theory = theoretical(cases, a)[0]
    reports = forward(cases, theory)
    np.testing.assert_allclose(invert(cases, reports), theory, atol=1e-14)
    assert np.all(theory[cases[:, 1] == 0][:, [0, 2]] == 0)
    fit, _ = training(cases, reports, probabilities(reports))
    assert fit["a"] == fit["probability_a"] == a
    assert all(v == a for v in fit["individual_shifts"].values())
    if a == 0:
        assert np.all(theory[cases[:, 0] == 0][:, [1, 3]] == 0)


def test_projections_match_the_society_code():
    for w, mu, vote in product(W, MU, [-1, 1]):
        cases = np.array([[w, mu, vote]])
        initial = probabilities(forward(cases, np.zeros((1, 4))))[0]/100
        d = dict(x=[[1]], opinions=[[.6 if vote == 1 else .4], [initial[0]]],
                 reliability=[[.5, .5], [initial[1], .5]])
        shifts = [-.3, 0, .7]
        state = Society([d], shifts)
        state.step(0, 1, 0)
        m = forward(cases, theoretical(cases, shifts))
        p, q = state.ledger()
        np.testing.assert_allclose(probabilities(m)[:, 0, :]/100,
                                   np.stack([p[:, 1, 0], q[:, 1, 0]], axis=1), atol=1e-12)
        np.testing.assert_allclose(m[:, 0, 1]**2, state.C[:, 1, 0, 0])
        np.testing.assert_allclose(m[:, 0, 3]**2, state.V[:, 1, 0])


def test_invalid_and_duplicate_responses(tmp_path):
    root = tmp_path/"probes"
    initialize(root, 1, 2, "example", single=True)
    packet = read(root)["packets"]["s01"]
    for raw in ["[[1,2,-1,0,1]]", "[[2,1,1,0,1]]", "[[1,0,1,0,NaN]]", "[]"]:
        with pytest.raises(ValueError):
            parse(raw, packet)
    raw = "[[1,0,1,0,1]]"
    submit(root, "s01", packet, raw)
    with pytest.raises(FileExistsError):
        submit(root, "s01", packet, raw)


def test_offline_protocol_known_shift(tmp_path):
    root = tmp_path/"test"
    initialize(root, 42, 2, "synthetic")
    for name, packet in read(root)["packets"].items():
        values = []
        for i, row in enumerate(packet["rows"], 1):
            x = np.array([[row["w"], row["mu"], row["vote"]]])
            f = theoretical(x, .47)[0] if row["vote"] else np.zeros((1, 4))
            m = forward(x, f)
            answer = m if packet["arm"] == "m" else probabilities(m)
            values.append([i, *answer[0].tolist()])
        submit(root, name, packet, json.dumps(values))
    result = analyze(root, root/"out")
    assert result["test_response_rmse"]["shifted"]["joint"] < 1e-12
    assert result["test_probability_rmse_pp"]["transfer"]["joint"] < 1e-12
    assert result["test_active_per_task"] == 50


def test_full_single_case_split_and_known_a(tmp_path):
    from consensus.replication import independent_cases, split_mask, split_sensitivity
    for key in ["single", "extension"]:
        root = tmp_path/key
        initialize(root, 1, 2, "test", **{key: True})
        for name, item in read(root)["packets"].items():
            submit(root, name, item, "[[1,0,1,0,1]]")
    _, x, _ = independent_cases(tmp_path/"single", tmp_path/"extension")
    mask = split_mask(x)
    assert mask.sum() == (~mask).sum() == 25
    for group in [x[mask], x[~mask]]:
        assert {(w*s, mu) for w, mu, s in group} == set(product(W, MU))
    result = split_sensitivity(x, theoretical(x, .35)[0], draws=20)
    assert result["shift_quantiles"] == [.35]*3
    assert result["fraction_improved"] == 1.
