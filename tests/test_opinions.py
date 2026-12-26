import json

import numpy as np
import pytest
from scipy.special import ndtr

from consensus.latent import (candidates, dataset, distrust_grid, families, grid_scores, histories,
                              profile, select, simulate)
from consensus.model import Society
from consensus.opinions import initialize, load, prompt, turn, validate, vote


@pytest.mark.parametrize("condition", ["preference", "forecast"])
def test_prompt_blinding_and_history(condition, tmp_path):
    root = tmp_path/"study"
    initialize(root, n=2, condition=condition)
    for path in root.iterdir():
        pre = [30, 55, 50, 80]*4
        message = turn(path)
        for step in range(17):
            for word in ("trust", "reliab", "agreeableness", "alignment", "skill", "distrust"):
                assert word not in message.lower()
            raw = json.dumps(dict(step=step, a_support=pre if step == 0 else pre[step-1]))
            message = turn(path, raw)
            if not step:
                with pytest.raises(ValueError):
                    turn(path, raw)
        assert message == "DONE"
        d, replies, log = load(path, complete=True)
        for i, item in enumerate(d["schedule"]):
            assert log[i+1]["prompt"] == prompt(d, replies[:i+1])
            if pre[i] != 50:
                assert ((pre[i]-50)*vote(item,pre[i]) > 0) == item["align"]
    rows, train, p, votes, y = dataset(root)
    assert train.tolist() == [True, False]
    assert [seq[0]["early_alignments"] for seq in rows] == [3, 1, 3, 1]
    np.testing.assert_array_equal(p, y)
    assert p.shape == votes.shape == (4, 8)


@pytest.mark.parametrize("raw", ["true", "null", "-1", "101", "NaN", "[]"])
def test_invalid_rating(raw):
    with pytest.raises(ValueError):
        validate('{"step":1,"a_support":'+raw+'}', 1)


def sample(seed=14, n=12):
    rng = np.random.default_rng(seed)
    p = rng.uniform(.1, .9, size=(n, 8))
    signs = rng.choice([-1, 1], size=p.shape)
    m = rng.choice(distrust_grid(), size=(1, n, 1))
    return p, signs, m


@pytest.mark.parametrize("a", [-.45, 0, .5])
def test_recover_shift_and_hidden_starts(a):
    p, signs, m = sample()
    y = simulate(p, signs, np.array([[a, 1, 1]]), m)[0, :, 0]
    pars = candidates(rates=(1.,))
    losses, starts = grid_scores(p, signs, y, pars)
    ix = select(losses[:, :3].mean(axis=1), families(pars)["signed"])
    assert pars[ix, 0] == a
    assert losses[ix, 3:].max() < 1e-20
    np.testing.assert_allclose(m[0, :, 0], starts[ix])


def test_later_outcomes_cannot_change_starts_or_predictions():
    p, signs, m = sample(n=8)
    pars = candidates(rates=(0., .5, 1.), shifts=[-.4, 0, .4])
    y = simulate(p, signs, np.array([[.4, .5, 1]]), m)[0, :, 0]
    loss, init = grid_scores(p, signs, y, pars)
    y[4:, 4:] = 1-y[4:, 4:]
    new_loss, other = grid_scores(p, signs, y, pars)
    np.testing.assert_array_equal(loss[:, :2], new_loss[:, :2])
    np.testing.assert_array_equal(init, other)
    with pytest.raises(ValueError):
        profile(p, signs, y, pars)


def test_exact_full_covariance_equivalence():
    p, signs, start = sample(n=2)
    shift = .35
    d = dict(x=np.eye(8).tolist(), opinions=np.stack([np.where(signs[0] > 0, .8, .2), p[0]]),
             reliability=[[.5, .5], [float(ndtr(-start[0, 0, 0]/np.sqrt(2))), .5]])
    society = Society([d], shift)
    pred, path = simulate(p, signs, np.array([[shift, 1, 1]]), start, history=True)
    for t in range(8):
        society.step(0, 1, t)
        ledger, q = society.ledger()
        assert pred[0, 0, 0, t] == pytest.approx(ledger[0, 1, t])
        np.testing.assert_allclose(path[0, 0, 0, t+1], [society.mu[0, 1, 0], society.V[0, 1, 0], q[0, 1, 0]])


def test_frozen_trust_and_opinion():
    p, signs, start = sample()
    pars = np.array([[.5, 1, 0], [.5, 0, 1]])
    pred, paths = simulate(p, signs, pars, np.repeat(start, 2, 0), history=True)
    assert np.all(np.diff(paths[0], axis=-2) == 0)
    np.testing.assert_allclose(pred[1, :, 0], p)
    np.testing.assert_allclose(histories(p, signs, pars[0], start[0, :, 0])[:, 4:],
                               simulate(p, signs, pars[:1], start[:, np.arange(len(p))^1])[0, :, 0, 4:])


def test_two_arm_schedule_reuses_ballots():
    from consensus.opinions import design
    first = design(9116)
    second = design(9116, "forecast")
    for a, b in zip(first["schedule"], second["schedule"]):
        assert all(a[k] == b[k] for k in ("item", "speaker", "align", "tie"))
        assert b["question"].startswith(a["question"])


def test_no_signal_and_shifted_hidden_paths():
    from consensus.latent import resample
    p, signs, _ = sample(n=8)
    pars = candidates(rates=(0., .5, 1.), shifts=[-.4, 0, .4])
    losses, starts = grid_scores(p, signs, p, pars)
    zero = select(losses.mean(axis=1), families(pars)["scaled_nonnegative"])
    assert losses[zero].max() < 1e-20
    assert pars[zero, 0] == 0
    out = resample(losses, pars, np.array([True, True, False, False]), draws=50)
    assert out["scaled_improvement_pp"] == [0., 0., 0.]


def test_shared_initial_means_and_independent_later_paths():
    p, signs, m = sample()
    pars = np.array([[.1, 1., 1.]])
    y = simulate(p, signs, pars, m)[0, :, 0]
    starts = profile(p, signs, y[:, :4], pars, shared=True)
    np.testing.assert_array_equal(starts[:, ::2], starts[:, 1::2])
    _, states = simulate(p, signs, pars, starts[..., None], True)
    assert not np.allclose(states[:, ::2, :, 4], states[:, 1::2, :, 4])


def test_history_contrast_counts_only_late_movement_toward_each_peer():
    from consensus.opinion_fit import contrast
    p, signs, _ = sample(n=4)
    y = p.copy()
    y[:, :4] = 1-p[:, :4]
    y[:, 4:] += signs[:, 4:]*np.array([.05, .02, .03, .04])[:, None]
    out = contrast(y, p, signs)
    assert out["difference_pp"] == pytest.approx(1.)
    assert out["high_larger"] == out["low_larger"] == 1
