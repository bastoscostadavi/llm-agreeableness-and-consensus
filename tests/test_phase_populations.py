"""Check matched population records, order statistics and the frozen Haiku forecast."""
import json
from tempfile import TemporaryDirectory

import numpy as np
import pytest
from scipy.special import ndtr

from consensus.haiku_bounds import WiderGrid, scale_prior
from consensus.haiku_forecast import future
from consensus.high_shift import extend_schedule
from consensus.joint import ROOT
from consensus.map_surface import OUT
from consensus.model import Society
from consensus.phase_fit import population
from consensus.phase_populations import RESULTS, compare
from consensus.threshold import compile_kernel, inputs, run


def read(path):
    return np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf8")


def test_pair_orders_against_python_dynamics():
    # Compare the fast measurement with the independent vectorized simulator.
    x, w, u, schedule = inputs(7, 50123, 173)
    base = dict(x=x, opinions=ndtr(w@x.T/np.sqrt(2)), reliability=ndtr(-u/np.sqrt(2)))
    sim = Society([base], a=.7)
    sim.w[0], sim.mu[0] = w, u-.4
    with TemporaryDirectory() as tmp:
        kernel = compile_kernel(tmp)
        summaries = run(kernel, (x, w, u, schedule), [0, 173], [[1, .4, .7]], order=True)
        expected = run(kernel, (x, w, u, schedule), [0, 173], [[1, .4, .7]])
    np.testing.assert_array_equal(summaries[:, :, :3], expected)
    for t in range(2):
        if t:
            for e, r, k in schedule:
                sim.step(e, r, k)
        unit = sim.w[0]/np.linalg.norm(sim.w[0], axis=1, keepdims=True)
        trust = 2*sim.ledger()[1][0]-1
        off = np.triu_indices(7, 1)
        rho = (unit@unit.T)[off]
        eta = ((trust+trust.T)/2)[off]
        np.testing.assert_allclose(summaries[t, 0, 3:], [
            rho.mean(), eta.mean(), (rho*eta).mean(), (rho**2).mean(),
            np.linalg.norm(unit.mean(0)), ((rho-rho.mean())*(eta-eta.mean())).mean()
        ], atol=1e-12)


def test_two_ideal_camps_and_one_direction():
    with TemporaryDirectory() as tmp:
        kernel = compile_kernel(tmp)
        for signs, expected in [([1, 1, -1, -1], -1/3), ([1]*4, 1)]:
            x, w, u, schedule = inputs(4, 1, 1)
            w[:] = np.outer(signs, [1., 0., 0.])
            u[:] = -20.*np.outer(signs, signs)
            row = run(kernel, (x, w, u, schedule), [0], [[1., 0., 0.]], order=True)[0, 0]
            np.testing.assert_allclose(row[3:7], [expected, expected, 1., 1.])


def test_surface_includes_paired_original_cells():
    grid = read(RESULTS/"surface.csv")
    assert len(grid) == len(np.unique(grid["a"]))*len(np.unique(grid["mean_mu"]))
    for r in read(OUT/"surface.csv"):
        sub = grid[(grid["a"] == r["a"]) & (grid["mean_mu"] == r["mean_mu"])]
        assert len(sub) == 1
        for name in ("polarization", "consensus"):
            assert sub[name][0] == r[name]
    assert (grid["rho"] >= -1/11).all()
    assert (abs(grid["R_w_mu"]) <= 1).all()


def test_matched_records_and_forecast(tmp_path):
    compare(tmp_path)
    for name in ("directions.csv", "vote_overlap.csv"):
        assert (tmp_path/name).read_bytes() == (RESULTS/name).read_bytes()
    p, info = population(ROOT/"haiku/groups")
    plan = future(p, info["seeds"])
    assert p["state"].shape == (12, 10, 3, 3)
    assert plan["speaker"].shape == (12, 57, 3)
    np.testing.assert_array_equal(plan["speaker"][:, :9], p["speaker"])
    groups = read(RESULTS/"forecast57_groups.csv")
    for r in read(RESULTS/"forecast57.csv"):
        sub = groups[(groups["feedback"] == r["feedback"]) & (groups["round"] == r["round"])]
        assert len(sub) == 12
        for name in ("consensus", "polarized", "unanimous_issues"):
            assert sub[name].sum() == pytest.approx(r[name])
        assert r["mixed"]+r["polarized"]+r["consensus"] == pytest.approx(12)
    prefix = inputs(12, 85000, 24000)[-1]
    np.testing.assert_array_equal(extend_schedule(85000, 48000)[-1][:24000], prefix)


def test_wider_prior_and_saved_marginals():
    marginal = read(RESULTS/"shift_marginals.csv")
    estimates = json.loads((RESULTS/"bounds.json").read_text())
    for lower in (1., .5, .25):
        grid = WiderGrid(lower=lower)
        assert grid.axes[1][0] == lower
        assert np.exp(scale_prior(grid)).sum() == pytest.approx(1.)
        sub = marginal[marginal["floor"] == lower]
        assert sub["mass"].sum() == pytest.approx(1.)
        assert sub["a"]@sub["mass"] == pytest.approx(estimates[str(lower)]["a"]["mean"])


def test_displayed_order_map_uses_simulated_range():
    from consensus.phase_plot import EXTENT, field
    grid = read(RESULTS/"surface.csv")
    assert EXTENT[:2] == (-1.5, 1.)
    visible = grid[(grid["mean_mu"] >= EXTENT[0]) & (grid["mean_mu"] <= EXTENT[1])]
    assert len(visible) == 728
    assert np.all(visible["replicates"] == 256)
    for key in ("rho", "trust", "R_w_mu"):
        x, y, z = field(visible, key)
        assert np.isfinite(z).all()
        for column in (0, -1):
            edge = visible[visible["mean_mu"] == x[0, column]]
            np.testing.assert_allclose(z[:, column], np.interp(y[:, column], edge["a"], edge[key]))
