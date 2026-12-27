"""Check the phase projections against the individual opinions and earlier integrals."""
import json

import numpy as np
import pytest

from consensus.joint import Grid, ROOT, cohort
from consensus.map_surface import OUT, PREVIOUS
from consensus.phase_fit import condition, nodes
from consensus.phase_transfer import configs, short_simulations


def table(filename):
    return np.genfromtxt(filename, names=True, delimiter=",", dtype=None, encoding="utf8")


@pytest.mark.parametrize("fixed_width", [True, False])
@pytest.mark.parametrize("zero", [True, False])
def test_nested_draws(fixed_width, zero):
    grid = Grid(step=.25, da=.25, ns=5, bound=1.25)
    rng = np.random.default_rng(71)
    p = np.exp(grid.prior())
    q, i, j = condition(p, grid, fixed_width, zero)
    expected = np.exp(grid.prior(shift="zero" if zero else "signed",
                                 width=1. if fixed_width else None))
    restored = np.zeros_like(p)
    restored[i:i+len(q), :, :, j:j+q.shape[-1]] = q
    np.testing.assert_allclose(restored, expected, atol=1e-13)
    nd = nodes(p, grid, fixed_width, zero, 512, rng)
    assert bool(np.all(grid.axes[0][nd[:, 0]] == 0.)) == zero
    assert bool(np.all(grid.axes[3][nd[:, 3]] == 1.)) == fixed_width


@pytest.mark.parametrize("family,previous", [("diagram","width_one"),("free_width","free")])
def test_holdout_reproduces_raw_targets_and_separate_joint_fit(family, previous):
    actual = 100*cohort("unprompted")["post"][:, 3:]
    predictions = table(OUT/"predictions.csv")
    p = predictions[predictions["family"] == family]
    assert len(p) == actual.size == 216
    p.sort(order=["group","round","listener"])
    np.testing.assert_array_equal(p["group"], np.repeat(np.arange(1,13),18))
    np.testing.assert_array_equal(p["round"], np.tile(np.repeat(np.arange(4,10),3),12))
    np.testing.assert_array_equal(p["listener"], np.tile(list("JKL"),72))
    np.testing.assert_allclose(p["observed_pp"], actual.ravel())
    summary = json.loads((OUT/"comparison.json").read_text())[family]
    folds, old = table(OUT/"folds.csv"), table(PREVIOUS/"folds.csv")
    for method in ("updating", "fixed", "freeze_same_fit"):
        f = folds[(folds["trust"] == method) & (folds["family"] == family)]
        err = (p[method]-p["observed_pp"]).reshape(12,18)
        np.testing.assert_allclose(f["mse_pp2"], (err**2).mean(1))
        assert summary[method+"_rmse_pp"] == pytest.approx(np.sqrt((err**2).mean()))
        if method == "updating":
            for shift, key in (("signed","log_score"), ("zero","zero_a_log_score")):
                earlier = old[(old["family"] == previous) & (old["shift"] == shift)]
                np.testing.assert_allclose(f[key], earlier["log_score"], atol=1e-8)


def test_sign_convention_and_paired_draws():
    draws = configs(OUT)
    model = json.loads((OUT/"updating.json").read_text())
    for key in ("diagram", "diagram_zero", "free_width"):
        p = model[key]
        np.testing.assert_allclose(draws[key].mean(0), [
            p["width"]["mean"], -p["center"]["mean"], p["a"]["mean"]], atol=.012)
    np.testing.assert_array_equal(draws["diagram"][:,:2], draws["same_center_zero"][:,:2])
    assert np.all(draws["same_center_zero"][:,2] == 0)
    within = short_simulations({k:v[:32] for k,v in draws.items()})
    assert within[0]["unanimous_issues"] == 26
    assert within[0]["consensus"] == 4
    for row in within:
        assert row["mixed"]+row["consensus"]+row["polarized"] == 12
    for row in table(OUT/"transfer.csv"):
        rates = [row[k] for k in ("consensus","polarization","mixed")]
        assert sum(rates) == pytest.approx(1.)
        assert all(0 <= x <= 1 and (x*row["seeds"]).is_integer() for x in rates)


def test_original_surface_and_width_of_second_slice():
    surface = table(OUT/"surface.csv")
    with np.load(ROOT/"neutral/results/surface_12.npz") as data:
        points = data["configs"]
        actual = data["outcomes"][:, -1].mean(0)
    for (_, m, a), values in zip(points, actual, strict=True):
        row = surface[(surface["mean_mu"] == -m) & (surface["a"] == a)]
        assert len(row) == 1
        np.testing.assert_array_equal([row["consensus"][0],row["polarization"][0]], values[:2])
    narrow = table(OUT/"narrow.csv")
    fitted = json.loads((OUT/"updating.json").read_text())
    np.testing.assert_allclose(narrow["width"], fitted["free_width"]["width"]["mean"])
