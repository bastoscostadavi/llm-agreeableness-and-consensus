"""Round-9 forecasts under the 48-round balanced continuation, without later replies."""
import json

import numpy as np

from .continuation import extension
from .fit import write_csv
from .initial_trust import roll, signs
from .joint import Fit, Kernel, ROOT, draw_pairs, matrices
from .persistence import classify
from .phase_fit import PhaseGrid, nodes, population, posterior, priors


def future(data, seeds):
    """Construct the same design from its seeds. Do not access any extension responses."""
    order = np.array([[[m["speaker"] for m in step] for step in extension(seed)["rounds"]]
                      for seed in seeds])
    return dict(data, speaker=np.concatenate([data["speaker"], order], axis=1),
                shown=np.concatenate([data["shown"], np.ones_like(order, bool)], axis=1))


def forecast(root=ROOT/"haiku", count=4096):
    data, info = population(root/"groups")
    plan = future(data, info["seeds"])
    grid = PhaseGrid()
    fit = Fit(Kernel(), data, grid, robust=True, folds=False)
    prob, _ = posterior(fit, priors(grid)["both"])
    rng = np.random.default_rng(271219)
    selected = nodes(prob, grid, count, rng)
    starts = matrices(draw_pairs(fit, selected, rng), fit.peers)
    shift, scale = [x[idx] for x, idx in zip(grid.axes[:2], selected.T[:2])]
    expected = json.loads((root/"results/updating.json").read_text())["both"]
    np.testing.assert_allclose(prob.sum(axis=(1, 2))@grid.axes[0], expected["a"]["mean"])
    rows, groups = [], []
    for noisy in (False, True):
        batches, issues, strict = [], [], []
        for j in range(0, count, 128):
            part = slice(j, j+128)
            noise = None
            if noisy:
                shape = (len(shift[part]), len(starts[0]), 48, 3)
                noise = rng.standard_t(4, size=shape)*scale[part, None, None, None]/100
            p = roll(plan, 0., a=shift[part], noise=starts[part], warmup=9,
                     autonomous=True, innovations=noise)
            np.testing.assert_array_equal(p[:, :, :10], np.broadcast_to(data["state"], p[:, :, :10].shape))
            p = p[:, :, 9:]
            side = signs(p, data["ties"][None, :, None])
            batches.append(classify(side))
            issues.append((side == side[..., :1, :]).all(-2).sum(-1))
            strict.append(((p > .5).all(-2) | (p < .5).all(-2)).all(-1))
        phase = np.concatenate(batches)
        aligned = np.concatenate(issues)
        certain = np.concatenate(strict)
        for index in range(phase.shape[2]):
            values = phase[:, :, index]
            yes = (values == 1).sum(axis=1)
            info_row = dict(feedback=noisy, draws=count, round=index+9)
            rows.append(dict(**info_row, consensus=yes.mean(), lo=np.quantile(yes, .025),
                             hi=np.quantile(yes, .975), p_none=(yes == 0).mean(),
                             polarized=(values == 2).sum(1).mean(), mixed=(values == 0).sum(1).mean(),
                             strict=certain[:, :, index].sum(1).mean(),
                             unanimous_issues=aligned[:, :, index].sum(1).mean()))
            for g in range(values.shape[1]):
                groups.append(dict(**info_row, group=g+1, consensus=(values[:, g] == 1).mean(),
                                   polarized=(values[:, g] == 2).mean(),
                                   unanimous_issues=aligned[:, g, index].mean()))
    write_csv(root/"results/forecast57.csv", rows)
    write_csv(root/"results/forecast57_groups.csv", groups)


if __name__ == "__main__":
    forecast()
