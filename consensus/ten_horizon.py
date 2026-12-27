"""Calibrate a common N=10 horizon from theory and stress-test the unit update rates."""
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
import json

import numpy as np

from . import ten_ballot
from .fit import write_csv
from .map_surface import OUT
from .phase_transfer import configs
from .ten import ROOT, N, CHECKS, theory_inputs
from .threshold import compile_kernel, run

SEED, REPS = 273000, 512
SCENARIOS = ("symmetric", "Luna", "Haiku", "Haiku_wide_mean", "a3_mu0",
             "Luna_half_gains", "Haiku_half_gains", "Luna_slow_trust", "Luna_fixed_trust")
TARGET = .95


def measure(kernel, seed, params, checks=CHECKS, ballot=False):
    data = theory_inputs(seed, N*checks[-1])
    if ballot:
        polls = np.array(ten_ballot.design(seed)["counts"])*100/sum(ten_ballot.COUNTS)
        data = ten_ballot.PLANES, ten_ballot.coords(polls), *data[2:]
    # Record exact unanimity at every sweep. Measure continuous order separately
    # so we need not recompute all pair overlaps after every ten events.
    series = run(kernel, data, np.arange(checks[-1]+1)*N, params)
    order = run(kernel, data, checks*N, params, order=True)
    np.testing.assert_array_equal(series[checks], order[:, :, :3])
    stable = np.stack([series[t-t//10:t+1, :, 0].min(0) if t >= 10
                       else np.zeros(len(params)) for t in checks])
    return np.concatenate([order, stable[:, :, None]], axis=-1)


def study(out=ROOT/"results", ballot=False):
    out.mkdir(exist_ok=True, parents=True)
    luna = configs(OUT)["both"]
    folder = ROOT.parent/"haiku/results"
    haiku = configs(folder)["both"]
    wide = json.loads((folder/"bounds.json").read_text())["1.0"]
    sensitivity = [1., -wide["center"]["mean"], wide["a"]["mean"]]
    with TemporaryDirectory() as tmp:
        kernel = compile_kernel(tmp)

        def simulate(j):
            unit = [[*q, 1., 1.] for q in ([1., 0., 0.], luna[j], haiku[j],
                                           sensitivity, [1., 0., 3.])]
            stress = [[*luna[j], .5, .5], [*haiku[j], .5, .5],
                      [*luna[j], 1., .002], [*luna[j], 1., 0.]]
            return measure(kernel, SEED+j, unit+stress, ballot=ballot)

        with ThreadPoolExecutor(max_workers=4) as pool:
            runs = np.stack(list(pool.map(simulate, range(REPS))))
    rows, targets = [], {}
    for j, model in enumerate(SCENARIOS):
        for k, t in enumerate(CHECKS):
            m = runs[:, k, j].mean(0)
            rows.append(dict(model=model, sweeps=t, exchanges=N*t, seeds=REPS,
                             unanimous=int(m[0]*REPS), polarized=int(m[1]*REPS),
                             mixed=int((1-m[0]-m[1])*REPS), stable=int(m[-1]*REPS),
                             vote_overlap=2*m[2]-1, C_w=m[3], T=m[4], R_w_mu=m[5]))
        targets[model] = next((int(t) for k, t in enumerate(CHECKS)
                               if t >= 10 and runs[:, k:, j, -1].mean(0).min() >= TARGET), None)
    write_csv(out/"horizon.csv", rows)
    def common(names):
        values = [targets[name] for name in names]
        return None if None in values else max(values)

    unit_budget = common(("Luna", "Haiku", "Haiku_wide_mean"))
    budget = common([name for name in SCENARIOS if name.startswith(("Luna", "Haiku"))])
    report = dict(n=N, first_seed=SEED, replicates=REPS, target=TARGET,
                  sustained_from=targets, unit_sweeps=unit_budget,
                  sweeps=budget, events=N*budget if budget else None)
    (out/"horizon.json").write_text(json.dumps(report, indent=2)+"\n")
    print(report)


if __name__ == "__main__":
    study()
    study(ROOT/"results"/"ballot", ballot=True)
