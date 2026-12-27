"""Continue the same theoretical societies beyond the phase diagram's horizon."""
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory

import numpy as np

from .fit import write_csv
from .joint import ROOT
from .map_surface import OUT
from .phase_transfer import configs
from .phase_populations import FIELDS
from .threshold import compile_kernel, inputs, run


def extend_schedule(seed, stop):
    """Changing the length of a seeded RNG request would change the earlier draws."""
    x, w, noise, prefix = inputs(12, seed, 24000)
    extra = inputs(12, seed+1000000, stop-len(prefix))[-1]
    return x, w, noise, np.concatenate((prefix, extra))


def study(out=ROOT/"haiku/results"):
    shifts = configs(out)["both"]
    luna = configs(OUT)["both"]
    times = np.array([500, 1000, 2000, 4000, 8000, 12000, 20000])
    names = ["Haiku", "symmetric", "a3_mu0", "Luna"]
    with TemporaryDirectory() as tmp:
        kernel = compile_kernel(tmp)

        def one(j):
            design = extend_schedule(85000+j, 12*times[-1])
            params = [shifts[j], (1., 0., 0.), (1., 0., 3.), luna[j]]
            return run(kernel, design, 12*times, params, order=True)

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = np.stack(list(pool.map(one, range(512))))
    initial = results[:, list(times).index(2000)]
    baseline = np.genfromtxt(out/"transfer.csv", names=True, delimiter=",", dtype=None, encoding="utf8")
    for j, key in enumerate(("both", "symmetric")):
        row = baseline[(baseline["agents"] == 12) & (baseline["model"] == key)][0]
        np.testing.assert_array_equal(initial[:, j, :2].mean(0), [row["consensus"], row["polarization"]])
    rows = []
    for k, t in enumerate(times):
        for j, label in enumerate(names):
            c, p = results[:, k, j, :2].astype(int).T
            mixed = initial[:, j, :2].sum(1) == 0
            order = results[:, k, j, 2:]
            means = dict(zip(FIELDS[2:], order.mean(0)))
            errors = {key+"_se": col.std(ddof=1)/np.sqrt(len(c))
                      for key, col in zip(FIELDS[2:], order.T)}
            rows.append(dict(model=label, updates_per_agent=t, seeds=len(c),
                             consensus=c.sum(), polarized=p.sum(), mixed=len(c)-c.sum()-p.sum(),
                             mixed_at_2000=mixed.sum(), consensus_among_mixed_at_2000=c[mixed].sum(),
                             **means, **errors))
    write_csv(out/"horizon.csv", rows)


if __name__ == "__main__":
    study()
