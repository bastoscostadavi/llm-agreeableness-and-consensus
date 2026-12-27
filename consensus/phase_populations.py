"""Compare nine-round matches in the same extended unit-rate phase diagram."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory

import numpy as np

from .fit import write_csv
from .initial_trust import signs
from .joint import ROOT
from .map_surface import OUT
from .phase_fit import DEFAULT, population
from .threshold import compile_kernel, inputs, run

HAIKU = ROOT/"haiku"
RESULTS = HAIKU/"results"


FIELDS = ("consensus", "polarization", "pair_agreement", "rho", "trust", "R_w_mu",
          "rho_squared", "magnetization", "connected")


def extend(out=RESULTS):
    """Measure order directly in the same 256 simulated populations at each cell."""
    rows = np.genfromtxt(OUT/"surface.csv", names=True, delimiter=",")
    previous = {(r["mean_mu"], r["a"]): (r["consensus"], r["polarization"]) for r in rows}
    xs = np.arange(-24, 11)/10
    ys = np.union1d(rows["a"], np.arange(16, 31)/10)
    keys = [(x, a) for a in ys for x in xs]
    configs = np.array([(1., -x, a) for x, a in keys])
    with TemporaryDirectory() as tmp:
        kernel = compile_kernel(tmp)

        def simulate(seed):
            return run(kernel, inputs(12, seed, 24000), [24000], configs, order=True)[0]

        with ThreadPoolExecutor(max_workers=5) as pool:
            samples = []
            for sample in pool.map(simulate, range(50000, 50256)):
                samples.append(sample)
                if len(samples)%32 == 0:
                    print(len(samples), "of 256 seeds", flush=True)
    avg = np.mean(samples, axis=0)
    error = np.std(samples, axis=0, ddof=1)/np.sqrt(len(samples))
    table = []
    for (x, a), values, se in zip(keys, avg, error, strict=True):
        if (x, a) in previous:
            np.testing.assert_array_equal(previous[x, a], values[:2])
        table.append(dict(mean_mu=x, a=a, replicates=len(samples), **dict(zip(FIELDS, values)),
                          **{k+"_se": e for k, e in zip(FIELDS, se)}))
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out/"surface.csv", table)


def compare(out=RESULTS):
    groups = [f"g{i:02d}" for i in range(1, 13)]
    rows = []
    reference = None
    trajectories = {}
    for name, root in (("Luna", DEFAULT), ("Haiku", HAIKU/"groups")):
        data, info = population(root)
        designs = [json.loads((root/g/"design.json").read_text()) for g in groups]
        for d in designs:
            del d["source"]
        if reference is None:
            reference = designs
        if designs != reference or len(groups) != info["groups"]:
            raise ValueError("Expected paired triad designs")
        # Directly measurable off-diagonal overlap of the three binary vote vectors.
        side = signs(data["state"], data["ties"][:, None])
        n = side.shape[-2]
        trajectories[name] = ((side.sum(-2)**2-n)/(n*(n-1))).mean(-1)
        change = (data["post"] - data["pre"]) * data["vote"]
        for part, sl in (("first", slice(3)), ("all", slice(None))):
            mask = data["shown"][:, sl]
            moved = change[:, sl][mask]
            rows.append(dict(population=name, period=part, visible=len(moved),
                             toward=(moved > 0).sum(), unchanged=(moved == 0).sum(),
                             away=(moved < 0).sum(), withheld=(~mask).sum(),
                             withheld_changed=(change[:, sl][~mask] != 0).sum()))
    write_csv(out/"directions.csv", rows)
    paired = trajectories["Luna"]-trajectories["Haiku"]
    delta = paired-paired[:, :1]
    draw = np.random.default_rng(29107).integers(12, size=(50000, 12))
    lo, hi = np.quantile(delta[draw].mean(1), [.025, .975], axis=0)
    write_csv(out/"vote_overlap.csv", [
        dict(round=t, luna=trajectories["Luna"][:, t].mean(), haiku=trajectories["Haiku"][:, t].mean(),
             difference_in_change=delta[:, t].mean(), lo=lo[t], hi=hi[t]) for t in range(10)])



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulate", action="store_true", help="Recompute the extended simulation grid")
    if parser.parse_args().simulate:
        extend()
    compare()
