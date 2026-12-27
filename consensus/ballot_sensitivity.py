"""Check the four-parameter calibration across observation models and support choices."""
from concurrent.futures import ProcessPoolExecutor
import json

from .ballot_fit import BASE, PANELS, PARAMS, infer
from .fit import write_csv
from .ten import N
from .ten_run import read, replay


def fits():
    # Separate numerical replicates for the principal estimate.
    for j in range(3):
        yield f"free{j+1}", "free", dict(inner=8,seed=27009+129*j)
    yield "repeat", "repeat", dict(inner=7)
    yield "repeat_noties", "repeat", {}
    yield "repeat_continuous", "repeat", dict(mode="continuous")
    yield "poll", "poll", {}
    yield "poll_continuous", "poll", dict(mode="continuous")
    yield "free_silent", "free", dict(mode="silent")
    yield "free_continuous", "free", dict(mode="continuous")
    yield "free_wide", "free", dict(limits=(-3.,4.,-3.,2.))
    yield "free_scale2", "free", dict(floor=2.)
    yield "free_noties", "free", {}
    yield "free_fixed", "free", dict(model="fixed_trust")
    for name in "BCEFG":
        yield "omit_"+name, "free", dict(power=12)


def evaluate(setting):
    label, condition, opts = setting
    spec, rows = read(PANELS[condition])
    replay(spec, rows)
    events = rows[N:N+40]
    if label.startswith("omit"):
        events = [ev for ev in events if ev["listener"] != label[-1]]
    if label.endswith("_noties"):
        # Remove the whole update of a tied sender. Keep recorded subsequent pre-states.
        events = [ev for ev in events if not ev["tie"]]
    stats = infer(events, **opts)[0]
    print(label, *(round(stats[key]["mean"],3) for key in PARAMS),
          round(stats["effective_draws"]),flush=True)
    return label, stats


def study():
    out = BASE/"results"
    out.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        fits_by_name = dict(pool.map(evaluate, fits()))
    (out/"sensitivity.json").write_text(json.dumps(fits_by_name,indent=2)+"\n")
    write_csv(out/"sensitivity.csv",[
        dict(condition=name,parameter=p,mean=m[p]["mean"],low=m[p]["interval"][0],
             median=m[p]["interval"][1],high=m[p]["interval"][2],
             positive_a=m["p_a_positive"],repeats=m["informative_repeats"],
             ess=m["effective_draws"]) for name,m in fits_by_name.items() for p in PARAMS])


if __name__ == "__main__":
    study()
