"""Posterior forecasts of the extended Luna sessions without using the new replies."""
import argparse
import json
from pathlib import Path

import numpy as np

from .continuation import DEST, END, FIRST, ROOT, WINDOW, extension
from .fit import write_csv
from .initial_trust import roll, signs
from .joint import cohort
from .persistence import RESULTS, LABELS, classify


def panel():
    data = cohort("adjusted")
    order = []
    for j in range(1,13):
        plan = extension(12100+j)
        if plan!=json.loads((DEST/f"g{j:02d}"/"design.json").read_text()):
            raise ValueError("Schedule mismatch")
        order.append([[m["speaker"] for m in step] for step in plan["rounds"]])
    order = np.array(order)
    data["speaker"] = np.concatenate([data["speaker"],order],axis=1)
    data["shown"] = np.concatenate([data["shown"],np.ones_like(order,bool)],axis=1)
    return data


def project(data, family, noisy, batch=128):
    folder = ROOT/"joint/results"
    if family=="student":
        folder = folder/"student"
    with np.load(folder/"adjusted/draws.npz") as saved:
        starts = saved["mu_index"]*saved["step"]
        a, scale = saved["a"],saved["sigma"]
    rng = np.random.default_rng(73214)
    for start in range(0,len(a),batch):
        sub = slice(start,start+batch)
        errors = None
        if noisy:
            shape = (len(a[sub]),len(starts[0]),END-FIRST,3)
            errors = (rng.standard_t(4,size=shape) if family=="student" else rng.normal(size=shape))
            errors *= scale[sub,None,None,None]/100
        p = roll(data,0.,a=a[sub],noise=starts[sub],warmup=FIRST,autonomous=True,
                 innovations=errors)
        np.testing.assert_allclose(p[:,:,:FIRST+1],
                                   np.broadcast_to(data["state"],p[:,:,:FIRST+1].shape))
        side = signs(p,data["ties"][None,:,None])
        phase = classify(side)
        stable = (side[:,:,-WINDOW-1:]==side[:,:,-1:]).all(axis=(2,3,4))
        yield phase, stable


def forecasts(out=RESULTS):
    data = panel()
    out.mkdir(exist_ok=True,parents=True)
    rows, summary, by_group, frequencies = [], [], [], []
    for family in ("gaussian", "student"):
        for noisy in (False, True):
            paths, fixed = zip(*project(data,family,noisy))
            phase, stable = np.concatenate(paths), np.concatenate(fixed)
            n, groups, _ = phase.shape
            info = dict(errors=family, innovation_feedback=noisy, draws=n)
            for t in range(FIRST,END+1):
                rows.append(dict(**info,round=t,**{str(k):float((phase[:,:,t]==j).mean())
                                                   for j,k in enumerate(LABELS)}))
            for j,k in enumerate(LABELS):
                counts=(phase[:,:,FIRST:]==j).sum(axis=1)
                for t,values in enumerate(counts.T,FIRST):
                    hist=np.bincount(values,minlength=groups+1)
                    frequencies.append(dict(**info,phase=k,round=t,
                        lo=np.quantile(values,.025),hi=np.quantile(values,.975),
                        mean_count=values.mean(),
                        **{f"n_{i}":v for i,v in enumerate(hist)}))
                mask = phase[:,:,-1]==j
                count = mask.sum(1)
                summary.append(dict(**info,phase=k,mean_count=count.mean(),stable_count=(mask&stable).sum(1).mean(),
                                    lo=np.quantile(count,.025),hi=np.quantile(count,.975),
                                    p_no_groups=(count==0).mean()))
            for g in range(groups):
                by_group.append(dict(**info,group=g+1,
                    **{str(k):float((phase[:,g,-1]==j).mean()) for j,k in enumerate(LABELS)}))
    write_csv(out/"model_trajectory.csv",rows)
    write_csv(out/"model_summary.csv",summary)
    write_csv(out/"model_groups.csv",by_group)
    write_csv(out/"model_counts.csv",frequencies)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,default=RESULTS)
    forecasts(ap.parse_args().out)
