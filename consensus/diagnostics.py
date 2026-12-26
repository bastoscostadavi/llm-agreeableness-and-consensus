"""Mechanism checks evaluated on held-out ledgers only."""
import numpy as np

from .model import Society
from .protocol import parse


def diagnose(d, rows, a):
    sim = Society([d], [0., a])
    opinions, trust = np.array(d["opinions"]), np.array(d["reliability"])
    records = []
    for t, (event, (e, r, issue)) in enumerate(zip(rows, d["schedule"], strict=True)):
        vote = event["vote"]
        old = opinions[r].copy()
        p, q = old[issue], trust[r, e]
        _, predicted = sim.step(e, r, issue, vote, [p, q], all_p=old)
        new, new_q = parse(event["raw"], t, len(old))
        mask = np.arange(len(old)) != issue
        item = dict(seed=d["seed"], step=t+1, below_chance=int(q < .5),
                    above_chance=int(q > .5), prior_agreement=int(vote == (1 if p >= .5 else -1)),
                    toward_pp=float(100*vote*(new[issue]-p)), trust_change_pp=float(100*(new_q-q)),
                    flip=int((p >= .5) != (new[issue] >= .5)))
        if len(old) > 1:
            for label, estimate in zip(["persistence", "original", "agreeableness"], [old, *predicted]):
                item[f"other_{label}_mse"] = float(np.mean((estimate[mask]-new[mask])**2))
        opinions[r], trust[r, e] = new, new_q
        records.append(item)
    return records


def summarize(records):
    # Counts and means describe individual exchanges, not independent samples.
    summary = {}
    for key in ["below_chance", "above_chance"]:
        subset = [r["toward_pp"] for r in records if r[key]]
        summary[key] = dict(n=len(subset), toward=sum(v > 1e-3 for v in subset),
                            away=sum(v < -1e-3 for v in subset),
                            mean_toward_pp=float(np.mean(subset)) if subset else None)
    for agreement in [0, 1]:
        subset = [r["trust_change_pp"] for r in records if r["prior_agreement"] == agreement]
        summary["agree" if agreement else "disagree"] = dict(
            n=len(subset), mean_trust_change_pp=float(np.mean(subset)) if subset else None)
    summary["focal_flips"] = sum(r["flip"] for r in records)
    for label in ["persistence", "original", "agreeableness"]:
        key = f"other_{label}_mse"
        group = {}
        for r in records:
            if key in r:
                group.setdefault(r["seed"], []).append(r[key])
        if group:
            mse = np.mean([np.mean(x) for x in group.values()])
            summary[f"other_{label}_rmse_pp"] = float(100*np.sqrt(mse))
    return summary
