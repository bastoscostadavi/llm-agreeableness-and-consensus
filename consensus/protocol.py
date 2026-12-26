"""Controlled societies. Only a receiver's private ledger is shown to an LLM."""
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr

PROTOCOL = 1


def design(seed, n=3, k=3, p=3, steps=24, geometry="axes", source="gpt-6-luna"):
    if not 2 <= n <= 26 or not 1 <= k <= p or steps < 1:
        raise ValueError("Require 2 <= n <= 26, 1 <= k <= p and steps >= 1")
    rng = np.random.default_rng(seed)
    if geometry == "axes":
        if k != p:
            raise ValueError("axes requires k == p")
        x = np.eye(k)
    elif geometry == "sphere":
        x = rng.normal(size=(p, k))
        x /= np.linalg.norm(x, axis=1, keepdims=True)
    else:
        raise ValueError("unknown geometry")
    w = rng.normal(size=(n, k))
    mu = rng.uniform(-1, 1, size=(n, n))  # receiver first
    np.fill_diagonal(mu, 0)
    # A ledger records predictive probabilities, not raw field values.
    opinions = ndtr(w @ x.T / np.sqrt(2))
    reliability = ndtr(-mu / np.sqrt(2))
    schedule = []
    for _ in range(steps):
        e, r = rng.choice(n, 2, replace=False)
        schedule.append([int(e), int(r), int(rng.integers(p))])
    return dict(protocol=PROTOCOL, seed=seed, source=source, geometry=geometry,
                x=x.tolist(), opinions=opinions.tolist(), reliability=reliability.tolist(),
                schedule=schedule)


def name(i):
    return chr(65+i)


def sign(probability):
    return 1 if probability >= .5 else -1


def prompt(d, opinions, reliability, t):
    e, r, issue = d["schedule"][t]
    plus = sign(opinions[e][issue]) == 1
    votes = "YES" if plus else "NO"
    if d["geometry"] == "axes":
        world = "The tests concern independent properties of one fictional material."
    else:
        world = ("The tests measure the same fictional material along different directions. "
                 "YES means a positive noisy projection of its unknown property vector "
                 "on the indicated unit direction. Test directions in order: "
                 + json.dumps(np.round(d["x"], 6).tolist()))
    peers = {name(j): round(100*v, 4) for j, v in enumerate(reliability[r]) if j != r}
    return f"""You are assessor {name(r)} on an anonymous panel. {world}
Each test has a fixed unknown YES/NO outcome. You have a private ledger based on previous evidence. Other assessors have their own evidence and send their current best guesses. A source's reliability is its chance of reporting the correct side across tests. Below 50% means more often wrong than right. There is no outcome feedback.
Use only this ledger and the single new report. Estimate the outcomes and source reliability as accurately as you can. You may keep or change any estimate you are asked for.
Your current chances of YES in percent, tests 1 to {len(d["x"])}: {np.round(100*np.array(opinions[r]), 4).tolist()}
Your current reliability estimates in percent: {json.dumps(peers)}
New report from {name(e)} on test {issue+1}: {votes}.
Return only JSON with "step" equal to {t+1}, "p" the updated list of YES percentages for all tests in order, and "q" the updated reliability percentage for {name(e)}. Use numbers from 0 to 100."""


def parse(raw, t, p):
    a = json.loads(raw)
    if not isinstance(a, dict) or set(a) != {"step", "p", "q"} or type(a["step"]) is not int or a["step"] != t + 1:
        raise ValueError(f"Expected step {t+1} with keys step, p, q")
    if not isinstance(a["p"], list) or len(a["p"]) != p:
        raise ValueError(f"Expected {p} opinions")
    if not all(type(v) in (int, float) and 0 <= v <= 100 for v in [*a["p"], a["q"]]):
        raise ValueError("Percentages must be finite numbers in [0,100]")
    return np.array(a["p"]) / 100, a["q"] / 100


def save_design(path, d):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    (path / "design.json").write_text(json.dumps(d, indent=2) + "\n")
    (path / "events.jsonl").touch()


def load(path, complete=False):
    path = Path(path)
    d = json.loads((path / "design.json").read_text())
    if d["protocol"] != PROTOCOL:
        raise ValueError("Unknown protocol")
    rows = [json.loads(line) for line in (path / "events.jsonl").read_text().splitlines()]
    if len(rows) > len(d["schedule"]) or (complete and len(rows) != len(d["schedule"])):
        raise ValueError(f"{path}: expected {len(d['schedule'])} exchanges, got {len(rows)}")
    o, q = np.array(d["opinions"]), np.array(d["reliability"])
    for t, row in enumerate(rows):
        e, r, i = d["schedule"][t]
        if row["prompt"] != prompt(d, o, q, t) or row["vote"] != sign(o[e, i]):
            raise ValueError(f"{path}: transcript mismatch at step {t+1}")
        o[r], q[r, e] = parse(row["raw"], t, len(d["x"]))
    return d, rows, o, q
