"""Held-apart, single-turn diagnostic trials. No control response is sent into a panel."""
import json
import numpy as np
from .ballot_fit import BASE
from .ten import NAMES, parse
from .ten_ballot import PROJECTS, PAIRS

ARMS = ("plain", "relabeled", "none", "poll", "poll_none")


def cases():
    """One pair per trial. Independently scramble ballot positions and poll values."""
    rng = np.random.default_rng(271907)
    for j, pair in enumerate(PAIRS):
        labels = rng.permutation(PROJECTS).tolist()
        counts = rng.permutation([2, 3, 5, 6]).tolist()
        shares = [n*6.25 for n in counts]
        lo, hi = sorted(pair,key=lambda i:counts[i])
        for arm in ARMS:
            speaker = "I" if arm == "relabeled" else "J"
            poll = f" Your poll of 16 residents gave {counts}." if arm.startswith("poll") else ""
            vote = (f" {speaker} ranks the {labels[lo]} ahead of the {labels[hi]}."
                    if "none" not in arm else "")
            text = (f"You are {NAMES[j]} on a ten-person forecasting panel. Residents vote for one park project. "
                    f"In order [{', '.join(labels)}], your current forecast is {shares}%.{poll}{vote} "
                    "What shares do you expect now? Return only a JSON array of four percentages "
                    "in the same order summing to 100. Do not use tools.")
            yield dict(case=j, arm=arm, before=shares, lower=lo, higher=hi, prompt=text)


def analyze(records):
    result = []
    for info, record in zip(cases(), records, strict=True):
        if dict(**info,raw=record["raw"]) != record:
            raise ValueError("Trial mismatch")
        y = np.asarray(parse(record["raw"],4))
        if abs(y.sum()-100)>1e-6 or y.min()<0:
            raise ValueError("Invalid shares")
        delta = y-record["before"]
        result.append(dict(case=record["case"],arm=record["arm"],moved=int(delta.any()),
                           signed_change=float(delta[info["lower"]]-delta[info["higher"]])))
    return result


if __name__ == "__main__":
    from .fit import write_csv
    records = [json.loads(line) for line in (BASE/"controls.jsonl").read_text().splitlines()]
    write_csv(BASE/"results"/"controls.csv",analyze(records))
