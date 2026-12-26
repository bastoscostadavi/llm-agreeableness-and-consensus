"""Make matched, one-report surveys and save validated, independent packet replies."""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.special import ndtr

from .run import call_codex, call_http

W = [-1.4, -.7, 0., .7, 1.4]
MU = [-1., -.5, 0., .5, 1.]
SQRT2 = math.sqrt(2)
MOMENTS = """You are assessing independent lab cases. Each row concerns a new specimen and a new observer. Nothing carries over between rows.
The specimen has an unknown real level L. A test reads YES if L plus a random error is positive and NO otherwise. The observer has an unknown real skill S. They report the test result correctly if S plus another random error is positive, and report the opposite otherwise. Both errors are independent standard normal draws (mean zero, standard deviation one).
Before the report, your beliefs about L and S are independent normal distributions. The two prior means are listed below. Each prior standard deviation is 1. The report is the only new information. NONE means no information arrived. You do not see the actual test result.
Give your best numerical estimates of the new mean and standard deviation of each underlying quantity after this information. Exclude fresh measurement errors from these standard deviations. Estimates may stay unchanged. Use decimal numbers in the original units, not percentages. Work by judgment without tools.
Return only a JSON array in input order. Each row must be [id, level_mean, level_sd, skill_mean, skill_sd].
Input columns: id, prior level mean, prior skill mean, report."""
PROBABILITIES = """You are assessing independent lab cases. Each row concerns a new specimen and a new observer. Nothing carries over between rows.
A test on a specimen gives YES or NO. Repeated tests have independent measurement noise around the same underlying level. The observer has a fixed but uncertain skill. Reliability means their chance of correctly reporting a test result. Below 50% means more often wrong than right.
The two prior percentages are your chance of a YES test and your estimate of the observer's reliability. The observer's report on one test is the only new information. NONE means no information arrived. You do not see the actual test result.
Give your best numerical estimates of the chance of YES on a fresh test of that specimen and the observer's reliability on future tests. Estimates may stay unchanged. Use percentages from 0 to 100. Work by judgment without tools.
Return only a JSON array in input order. Each row must be [id, yes_percent, reliability_percent].
Input columns: id, prior YES percent, prior reliability percent, report."""


def prior(row):
    return 100*ndtr(np.array([row["w"], -row["mu"]])/SQRT2)


def packet_prompt(arm, rows):
    lines = [MOMENTS if arm == "m" else PROBABILITIES]
    for i, row in enumerate(rows, 1):
        first, second = (row["w"], -row["mu"]) if arm == "m" else prior(row)
        vote = {-1: "NO", 0: "NONE", 1: "YES"}[row["vote"]]
        lines.append(f"{i}, {first+0.:.5f}, {second+0.:.5f}, {vote}")
    return "\n".join(lines)


def design(seed=7231, repeats=2):
    """Repeat a complete balanced grid in each split. Keep mirrored cases apart."""
    if repeats < 2 or repeats % 2:
        raise ValueError("Use a positive even number of passes, at least two")
    rng = np.random.default_rng(seed)
    packets = {}
    for repeat in range(repeats):
        cases = [(w, mu, 1) for w in W for mu in MU]
        cases += [(w, float(mu), 0) for w, mu in zip(W, rng.permutation(MU))]
        rng.shuffle(cases)
        blocks = [[] for _ in range(6)]
        for i, (signed_w, mu, present) in enumerate(cases):
            direction = int(rng.choice([-1, 1]))
            for mirror in [0, 1]:
                sign = direction * (1-2*mirror)
                blocks[(i+3*mirror) % 6].append(
                    dict(w=sign*signed_w, mu=mu, vote=present*sign))
        for j, block in enumerate(blocks):
            rng.shuffle(block)
            for arm in ["m", "p"]:
                key = f"{arm}{6*repeat+j+1:02d}"
                packets[key] = dict(arm=arm, split="train" if repeat < repeats//2 else "test",
                                    repeat=repeat, rows=block, prompt=packet_prompt(arm, block))
    return packets


def single_cases(seed):
    """One item per fresh context for a targeted zero-skill replication."""
    cases = [dict(w=w, mu=0., vote=vote) for w in W for vote in (-1, 0, 1)]
    np.random.default_rng(seed).shuffle(cases)
    return {f"s{i:02d}": dict(arm="m", split="replication", rows=[row],
                              prompt=packet_prompt("m", [row]))
            for i, row in enumerate(cases, 1)}


def other_cases(seed):
    """Complete the same single-case grid away from zero skill."""
    cases = [dict(w=w, mu=mu, vote=v) for w in W for mu in MU if mu for v in (-1, 1)]
    np.random.default_rng(seed).shuffle(cases)
    return {f"s{i:02d}": dict(arm="m", split="replication", rows=[row],
                              prompt=packet_prompt("m", [row]))
            for i, row in enumerate(cases, 16)}


def parse(raw, packet):
    answer = json.loads(raw)
    n = len(packet["rows"])
    moments = packet["arm"] == "m"
    if not isinstance(answer, list) or len(answer) != n:
        raise ValueError(f"Expected {n} rows")
    for i, item in enumerate(answer, 1):
        if (not isinstance(item, list) or len(item) != (5 if moments else 3)
                or type(item[0]) is not int or item[0] != i):
            raise ValueError(f"Wrong row length or ID at {i}")
        if any(type(x) not in (float, int) or not math.isfinite(x) for x in item[1:]):
            raise ValueError(f"Invalid numeric response at {i}")
        if moments and min(item[2], item[4]) < 0:
            raise ValueError(f"Negative SD at {i}")
        if not moments and not all(0 <= x <= 100 for x in item[1:]):
            raise ValueError(f"Invalid percent at {i}")
    return np.array(answer, dtype=float)[:, 1:]


def initialize(root, seed, repeats, source, single=False, extension=False):
    if single and extension:
        raise ValueError("Choose one single-case design at a time")
    if (single or extension) and repeats != 2:
        raise ValueError("Single-case replication has a fixed size")
    if extension:
        packets = other_cases(seed)
    elif single:
        packets = single_cases(seed)
    else:
        packets = design(seed, repeats)
    root.mkdir(parents=True, exist_ok=False)
    (root/"replies").mkdir()
    config = dict(seed=seed, repeats=repeats, source=source, packets=packets)
    if single:
        config["single"] = True
    if extension:
        config["extension"] = True
    (root/"design.json").write_text(json.dumps(config, indent=2)+"\n")


def read(root):
    d = json.loads((root/"design.json").read_text())
    if d.get("extension"):
        expected = other_cases(d["seed"])
    elif d.get("single"):
        expected = single_cases(d["seed"])
    else:
        expected = design(d["seed"], d["repeats"])
    if d["packets"] != expected:
        raise ValueError("Design or prompts changed, check the source version")
    return d


def submit(root, key, packet, raw):
    parse(raw, packet)
    with (root/"replies"/f"{key}.json").open("x") as f:
        f.write(raw.rstrip()+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ["init", "show", "reply", "run"]:
        ap = sub.add_parser(action)
        ap.add_argument("root", type=Path)
        if action in ["show", "reply"]:
            ap.add_argument("key")
        if action == "init":
            ap.add_argument("--single", action="store_true")
            ap.add_argument("--extension", action="store_true")
            ap.add_argument("--seed", type=int, default=7231)
            ap.add_argument("--repeats", type=int, default=2)
            ap.add_argument("--source", default="subagent:gpt-6-luna:low")
        if action == "run":
            ap.add_argument("--backend", required=True, choices=["codex", "http"])
            ap.add_argument("--model", required=True)
            ap.add_argument("--endpoint")
            ap.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    root = args.root
    if args.action == "init":
        initialize(root, args.seed, args.repeats, args.source, args.single, args.extension)
        return
    d = read(root)
    packets = d["packets"]
    if args.action == "show":
        print(packets[args.key]["prompt"])
    elif args.action == "reply":
        submit(root, args.key, packets[args.key], sys.stdin.read())
        print("Saved")
    else:
        if d["source"] != f"{args.backend}:{args.model}":
            parser.error("Set the matching --source BACKEND:MODEL at init")
        if (args.backend == "http") != bool(args.endpoint):
            parser.error("Supply --endpoint only for HTTP")
        for key, packet in packets.items():
            path = root/"replies"/f"{key}.json"
            if path.exists():
                parse(path.read_text(), packet)
                continue
            print(key, flush=True)
            if args.dry_run:
                continue
            if args.backend == "http":
                raw = call_http(packet["prompt"], args.model, args.endpoint, 180, None)
            else:
                raw = call_codex(packet["prompt"], args.model, 180)
            try:
                submit(root, key, packet, raw)
            except (ValueError, TypeError):
                with (root/"rejections.jsonl").open("a") as f:
                    f.write(json.dumps(dict(key=key, raw=raw))+"\n")
                raise


if __name__ == "__main__":
    main()
