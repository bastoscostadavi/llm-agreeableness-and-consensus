"""Continue the original Luna forecast contexts, preserving their nine-round histories."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import random
import time

from .triads import NAMES, load, local, parse, prompt

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/"neutral/adjusted"
DEST = ROOT/"persistence/groups"
FIRST = 9
EXTRA = 48
END = FIRST+EXTRA
WINDOW = 18


def extension(seed):
    rng = random.Random(740000 + seed)
    rounds = []
    for start in range(0, EXTRA, 6):
        plan = [[rng.choice([j for j in range(3) if j != r]) for _ in range(3)] for r in range(3)]
        for t in range(6):
            i = t%3
            rounds.append([dict(issue=i, speaker=plan[r][i] if t<3 else 3-r-plan[r][i],
                                shown=True) for r in range(3)])
    return dict(seed=seed, schedule_seed=740000+seed, start=FIRST, end=END, rounds=rounds)


def init(dest=DEST, source=SOURCE):
    dest.mkdir(parents=True, exist_ok=False)
    for j in range(1, 13):
        group = f"g{j:02d}"
        design, history, _ = load(source/group)
        if len(history)!=FIRST+1 or design["seed"]!=12100+j:
            raise ValueError("Unexpected original group")
        path = dest/group
        path.mkdir()
        (path/"design.json").write_text(json.dumps(extension(design["seed"]),indent=2)+"\n")
        (path/"replies.jsonl").touch()


def replay(path, source=SOURCE, complete=True):
    design, history, pending = load(source/path.name)
    plan = json.loads((path/"design.json").read_text())
    if len(history)!=FIRST+1 or plan!=extension(design["seed"]):
        raise ValueError("Wrong starting state or schedule")
    design["rounds"].extend(plan["rounds"])
    for line in (path/"replies.jsonl").read_text().splitlines():
        rec = json.loads(line)
        r = NAMES.index(rec["actor"])
        t = len(history)
        if (r in pending or t>END or
                rec["prompt"]!=prompt(design, history[-1], r, t)):
            raise ValueError(f"Duplicate or invalid reply in {path} at {t}")
        pending[r] = parse(rec["raw"],t)
        if len(pending)==3:
            state = [list(v) for v in history[-1]]
            for listener, value in pending.items():
                i = design["rounds"][t-1][listener]["issue"]
                state[listener][i] = local(design,listener,i,value)
            history.append(state)
            pending = {}
    if complete and len(history)!=END+1:
        raise ValueError(f"Incomplete group {path}")
    return design,history,pending


def turn(path, actor, raw=None, timeout=14):
    r = NAMES.index(actor)
    until = time.monotonic()+timeout
    while True:
        with (path/"replies.jsonl").open("a") as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            design,hist,pending = replay(path, complete=False)
            t = len(hist)
            if t>END:
                return "DONE"
            if r not in pending:
                message = prompt(design,hist[-1],r,t)
                if raw is None:
                    return message
                parse(raw,t)
                f.write(json.dumps(dict(actor=actor,prompt=message,raw=raw))+"\n")
                f.flush()
                os.fsync(f.fileno())
                raw = None
            elif raw is not None:
                raise ValueError("Already recorded. Poll without --answer.")
            if t==END:
                return "DONE"
        if time.monotonic()>=until:
            return "WAIT. Repeat without --answer."
        time.sleep(.12)


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd",required=True)
    sub.add_parser("init")
    t = sub.add_parser("turn")
    t.add_argument("group",choices=[f"g{i:02d}" for i in range(1,13)])
    t.add_argument("actor",choices=NAMES)
    t.add_argument("--answer")
    args = ap.parse_args()
    if args.cmd=="init":
        init()
    else:
        print(turn(DEST/args.group,args.actor,args.answer))
