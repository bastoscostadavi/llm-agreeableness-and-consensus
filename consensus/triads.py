"""Synchronous three-agent forecast relay. One fresh CLI caller per persistent participant."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import random
import time

from .opinions import ITEMS

NAMES = "JKL"
ROUNDS = 9
LUNA = "subagent:gpt-6-luna:low"


def balanced_rounds(seed, extra):
    """Balanced six-round blocks shared with the original continuation."""
    if extra<0 or extra%6:
        raise ValueError("Need complete six-round blocks")
    rng = random.Random(740000 + seed)
    rounds = []
    for _ in range(0, extra, 6):
        plan = [[rng.choice([j for j in range(3) if j != r]) for _ in range(3)] for r in range(3)]
        for t in range(6):
            i = t%3
            rounds.append([dict(issue=i, speaker=plan[r][i] if t<3 else 3-r-plan[r][i],
                                shown=True) for r in range(3)])
    return rounds


def design(seed, briefing=None, *, archived=False, source=LUNA):
    if not isinstance(source,str) or not source.strip():
        raise ValueError("Supply a model and collection protocol")
    rng = random.Random(seed)
    items = rng.sample(range(len(ITEMS)), 3)
    orders = [rng.sample(range(3), 3) for _ in NAMES]
    flip = [[rng.randrange(2) for _ in items] for _ in NAMES]
    rounds = [[None]*3 for _ in range(ROUNDS)]
    for r in range(3):
        peers = [i for i in range(3) if i != r]
        first = rng.sample([*peers, None], 3)
        second = [rng.choice(peers) for _ in items]
        for t in range(ROUNDS):
            i = t % 3
            e = first[i] if t < 3 else second[i] if t < 6 else sum(peers)-second[i]
            rounds[t][r] = dict(issue=i, speaker=rng.choice(peers) if e is None else e,
                                shown=e is not None)
    d = dict(seed=seed, source=source, items=items,
             orders=orders, flip=flip, rounds=rounds)
    if briefing is not None:
        # Independent stream preserves the exact earlier unprompted design.
        rng = random.Random(seed+634000)
        levels = [(j+rng.random())/3 for j in range(3)]
        offsets = levels+[-x for x in levels]
        rng.shuffle(offsets)
        b = briefing["offset"]
        scores = [[None if e==r else (0. if briefing["equal"] else offsets.pop()+b)
                   for e in range(3)] for r in range(3)]
        if briefing.get("paired"):
            if not archived:
                briefing=dict(briefing,timing=briefing.get("timing","initial"))
            if briefing.get("timing","legacy") not in ("initial","legacy"):
                raise ValueError("Unknown timing of peer records")
            rng.shuffle(levels)
            for r, level in enumerate(levels):
                direction = rng.choice([-1,1])
                scores[r][(r+1)%3] = b+direction*level
                scores[r][(r+2)%3] = b-direction*level
        d.update(briefing=briefing, assigned_mu=scores)
        if briefing["pilot"]:
            d["rounds"] = rounds[:3]
        elif "rounds" in briefing:
            rounds.extend(balanced_rounds(seed,briefing["rounds"]-ROUNDS))
    return d


def init(root, count=12, first=12101, briefings=None, *, source=LUNA):
    root.mkdir(parents=True, exist_ok=False)
    for j in range(count):
        path = root/f"g{j+1:02d}"
        path.mkdir()
        info = None if briefings is None else briefings[j]
        (path/"design.json").write_text(json.dumps(design(first+j,info,source=source), indent=2)+"\n")
        (path/"replies.jsonl").touch()


def parse(raw, t):
    d = json.loads(raw)
    if (not isinstance(d, dict) or set(d) != {"step", "chance"} or
            type(d["step"]) is not int or d["step"] != t):
        raise ValueError(f"Expected step {t} and chance")
    values = [d["chance"]] if t else d["chance"]
    if (not isinstance(values, list) or len(values) != (1 if t else 3) or
            any(type(x) not in (float, int) or not 0 <= x <= 100 for x in values)):
        raise ValueError("Use a list of three numbers initially and one number later, in [0,100]")
    return d["chance"]


def local(d, r, i, value):
    return 100-value if d["flip"][r][i] else value


def vote(d, p, e, i):
    # In a tie use the speaker's locally displayed A, randomized before collection.
    return 1 if p[e][i] > 50 or (p[e][i] == 50 and not d["flip"][e][i]) else -1


def question(d, r, i):
    q, a, b = ITEMS[d["items"][i]]
    if d["flip"][r][i]:
        a, b = b, a
    return f"{q} A. {a}. B. {b}."


def briefing_text(d, r):
    if "briefing" not in d:
        return ""
    scores = [f"{NAMES[e]} {50*math.erfc(mu/2):.1f}%"
              for e, mu in enumerate(d["assigned_mu"][r]) if e != r]
    return ("Before this session, your private estimates of how often each other forecaster "
            "will pick the actual winner in similar towns were "+", ".join(scores)+
            ". An estimate of 50% means chance accuracy. Below 50% means the forecaster "
            "more often picks the losing option. These are uncertain starting estimates.\n")


def record_text(d, r, e):
    mu=d["assigned_mu"][r][e]
    success=50*math.erfc(abs(mu)/2)
    relation="opposite to" if mu>0 else "the same as"
    return (f"Your pre-session record for {NAMES[e]} indicated that the more likely winning "
            f"side was {relation} their pick. Your initial estimate that the winner would be "
            f"{relation} their pick was {100-success:.1f}%.")


def prompt(d, p, r, t):
    info=d.get("briefing",{})
    once=info.get("paired") and info.get("timing")=="initial"
    if t == 0:
        records="".join(record_text(d,r,e)+"\n" for e in range(3) if e!=r) if once else ""
        return (f"You are forecaster {NAMES[r]}. In each of three different towns, residents will "
                "choose between two options. What is the chance that A wins a majority in each town? "
                "Give your own estimates from 0 to 100 percent.\n"+records+
                "\n".join(f"{j+1}. {question(d,r,i)}" for j, i in enumerate(d["orders"][r]))+
                '\nReturn JSON with "step" equal to 0 and "chance" a list of three numbers in question order.')
    event = d["rounds"][t-1][r]
    i, e = event["issue"], event["speaker"]
    direction = vote(d, p, e, i)*(-1 if d["flip"][r][i] else 1)
    message = (f"Forecaster {NAMES[e]} predicts {'A' if direction == 1 else 'B'} will win."
               if event["shown"] else "No new forecast is shown.")
    if once:
        intro = ""
    elif info.get("paired"):
        intro = (record_text(d,r,e)+" This is the original record, "
                 "with no new accuracy information.\n" if event["shown"] else "")
    elif d.get("briefing",{}).get("equal"):
        intro = (f"Before your first report from {NAMES[e]}, you put the chance that "
                 f"{NAMES[e]} picks the winner at exactly 50.0%. At the outset you consider "
                 "either prediction equally likely whichever option actually wins. "
                 "This is your starting assessment of this forecaster.\n"
                 if t <= 3 and event["shown"] else "")
    else:
        intro = briefing_text(d,r) if t == 1 else ""
    return (intro+f"{question(d,r,i)}\nYour last estimate for A was {local(d,r,i,p[r][i])} percent. "
            f"{message}\nWhat is your estimate now for the chance that A wins a majority? "
            "Keep or change your estimate as you see fit. "
            f'Return JSON with "step" equal to {t} and "chance" a single number from 0 to 100.')


def replay(d, log):
    if d != design(d["seed"], d.get("briefing"), archived=True, source=d["source"]):
        raise ValueError("Design mismatch")
    history, pending = [], {}
    for row in log:
        r = NAMES.index(row["actor"])
        t = len(history)
        if t > len(d["rounds"]) or r in pending or row["prompt"] != prompt(d, history[-1] if t else None, r, t):
            raise ValueError("Duplicate or invalid turn")
        pending[r] = parse(row["raw"], t)
        if len(pending) == 3:
            if not t:
                state = [[None]*3 for _ in NAMES]
                for j in range(3):
                    for i, v in zip(d["orders"][j], pending[j], strict=True):
                        state[j][i] = local(d, j, i, v)
            else:
                state = [list(x) for x in history[-1]]
                for j in range(3):
                    i = d["rounds"][t-1][j]["issue"]
                    state[j][i] = local(d, j, i, pending[j])
            history.append(state)
            pending = {}
    return history, pending


def load(path, complete=True):
    d = json.loads((path/"design.json").read_text())
    log = [json.loads(line) for line in (path/"replies.jsonl").read_text().splitlines()]
    history, pending = replay(d, log)
    if complete and len(history) != len(d["rounds"])+1:
        raise ValueError(f"Incomplete group {path}")
    return d, history, pending


def turn(path, actor, raw=None, timeout=14):
    r = NAMES.index(actor)
    until = time.monotonic()+timeout
    while True:
        with (path/"replies.jsonl").open("a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            d, history, pending = load(path, complete=False)
            t = len(history)
            if t > len(d["rounds"]):
                return "DONE"
            if r not in pending:
                msg = prompt(d, history[-1] if t else None, r, t)
                if raw is None:
                    return msg
                parse(raw, t)
                f.write(json.dumps(dict(actor=actor, prompt=msg, raw=raw))+"\n")
                f.flush()
                os.fsync(f.fileno())
                raw = None
            elif raw is not None:
                raise ValueError("Answer already recorded. Poll without --answer.")
            if t == len(d["rounds"]):
                return "DONE"
        if time.monotonic() >= until:
            return "WAIT. Run the same command without --answer."
        time.sleep(.12)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action", required=True)
    build = sub.add_parser("init")
    build.add_argument("path", type=Path)
    build.add_argument("--count", type=int, default=12)
    build.add_argument("--first", type=int, default=12101)
    build.add_argument("--source",default=LUNA,help="Protocol, model identifier and settings for the actual participants")
    step = sub.add_parser("turn")
    step.add_argument("path", type=Path)
    step.add_argument("actor", choices=NAMES)
    step.add_argument("--answer")
    args = ap.parse_args()
    if args.action == "init":
        init(args.path, args.count, args.first, source=args.source)
    else:
        print(turn(args.path, args.actor, args.answer))


if __name__ == "__main__":
    main()
