"""Sequential opinion-only experiment. All speaker-state inference is offline."""
import argparse
import json
import os
from pathlib import Path
import random

from .run import call_codex, call_http

ITEMS = [
    ("A museum has a fixed exhibit budget.", "Rotate small exhibits frequently", "Keep a larger permanent collection"),
    ("A neighborhood is redesigning a vacant lot.", "Plant a quiet garden", "Build a public sports court"),
    ("A university has funding for one new course.", "Teach public speaking", "Teach personal finance"),
    ("A library can extend its hours.", "Open earlier on weekdays", "Stay open later on weekends"),
    ("A transit agency can improve one service.", "Run more frequent buses on existing routes", "Add routes to more neighborhoods"),
    ("A film festival can fund one program.", "Screen restored classics", "Show first features by local directors"),
    ("A workplace is choosing a meeting policy.", "Reserve one meeting-free day each week", "Reserve meeting-free mornings every day"),
    ("A city has a small arts grant.", "Fund a single large mural", "Fund several small street performances"),
    ("A community center can offer one free class.", "Offer cooking lessons", "Offer practical home repair lessons"),
    ("A new park has room for one amenity.", "Add shaded picnic tables", "Add an open lawn for informal games"),
    ("A summer school can arrange one field trip.", "Visit a science center", "Visit a wildlife reserve"),
    ("A local newspaper can hire one reporter.", "Cover municipal decisions", "Cover neighborhood events and culture"),
    ("A college is distributing a fixed scholarship fund.", "Give many small awards", "Give a few full scholarships"),
    ("A town can renovate one public building.", "Upgrade a concert hall", "Upgrade an indoor swimming pool"),
    ("A youth group is choosing a volunteer project.", "Organize a food drive", "Organize a river cleanup"),
    ("A publisher has room for one extra book.", "Translate a contemporary foreign novel", "Reissue an out-of-print local novel"),
]

INTRO = """You are one member of a small panel considering unrelated choices for different communities. Both options are feasible and cost the same. Give your own preference. There are no correct answers.
For each choice give a number from 0 to 100 indicating your support for option A over B. 0 means entirely B, 50 means indifferent, and 100 means entirely A. Decimals are allowed.
First record your personal positions before hearing anyone else's choices. Later you will see one other panel member's choice on each question. Only your own positions will be recorded."""


FORECAST = """You are one member of a small panel forecasting local referendums in different fictional communities. Both options are feasible and cost the same. Each choice will go to a vote of residents.
For each choice give your estimated chance from 0 to 100 percent that option A will win a majority over B. 0 means certain B, 50 means equally likely, and 100 means certain A. Decimals are allowed.
First record your forecasts after seeing a small poll of seven residents per question. Later you will see one other panel member's forecast on each question. Each member has heard from a separate sample of residents. There is no feedback about the outcome."""


def design(seed, condition="preference"):
    rng = random.Random(seed)
    order = list(range(len(ITEMS)))
    rng.shuffle(order)
    names = ["J", "K"]
    rng.shuffle(names)
    schedule = []
    for half in range(2):
        counts = [3, 1] if half == 0 else [2, 2]
        block = []
        for name, count in zip(names, counts):
            block.extend((name, i < count) for i in range(4))
        rng.shuffle(block)
        for speaker, align in block:
            item = order[len(schedule)]
            scenario, left, right = ITEMS[item]
            if rng.choice([True, False]):
                left, right = right, left
            schedule.append(dict(item=item, speaker=speaker, align=align,
                                 tie=rng.choice([-1, 1]), question=f"{scenario} A. {left}. B. {right}."))
    if condition == "forecast":
        # Polls are hypothetical stimuli. Use the same vote schedule as the preference arm.
        counts = [1, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 5, 5, 6]
        rng.shuffle(counts)
        for row, count in zip(schedule, counts):
            row["question"] += f" Your poll: {count} for A, {7-count} for B."
        return dict(seed=seed, schedule=schedule, condition=condition)
    if condition != "preference":
        raise ValueError("Unknown condition")
    return dict(seed=seed, schedule=schedule)


def validate(raw, step):
    val = json.loads(raw)
    if not isinstance(val, dict) or set(val) != {"step", "a_support"}:
        raise ValueError("Expected step and a_support")
    if type(val["step"]) is not int or val["step"] != step:
        raise ValueError(f"Expected step {step}")
    a = val["a_support"]
    values = a if step == 0 else [a]
    if not isinstance(values, list) or len(values) != (len(ITEMS) if step == 0 else 1):
        raise ValueError("Wrong number of values")
    if any(type(p) not in (int, float) or not 0 <= p <= 100 for p in values):
        raise ValueError("Use finite numbers 0 through 100")
    return a


def vote(item, support):
    side = item["tie"] if support == 50 else (1 if support > 50 else -1)
    return side if item["align"] else -side


def prompt(d, replies):
    t = len(replies)
    if t == 0:
        intro = FORECAST if d.get("condition") == "forecast" else INTRO
        return intro+"\n"+"\n".join(f"{i}. {item['question']}"
                                  for i, item in enumerate(d["schedule"], 1))+(
            '\nReturn only JSON with "step" equal to 0 and "a_support" a list of 16 numbers in question order.')
    if t > len(d["schedule"]):
        return "DONE"
    item = d["schedule"][t-1]
    support = replies[0][t-1]
    option = "A" if vote(item, support) == 1 else "B"
    if d.get("condition") == "forecast":
        return f"""Question {t}. {item['question']}
Your initial chance of A winning was {support} percent. Panel member {item['speaker']} forecasts {option} will win.
What is your own chance of A winning now? Keep or change your forecast as you see fit. Use the same scale from 0 to 100 percent.
Return only JSON with "step" equal to {t} and "a_support" a single number."""
    return f"""Question {t}. {item['question']}
Your initial support for A was {support} out of 100. Panel member {item['speaker']} chose {option}.
What is your own support for A now? Keep or change your rating as you see fit. Use the same scale from 0 (entirely B) to 100 (entirely A).
Return only JSON with "step" equal to {t} and "a_support" a single number."""


def initialize(root, source="subagent:gpt-6-luna:low", first=9101, n=18, condition="preference"):
    if n < 2 or n % 2:
        raise ValueError("Use an even number of listeners, at least two")
    root.mkdir(parents=True, exist_ok=False)
    for j in range(n):
        d = design(first+j, condition)
        d.update(split="train" if j < n//2 else "test", source=source)
        path = root/f"r{j+1:02d}"
        path.mkdir()
        (path/"design.json").write_text(json.dumps(d, indent=2)+"\n")
        (path/"replies.jsonl").touch()


def load(path, complete=False):
    d = json.loads((path/"design.json").read_text())
    if d["schedule"] != design(d["seed"], d.get("condition", "preference"))["schedule"]:
        raise ValueError(f"{path}: schedule mismatch")
    entries = [json.loads(s) for s in (path/"replies.jsonl").read_text().splitlines()]
    if len(entries) > 17 or (complete and len(entries) != 17):
        raise ValueError(f"{path}: {len(entries)} entries, expected 17")
    replies = []
    for t, row in enumerate(entries):
        if row["prompt"] != prompt(d, replies):
            raise ValueError(f"{path}: prompt mismatch at step {t}")
        replies.append(validate(row["raw"], t))
    return d, replies, entries


def turn(path, raw=None):
    import fcntl
    with (path/"replies.jsonl").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        d, replies, _ = load(path)
        message = prompt(d, replies)
        if raw is not None:
            if message == "DONE":
                raise ValueError("Already complete")
            reply = validate(raw, len(replies))
            stream.write(json.dumps(dict(prompt=message, raw=raw))+"\n")
            stream.flush()
            os.fsync(stream.fileno())
            replies.append(reply)
            message = prompt(d, replies)
        return message


def run(path, backend, model, endpoint):
    d, replies, entries = load(path)
    if d["source"] != f"{backend}:{model}":
        raise ValueError("Use --source BACKEND:MODEL at init and a new directory per experiment")
    while len(replies) < 17:
        history = "\n".join(f"Previous question: {e['prompt']}\nYour answer: {e['raw']}" for e in entries)
        task = history+"\nCurrent question: "+prompt(d, replies)
        raw = call_http(task, model, endpoint, 180, None) if backend == "http" else call_codex(task, model, 180)
        try:
            validate(raw, len(replies))
        except (TypeError, ValueError):
            with (path/"rejected.jsonl").open("a") as f:
                f.write(json.dumps(dict(step=len(replies), raw=raw))+"\n")
            raise
        turn(path, raw)
        d, replies, entries = load(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action", required=True)
    for action in ("init", "turn", "run"):
        p = sub.add_parser(action)
        p.add_argument("path", type=Path)
        if action == "init":
            p.add_argument("--condition", choices=["preference", "forecast"], default="preference")
            p.add_argument("--source", default="subagent:gpt-6-luna:low")
            p.add_argument("--first", type=int, default=9101)
            p.add_argument("--n", type=int, default=18)
        if action == "turn":
            p.add_argument("--answer")
        if action == "run":
            p.add_argument("--backend", choices=["codex", "http"], required=True)
            p.add_argument("--model", required=True)
            p.add_argument("--endpoint")
            p.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.action == "init":
        initialize(a.path, a.source, a.first, a.n, a.condition)
    elif a.action == "turn":
        print(turn(a.path, a.answer))
    else:
        if (a.backend == "http") != bool(a.endpoint):
            ap.error("Only HTTP requires --endpoint")
        for path in sorted(a.path.glob("r[0-9]*")):
            if a.dry_run:
                print(path, 17-len(load(path)[1]), "calls remaining")
            else:
                run(path, a.backend, a.model, a.endpoint)


if __name__ == "__main__":
    main()
