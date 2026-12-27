"""Resumable N=10 relay and bounded-history chat runner. One call per exchange."""
import argparse
from collections import deque
import fcntl
import json
import math
import os
from pathlib import Path
from urllib.request import Request, urlopen

from . import ten_ballot
from .ten import (N, NAMES, ROOT, assisted, design, display, intro, local_intro,
                  local_prompt, parse, prompt, schedule, vote, world)

VARIANTS = {"plain": prompt, "dot": assisted, "local": local_prompt, "mirror": local_prompt}
WINDOW = 32
_HORIZONS = [json.loads((ROOT/"results"/folder/"horizon.json").read_text())["sweeps"]
             for folder in ("", "ballot")]
DEFAULT_SWEEPS = max(_HORIZONS) if all(_HORIZONS) else None


def manifest(seed, model, variant, backend, endpoint=None, effort=None):
    setup = ten_ballot.design(seed, variant) if variant in ten_ballot.VARIANTS else design(seed)
    return dict(**setup, protocol=1, variant=variant, backend=backend, model=model,
                endpoint=endpoint, effort=effort, history=WINDOW if backend == "http" else None)


class Society:
    def __init__(self, spec, events):
        self.spec = spec
        self.send = VARIANTS[spec["variant"]]
        self.flip = spec["variant"] == "mirror"
        self.intro = local_intro if self.send is local_prompt else intro
        self.steps = schedule(spec["seed"], events)
        self.w = list(spec["w"])
        self.history = [deque(maxlen=spec["history"] or 1) for _ in NAMES]
        self.index = 0

    def current(self):
        e, r, p = map(int, self.steps[self.index])
        x = self.spec["x"][p]
        s = vote(self.w[e], x)
        if self.send is local_prompt:
            full = self.send(NAMES[r], NAMES[e], p, display(self.w[r], x, self.flip),
                             -s if self.flip else s)
        else:
            full = self.send(NAMES[r], NAMES[e], x, s, self.w[r])
        return dict(step=self.index+1, speaker=NAMES[e], listener=NAMES[r], issue=p,
                    vote=s, before=self.w[r], prompt=full.split("\n", 1)[1] if self.history[r] else full)

    def messages(self):
        """Rebuild one private chat, including exactly one introduction after truncation."""
        item = self.current()
        person = item["listener"]
        r = NAMES.index(person)
        past = self.history[r]
        messages = []
        for j, (msg, raw) in enumerate(past):
            if j == 0 and not msg.startswith("You are"):
                msg = self.intro(person)+"\n"+msg
            messages.extend([dict(role="user", content=msg), dict(role="assistant", content=raw)])
        messages.append(dict(role="user", content=item["prompt"]))
        return messages

    def accept(self, raw):
        item = self.current()
        r = NAMES.index(item["listener"])
        values = parse(raw)
        if self.send is local_prompt:
            values = world(self.w[r], self.spec["x"][item["issue"]], values, self.flip)
        if not all(map(math.isfinite, values)):
            raise ValueError("Nonfinite global estimate")
        self.w[r] = values
        self.history[r].append((item["prompt"], raw))
        self.index += 1
        return dict(**item, raw=raw, after=self.w[r])


def replay(spec, rows, events=0):
    ballot = spec["variant"] in ten_ballot.VARIANTS
    setup = ten_ballot.design(spec["seed"], spec["variant"]) if ballot else design(spec["seed"])
    if setup != {k:spec[k] for k in setup} or spec["protocol"] != 1:
        raise ValueError("Unexpected initialization or protocol")
    cls = ten_ballot.Ballot if ballot else Society
    society = cls(spec, max(events, len(rows)))
    for row in rows:
        if society.accept(row["raw"]) != row:
            raise ValueError(f"Replay mismatch at step {society.index}")
    return society


def read(path):
    return (json.loads((path/"design.json").read_text()),
            [json.loads(line) for line in (path/"events.jsonl").read_text().splitlines()])


def request(spec, messages):
    body = dict(model=spec["model"], messages=messages)
    if spec["effort"]:
        body["reasoning_effort"] = spec["effort"]
    headers = {"Content-Type": "application/json"}
    if os.getenv("CONSENSUS_API_KEY"):
        headers["Authorization"] = "Bearer "+os.environ["CONSENSUS_API_KEY"]
    req = Request(spec["endpoint"], data=json.dumps(body).encode(), headers=headers)
    with urlopen(req, timeout=180) as resp:
        return json.load(resp)["choices"][0]["message"]["content"]


def collect(path, spec, target, ask=None, step=None, reply=None):
    """Target is cumulative. Persist only complete, validated turns and reject stale replies."""
    path.mkdir(parents=True, exist_ok=True)
    with (path/"events.jsonl").open("a") as log:
        fcntl.flock(log, fcntl.LOCK_EX)
        config = path/"design.json"
        if not config.exists() and not log.tell():
            config.write_text(json.dumps(spec, indent=2)+"\n")
        saved, rows = read(path)
        if saved != spec:
            raise ValueError("Run configuration changed. Use a new folder.")
        sim = replay(spec, rows, target)
        if reply is not None and (step != sim.index+1 or step > target or ask is not None):
            raise ValueError("Stale reply, invalid step or automatic collection enabled")
        while sim.index < target:
            if ask is None and reply is None:
                return sim.current()
            raw = ask(spec, sim.messages()) if ask else reply
            try:
                item = sim.accept(raw)
            except (ValueError, TypeError, OverflowError):
                with (path/"rejected.jsonl").open("a") as rejected:
                    rejected.write(json.dumps(dict(**sim.current(), raw=raw))+"\n")
                raise
            log.write(json.dumps(item)+"\n")
            log.flush()
            os.fsync(log.fileno())
            reply = None
        return dict(completed=sim.index)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path", type=Path)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--variant", choices=[*VARIANTS, *ten_ballot.VARIANTS], default="ballot")
    ap.add_argument("--model", required=True)
    ap.add_argument("--effort")
    ap.add_argument("--sweeps", type=int, default=DEFAULT_SWEEPS)
    ap.add_argument("--endpoint", help="Trusted chat completions URL. Omit for a persistent actor relay.")
    ap.add_argument("--live", action="store_true", help="Call the specified endpoint to the cumulative target")
    ap.add_argument("--step", type=int)
    ap.add_argument("--reply")
    args = ap.parse_args()
    if args.seed < 0 or args.sweeps is None or args.sweeps < 1:
        ap.error("Specify a nonnegative seed and a positive sweep count")
    if args.live and not args.endpoint:
        ap.error("--live requires --endpoint")
    if (args.reply is None) != (args.step is None) or (args.endpoint and args.reply is not None):
        ap.error("Supply --step and --reply together for the manual relay only")
    spec = manifest(args.seed, args.model, args.variant, "http" if args.endpoint else "relay",
                    args.endpoint, args.effort)
    result = collect(args.path, spec, N*(args.sweeps + (args.variant in ten_ballot.VARIANTS)), request if args.live else None,
                     args.step, args.reply)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
