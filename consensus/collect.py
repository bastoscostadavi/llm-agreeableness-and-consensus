"""Create a society, relay private prompts, and append validated replies atomically."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import time

from .protocol import design, save_design, load, name, prompt, parse, sign


def turn(path, actor=None, answer=None, wait=0):
    path = Path(path)
    until = time.monotonic() + wait
    while True:
        with (path / "events.jsonl").open("a+") as log:
            fcntl.flock(log, fcntl.LOCK_EX)
            d, rows, o, q = load(path)
            t = len(rows)
            if answer is not None:
                if t == len(d["schedule"]):
                    raise ValueError("Already complete")
                e, r, i = d["schedule"][t]
                if actor is not None and actor != name(r):
                    raise ValueError("Another receiver is active")
                new_o, new_q = parse(answer, t, len(d["x"]))
                event = dict(prompt=prompt(d, o, q, t), vote=sign(o[e, i]), raw=answer)
                log.write(json.dumps(event) + "\n")
                log.flush()
                os.fsync(log.fileno())
                o[r], q[r, e] = new_o, new_q
                t += 1
                answer = None
            if t == len(d["schedule"]):
                return "DONE"
            if actor is None or name(d["schedule"][t][1]) == actor:
                return prompt(d, o, q, t)
        if time.monotonic() >= until:
            return "WAIT"
        time.sleep(.3)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action", required=True)
    init = sub.add_parser("init")
    init.add_argument("path", type=Path)
    init.add_argument("--seed", type=int, required=True)
    init.add_argument("--n", type=int, default=3)
    init.add_argument("--k", type=int, default=3)
    init.add_argument("--p", type=int, default=3)
    init.add_argument("--steps", type=int, default=24)
    init.add_argument("--geometry", choices=["axes", "sphere"], default="axes")
    init.add_argument("--source", default="gpt-6-luna")
    relay = sub.add_parser("turn")
    relay.add_argument("path", type=Path)
    relay.add_argument("--actor")
    relay.add_argument("--answer")
    relay.add_argument("--wait", type=float, default=0)
    args = vars(ap.parse_args())
    action = args.pop("action")
    path = args.pop("path")
    if action == "init":
        save_design(path, design(**args))
    else:
        print(turn(path, **args))


if __name__ == "__main__":
    main()
