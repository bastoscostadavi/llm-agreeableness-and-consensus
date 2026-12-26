"""Resumable independent-context experiments. One call per exchange."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from urllib.request import Request, urlopen

import numpy as np

from .model import Society
from .protocol import design, load, parse, prompt, save_design, sign


def call_codex(message, model, timeout):
    # Fresh context outside the project. No model fallback.
    with tempfile.TemporaryDirectory() as directory:
        out = Path(directory)/"response.txt"
        args = ["codex", "exec", "--ephemeral", "--skip-git-repo-check",
                "--sandbox", "read-only", "-m", model, "-o", str(out), "-"]
        task = "Answer this survey without tools or file access. Return only the requested JSON.\n" + message
        run = subprocess.run(args, input=task, timeout=timeout, capture_output=True,
                             text=True, cwd=directory)
        if run.returncode:
            raise RuntimeError(f"codex exec failed ({run.returncode}): {run.stderr[-1000:]}")
        return out.read_text().strip()


def call_http(message, model, endpoint, timeout, temperature):
    body = dict(model=model, messages=[{"role": "user", "content": message}])
    if temperature is not None:
        body["temperature"] = temperature
    headers = {"Content-Type": "application/json"}
    if os.getenv("CONSENSUS_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["CONSENSUS_API_KEY"]
    req = Request(endpoint, data=json.dumps(body).encode(), headers=headers)
    with urlopen(req, timeout=timeout) as resp:
        return json.load(resp)["choices"][0]["message"]["content"]


def experiment(path, d, ask=None, teacher_a=None):
    """Commit only valid exchanges. Restarting replays and verifies the saved prefix."""
    if not path.exists():
        save_design(path, d)
    with (path/"events.jsonl").open("a") as log:
        fcntl.flock(log, fcntl.LOCK_EX)
        previous, rows, o, q = load(path)
        if previous != d:
            raise ValueError(f"{path}: design or backend changed, select a new destination")
        sim = Society([d], teacher_a) if teacher_a is not None else None
        if sim is not None:
            for e, r, i in d["schedule"][:len(rows)]:
                sim.step(e, r, i)
        for t in range(len(rows), len(d["schedule"])):
            e, r, i = d["schedule"][t]
            message = prompt(d, o, q, t)
            vote = sign(o[e, i])
            if sim is not None:
                sim.step(e, r, i)
                pred, rel = sim.ledger()
                raw = json.dumps(dict(step=t+1, p=(pred[0, r]*100).tolist(),
                                      q=rel[0, r, e]*100))
            else:
                raw = ask(message)
            try:
                new, rel = parse(raw, t, len(d["x"]))
            except (TypeError, ValueError) as exc:
                with (path/"rejected.jsonl").open("a") as rejected:
                    rejected.write(json.dumps(dict(step=t+1, prompt=message, raw=raw))+"\n")
                raise ValueError(f"{path}: invalid response on step {t+1}, saved to rejected.jsonl") from exc
            log.write(json.dumps(dict(prompt=message, vote=vote, raw=raw))+"\n")
            log.flush()
            os.fsync(log.fileno())
            o[r], q[r, e] = new, rel
    return len(d["schedule"])-len(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--backend", choices=["synthetic", "http", "codex"], required=True)
    ap.add_argument("--model")
    ap.add_argument("--endpoint", help="Full chat completions URL (http backend)")
    ap.add_argument("--temperature", type=float)
    ap.add_argument("--a", type=float, help="Synthetic teacher shift only")
    ap.add_argument("--first-seed", type=int, default=1)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--p", type=int, default=3)
    ap.add_argument("--geometry", choices=["axes", "sphere"], default="axes")
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if min(args.runs, args.workers, args.timeout) < 1:
        ap.error("runs, workers and timeout must be positive")
    if args.backend != "http" and (args.endpoint or args.temperature is not None):
        ap.error("--endpoint and --temperature require --backend http")
    if args.backend != "synthetic" and args.a is not None:
        ap.error("--a is only for synthetic data")
    teacher = ask = None
    if args.backend == "synthetic":
        if args.model:
            ap.error("Supply --model for a real backend only")
        teacher = 0. if args.a is None else args.a
        if not np.isfinite(teacher):
            ap.error("Invalid teacher shift")
        source = f"synthetic:{teacher}"
    elif args.backend == "http":
        if not args.endpoint or not args.model:
            ap.error("Specify both --endpoint and --model for http")
        source = f"http:{args.model}:temperature={args.temperature}"
        def ask(message):
            return call_http(message, args.model, args.endpoint, args.timeout, args.temperature)
    else:
        model = args.model or "gpt-6-luna"
        source = f"codex:{model}"
        def ask(message):
            return call_codex(message, model, args.timeout)

    def one(seed):
        d = design(seed, args.n, args.k, args.p, args.steps, args.geometry, source)
        path = args.root/str(seed)
        if args.dry_run:
            if path.exists():
                previous, rows, _, _ = load(path)
                if previous != d:
                    raise ValueError(f"{path}: design mismatch")
                return args.steps-len(rows)
            return args.steps
        count = experiment(path, d, ask, teacher)
        print(f"{path}: {count} new exchanges", flush=True)
        return count

    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        total = sum(pool.map(one, range(args.first_seed, args.first_seed+args.runs)))
    print(f"{'Planned' if args.dry_run else 'Completed'} {total} exchanges for {source} "
          f"in {time.monotonic()-start:.2f}s")


if __name__ == "__main__":
    main()
