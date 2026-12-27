"""Inspect actual N=10 trajectories before attempting to infer latent trust."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scipy.special import ndtr

from . import ten_ballot
from .fit import write_csv
from .model import Society as Bayesian
from .map_surface import OUT
from .phase_transfer import configs
from .ten import ROOT, N, NAMES, theory_inputs
from .ten_run import Society, read, replay
from .threshold import compile_kernel, run


def order(w, planes, signs=None):
    """Observable order. Mu, V, T and opinion-trust alignment are unobserved."""
    w = np.asarray(w)
    if signs is None:
        signs = np.where(w @ np.transpose(planes) >= 0, 1, -1)
    votes = int(np.all(signs == signs[0], axis=0).sum())
    two = np.all(np.all(signs == signs[0], axis=1) | np.all(signs == -signs[0], axis=1))
    status = "consensus" if votes == signs.shape[1] else ("polarized" if two else "mixed")
    norms = np.linalg.norm(w, axis=1)
    cw = None
    if norms.min() > 0:
        u = w/norms[:, None]
        cw = float((np.sum(u.sum(axis=0)**2)-N)/(N*(N-1)))
    overlap = float((np.mean(signs.sum(axis=0)**2)-N)/(N*(N-1)))
    return dict(C_w=cw, vote_overlap=overlap, unanimous_issues=votes, status=status)


def firsts(rows):
    seen = set()
    for row in rows:
        if row["listener"] not in seen:
            seen.add(row["listener"])
            yield row


def probes(spec, rows, path):
    records = [json.loads(line) for line in path.read_text().splitlines()]
    answers = []
    starts = list(firsts(rows))
    for row, left, right in zip(starts, records[::2], records[1::2], strict=True):
        pair = []
        for name, record in (("local", left), ("mirror", right)):
            sim = replay(spec, rows[:row["step"]-1], len(rows))
            # Replay the actual history to recover the exact speaker sign. The new listener
            # has no history, so only their coordinate frame changes in the isolated probe.
            probe = Society(dict(spec, variant=name), len(rows))
            probe.w, probe.index = sim.w, sim.index
            expected = dict(variant=name, **probe.accept(record["raw"]))
            if record != expected or row["before"] != record["before"]:
                raise ValueError("First-contact probe mismatch")
            pair.append(np.array(record["after"])-record["before"])
        answers.append(dict(listener=row["listener"], step=row["step"],
                            local_move=bool(pair[0].any()), mirror_move=bool(pair[1].any()),
                            gap=float(np.linalg.norm(pair[0]-pair[1]))))
    return answers


def analyze(spec, rows):
    replay(spec, rows)
    w = list(spec["w"])
    trajectory = [dict(step=0, **order(w, spec["x"]))]
    changes, edges, seen = [], set(), set()
    for row in rows:
        r, e, p = row["listener"], row["speaker"], row["issue"]
        normal = np.array(spec["x"][p])
        normal /= np.linalg.norm(normal)
        delta = np.array(row["after"])-row["before"]
        length = np.linalg.norm(delta)
        before = normal @ row["before"]
        after = normal @ row["after"]
        parallel = (after-before)*row["vote"]
        cross = np.linalg.norm(delta-(normal @ delta)*normal)
        changes.append(dict(step=row["step"], listener=r, speaker=e, first=r not in seen,
                            repeated_edge=(r, e) in edges, issue=p, side=row["vote"],
                            disagreed=(1 if before >= 0 else -1) != row["vote"],
                            before=before, after=after, norm=length, toward=parallel,
                            perpendicular=cross, cosine=parallel/length if length else None,
                            near_plane=bool(length and abs(after) < .001),
                            doubled=bool(length and abs(after-2*before) < .001)))
        seen.add(r)
        edges.add((r, e))
        w[NAMES.index(r)] = row["after"]
        if row["step"] % N == 0 or row["step"] == len(rows):
            trajectory.append(dict(step=row["step"], **order(w, spec["x"])))
    moves = [c for c in changes if c["norm"]]
    summary = dict(events=len(rows), edges=len(edges), revisers=len({c["listener"] for c in moves}),
                   moves=len(moves), first_moves=sum(c["first"] for c in moves),
                   repeat_moves=sum(c["repeated_edge"] for c in moves),
                   disagreements=sum(int(c["disagreed"]) for c in changes),
                   toward=sum(int(c["toward"] > 0) for c in moves),
                   near_plane=sum(c["near_plane"] for c in moves),
                   doubled=sum(c["doubled"] for c in moves),
                   initial=trajectory[0], final=trajectory[-1])
    return summary, trajectory, changes


def geometry(spec, rows, count=512):
    """Do axis projections concentrate at zero or twice the previous value under theory?"""
    seed = spec["seed"]
    x, w, _, agenda = theory_inputs(seed, len(rows))
    noise = np.stack([np.random.default_rng([seed, N, 5, j]).uniform(-1, 1, (N, N))
                      for j in range(count)])
    pars = configs(OUT, count)["both"]
    init = dict(x=x, opinions=ndtr(w @ x.T/np.sqrt(2)), reliability=np.full((N,N), .5))
    model = Bayesian([init], a=pars[:,2])
    model.mu[:] = noise-pars[:,1,None,None]
    traces = []
    for e, r, p in agenda:
        before = model.w[:,r].copy()
        model.step(e, r, p)
        after = model.w[:,r]
        traces.append([before@x[p], after@x[p], np.linalg.norm(after-before, axis=1)])
    results = []

    def rates(name, pre, post, length):
        for tol in (.0001, .001, .01):
            moves = length > 0
            near = moves & ((abs(post) < tol) | (abs(post-2*pre) < tol))
            results.append(dict(sample=name, tolerance_km=tol, events=moves.size,
                                moves=int(moves.sum()), near=int(near.sum()),
                                fraction=float(near.sum()/moves.sum()) if moves.any() else None))

    rates("Luna_triads", *np.array(traces).transpose(1,0,2))
    for variant in ("plain", "dot"):
        _, _, changes = analyze(*read(ROOT/"pilot"/variant))
        rates(variant, *[np.array([c[key] for c in changes]) for key in ("before", "after", "norm")])
    return results


def ballot_activity(spec, rows, count=512):
    """Autonomous paths, fixed openings. Count large revisions without clipping predictions."""
    x = ten_ballot.PLANES
    opening = [r["after"] for r in rows[:N]]
    w = ten_ballot.coords(opening)
    seed = spec["seed"]
    steps = len(rows)-N
    noise = np.stack([np.random.default_rng([seed, N, 5, j]).uniform(-1, 1, (N,N))
                      for j in range(count)])
    agenda = theory_inputs(seed, steps)[-1]
    init = dict(x=x, opinions=ndtr(w @ x.T/np.sqrt(2)), reliability=np.full((N,N), .5))
    result = []
    obs = np.array([np.max(abs(np.array(r["after"])-r["before"])) for r in rows[N:]])
    for name, pars in [("Luna_triads", configs(OUT, count)["both"]),
                       ("symmetric", np.zeros((count,3)))]:
        model = Bayesian([init], a=pars[:,2])
        model.mu[:] = noise-pars[:,1,None,None]
        changes = []
        invalid = 0
        for e,r,p in agenda:
            before = model.w[:,r].copy()
            model.step(e,r,p)
            after = model.w[:,r]
            delta = (after-before) @ ten_ballot.H.T*100/ten_ballot.SCALE
            changes.append(np.max(abs(delta), axis=1))
            invalid += int(np.any(after@ten_ballot.H.T/ten_ballot.SCALE + .25 < 0, axis=1).sum())
        for threshold in (.5, 1., 2., 5.):
            counts = (np.array(changes) >= threshold).sum(axis=0)
            actual = int((obs >= threshold).sum())
            lo, med, hi = np.quantile(counts,[.025,.5,.975])
            result.append(dict(model=name, threshold_pp=threshold, observed=actual, draws=count,
                               low=lo, median=med, high=hi, at_most_observed=int((counts<=actual).sum()),
                               outside_simplex=invalid, updates=count*steps))
    return result


def compare(spec, steps, count=512, openings=None):
    """Conditional on the exact LLM openings and schedule. Never use observed later votes."""
    seed = spec["seed"]
    data = theory_inputs(seed, steps)
    if openings is not None:
        data = ten_ballot.PLANES, ten_ballot.coords(openings), *data[2:]
    times = sorted(set([0, *range(N, steps+1, N), steps]))
    # Each configuration uses the same random offsets on each directed edge in a draw.
    pars = configs(OUT, count)["both"]
    samples = []
    with TemporaryDirectory() as tmp:
        kernel = compile_kernel(tmp)
        for j, param in enumerate(pars):
            noise = np.random.default_rng([seed, N, 5, j]).uniform(-1, 1, (N, N))
            samples.append(run(kernel, (*data[:2], noise, data[3]), times,
                               [[1., 0., 0.], param], order=True))
    samples = np.array(samples)
    results = []
    for k, time in enumerate(times):
        for i, name in enumerate(("symmetric", "Luna_triads")):
            draw = samples[:, k, i]
            lo, mid, hi = np.quantile(draw[:, 3], [.025, .5, .975])
            results.append(dict(model=name, step=time, draws=count,
                                C_w_mean=draw[:, 3].mean(), C_w_low=lo, C_w_median=mid, C_w_high=hi,
                                vote_overlap=2*draw[:, 2].mean()-1,
                                unanimous=int(draw[:, 0].sum()), polarized=int(draw[:, 1].sum())))
    return results


def ballot_report(path, out):
    out.mkdir(parents=True, exist_ok=True)
    spec, rows = read(path)
    replay(spec, rows)
    if spec["variant"] not in ten_ballot.VARIANTS or len(rows) < N:
        raise ValueError("Expected a ballot with all openings")
    opening = [r["after"] for r in rows[:N]]
    w = list(opening)
    edges, updates = set(), []

    def measures(step):
        votes = np.array([[1 if v[i] >= v[j] else -1 for i,j in ten_ballot.PAIRS] for v in w])
        return dict(step=step, **order(ten_ballot.coords(w), ten_ballot.PLANES, votes))

    trajectory = [measures(0)]
    for t, row in enumerate(rows[N:], 1):
        r, e = row["listener"], row["speaker"]
        i, j = ten_ballot.PAIRS[row["issue"]]
        before, after = row["before"], row["after"]
        side = 1 if before[i] >= before[j] else -1
        updates.append(dict(step=t, listener=r, speaker=e, repeated=(r,e) in edges,
                            disagreed=side != row["vote"], tied_sender=row["tie"],
                            moved=before != after,
                            signed_change=row["vote"]*((after[i]-after[j])-(before[i]-before[j]))))
        w[NAMES.index(r)] = after
        edges.add((r,e))
        if t % N == 0 or t == len(rows)-N:
            trajectory.append(measures(t))
    if updates:
        write_csv(out/"steps.csv", updates)
    write_csv(out/"order.csv", trajectory)
    return dict(events=len(updates), edges=len(edges), moves=sum(r["moved"] for r in updates),
                disagreements=sum(r["disagreed"] for r in updates),
                ties=sum(r["tied_sender"] for r in updates),
                initial=trajectory[0], final=trajectory[-1])


def study(out):
    out.mkdir(exist_ok=True, parents=True)
    plain, base = read(ROOT/"pilot"/"plain")
    summaries = {}
    for name in ("plain", "dot"):
        spec, rows = read(ROOT/"pilot"/name)
        if dict(spec, variant="plain") != plain or len(base) != len(rows):
            raise ValueError("Unmatched pilot designs")
        summaries[name], series, events = analyze(spec, rows)
        write_csv(out/f"{name}_order.csv", series)
        write_csv(out/f"{name}_steps.csv", events)
    control = probes(plain, base, ROOT/"pilot"/"probes.jsonl")
    write_csv(out/"reflection.csv", control)
    summaries["reflection"] = dict(pairs=len(control), different=sum(c["gap"] > 1e-6 for c in control),
                                    moves=sum(c["local_move"]+c["mirror_move"] for c in control))
    write_csv(out/"geometry.csv", geometry(plain, base))
    write_csv(out/"matched.csv", compare(plain, len(base)))
    path = ROOT/"pilot"/"ballot"
    summaries["ballot"] = ballot_report(path, out/"ballot")
    spec, rows = read(path)
    write_csv(out/"ballot"/"activity.csv", ballot_activity(spec, rows))
    write_csv(out/"ballot"/"matched.csv", compare(spec, len(rows)-N,
              openings=[r["after"] for r in rows[:N]]))
    (out/"pilot.json").write_text(json.dumps(summaries, indent=2)+"\n")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT/"results")
    ap.add_argument("--ballot", type=Path, help="Analyze a new run in a separate output folder")
    args = ap.parse_args()
    if args.ballot:
        print(ballot_report(args.ballot, args.ballot/"analysis"))
    else:
        study(args.out)
