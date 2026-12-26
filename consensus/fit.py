"""Fit on whole training societies and score untouched societies at two horizons."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .diagnostics import diagnose, summarize
from .model import METRICS, Society, metrics
from .protocol import load, parse


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, lineterminator="\n", fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def observations(d, rows):
    o, q = np.array(d["opinions"]), np.array(d["reliability"])
    for t, (event, (e, r, i)) in enumerate(zip(rows, d["schedule"], strict=True)):
        pre = np.array([o[r, i], q[r, e]])
        o[r], q[r, e] = parse(event["raw"], t, len(d["x"]))
        post = np.array([o[r, i], q[r, e]])
        yield t, (e, r, i), event["vote"], pre, post, o, q


def conditional(d, rows, grid):
    """T x candidates x 2 changes, scored on the focal test and reporting peer."""
    z = np.zeros_like(grid)
    sim = Society([d], np.r_[grid, z], np.r_[z, grid])
    delta, predicted, info = [], [], []
    for t, (e, r, i), vote, pre, post, _, _ in observations(d, rows):
        y = sim.step(e, r, i, vote, pre)
        # Direct imitation and persistence are controls on the same two scales.
        copy = np.array([(vote+1)/2, pre[1]])
        predicted.append(np.vstack([y, copy])-pre)
        delta.append(post-pre)
        info.append(dict(seed=d["seed"], step=t+1, speaker=e, receiver=r, issue=i,
                         vote=vote, p_before=pre[0], q_before=pre[1],
                         p_after=post[0], q_after=post[1]))
    return np.array(delta), np.array(predicted), info


def moments(data):
    # Average within each society first so longer trajectories do not dominate.
    stats = []
    for actual, preds, _ in data:
        xx = np.mean(preds**2, axis=0)
        xy = np.mean(preds*actual[:, None, :], axis=0)
        yy = np.broadcast_to(np.mean(actual**2, axis=0), xx.shape)
        stats.append(np.stack([xx, xy, yy]))
    return np.array(stats)


def estimate(stats, grid):
    xx, xy, yy = stats.mean(axis=0)
    raw = (xx-2*xy+yy).mean(-1)
    # Nuisance gains allow different amounts of inertia in p and q.
    gains = np.divide(xy, xx, out=np.zeros_like(xx), where=xx > 1e-18).clip(0, 1)
    scaled = (xx*gains**2-2*xy*gains+yy).mean(-1)
    m = len(grid)
    null = int(np.argmin(abs(grid)))
    def best(loss):
        return int(np.argmin(loss[:m]))
    a, b, g = best(raw), m+best(raw[m:]), best(scaled)
    fits = dict(persistence=(null, np.zeros(2)), imitation=(-1, gains[-1]),
                original=(null, np.ones(2)), agreeableness=(a, np.ones(2)),
                trust_shift=(b, np.ones(2)), scaled_original=(null, gains[null]),
                scaled_agreeableness=(g, gains[g]))
    return fits, raw, scaled


def errors(squared):
    p, q = np.sqrt(np.mean(squared, axis=0))*100
    return dict(joint_rmse_pp=float(np.hypot(p, q)/np.sqrt(2)),
                opinion_rmse_pp=float(p), reliability_rmse_pp=float(q))


def evaluate(data, fits, grid):
    result, records, per_society = {}, [], []
    for label, (idx, gain) in fits.items():
        losses = []
        for actual, pred, info in data:
            delta = pred[:, idx]*gain
            loss = np.mean((delta-actual)**2, axis=0)
            losses.append(loss)
            per_society.append(dict(seed=info[0]["seed"], model=label, **errors([loss])))
            for row, (dp, dq) in zip(info, delta):
                records.append(dict(**row, model=label,
                                    p_hat=row["p_before"]+dp, q_hat=row["q_before"]+dq))
        result[label] = dict(a=float(grid[idx]) if 0 <= idx < len(grid) else 0.,
                             b=float(grid[idx-len(grid)]) if idx >= len(grid) else 0.,
                             gains=gain.tolist(), **errors(losses))
    return result, records, per_society


def bootstrap(train, test, grid, draws):
    """Resample independent societies, refit and re-evaluate paired test losses."""
    if draws == 0 or min(len(train), len(test)) < 2:
        return None
    rng = np.random.default_rng(95173)
    samples = []
    for _ in range(draws):
        fits, _, _ = estimate(train[rng.integers(len(train), size=len(train))], grid)
        xx, xy, yy = test[rng.integers(len(test), size=len(test))].mean(axis=0)
        def rmse(key):
            i, gain = fits[key]
            return 100*np.sqrt(max(0., np.mean(xx[i]*gain**2 - 2*xy[i]*gain + yy[i])))
        samples.append([grid[fits["agreeableness"][0]], grid[fits["scaled_agreeableness"][0]],
                        rmse("original")-rmse("agreeableness"),
                        rmse("scaled_original")-rmse("scaled_agreeableness")])
    return dict(zip(["a", "scaled_a", "rmse_improvement_pp", "scaled_improvement_pp"],
                    np.percentile(samples, [2.5, 97.5], axis=0).T.tolist()))


def rollout(d, rows, fits, grid):
    """Fully endogenous counterfactuals. No post-initialization LLM state enters step()."""
    labels = ["original", "agreeableness", "trust_shift"]
    s = Society([d], [0., grid[fits["agreeableness"][0]], 0.],
                [0., 0., grid[fits["trust_shift"][0]-len(grid)]])
    copying = np.array(d["opinions"])
    gain = fits["imitation"][1][0]
    initial = metrics(copying >= .5)
    trace = []
    for label in ["observed", "persistence", "imitation", *labels]:
        trace.append(dict(seed=d["seed"], step=0, model=label, **dict(zip(METRICS, initial))))
    for t, event, _, _, _, o, _ in observations(d, rows):
        s.step(*event)
        e, r, i = event
        copying[r, i] += gain*(float(copying[e, i] >= .5)-copying[r, i])
        for label, row in zip(["observed", "persistence", "imitation", *labels],
                              [metrics(o >= .5), initial, metrics(copying >= .5), *metrics(s.positive())]):
            trace.append(dict(seed=d["seed"], step=t+1, model=label, **dict(zip(METRICS, row))))
    def path(label):
        return np.array([[row[m] for m in METRICS] for row in trace
                         if row["model"] == label and row["step"] > 0])
    actual = path("observed")
    scores = {}
    for label in ["observed", "persistence", "imitation", *labels]:
        trajectory = path(label)
        scores[label] = {**{f"final_{m}": v for m, v in zip(METRICS, trajectory[-1])},
                         **{f"mae_{m}": v for m, v in zip(METRICS, abs(trajectory-actual).mean(0))}}
    return scores, trace


def analyze(train_paths, test_paths, out, limit=2., spacing=.05, draws=1000):
    if not train_paths or not test_paths or limit <= 0 or spacing <= 0 or draws < 0:
        raise ValueError("Require train and test, a positive grid and nonnegative bootstrap count")
    steps = round(limit/spacing)
    if steps < 1 or not np.isclose(steps*spacing, limit):
        raise ValueError("Grid limit must be a multiple of spacing")
    grid = np.arange(-steps, steps+1)*spacing
    datasets = [load(path, complete=True)[:2] for path in [*train_paths, *test_paths]]
    seeds = [d["seed"] for d, _ in datasets]
    if len(set(seeds)) != len(seeds):
        raise ValueError("Repeated seed within or across splits")
    if len({d["source"] for d, _ in datasets}) != 1:
        raise ValueError("Use separate analyses for different sources")
    cut = len(train_paths)
    train = [conditional(*pair, grid) for pair in datasets[:cut]]
    tr_stats = moments(train)
    fits, raw, scaled = estimate(tr_stats, grid)
    tr_summary = evaluate(train, fits, grid)[0]
    test = [conditional(*pair, grid) for pair in datasets[cut:]]
    summary, records, groups = evaluate(test, fits, grid)
    rollouts, traces, checks = [], [], []
    for d, rows in datasets[cut:]:
        scores, trace = rollout(d, rows, fits, grid)
        checks.extend(diagnose(d, rows, summary["agreeableness"]["a"]))
        rollouts.append(scores)
        traces.extend(trace)
    aggregate = {key: {m: float(np.mean([s[key][m] for s in rollouts]))
                       for m in rollouts[0][key]} for key in rollouts[0]}
    notes = []
    if min(cut, len(test)) < 10:
        notes.append("Small pilot. Society bootstrap ranges are descriptive only.")
    if any(abs(summary[key]["a"]) >= limit-1e-10 for key in ["agreeableness", "scaled_agreeableness"]):
        notes.append("Grid boundary reached. Inspect the loss profile and expand the grid.")
    result = dict(source=datasets[0][0]["source"], train_seeds=seeds[:cut], test_seeds=seeds[cut:],
                  train_steps=sum(len(x[1]) for x in datasets[:cut]),
                  test_steps=len(records)//len(fits), train=tr_summary, test=summary,
                  autonomous=aggregate, bootstrap_95=bootstrap(tr_stats, moments(test), grid, draws),
                  diagnostics=summarize(checks), notes=notes)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out/"summary.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    write_csv(out/"diagnostics.csv", checks)
    write_csv(out/"conditional.csv", records)
    write_csv(out/"societies.csv", groups)
    write_csv(out/"trajectories.csv", traces)
    write_csv(out/"profile.csv", [dict(a=a, train_mse=raw[i], scaled_train_mse=scaled[i],
                                       trust_shift_train_mse=raw[i+len(grid)])
                                  for i, a in enumerate(grid)])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", nargs="+", required=True)
    parser.add_argument("--test", nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=float, default=2.)
    parser.add_argument("--spacing", type=float, default=.05)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    result = analyze(args.train, args.test, args.out, args.limit, args.spacing, args.bootstrap)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
