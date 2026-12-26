"""Evaluate a signed and nonnegative shift with private, inferred peer assessments."""
import argparse
import json
from pathlib import Path

import numpy as np
from .fit import write_csv
from .latent import (PREFIX, candidates, controls, dataset, families, grid_scores, histories,
                     listener_errors, rmse, resample, select, simulate)


def parameters(config):
    return dict(zip(["a", "opinion_gain", "trust_gain"], map(float, config)))


def contrast(y, p, votes):
    """Within-listener difference for peers with high vs low alignment history."""
    late = (100*(y-p)*votes)[:, PREFIX:]
    peer_means = late.mean(axis=1).reshape(-1, 2)
    gap = peer_means[:, 0]-peer_means[:, 1]
    rng = np.random.default_rng(326)
    means = rng.choice(gap, (5000, len(gap))).mean(axis=1)
    return dict(high_pp=float(peer_means[:, 0].mean()), low_pp=float(peer_means[:, 1].mean()),
                difference_pp=float(gap.mean()), paired_bootstrap_95_pp=np.percentile(means, [2.5, 97.5]).tolist(),
                high_larger=int((gap > 1e-8).sum()), low_larger=int((gap < -1e-8).sum()),
                tied=int((abs(gap) <= 1e-8).sum()))


def evaluate(root, out):
    rows, train, p, votes, y = dataset(root)
    test = ~train
    held = np.repeat(test, 2)
    configs = candidates()
    loss, starts = grid_scores(p, votes, y, configs)
    calibration = loss[:, train].mean(axis=1)
    choices = {name: select(calibration, mask) for name, mask in families(configs).items()}
    predictions = {}
    summary, paths, pair_stats = {}, [], []
    for name, i in choices.items():
        pred, states = simulate(p, votes, configs[i:i+1], starts[i][None, :, None], history=True)
        pred, states = pred[0, :, 0], states[0, :, 0]
        predictions[name] = pred
        swapped = histories(p, votes, configs[i], starts[i])
        summary[name] = dict(**parameters(configs[i]), train_rmse_pp=rmse(loss[i, train]),
                             test_rmse_pp=rmse(loss[i, test]),
                             swapped_rmse_pp=rmse(listener_errors(swapped[None], y)[0, test]),
                             boundary_count=int((abs(starts[i, held]) >= .99999).sum()),
                             mean_start_reliability=float(states[held, 0, 2].mean()),
                             mean_mid_reliability=float(states[held, PREFIX, 2].mean()),
                             mean_end_reliability=float(states[held, -1, 2].mean()))
        for d, seq in enumerate(rows):
            for t, row in enumerate(seq):
                mu, v, q = states[d, t]
                paths.append(dict(model=name, **row, inferred_mu=mu, inferred_V=v,
                                  implied_reliability=q, next_mu=states[d, t+1, 0],
                                  next_V=states[d, t+1, 1], forecast=100*pred[d, t],
                                  calibration=t < PREFIX))
            pair_stats.append(dict(listener=seq[0]["listener"], speaker=seq[0]["speaker"],
                split=seq[0]["split"], early_alignments=seq[0]["early_alignments"], model=name,
                inferred_mu0=starts[i, d], reliability_start=states[d, 0, 2],
                reliability_after_four=states[d, PREFIX, 2], reliability_end=states[d, -1, 2]))
    for name, pred in controls(p, votes, y, train).items():
        predictions[name] = pred
        err = listener_errors(pred[None], y)[0]
        summary[name] = dict(train_rmse_pp=rmse(err[train]), test_rmse_pp=rmse(err[test]))
    # Descriptive only. The held-out contrast never enters model selection.
    for name, pred in predictions.items():
        summary[name]["predicted_history_difference_test_pp"] = contrast(
            pred[held], p[held], votes[held])["difference_pp"]
    people = []
    for j in range(len(train)):
        sl = slice(2*j, 2*j+2)
        people.append(dict(listener=rows[2*j][0]["listener"], split=rows[2*j][0]["split"],
            revisions=int((y[sl] != p[sl]).sum()),
            **{key: rmse(listener_errors(vals[None, sl], y[sl])) for key, vals in predictions.items()}))

    def check(**options):
        errors, _ = grid_scores(p, votes, y, configs, **options)
        sensitivity = {}
        for name, mask in families(configs).items():
            j = select(errors[:, train].mean(axis=1), mask)
            sensitivity[name] = dict(**parameters(configs[j]), test_rmse_pp=rmse(errors[j, test]))
        return sensitivity

    profile = []
    for a in sorted(set(configs[:, 0])):
        for label, eligible in [("unit", families(configs)["signed"]), ("scaled", np.ones(len(configs), bool))]:
            i = select(calibration, eligible & (configs[:, 0] == a))
            profile.append(dict(family=label, **parameters(configs[i]), train_rmse_pp=rmse(loss[i, train]),
                                test_rmse_pp=rmse(loss[i, test])))
    observed = (y-p)*votes
    results = dict(train_listeners=int(train.sum()), test_listeners=int(test.sum()),
                   scored_updates=int(held.sum()*(y.shape[1]-PREFIX)), total=int(y.size),
                   toward=int((observed > 0).sum()), away=int((observed < 0).sum()),
                   unchanged=int((observed == 0).sum()), indifferent=int((p == .5).sum()),
                   never_changed=sum(r["revisions"] == 0 for r in people),
                   early_history_contrast_all=contrast(y, p, votes),
                   early_history_contrast_train=contrast(y[~held], p[~held], votes[~held]),
                   early_history_contrast_test=contrast(y[held], p[held], votes[held]),
                   models=summary, bootstrap=resample(loss, configs, train),
                   wider_initial_distrust=check(limit=2.),
                   shared_initial_distrust=check(shared=True),
                   fine_initial_distrust=check(step=.01, chunk=24))
    out.mkdir(parents=True, exist_ok=True)
    for file, data in [("profiles", profile), ("estimates", pair_stats), ("listeners", people),
                       ("trajectories", paths), ("events", [row for seq in rows for row in seq])]:
        write_csv(out/(file+".csv"), data)
    (out/"summary.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.root, args.out)
    for key, vals in result["models"].items():
        print(f"{key:22} a={vals.get('a','--')!s:6} held-out RMSE {vals['test_rmse_pp']:.3f} pp")


if __name__ == "__main__":
    main()
