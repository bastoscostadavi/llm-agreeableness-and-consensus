"""Measure and score the four one-step response surfaces from matched packets."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from .fit import write_csv
from .model import responses
from .probes import read, parse, SQRT2, W, MU

GRID = np.arange(-200, 201)/100
ZERO = 200
TERMS = ["Fw", "Fmu", "FC", "FV"]
PROBS = ["yes_pp", "reliability_pp"]


def load_pairs(root, split):
    design = read(root)
    ids, cases, moments, probabilities = [], [], [], []
    for name, packet in design["packets"].items():
        if packet["arm"] != "m" or packet["split"] != split:
            continue
        pair = "p"+name[1:]
        for key, out in [(name, moments), (pair, probabilities)]:
            raw = (root/"replies"/(key+".json")).read_text()
            out.extend(parse(raw, design["packets"][key]))
        for i, row in enumerate(packet["rows"], 1):
            ids.append(dict(packet=name[1:], row=i))
            cases.append([row["w"], row["mu"], row["vote"]])
    return ids, np.array(cases), np.array(moments), np.array(probabilities)


def invert(cases, moments):
    """C=V=1 and x=1. Positive observed skill corresponds to negative distrust."""
    w, mu, vote = cases.T
    if np.any(vote == 0):
        raise ValueError("A report is needed to invert the response")
    level, sd, skill, skill_sd = moments.T
    return np.column_stack([vote*SQRT2*(level-w), -SQRT2*(skill+mu),
                            2*(sd**2-1), 2*(skill_sd**2-1)])


def theoretical(cases, shifts):
    """Grid x exchange x response. All four terms depend on the same shifted field."""
    w, mu, vote = cases.T
    if np.any(vote == 0):
        raise ValueError("No information is a control, not a vote")
    h = vote*w/SQRT2 + np.atleast_1d(shifts)[:, None]
    return np.stack(responses(h, mu/SQRT2), axis=-1)


def forward(cases, terms):
    w, mu, vote = cases.T
    fw, fm, fc, fv = np.moveaxis(terms, -1, 0)
    return np.stack([w+vote*fw/SQRT2, np.sqrt(1+fc/2),
                     -mu-fm/SQRT2, np.sqrt(1+fv/2)], axis=-1)


def probabilities(moments):
    return 100*ndtr(moments[..., ::2]/np.sqrt(1+moments[..., 1::2]**2))


def training(cases, moments, reports=None):
    observed = invert(cases, moments)
    theory = theoretical(cases, GRID)
    mse = ((theory-observed)**2).mean(axis=1)
    denom = (theory**2).sum(axis=1)
    gains = np.divide((theory*observed).sum(axis=1), denom,
                      out=np.zeros_like(denom), where=denom > 1e-15).clip(0, 1)
    scaled = ((gains[:, None, :]*theory-observed)**2).mean(axis=(1, 2))
    if reports is not None:
        p_mse = ((probabilities(forward(cases, theory))-reports)**2).mean(axis=(1, 2))

    def best(loss):
        # Prefer zero for ties, e.g. a channel that never changes.
        candidates = np.flatnonzero(np.isclose(loss, loss.min(), atol=1e-14, rtol=1e-12))
        return int(candidates[np.argmin(np.abs(GRID[candidates]))])

    a, scaled_a = best(mse.mean(axis=1)), best(scaled)
    single = [float(GRID[best(err)]) for err in mse.T]
    fit = dict(a=float(GRID[a]), scaled_a=float(GRID[scaled_a]),
               gains_zero=gains[ZERO].tolist(), gains_shift=gains[scaled_a].tolist(),
               individual_shifts=dict(zip(TERMS, single)))
    profile = [dict(a=shift, mse=mse[i].mean(), scaled_mse=scaled[i],
                    **dict(zip(TERMS, mse[i])))
               for i, shift in enumerate(GRID)]
    if reports is not None:
        fit["probability_a"] = float(GRID[best(p_mse)])
        for row, loss in zip(profile, p_mse):
            row["probability_mse_pp"] = loss
    return fit, profile


def scores(actual, predicted, names):
    mse = ((actual-predicted)**2).mean(axis=0)
    return dict(joint=float(np.sqrt(mse.mean())), **dict(zip(names, np.sqrt(mse).tolist())))


def count_sign(x):
    return dict(n=len(x), mean=float(x.mean()), increase=int((x > 1e-8).sum()),
                decrease=int((x < -1e-8).sum()), unchanged=int((abs(x) <= 1e-8).sum()))


def active(data):
    _, x, m, p = data
    idx = x[:, 2] != 0
    return x[idx], m[idx], p[idx]


def controls(data):
    _, cases, moments, reports = data
    silent = cases[:, 2] == 0
    x, m, p = active(data)
    w, mu, vote = x.T
    neutral = w == 0
    uninformative = mu == 0
    priors = forward(cases, np.zeros((len(cases), 4)))
    return dict(
        no_report_n=int(silent.sum()),
        no_report_moment_max_abs_change=float(abs(moments[silent]-priors[silent]).max()),
        no_report_probability_max_abs_change_pp=float(
            abs(reports[silent]-probabilities(priors[silent]).round(5)).max()),
        skill_change_at_neutral_agreement=count_sign((m[:, 2]+mu)[neutral]),
        reliability_change_at_neutral_agreement_pp=count_sign(
            (p[:, 1]-(100*ndtr(-mu/SQRT2)).round(5))[neutral]),
        signed_level_change_at_zero_skill=count_sign((vote*(m[:, 0]-w))[uninformative]),
        toward_vote_at_zero_skill_pp=count_sign(
            (vote*(p[:, 0]-(100*ndtr(w/SQRT2)).round(5)))[uninformative]),
        level_variance_change=count_sign(m[:, 1]**2-1),
        skill_variance_change=count_sign(m[:, 3]**2-1),
        level_variance_change_at_zero_skill=count_sign((m[:, 1]**2-1)[uninformative]),
        skill_variance_change_at_neutral_agreement=count_sign((m[:, 3]**2-1)[neutral]))


def field_rows(data, split):
    ids, cases, moments, reports = data
    result = []
    for key, case, m, p in zip(ids, cases, moments, reports, strict=True):
        w, mu, vote = case
        r = dict(split=split, **key, w=w, mu=mu, vote=int(vote), h=vote*w/SQRT2 if vote else "",
                 k=mu/SQRT2, level=m[0], level_sd=m[1], skill=m[2], skill_sd=m[3],
                 yes_percent=p[0], reliability_percent=p[1])
        f = invert(case[None], m[None])[0] if vote else [""]*4
        result.append({**r, **dict(zip(TERMS, f))})
    return result


def surfaces(cases, observed, null, fitted):
    w, mu, vote = cases.T
    values = {"observed": observed, "original": null, "shifted": fitted}
    rows = []
    for signed_level in W:
        for distrust in MU:
            subset = (vote*w == signed_level) & (mu == distrust)
            row = dict(h=signed_level/SQRT2, k=distrust/SQRT2, n=int(subset.sum()))
            for label, data in values.items():
                for key, v in zip(TERMS, data[subset].T):
                    row[label+"_"+key] = float(v.mean())
            for key, v in zip(TERMS, observed.T):
                row["mirror_gap_"+key] = float(v[subset & (vote > 0)].mean() -
                                                v[subset & (vote < 0)].mean())
            rows.append(row)
    return rows


def predict(cases, fit):
    null, shift, scaled = theoretical(
        cases, [0, fit["a"], fit["scaled_a"]])
    single = theoretical(cases, [fit["individual_shifts"][name] for name in TERMS])
    return dict(no_change=np.zeros_like(null), original=null, shifted=shift,
                       scaled_original=null*fit["gains_zero"], scaled_shifted=scaled*fit["gains_shift"],
                       separate_shifts=np.diagonal(single, axis1=0, axis2=2))


def analyze_single(root, out):
    d = read(root)
    rows = []
    for key, packet in d["packets"].items():
        prior = packet["rows"][0]
        m = parse((root/"replies"/(key+".json")).read_text(), packet)[0]
        rows.append(dict(packet=key, **prior, level=m[0], level_sd=m[1],
                         skill=m[2], skill_sd=m[3],
                         signed_level_change=prior["vote"]*(m[0]-prior["w"]),
                         level_variance_change=m[1]**2-1))
    result = dict(source=d["source"])
    for label, present in [("report", True), ("no_report", False)]:
        block = [r for r in rows if bool(r["vote"]) == present]
        result[label] = dict(
            absolute_level_change=count_sign(np.array([abs(r["level"]-r["w"]) for r in block])),
            level_variance_change=count_sign(np.array([r["level_variance_change"] for r in block])))
        if present:
            result[label]["signed_level_change"] = count_sign(
                np.array([r["signed_level_change"] for r in block]))
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out/"responses.csv", rows)
    (out/"summary.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    return result


def analyze(root, out):
    config = read(root)
    if config.get("extension"):
        raise ValueError("Use python3 -m consensus.replication to combine both single-case runs")
    if config.get("single"):
        return analyze_single(root, out)
    train = load_pairs(root, "train")
    fit, profile = training(*active(train))
    test = load_pairs(root, "test")
    cases, moments, p = active(test)
    obs = invert(cases, moments)
    predictions = predict(cases, fit)
    null, shift = predictions["original"], predictions["shifted"]
    probability_fit = theoretical(cases, fit["probability_a"])[0]
    p_pred = {key: probabilities(forward(cases, vals)) for key, vals in
              [("no_change", predictions["no_change"]), ("original", null),
               ("transfer", shift), ("probability_fit", probability_fit)]}
    p_pred["elicited_moments"] = probabilities(moments)
    summary = dict(source=read(root)["source"], test_active_per_task=len(cases),
                   fit=fit, test_response_rmse={key: scores(obs, vals, TERMS)
                                               for key, vals in predictions.items()},
                   test_probability_rmse_pp={key: scores(p, vals, PROBS)
                                             for key, vals in p_pred.items()},
                   train_controls=controls(train), test_controls=controls(test))
    cells = surfaces(cases, obs, null, shift)
    diagnostics = {}
    for i, term in enumerate(TERMS):
        y = np.array([r["observed_"+term] for r in cells])
        x = np.array([r["original_"+term] for r in cells])
        corr = float(np.corrcoef(x, y)[0, 1]) if y.std() > 1e-12 else None
        diagnostics[term] = dict(correlation_of_cell_means=corr,
                                 mean_absolute_mirror_gap=float(np.mean(
                                     [abs(r["mirror_gap_"+term]) for r in cells])),
                                 observed=count_sign(obs[:, i]), original=count_sign(null[:, i]))
    summary["shape"] = diagnostics
    # Post-hoc check of how much any single held-out context drives error.
    packets = np.array([key["packet"] for key, row in zip(test[0], test[1]) if row[2]])
    sensitivity = []
    for packet in np.unique(packets):
        keep = packets != packet
        sensitivity.append(dict(omitted_packet=packet, n=int(keep.sum()), **{
            label: scores(obs[keep], values[keep], TERMS)["joint"]
            for label, values in predictions.items()}))
    summary["omit_one_test_packet"] = sensitivity
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out/"responses.csv", field_rows(train, "train")+field_rows(test, "test"))
    write_csv(out/"surfaces.csv", cells)
    write_csv(out/"profile.csv", profile)
    (out/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    results = analyze(args.root, args.out or args.root/"results")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
