"""Compare the batched response experiment with the independent single-case follow-up."""
import argparse
import json
from pathlib import Path

import numpy as np

from .fit import write_csv
from .probes import read, parse, W, MU
from .response import (analyze, predict, scores, training, invert, surfaces, TERMS,
                       count_sign, SQRT2, theoretical, GRID, ZERO)


def independent_cases(control_root, extension_root):
    ids, x, m = [], [], []
    for root, flag in [(control_root, "single"), (extension_root, "extension")]:
        d = read(root)
        if not d.get(flag):
            raise ValueError(f"Expected {flag} survey in {root}")
        for key, packet in d["packets"].items():
            row = packet["rows"][0]
            if not row["vote"]:
                continue
            ids.append(key)
            x.append([row["w"], row["mu"], row["vote"]])
            m.append(parse((root/"replies"/f"{key}.json").read_text(), packet)[0])
    return ids, np.array(x), np.array(m)


def split_mask(x):
    rng = np.random.default_rng(8344)
    direction = {(w, mu): rng.choice([-1, 1]) for w in W for mu in MU}
    return np.array([direction[w*s, mu] == s for w, mu, s in x])


def split_sensitivity(x, observed, draws=2000):
    """Vary which member of each ± pair is used to fit a, without collecting new data."""
    choices = np.random.default_rng(8345).choice([-1, 1], size=(draws, len(W)*len(MU)))
    columns = {(w, mu): i for i, (w, mu) in
               enumerate((w, mu) for w in W for mu in MU)}
    indices = [columns[w*vote, mu] for w, mu, vote in x]
    train = (choices[:, indices] == x[:, 2]).astype(float)
    if not np.all(train.sum(axis=1) == 25):
        raise ValueError("Each cell must have one vote of each sign")
    losses = ((theoretical(x, GRID)-observed)**2).mean(axis=-1)
    train_mse = (train @ losses.T)/25
    test_mse = ((1-train) @ losses.T)/25
    selected = np.argmin(train_mse, axis=1)
    delta = np.sqrt(test_mse[:, ZERO])-np.sqrt(test_mse[np.arange(draws), selected])
    return dict(draws=draws, shift_quantiles=np.quantile(GRID[selected], [.05, .5, .95]).tolist(),
                improvement_quantiles=np.quantile(delta, [.05, .5, .95]).tolist(),
                fraction_improved=float((delta > 1e-12).mean()))


def replication(root, out):
    batched = analyze(root/"luna", out/"luna")
    controls = analyze(root/"single", out/"single")
    if not read(root/"solo").get("source") == controls["source"] == batched["source"]:
        raise ValueError("Inconsistent sources across surveys")
    ids, x, m = independent_cases(root/"single", root/"solo")
    mask = split_mask(x)
    obs = invert(x, m)
    fit, profile = training(x[mask], m[mask])
    transfer = predict(x, batched["fit"])
    heldout = predict(x[~mask], fit)
    cells = surfaces(x, obs, transfer["original"], transfer["shifted"])
    result = dict(source=controls["source"], transfer_n=len(x), refit_test_n=int((~mask).sum()),
                  transfer_rmse={label: scores(obs, pred, TERMS) for label, pred in transfer.items()},
                  fit=fit, test_rmse={label: scores(obs[~mask], pred, TERMS)
                                      for label, pred in heldout.items()},
                  skill_change_at_neutral_agreement=count_sign((m[:, 2]+x[:, 1])[x[:, 0] == 0]))
    shape = {}
    for i, term in enumerate(TERMS):
        y = np.array([r["observed_"+term] for r in cells])
        z = np.array([r["original_"+term] for r in cells])
        shape[term] = dict(
            correlation_of_cell_means=float(np.corrcoef(y, z)[0, 1]) if y.std() > 1e-12 else None,
            observed=count_sign(obs[:, i]),
            mean_absolute_mirror_gap=float(np.mean([abs(r["mirror_gap_"+term]) for r in cells])))
    result["shape"] = shape
    result["split_sensitivity"] = split_sensitivity(x, obs)
    rows = []
    for i, (w, mu, vote) in enumerate(x):
        rows.append(dict(packet=ids[i], split="train" if mask[i] else "test",
                         w=w, mu=mu, vote=int(vote), h=vote*w/SQRT2, k=mu/SQRT2,
                         level=m[i, 0], level_sd=m[i, 1], skill=m[i, 2], skill_sd=m[i, 3],
                         **dict(zip(TERMS, obs[i]))))
    folder = out/"solo"
    folder.mkdir(parents=True, exist_ok=True)
    write_csv(folder/"responses.csv", rows)
    write_csv(folder/"surfaces.csv", cells)
    write_csv(folder/"profile.csv", profile)
    (folder/"summary.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    return result


def plot(out):
    import csv
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    def load_table(name):
        with (out/name/"surfaces.csv").open() as f:
            return list(csv.DictReader(f))

    batch, single = load_table("luna"), load_table("solo")
    ink = "#19344b"
    cmap = LinearSegmentedColormap.from_list("signed", ["#215796", "#f9f9f7", "#aa3c14"])
    plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": ink, "ytick.color": ink})
    fig, axes = plt.subplots(3, 4, figsize=(14, 10.5))
    fig.subplots_adjust(left=.155, right=.992, top=.84, bottom=.145, hspace=.16, wspace=.08)
    fig.text(.035, .946, "How Luna revises an opinion and its trust in the speaker",
             size=19, weight="bold")
    fig.text(.035, .905, "Each cell averages the YES and NO versions of one case. "
             "Blue indicates a negative response and orange a positive one.", size=11)
    columns = [r"Opinion mean  $F_w$", r"Distrust mean  $F_\mu$",
               r"Opinion variance  $F_C$", r"Distrust variance  $F_V$"]
    labels = ["Theory\n$a = 0$", "Luna\n10 per context", "Luna\n1 per context"]
    for i, (data, prefix) in enumerate([(batch, "original"), (batch, "observed"),
                                        (single, "observed")]):
        for j, field in enumerate(TERMS):
            ax = axes[i, j]
            vals = np.array([float(r[prefix+"_"+field]) for r in data]).reshape(5, 5).T
            im = ax.imshow(vals, vmin=-.6, vmax=.6, cmap=cmap, origin="lower", aspect="auto")
            for (y, x), v in np.ndenumerate(vals):
                label = f"{v:.2f}" if abs(v) >= .005 else "0"
                ax.text(x, y, label, ha="center", va="center", size=9,
                        color="white" if abs(v) >= .38 else ink)
            ax.set_xticks(range(5), [f"{x/SQRT2:.2f}" for x in W])
            ax.set_yticks(range(5), [f"{x/SQRT2:.2f}" for x in MU])
            ax.tick_params(length=0, labelbottom=i == 2, labelleft=j == 0, labelsize=9)
            ax.set_xticks(np.arange(-.5, 5, 1), minor=True)
            ax.set_yticks(np.arange(-.5, 5, 1), minor=True)
            ax.tick_params(which="minor", length=0)
            ax.grid(which="minor", color="#dce3e6", lw=.65)
            for spine in ax.spines.values():
                spine.set_visible(False)
            if i == 0:
                ax.set_title(columns[j], fontsize=12, weight="bold", pad=11)
            if j == 0:
                ax.text(-.19, .5, labels[i], transform=ax.transAxes, va="center", ha="right",
                        fontsize=11, weight="bold", linespacing=1.5)
    fig.text(.155, .074, r"Horizontal  $h_w$   disagreement → agreement", size=11)
    fig.text(.155, .037, r"Vertical  $h_\mu$   trust → distrust", size=11)
    fig.colorbar(im, cax=fig.add_axes([.575, .077, .365, .014]), orientation="horizontal",
                 ticks=[-.6, -.3, 0, .3, .6], extend="both")
    fig.text(.757, .025, "Response units. Color saturates at ±0.60.", ha="center", size=9)
    fig.savefig(out/"surfaces.png", dpi=145)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("probes"))
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    out = args.out or args.root/"results"
    result = replication(args.root, out)
    plot(out)
    print(f"Single-case training shift: {result['fit']['a']:+.2f}")
    for name, vals in result["test_rmse"].items():
        print(f"{name:20s} held-out RMSE {vals['joint']:.5f}")


if __name__ == "__main__":
    main()
