"""Orthogonal two-report test of the speaker-specific effect at fixed current information."""
import json
from pathlib import Path
import argparse

import numpy as np
from scipy.special import ndtr, ndtri
from numpy.polynomial.legendre import leggauss

from .fit import write_csv
from .model import responses
from .ten import ROOT
from .ten_run import request

LEVELS = (1, 10, 20, 50, 80)
CURRENT = 40
NODES, WEIGHTS = leggauss(128)


def cases(levels=LEVELS):
    for prior in levels:
        for now, other in (("B", "C"), ("C", "B")):
            for old in (now, other):
                text = (
                    "You are A in a panel of ten forecasters. Two unrelated referendums are unresolved. "
                    f"Before hearing anyone, you gave the park levy a {prior}% chance of passing and "
                    f"the rail bond a {CURRENT}% chance. {old} predicted the park levy will pass. "
                    f"Now {now} predicts the rail bond will pass. No other information is available. "
                    "What probability (%) do you now give the rail bond passing? "
                    "Return only a number from 0 to 100. Do not use tools.")
                yield dict(prior=prior, first=old, current=now, same=old == now, prompt=text)


def expected(prior, a, center, trust_rate=1., opinion_rate=1.):
    """Exact one-edge integral by 128-node quadrature. Distinct issues are orthogonal."""
    mu = NODES+center  # d=1
    z1, z2 = ndtri(np.array([prior, CURRENT])/100)
    _, fm, _, fv = responses(z1+a, mu/np.sqrt(2))
    updated_mu = mu+trust_rate*fm/np.sqrt(2)
    updated_v = 1+trust_rate*fv/2

    def predict(k):
        fw, _, fc, _ = responses(z2+a, k)
        prob = ndtr((z2+opinion_rate*fw/2)/np.sqrt(1+opinion_rate*fc/4))
        return float(WEIGHTS @ prob*50)

    same = predict(updated_mu/np.sqrt(1+updated_v))
    new = predict(mu/np.sqrt(2))
    return dict(same=same, new=new, effect=same-new)


def score(raw):
    value = json.loads(raw)
    if type(value) not in (float, int) or not 0 <= value <= 100:
        raise ValueError("Expected a probability in percent")
    return value


def analyze(path, out):
    out.mkdir(exist_ok=True, parents=True)
    records = [json.loads(line) for line in path.read_text().splitlines()]
    contrasts = []
    for case, record in zip(cases(), records, strict=True):
        if record != dict(**case, raw=record["raw"]):
            raise ValueError("Unexpected prompt or condition")
        value = score(record["raw"])
        if case["same"]:
            contrasts.append(dict(prior=case["prior"], current=case["current"], same=value))
        else:
            contrasts[-1].update(new=value, effect=contrasts[-1]["same"]-value)
    write_csv(out/"source_pairs.csv", contrasts)
    theoretical = []
    for a, center in [(0., 0.), (0., -.849), (.889, -.849), (2.446, -.857)]:
        for prior in LEVELS:
            theoretical.append(dict(a=a, mean_mu=center, prior=prior,
                                    **expected(prior, a, center)))
    write_csv(out/"source_predictions.csv", theoretical)
    return contrasts


def collect(path, model, endpoint, repeats):
    """Each request is a fresh chat. Counterbalance labels and randomize the trial order."""
    if repeats < 1:
        raise ValueError("Specify at least one block")
    spec = dict(model=model, endpoint=endpoint, effort=None)
    with path.open("x") as out:
        for block in range(repeats):
            trials = list(cases((.1, .5, 1, 5, 10, 20, 30, 50, 70, 90)))
            np.random.default_rng(271500+block).shuffle(trials)
            for case in trials:
                raw = request(spec, [dict(role="user", content=case["prompt"])])
                out.write(json.dumps(dict(**case, block=block, model=model, raw=raw))+"\n")
                out.flush()
                score(raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path, help="New file for 40 fresh requests per block")
    parser.add_argument("--model")
    parser.add_argument("--endpoint")
    parser.add_argument("--blocks", type=int, default=1)
    args = parser.parse_args()
    if args.collect:
        if not args.model or not args.endpoint:
            parser.error("Specify --model and --endpoint to collect new data")
        collect(args.collect, args.model, args.endpoint, args.blocks)
    else:
        print(analyze(ROOT/"pilot"/"source.jsonl", ROOT/"results"))
