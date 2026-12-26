"""Infer directed distrust from early opinions, then forecast later opinions."""
from itertools import product

import numpy as np
from scipy.special import ndtr, ndtri

from .model import responses
from .opinions import load, vote

SHIFTS = np.arange(-40, 41)/20
RATES = (0., .1, .25, .5, .75, 1.)
PREFIX = 4


def dataset(root):
    """Organize encounters by receiver, then high/low prior alignment, then time."""
    rows, ids, sources = [], set(), set()
    for path in sorted(root.glob("r[0-9]*")):
        d, replies, _ = load(path, complete=True)
        if d["seed"] in ids or d["split"] not in ("train", "test"):
            raise ValueError("Duplicate listener seed or invalid split")
        ids.add(d["seed"])
        sources.add((d["source"], d.get("condition", "preference")))
        peers = {"J": [], "K": []}
        for t, (item, pre, post) in enumerate(zip(d["schedule"], replies[0], replies[1:], strict=True)):
            s = vote(item, pre)
            peers[item["speaker"]].append(dict(listener=path.name, split=d["split"],
                speaker=item["speaker"], step=t+1, item=item["item"], pre=pre, post=post,
                vote=s, planned_agree=item["align"], signed_change=s*(post-pre)))
        for peer in sorted(peers.values(), key=lambda x: -sum(i["planned_agree"] for i in x[:PREFIX])):
            count = sum(i["planned_agree"] for i in peer[:PREFIX])
            if len(peer) != 8 or count not in (1, 3) or sum(i["planned_agree"] for i in peer[PREFIX:]) != 2:
                raise ValueError("Invalid alignment schedule")
            for t, row in enumerate(peer):
                row.update(early_alignments=count, encounter=t+1)
            rows.append(peer)
    if len(sources) != 1 or len({seq[0]["split"] for seq in rows}) != 2:
        raise ValueError("Require one source and two listener splits")
    p, s, y = [np.array([[r[key] for r in seq] for seq in rows]) for key in ["pre", "vote", "post"]]
    train = np.array([seq[0]["split"] == "train" for seq in rows[::2]])
    return rows, train, p/100, s, y/100


def candidates(rates=RATES, shifts=SHIFTS):
    """Columns are a, opinion gain, trust gain. Tie priority favors the null and full rates."""
    pars = list(product(shifts, rates, rates))
    pars.sort(key=lambda z: (abs(z[0]), -z[1], -z[2]))
    return np.array(pars, dtype=float)


def distrust_grid(limit=1., step=.05):
    if step <= 0 or limit <= 0 or not np.isclose(limit/step, round(limit/step)):
        raise ValueError("Use a positive multiple of the grid step")
    side = np.arange(1, round(limit/step)+1)*limit/round(limit/step)
    return np.r_[0, np.column_stack([-side, side]).ravel()]


def simulate(p, votes, pars, initial, history=False):
    """Forecast support on distinct orthogonal issues, with no access to post-ratings.

    p and votes are dyad x encounter. initial is candidate x dyad x starting value.
    Each candidate gets its own persistent, directed mean and variance trajectory.
    """
    a, opinion, trust = np.asarray(pars).T[:, :, None, None]
    z = ndtri(np.clip(p, 1e-6, 1-1e-6))
    mu = np.asarray(initial, dtype=float)
    v = np.ones_like(mu)
    preds, states = [], []
    for t in range(p.shape[1]):
        signed = votes[None, :, t, None]
        prior = z[None, :, t, None]
        h = signed*prior+a
        k = mu/np.sqrt(1+v)
        if history:
            states.append(np.stack([mu, v, ndtr(-k)], axis=-1))
        fw, fm, fc, fv = responses(h, k)
        # New orthogonal issue at every encounter: C_xx = 1, gamma_C = sqrt(2).
        post = ndtr((prior+signed*opinion*fw/2)/np.sqrt(1+opinion*fc/4))
        preds.append(np.where(opinion == 0, p[None, :, t, None], post))
        mu, v = mu+trust*v*fm/np.sqrt(1+v), v+trust*v*v*fv/(1+v)
    forecasts = np.stack(preds, axis=-1)
    if not history:
        return forecasts
    states.append(np.stack([mu, v, ndtr(-mu/np.sqrt(1+v))], axis=-1))
    return forecasts, np.stack(states, axis=-2)


def profile(p, votes, early, pars, limit=1., chunk=60, shared=False, step=.05):
    """Fit mu_0 independently on the prefix of each dyad. No later outcomes accepted."""
    if early.shape != (len(p), PREFIX):
        raise ValueError("Supply the four calibration outcomes only")
    grid = distrust_grid(limit, step)
    starts = np.empty((len(pars), len(p)))
    for i in range(0, len(pars), chunk):
        part = pars[i:i+chunk]
        m = np.broadcast_to(grid, (len(part), len(p), len(grid)))
        pred = simulate(p[:, :PREFIX], votes[:, :PREFIX], part, m)
        loss = ((pred-early[None, :, None, :])**2).mean(axis=-1)
        if shared:
            loss = np.repeat(loss.reshape(len(part), -1, 2, len(grid)).mean(axis=2), 2, axis=1)
        starts[i:i+chunk] = grid[loss.argmin(axis=-1)]
    return starts


def listener_errors(pred, y):
    """Forecast MSE per independent listener, averaging over their two peers."""
    loss = (pred[..., PREFIX:]-y[:, PREFIX:])**2
    return loss.reshape(len(pred), -1, 2, y.shape[1]-PREFIX).mean(axis=(2, 3))


def grid_scores(p, votes, y, pars, limit=1., **options):
    starts = profile(p, votes, y[:, :PREFIX], pars, limit, **options)
    pred = simulate(p, votes, pars, starts[..., None])[:, :, 0]
    return listener_errors(pred, y), starts


def families(pars):
    a, opinion, trust = pars.T
    full = (opinion == 1) & (trust == 1)
    return dict(original=full & (a == 0), signed=full, nonnegative=full & (a >= 0),
                static=(opinion == 1) & (trust == 0) & (a == 0),
                scaled_static=(trust == 0) & (a == 0),
                scaled_original=a == 0, scaled_signed=np.ones(len(a), bool),
                scaled_nonnegative=a >= 0)


def select(loss, allowed):
    """For numerical ties keep a=0, then the smallest |a|, with larger gains first."""
    values = np.where(allowed, loss, np.inf)
    return np.argmax(values <= values.min(axis=-1, keepdims=True)+1e-14, axis=-1)


def resample(loss, pars, train, draws=2000):
    """Resample at listener level and repeat the training-only parameter selection."""
    rng = np.random.default_rng(91473)
    def weights(n):
        return rng.multinomial(n, np.full(n, 1/n), size=draws)/n
    tr = weights(int(train.sum())) @ loss[:, train].T
    te = weights(int((~train).sum())) @ loss[:, ~train].T
    idx = np.arange(draws)
    output = {}
    masks = families(pars)
    for prefix in ("", "scaled_"):
        signed = select(tr, masks[prefix+"signed"])
        pos = select(tr, masks[prefix+"nonnegative"])
        null = select(tr, masks[prefix+"original"])
        gain = 100*(np.sqrt(te[idx, null])-np.sqrt(te[idx, pos]))
        output[prefix+"signed_a"] = np.percentile(pars[signed, 0], [2.5, 50, 97.5]).tolist()
        output[prefix+"improvement_pp"] = np.percentile(gain, [2.5, 50, 97.5]).tolist()
        output[prefix+"positive_selection_rate"] = float(np.mean(pars[pos, 0] > 0))
    return output


def controls(p, votes, y, train):
    """No change, shared imitation and early listener-specific imitation or movement."""
    gap = (votes+1)/2-p
    delta = y-p
    t = np.repeat(train, 2)
    common = (gap[t, PREFIX:]*delta[t, PREFIX:]).sum()/max(1e-15, (gap[t, PREFIX:]**2).sum())
    tx = gap[:, :PREFIX].reshape(-1, 2*PREFIX)
    ty = delta[:, :PREFIX].reshape(-1, 2*PREFIX)
    indiv = (tx*ty).sum(axis=1)/np.maximum((tx**2).sum(axis=1), 1e-15)
    movement = (ty*votes[:, :PREFIX].reshape(ty.shape)).mean(axis=1)
    return dict(no_change=p, imitation=p+np.clip(common, 0, 1)*gap,
                personal_imitation=p+np.repeat(indiv.clip(0, 1), 2)[:, None]*gap,
                personal_step=np.clip(p+votes*np.repeat(movement, 2)[:, None], 0, 1))


def rmse(loss):
    return float(100*np.sqrt(np.mean(loss)))


def histories(p, votes, config, starts):
    """Replace only the four-encounter history by the other peer's history."""
    order = np.arange(len(p)) ^ 1
    def swap(x):
        return np.concatenate([x[order, :PREFIX], x[:, PREFIX:]], axis=1)
    return simulate(swap(p), swap(votes), config[None], starts[order][None, :, None])[0, :, 0]
