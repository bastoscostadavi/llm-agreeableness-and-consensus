"""Batched Gaussian opinion and directed distrust updates from opinion_model.md."""
import numpy as np
from scipy.special import erf, log_ndtr, ndtr, ndtri

SQRT2 = np.sqrt(2.0)
LOG_SQRT_2PI = .5 * np.log(2*np.pi)


def responses(h, k):
    """Stable even for a highly surprising message. Both tails use log CDFs."""
    log_z = np.logaddexp(log_ndtr(h) + log_ndtr(-k), log_ndtr(-h) + log_ndtr(k))
    fw = -erf(k/SQRT2) * np.exp(-.5*h*h - LOG_SQRT_2PI - log_z)
    fm = -erf(h/SQRT2) * np.exp(-.5*k*k - LOG_SQRT_2PI - log_z)
    return fw, fm, -fw*(fw+h), -fm*(fm+k)


def metrics(positive):
    """Per society, average over issues, excluding self pairs. Shape (..., N, P)."""
    n = positive.shape[-2]
    count = positive.sum(axis=-2)
    unanimous = (count == 0) | (count == n)
    pair = 1 - 2*count*(n-count)/(n*(n-1))
    return np.stack([pair.mean(-1), unanimous.mean(-1), unanimous.all(-1)], axis=-1)


METRICS = ("pair_agreement", "unanimous_fraction", "full_consensus")


class Society:
    """One batch row per (replicate, parameter) combination. mu[r,e] is distrust."""

    def __init__(self, designs, a=0., b=0.):
        # b is a competing effective trust shift, not part of the proposed model.
        self.a, self.b, _ = np.broadcast_arrays(np.atleast_1d(a), np.atleast_1d(b),
                                                np.empty(len(designs)))
        self.batch = np.arange(len(self.a))
        xs, ws, mus = [], [], []
        for d in designs:
            x = np.array(d["x"])
            z = ndtri(d["opinions"]) * SQRT2
            w = np.linalg.lstsq(x, z.T, rcond=None)[0].T
            if not np.allclose(w @ x.T, z, atol=1e-8):
                raise ValueError("Initial opinion probabilities inconsistent with geometry")
            xs.append(x)
            ws.append(w)
            mus.append(-ndtri(d["reliability"]) * SQRT2)
        size = len(self.batch)
        def expand(values):
            return np.broadcast_to(values, (size, *values[0].shape)).copy()
        self.x = expand(xs)
        self.w = expand(ws)
        self.mu = expand(mus)
        n, k = self.w.shape[1:]
        self.C = np.broadcast_to(np.eye(k), (size, n, k, k)).copy()
        self.V = np.ones_like(self.mu)

    def positive(self):
        return (self.w @ self.x.swapaxes(-1, -2)) >= 0

    def ledger(self):
        proj = self.w @ self.x.swapaxes(-1, -2)
        var = np.einsum("bpi,bnij,bpj->bnp", self.x, self.C, self.x)
        return ndtr(proj / np.sqrt(1+var)), ndtr(-self.mu / np.sqrt(1+self.V))

    def step(self, e, r, issue, vote=None, anchor=None, all_p=None):
        """Update once. Optional (p_yes, reliability) anchors condition on a recorded pre-state.

        Anchoring matches only the focal projection. It is used for one-step scoring
        only, with observed votes. Covariances are filtered from the past.
        """
        j = self.batch
        x = self.x[j, issue]
        c = self.C[j, r]
        v = self.V[j, r, e]
        w = self.w[j, r]
        mu = self.mu[j, r, e]
        u = np.einsum("bij,bj->bi", c, x)
        s = (x*u).sum(-1)
        gc = np.sqrt(1+s)
        gv = np.sqrt(1+v)
        if vote is None:
            if anchor is not None:
                raise ValueError("A conditional update requires an observed vote")
            vote = np.where((self.w[j, e]*x).sum(-1) >= 0, 1, -1)
        projection = (w*x).sum(-1)
        if anchor is not None:
            # Finite fields for reports of exactly 0 or 100 percent.
            p, q = ndtri(np.clip(anchor, 1e-6, 1-1e-6))
            w += (p*gc-projection)[:, None] * x
            projection = p*gc
            mu = -q*gv
        h = vote*projection/gc + self.a
        k = mu/gv - self.b
        fw, fm, fc, fv = responses(h, k)
        # All increments use the same pre-message quantities, including both scales.
        dw = (vote*fw/gc)[:, None]*u
        self.w[j, r] = w + dw
        self.C[j, r] = c + (fc/(1+s))[:, None, None]*u[:, :, None]*u[:, None, :]
        self.mu[j, r, e] = mu + v*fm/gv
        self.V[j, r, e] = v + v**2*fv/(1+v)
        if anchor is not None:
            updated_p = ndtr((projection + vote*fw*s/gc) / np.sqrt(1+s+fc*s*s/(1+s)))
            updated_q = ndtr(-self.mu[j, r, e]/np.sqrt(1+self.V[j, r, e]))
            focal = np.stack([updated_p, updated_q], axis=-1)
            if all_p is None:
                return focal
            # Translate each old report to its own raw projection and apply the
            # same change in w. This does not force inconsistent LLM reports
            # onto the K-dimensional subspace when P > K.
            z = ndtri(np.clip(all_p, 1e-6, 1-1e-6))
            def variances(matrix):
                return np.einsum("bpi,bij,bpj->bp", self.x, matrix, self.x)
            old = z*np.sqrt(1+variances(c))
            delta = np.einsum("bpi,bi->bp", self.x, dw)
            other = ndtr((old+delta)/np.sqrt(1+variances(self.C[j, r])))
            return focal, other
