"""Joint posterior of agreement, population parameters and directed initial distrust."""
import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from scipy.special import logsumexp, ndtri

from .initial_trust import panels, roll

CONDITIONS = ("unprompted", "main", "equal", "paired", "adjusted")
ROOT = Path(__file__).resolve().parents[1]


def cohort(name):
    path = ROOT / ("initial_trust/groups" if name == "unprompted" else "neutral/"+name)
    return panels(path)


def records(data):
    """Index each listener's two peers by first contact, retaining all nine rounds."""
    pre, shown, speaker = (data[key] for key in ("pre", "shown", "speaker"))
    n = len(pre)
    if (pre.shape != (n, 9, 3) or not np.all(shown[:, :3].sum(1) == 2)
            or not shown[:, 3:].all()):
        raise ValueError("Expected two first contacts and six follow-ups per listener")
    peers = speaker[:, :3].transpose(0, 2, 1)[shown[:, :3].transpose(0, 2, 1)].reshape(n, 3, 2)
    if (np.any(np.sort(peers, axis=-1) != np.array([[1, 2], [0, 2], [0, 1]]))
            or np.any(speaker == np.arange(3)) or not np.isin(speaker, (0, 1, 2)).all()):
        raise ValueError("Expected two distinct non-self peers")
    index = np.where(shown, speaker == peers[:, None, :, 1], -1)
    z = ndtri(np.clip(pre, 1e-6, 1-1e-6))
    design = np.stack([z, data["vote"], 100*data["post"], index], axis=-1)
    if not np.isfinite(design).all():
        raise ValueError("Invalid observations")
    return np.ascontiguousarray(design.transpose(0, 2, 1, 3)), peers


@dataclass(frozen=True)
class Grid:
    """Equal spacing in a, location, half-width and log residual scale."""
    step: float = .05
    da: float = .05
    ns: int = 61
    bound: float = 2.4

    @cached_property
    def axes(self):
        b, w, a = [round(self.bound/self.step), round(self.bound/self.step), round(2.5/self.da)]
        if min(b, w, a, self.ns-1) < 1:
            raise ValueError("Need multiple quadrature nodes")
        return (np.arange(-a, a+1)*self.da, np.geomspace(1., 14., self.ns),
                np.arange(-b, b+1)*self.step, np.arange(w+1)*self.step)

    @cached_property
    def axis(self):
        _, _, b, w = self.axes
        m = len(b)//2+len(w)-1
        return np.arange(-m, m+1)*self.step

    @property
    def shape(self):
        return tuple(map(len, self.axes))

    def prior(self, shift="signed", center=None, width=None, scale=1., spread=1.):
        """Normalized quadrature weights. Conditioning on a point removes its prior."""
        if shift not in ("zero", "signed", "positive"):
            raise ValueError(shift)
        logp = 0.
        for j, (x, fixed) in enumerate(zip(self.axes, (0. if shift=="zero" else None,
                                                     None, center, width))):
            f = np.ones(len(x))
            f[[0, -1]] = .5
            if j == 0:
                f *= np.exp(-.5*(x/scale)**2)
                if shift == "positive":
                    f[x < 0] = 0.
                    f[x == 0] = .5
            if j in (2, 3):
                f *= np.exp(-.5*(x/spread)**2)
            if fixed is not None:
                f = np.isclose(x, fixed).astype(float)
                if f.sum() != 1:
                    raise ValueError("Constraint outside grid")
            with np.errstate(divide="ignore"):
                logp = logp + np.log(f/f.sum()).reshape((1,)*j+(-1,)+(1,)*(3-j))
        return logp


class Kernel:
    def __init__(self):
        with TemporaryDirectory() as tmp:
            target = Path(tmp)/"joint.so"
            subprocess.run(["c++", "-std=c++17", "-O3", "-shared", "-fPIC",
                            str(Path(__file__).with_suffix(".cpp")), "-o", str(target)], check=True)
            self.lib = ct.CDLL(str(target))
        array = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
        self.lib.residuals.argtypes = [ct.c_int]*2+[ct.c_double]*3+[array]*3
        self.lib.residuals.restype = ct.c_int
        self.lib.evidence.argtypes = [ct.c_int]*6+[array]*3
        self.lib.evidence.restype = None
        ints = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
        self.lib.sample_pairs.argtypes = [ct.c_int]*4+[array, ints, array, array, ints]
        self.lib.sample_pairs.restype = ct.c_int

    def residuals(self, design, axis, a, learn=1., opinion_gain=1.):
        if (design.shape[1:] != (3, 9, 4) or axis.ndim != 1
                or not np.isin(design[..., 3], (-1,0,1)).all()):
            raise ValueError("Design or axis mismatch")
        m = len(axis)
        out = np.empty((len(design), 3, m, m, 8))
        rc = self.lib.residuals(3*len(design), m, a, learn, opinion_gain, design, axis, out)
        if rc:
            raise ArithmeticError(f"Invalid path, code {rc}")
        return out

    def evaluate(self, errors, grid, robust=False):
        n = len(errors)
        _, ns, nb, nw = grid.shape
        m = len(grid.axis)
        if errors.shape != (n, 3, m, m, 8):
            raise ValueError("Wrong residual dimensions")
        out = np.empty((n+1, ns, nb, nw))
        sigma = grid.axes[1]
        self.lib.evidence(n, m, nb, nw, ns, int(robust), errors, sigma, out)
        log_norm = np.log((.375 if robust else 1/np.sqrt(2*np.pi))/sigma)
        out[0] += (24*n)*log_norm[:, None, None]
        out[1:] -= 18*log_norm[:, None, None]
        return out


class Fit:
    """Full evidence and differences for the 12 exact leave-group-out refits."""
    def __init__(self, kernel, data, grid=Grid(), robust=False, learn=1., workers=3,
                 folds=True, opinion_gain=1.):
        self.design, self.peers = records(data)
        self.data, self.grid, self.kernel = data, grid, kernel
        self.robust, self.learn = robust, learn
        self.opinion_gain = opinion_gain
        self.full = np.empty(grid.shape)
        self.diff = np.empty((len(self.design), *grid.shape), np.float32) if folds else None

        def run(j):
            r = kernel.residuals(self.design, grid.axis, grid.axes[0][j], learn, opinion_gain)
            e = kernel.evaluate(r, grid, robust)
            self.full[j] = e[0]
            if folds:
                self.diff[:, j] = e[1:]

        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(run, range(len(grid.axes[0]))))

    def posterior(self, group=None, **model):
        logp = self.full+self.grid.prior(**model)
        if group is not None:
            logp += self.diff[group]
        z = logsumexp(logp)
        return np.exp(logp-z), float(z)


def quantiles(x, weights, ps=(.025, .05, .5, .95, .975)):
    """Quantiles by linear interpolation within the quadrature cells."""
    take = weights > 0
    y, p = x[take], weights[take]
    return np.interp(ps, (np.cumsum(p)-.5*p)/p.sum(), y)


def summarize(grid, prob):
    """Use half of a boundary node when integrating up to an interior cutoff."""
    def mass(x, p, radius):
        mask = np.abs(x)
        return float(p[mask < radius-1e-9].sum()+.5*p[np.isclose(mask, radius)].sum())

    result = {}
    marginals = []
    for j, (key, x) in enumerate(zip(("a", "sigma", "center", "width"), grid.axes)):
        p = prob.sum(axis=tuple(i for i in range(4) if i != j))
        marginals.append(p)
        mean = p@x
        sd = np.sqrt(p@(x-mean)**2)
        result[key] = dict(mean=mean, sd=sd, quantiles=quantiles(x, p).tolist(),
                           boundary=float(p[0]+p[-1]))
    a, _, b, w = grid.axes
    pa, _, pb, pw = marginals
    result["p_positive"] = float(pa[a>0].sum()+.5*pa[a==0].sum())
    result["p_center_near_zero"] = mass(b, pb, .10)
    result["p_width_near_one"] = mass(w-1, pw, .10)
    result["p_width_below_point2"] = mass(w, pw, .20)
    result["p_center_and_width"] = float((np.where(abs(b)<.1-1e-9, 1., .5*np.isclose(abs(b),.1))
        @prob.sum(axis=(0,1)))@np.where(abs(w-1)<.1-1e-9, 1., .5*np.isclose(abs(w-1),.1)))
    cov = a@prob.sum(axis=(1,3))@b-result["a"]["mean"]*result["center"]["mean"]
    denom = result["a"]["sd"]*result["center"]["sd"]
    result["correlation"] = float(cov/denom) if denom>1e-12 else None
    return result


def select_nodes(prob, n, rng):
    """Stratified draws sorted in grid order, for reusing paths at common shifts."""
    flat = prob.ravel()
    support = np.flatnonzero(flat > flat.max()*1e-18)
    if not len(support):
        raise ValueError("Empty posterior")
    cdf = np.cumsum(flat[support])
    idx = support[np.searchsorted(cdf, (rng.random(n)+np.arange(n))*(cdf[-1]/n))]
    return np.ascontiguousarray(np.column_stack(np.unravel_index(idx, prob.shape)), dtype=np.int32)


def draw_pairs(fit, nodes, rng):
    """Draw both latent initial values jointly for every receiver."""
    grid = fit.grid
    axis = grid.axis
    a, sigma, b, _ = grid.axes
    if (nodes.ndim != 2 or nodes.shape[1] != 4 or
            not np.issubdtype(nodes.dtype, np.integer) or
            (nodes < 0).any() or (nodes >= grid.shape).any()):
        raise ValueError("Invalid posterior grid indices")
    if not np.all(np.diff(nodes[:, 0]) >= 0):
        raise ValueError("Sort by shift first")
    params = np.array(nodes, dtype=np.int32, order="C", copy=True)
    params[:, 2] -= len(b)//2
    u = rng.random((len(nodes), len(fit.design), 3))
    idx = np.empty((*u.shape, 2), dtype=np.int32)
    for j in np.unique(nodes[:, 0]):
        sub = slice(*np.searchsorted(nodes[:, 0], [j, j+1]))
        err = fit.kernel.residuals(fit.design, axis, a[j], fit.learn, fit.opinion_gain)
        rc = fit.kernel.lib.sample_pairs(3*len(fit.design), len(axis), len(params[sub]),
                                         fit.robust, err, params[sub], sigma, u[sub], idx[sub])
        if rc:
            raise ArithmeticError(f"Sampling failed, code {rc}")
    return axis[idx]


def matrices(ordered, peers):
    """Convert peers in first-contact order into [draw, group, listener, speaker]."""
    matrix = np.zeros((*ordered.shape[:-1], 3))
    np.put_along_axis(matrix, peers[None], ordered, axis=-1)
    return matrix


def forecast_draws(fit, group, nodes, rng, *, autonomous=False):
    """Integrate over held-out initial edges conditional only on their first responses."""
    from .model import responses
    a, sigma, b, w = [axis[ix] for axis, ix in zip(fit.grid.axes, nodes.T)]
    rec = fit.design[group, :, :3]
    z, vote, y, _ = rec[rec[:, :, 3]>=0].T
    h = (z*vote)[None, :, None] + a[:, None, None]
    # Only the first report of each source enters its latent calibration.
    axis = fit.grid.axis
    ix = np.abs(np.arange(len(axis))[None]-len(axis)//2 -
                (nodes[:, 2:3]-len(fit.grid.axes[2])//2))
    d = nodes[:, 3:4]
    support = np.nonzero(np.any(ix<=d, axis=0))[0]
    x = axis[support]
    fw, _, fc, _ = responses(h, x[None, None]/np.sqrt(2))
    from scipy.special import ndtr
    gain = fit.opinion_gain
    pred = 100*ndtr((z[None, :, None]+gain*vote[None, :, None]*fw/2)/np.sqrt(1+gain*fc/4))
    scaled = (pred-y[None, :, None])/sigma[:, None, None]
    ll = -2.5*np.log1p(.25*scaled**2) if fit.robust else -.5*scaled**2
    ix = ix[:, support]
    ll = np.where((ix<=d)[:, None], ll, -np.inf)
    weights = np.exp(ll-ll.max(-1, keepdims=True))*np.where(ix==d, .5, 1.)[:, None]
    cum = np.cumsum(weights, axis=-1)
    thresholds = rng.random((*cum.shape[:2], 1))*cum[..., -1:]
    selected = np.sum(cum<=thresholds, axis=-1).clip(max=len(x)-1)
    initial = matrices(x[selected].reshape(-1, 1, 3, 2), fit.peers[group:group+1])
    data = {key: v[group:group+1] for key, v in fit.data.items()}
    if autonomous:
        # Condition on three calibration rounds, then generate all votes internally.
        return roll(data, 0., a=a, learn=fit.learn, noise=initial, opinion_gain=gain,
                    autonomous=True, warmup=3)[:, 0, -1]
    return roll(data, 0., a=a, learn=fit.learn, noise=initial, opinion_gain=gain)[:, 0, 3:]
