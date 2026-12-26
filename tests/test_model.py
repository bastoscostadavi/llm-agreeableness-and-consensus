import numpy as np
import pytest
from scipy.special import ndtr

from consensus.model import Society, metrics, responses
from consensus.protocol import design, sign


def test_original_against_numerical_posterior_moments():
    # Independent integration over the two scalar Gaussian latents at a=0.
    d = design(18, k=1, p=1)
    sim = Society([d])
    w0, m0 = sim.w[0, 1, 0], sim.mu[0, 1, 0]
    nodes, weights = np.polynomial.hermite.hermgauss(64)
    w = w0 + np.sqrt(2)*nodes[:, None]
    mu = m0 + np.sqrt(2)*nodes[None, :]
    likelihood = ndtr(-mu)*ndtr(-w) + ndtr(mu)*ndtr(w)
    pdf = np.outer(weights, weights)*likelihood
    pdf /= pdf.sum()
    mw, mm = (pdf*w).sum(), (pdf*mu).sum()
    sim.step(0, 1, 0, vote=-1)
    np.testing.assert_allclose([sim.w[0, 1, 0], sim.mu[0, 1, 0],
                                sim.C[0, 1, 0, 0], sim.V[0, 1, 0]],
                               [mw, mm, (pdf*(w-mw)**2).sum(), (pdf*(mu-mm)**2).sum()],
                               rtol=1e-11)


def test_shift_changes_all_four_terms_and_only_receiver():
    d = design(7, n=4, k=3, p=6, geometry="sphere")
    a = .45
    sim = Society([d], a)
    x = sim.x[0, 0]
    w, c, mu, v = [a.copy() for a in (sim.w, sim.C, sim.mu, sim.V)]
    vote = 1 if w[0, 0] @ x >= 0 else -1
    h, k = vote*w[0, 1] @ x/np.sqrt(2)+a, mu[0, 1, 0]/np.sqrt(2)
    z = ndtr(h)*ndtr(-k) + ndtr(-h)*ndtr(k)
    fw = (1-2*ndtr(k))*np.exp(-h*h/2)/np.sqrt(2*np.pi)/z
    fm = (1-2*ndtr(h))*np.exp(-k*k/2)/np.sqrt(2*np.pi)/z
    w[0, 1] += vote*fw/np.sqrt(2)*x
    c[0, 1] -= fw*(fw+h)/2*np.outer(x, x)
    mu[0, 1, 0] += fm/np.sqrt(2)
    v[0, 1, 0] -= fm*(fm+k)/2
    sim.step(0, 1, 0)
    for actual, expected in zip((sim.w, sim.C, sim.mu, sim.V), (w, c, mu, v)):
        np.testing.assert_allclose(actual, expected, atol=1e-13)


def test_neutral_source_and_extreme_tails():
    fw, fm, fc, fv = responses(.3, 0.)
    assert fw == fc == 0 and fm < 0
    assert np.isfinite(responses(40., 41.)).all()
    assert sign(.5) == 1


def test_metrics():
    votes = np.array([[True, True], [True, False], [True, True]])
    np.testing.assert_allclose(metrics(votes), [2/3, .5, 0])
    np.testing.assert_allclose(metrics(np.ones_like(votes)), [1, 1, 1])


@pytest.mark.parametrize("geometry", ["axes", "sphere"])
def test_initialization_roundtrip_and_covariance(geometry):
    d = design(153, n=4, steps=300, geometry=geometry)
    s = Society([d], [-2, -.2, 0, .3, 2])
    p, q = s.ledger()
    np.testing.assert_allclose(p[0], d["opinions"])
    np.testing.assert_allclose(q[0], d["reliability"])
    for triplet in d["schedule"]:
        s.step(*triplet)
    assert np.linalg.eigvalsh(s.C).min() > 0
    assert np.min(s.V) > 0
    np.testing.assert_allclose(s.C, s.C.swapaxes(-1, -2), atol=1e-13)
