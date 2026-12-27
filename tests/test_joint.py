import shutil

import numpy as np
import pytest
from scipy.stats import norm, t
from scipy.special import logsumexp

from consensus.joint import (Fit, Grid, Kernel, cohort, records, draw_pairs, matrices,
                             forecast_draws, select_nodes)
from consensus.joint_fit import discrete_masses, evidence_table
from consensus.joint_validation import synthetic
from consensus.initial_trust import roll

pytestmark = pytest.mark.skipif(not shutil.which("c++"), reason="C++17 compiler required")


@pytest.fixture(scope="module")
def kernel():
    return Kernel()


@pytest.fixture()
def data():
    return {k:v[:2].copy() for k,v in cohort("paired").items()}


def test_disallow_self_or_duplicate(data):
    data["speaker"][0,2,0] = 0
    with pytest.raises(ValueError):
        records(data)


@pytest.mark.parametrize("learn,opinion", [(1.,1.), (0.,1.), (.5,1.), (.5,.5), (.0625,.75)])
def test_grid_matches_reference_roll(data, kernel, learn, opinion):
    design, peers = records(data)
    grid = Grid(.5, .5, 4, 1.)
    m = len(grid.axis)
    i, j = np.indices((m, m))
    raw = np.stack([grid.axis[i.ravel()],grid.axis[j.ravel()]], axis=1)
    ordered = np.broadcast_to(raw[:,None,None], (m*m,2,3,2))
    mu = matrices(ordered, peers)
    for a in (-.6, 0., .95):
        error = kernel.residuals(design, grid.axis, a, learn, opinion)
        pred = roll(data, 0., a=np.full(m*m, a), noise=mu, learn=learn, opinion_gain=opinion)
        loss = 100*(pred-data["post"])
        for g in range(2):
            for r in range(3):
                shown = data["shown"][g,:,r]
                np.testing.assert_allclose(error[g,r].reshape(-1,8), loss[:,g,:,r][:,shown], atol=1e-11)


@pytest.mark.parametrize("robust", [True, False])
def test_all_squares_and_first_contacts_against_brute_force(kernel, data, robust):
    design, _ = records(data)
    grid = Grid(.5,.5,4,1.)
    r = kernel.residuals(design, grid.axis, .4)
    scores = kernel.evaluate(r, grid, robust)
    distribution = t(4) if robust else norm
    for s, sigma in enumerate(grid.axes[1]):
        log_kernel = distribution.logpdf(r/sigma)-distribution.logpdf(0.)
        for b in range(len(grid.axes[2])):
            for d in range(len(grid.axes[3])):
                first = b+len(grid.axes[3])-1-d
                q = np.zeros(len(grid.axis))
                q[first:first+2*d+1] = 1.
                q[[first,first+2*d]] = .5
                q /= q.sum()
                def marginal(n):
                    # Match the documented floor on the integrated kernel, before
                    # normalizing constants. Direct density products can underflow.
                    lw = np.full(q.shape, -np.inf)
                    lw[q>0] = np.log(q[q>0])
                    pair = log_kernel[..., :n].sum(-1)+lw[:,None]+lw[None,:]
                    val = logsumexp(pair, axis=(-1,-2))
                    base = distribution.logpdf(0.)-np.log(sigma)
                    return (np.maximum(val, np.log(1e-300))+n*base).sum(1)
                full = marginal(8)
                early = marginal(2)
                np.testing.assert_allclose(scores[0,s,b,d], full.sum(), atol=1e-10)
                np.testing.assert_allclose(scores[1:,s,b,d], early-full, atol=1e-10)


def test_fold_no_later_leakage(data, kernel):
    grid = Grid(.5,.5,5,1.)
    f = Fit(kernel, data, grid)
    p, z = f.posterior(0)
    data["post"][0,3:] += .03
    changed = Fit(kernel, data, grid)
    q, zz = changed.posterior(0)
    assert f.posterior()[1] != changed.posterior()[1]
    assert zz == pytest.approx(z, abs=5e-6)
    np.testing.assert_allclose(p,q,atol=2e-6)
    nodes = select_nodes(p,64,np.random.default_rng(1))
    before = forecast_draws(f,0,nodes,np.random.default_rng(2))
    after = forecast_draws(changed,0,nodes,np.random.default_rng(2))
    np.testing.assert_array_equal(before,after)


def test_restricted_evidence_is_normalized(kernel, data):
    grid = Grid(.5,.5,6,1.)
    f = Fit(kernel, data, grid)
    p,z = f.posterior()
    prob = np.exp(grid.prior())
    result = evidence_table(grid,p,z,discrete_masses(grid,prob))
    for i, option in enumerate(({},dict(center=0.),dict(width=1.),dict(width=1.,center=0.))):
        for j, shift in enumerate(("signed","zero","positive")):
            prior = np.exp(grid.prior(shift=shift, **option))
            assert prior.sum()==pytest.approx(1)
            assert f.posterior(shift=shift,**option)[1]==pytest.approx(result[i,j],abs=1e-10)


def test_pair_sampling_matches_direct_conditional(kernel, data):
    grid = Grid(.5,.5,5,1.)
    fit = Fit(kernel, data, grid)
    n = 24000
    rng = np.random.default_rng(45)
    nodes = np.tile([6,4,1,2], (n,1))
    pairs = draw_pairs(fit,nodes,rng)
    axis = grid.axis
    residual = kernel.residuals(fit.design,axis,grid.axes[0][6])[0,0,1:6,1:6]
    likelihood = norm.pdf(residual/grid.axes[1][4]).prod(-1)
    w = np.array([.5,1.,1.,1.,.5])
    prob = likelihood*np.outer(w,w)
    expect = prob/prob.sum()
    starts = np.rint((pairs[:,0,0]-axis[1])/grid.step).astype(int)
    empirical = np.bincount(starts[:,0]*5+starts[:,1],minlength=25).reshape(5,5)/n
    np.testing.assert_allclose(empirical,expect,atol=.008)
    nodes[:,3] = 0
    np.testing.assert_array_equal(draw_pairs(fit,nodes[:8],rng),-.5)


def test_synthetic_generates_noiseless_roll(data):
    generated,mu,clips = synthetic(data,-.2,.9,.6,0.,np.random.default_rng(47))
    path = roll(data,0.,a=.6,noise=mu,autonomous=True)[0]
    np.testing.assert_allclose(generated["state"],path,atol=1e-12)
    assert clips==0


def test_positive_shift_prior_sensitivity(kernel, data):
    from consensus.joint_report import positive_bf
    grid = Grid(.5,.25,6,1.)
    f = Fit(kernel,data,grid)
    null = f.posterior(shift="zero")[1]
    p,_ = f.posterior()
    for scale in (.1,.5,1.):
        positive = f.posterior(shift="positive",scale=scale)[1]
        bf = positive_bf(grid.axes[0],p.sum((1,2,3)),scale)
        np.testing.assert_allclose(bf,np.exp(null-positive),rtol=1e-9)
