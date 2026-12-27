import json
import shutil

import numpy as np
import pytest

from consensus.initial_trust import roll
from consensus.rate_horizon import observed_history
from consensus.trust_rate import OUT, SETTINGS, Kernel, design, diagnostic


@pytest.fixture(scope="module")
def kernel():
    if not shutil.which("c++"):
        pytest.skip("C++17 compiler required")
    return Kernel()


@pytest.mark.parametrize("rate,student", [(0.,True),(.003,True),(.0625,False),(1.,True)])
def test_full_history_score_matches_existing_equations(kernel,rate,student):
    data=observed_history()
    x=design(data)
    assert x.shape==(36,56,5)
    assert (x[:,:,3].sum(1)==28).all()
    mu=np.random.default_rng(407).uniform(-1,1,(12,3,3))
    pred=roll(data,0.,a=-.3,learn=rate,opinion_gain=.83,noise=mu)[0]
    z=(pred-data["post"])*100/3.5
    lp=(-2.5*np.log1p(.25*z*z) if student else -.5*z*z)-np.log(3.5)
    target=np.where(data["shown"],lp,0).sum(1).ravel()
    pairs=mu[:,~np.eye(3,dtype=bool)].reshape(-1,2)
    actual=[kernel.lib.check_score(v,len(v),*pair,rate,-.3,3.5,.83,student)
            for v,pair in zip(x,pairs,strict=True)]
    np.testing.assert_allclose(actual,target,atol=1e-10,rtol=0)


def test_chain_support_and_point_comparison(kernel):
    x=design(observed_history())[:3]
    y=kernel.chain(x,"free_gain",2,400,fixed=0.)
    assert np.all(y[:,0]==0.)
    assert np.all(y[:,7]==1.)
    assert (abs(y[:,8:]-y[:,4:5])<=y[:,5:6]+1e-12).all()
    assert (y[:,5]<=2.4).all()
    z=kernel.chain(x,"positive",0,100)
    assert (z[:,1]>=0).all() and (abs(z[:,8:])<=1).all()


def test_rank_check_detects_unmixed_chains():
    x=np.random.default_rng(415).normal(size=(4,2000))
    assert diagnostic(x)[0]<1.01
    x[0]+=3
    assert diagnostic(x)[0]>1.1


def test_saved_full_history_diagnostics():
    results=json.loads((OUT/"summary.json").read_text())
    assert set(results)==set(SETTINGS)
    for s in results.values():
        assert s["rate"]["rhat"]<1.01 and s["rate"]["ess"]>400
        assert s["max_edge_rhat"]<1.01
        bf=list(s["bf_zero_vs_uniform"].values())
        assert max(bf)<1.15*min(bf)
