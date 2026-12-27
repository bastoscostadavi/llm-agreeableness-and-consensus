import csv

import numpy as np
import pytest

from consensus.initial_trust import roll
from consensus.persistence import states
from consensus.persistence_model import panel
from consensus.rate_horizon import TIMES, conditional, longer_panel, observed_history
from consensus.update_rates import FIRST, END, OUT, PRIORS, RATES, measures, selected


def test_update_counts_and_displacement():
    p,ties=states()
    obs=measures(p[None],ties)
    assert obs["move_pp"][0]==pytest.approx(7987/1728)
    assert obs["late_reversals"][0]==66
    assert obs["reversals"][0]==190
    assert obs["stable"][0]==4
    assert obs["mixed"][0]==9
    assert 0 < obs["net_fraction"][0] < 1
    frozen=np.repeat(p[:,FIRST:FIRST+1],END+1,axis=1)
    control=measures(frozen[None],ties)
    assert control["net_fraction"][0]==0
    assert control["stable"][0]==12


def test_future_schedule_preserves_observed_design_and_balance():
    extended=longer_panel()
    d=panel()
    for k in ("shown","speaker"):
        np.testing.assert_array_equal(d[k],extended[k][:,:END])
    a=extended["speaker"][:,END:].reshape(12,-1,6,3)
    assert extended["shown"][:,END:].all()
    assert not (a==np.arange(3)).any()
    assert (a[:,:,:3]+a[:,:,3:]+np.arange(3)==3).all()
    assert extended["speaker"].shape[1]==TIMES[-1]
    def pred(data):
        return roll(data,0.,a=.5,learn=.0625,opinion_gain=.75,noise=.15,
                    autonomous=True,warmup=FIRST)
    np.testing.assert_array_equal(pred(d),pred(extended)[:,:,:END+1])


def test_selection_uses_calibration_only():
    with (OUT/"calibration.csv").open() as src:
        rows=[{k:v if k=="prior" else float(v) for k,v in r.items()}
              for r in csv.DictReader(src)]
    for prior in PRIORS:
        choices=selected(rows,prior)
        assert sum(r["prior"]==prior for r in rows)==len(RATES)*(len(RATES)+1)
        assert choices["unit"]["trust"]==choices["unit"]["opinion"]==1.
        assert choices["shared"]["trust"]==choices["shared"]["opinion"]
        scores=[r["log_evidence"] for r in choices.values()]
        assert scores==sorted(scores)


def test_conditional_score_uses_only_current_report_and_prefix():
    from scipy.stats import t
    data=observed_history()
    draws=(np.array([.2]),np.array([4.]),np.zeros((1,12,3,3)))
    logp,err=conditional(data,draws,0.)
    # Neutral frozen edges preserve the prior, with inverse-probit clipping at 0 and 1.
    prior=np.clip(data["pre"][:,FIRST:],1e-6,1-1e-6)
    change=100*(data["post"][:,FIRST:]-prior)
    np.testing.assert_allclose(err,-change,atol=1e-10)
    np.testing.assert_allclose(logp,t(4,scale=4.).logpdf(change))
    logp,_=conditional(data,draws,.5)
    data["vote"][:,-1]*=-1
    new,_=conditional(data,draws,.5)
    np.testing.assert_array_equal(new[:,:-1],logp[:,:-1])
    assert not np.allclose(new[:,-1],logp[:,-1])
