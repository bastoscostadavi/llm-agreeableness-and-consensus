"""Numerical checks for model restrictions, temporal masking and the phase figure."""
import json

import numpy as np
import pytest
from scipy.stats import t
from scipy.special import logsumexp

from consensus.joint import Fit, ROOT, cohort
from consensus.map_surface import OUT
from consensus.phase_fit import PhaseGrid, MODELS, nodes, priors
from consensus.phase_time import PrefixKernel, forecasts, redact
from consensus.phase_transfer import configs, short_simulations
from consensus.triads import design, replay


def table(filename):
    return np.genfromtxt(filename,names=True,delimiter=",",dtype=None,encoding="utf8")


def test_new_population_reuses_the_same_experimental_design():
    d=design(12101,source="chat:example:temperature=0.5")
    ref=design(12101)
    assert {**ref,"source":d["source"]} == d
    assert replay(d,[]) == ([],{})
    with pytest.raises(ValueError):
        design(12101,source="")


@pytest.mark.parametrize("model", MODELS)
def test_nested_draws(model):
    grid=PhaseGrid(step=.25,da=.25,ns=5,bound=1.25)
    p=np.exp(priors(grid)[model])
    assert p.sum()==pytest.approx(1.)
    nd=nodes(p,grid,512,np.random.default_rng(1))
    assert np.all(grid.axes[3][nd[:,3]]==1.)
    assert bool(np.all(grid.axes[0][nd[:,0]]==0.)) == ("shift" in MODELS[model])
    assert bool(np.all(grid.axes[2][nd[:,2]]==0.)) == ("center" in MODELS[model])


@pytest.mark.parametrize("cut",[3,6])
def test_prefix_likelihood_and_blinding(cut):
    panel={k:v[:2].copy() for k,v in cohort("unprompted").items()}
    grid=PhaseGrid(step=.5,da=.5,ns=5,bound=1.)
    clean=redact(panel,cut)
    fit=Fit(PrefixKernel(cut),clean,grid,robust=True,folds=False)
    # Explicitly integrate only the early revisions on the central unit square.
    ia,si,b,d=6,1,2,2
    err=fit.kernel.residuals(fit.design,grid.axis,grid.axes[0][ia])
    sl=slice(2,7)
    weights=np.array([.5,1.,1.,1.,.5])/4
    ll=t.logpdf(err[:,:,sl,sl,:cut-1],df=4,scale=grid.axes[1][si]).sum(-1)
    target=logsumexp(ll+np.log(np.outer(weights,weights)),axis=(2,3)).sum()
    assert fit.full[ia,si,b,d]==pytest.approx(target,abs=1e-9)
    # A change to every future vote and opinion cannot change any simulated path.
    for key in ("pre","post","state"):
        panel[key][:,cut+int(key=="state"):] = .999
    panel["vote"][:,cut:] *= -1
    alt=redact(panel,cut)
    for k in clean:
        np.testing.assert_array_equal(clean[k],alt[k])
    a,b={},{}
    for (label,x),(other,y) in zip(forecasts(clean,cut,grid,32,a),
                                   forecasts(alt,cut,grid,32,b),strict=True):
        assert label==other
        np.testing.assert_array_equal(x,y)
    assert a==b


def test_holdout_reproduces_raw_targets_and_separate_joint_fit():
    actual=100*cohort("unprompted")["post"][:,3:]
    predictions=table(OUT/"predictions.csv")
    summary=json.loads((OUT/"comparison.json").read_text())
    folds=table(OUT/"folds.csv")
    old=table(ROOT/"joint/results/student/unprompted/folds.csv")
    for method in (*MODELS,"fixed_trust"):
        p=predictions[predictions["model"]==method]
        assert len(p)==actual.size==216
        p.sort(order=["group","round","listener"])
        np.testing.assert_array_equal(p["group"],np.repeat(np.arange(1,13),18))
        np.testing.assert_array_equal(p["round"],np.tile(np.repeat(np.arange(4,10),3),12))
        np.testing.assert_array_equal(p["listener"],np.tile(list("JKL"),72))
        np.testing.assert_allclose(p["observed_pp"],actual.ravel())
        f=folds[folds["model"]==method]
        err=(p["prediction_pp"]-p["observed_pp"]).reshape(12,18)
        np.testing.assert_allclose(f["mse_pp2"],(err**2).mean(1))
        assert summary[method]["rmse_pp"]==pytest.approx(np.sqrt((err**2).mean()))
        if method=="fixed_trust":
            continue
        family="original" if "center" in MODELS[method] else "width_one"
        shift=MODELS[method].get("shift","signed")
        earlier=old[(old["family"]==family)&(old["shift"]==shift)]
        np.testing.assert_allclose(f["log_score"],earlier["log_score"],atol=1e-8)


def test_sign_convention_and_paired_draws():
    draws=configs(OUT)
    model=json.loads((OUT/"updating.json").read_text())
    for key in MODELS:
        p=model[key]
        np.testing.assert_allclose(draws[key].mean(0),[
            1.,-p["center"]["mean"],p["a"]["mean"]],atol=.012)
    for index,key in [(1,"remove_trust"),(2,"remove_a")]:
        same=draws["both"].copy()
        same[:,index]=0
        np.testing.assert_array_equal(draws[key],same)
    within=short_simulations({k:v[:32] for k,v in draws.items()})
    assert within[0]["unanimous_issues"]==26
    assert within[0]["consensus"]==4
    for row in within:
        assert row["mixed"]+row["consensus"]+row["polarized"]==12
    for row in table(OUT/"transfer.csv"):
        rates=[row[k] for k in ("consensus","polarization","mixed")]
        assert sum(rates)==pytest.approx(1.)
        assert all(0<=x<=1 and (x*row["seeds"]).is_integer() for x in rates)


def test_surface_and_profiles():
    surface=table(OUT/"surface.csv")
    with np.load(ROOT/"neutral/results/surface_12.npz") as data:
        points=data["configs"]
        actual=data["outcomes"][:,-1].mean(0)
    for (_,m,a),values in zip(points,actual,strict=True):
        row=surface[(surface["mean_mu"]==-m)&(surface["a"]==a)]
        assert len(row)==1
        np.testing.assert_array_equal([row["consensus"][0],row["polarization"][0]],values[:2])
    data=json.loads((OUT/"profiles.json").read_text())
    same,split=np.array(data["votes"])
    assert len(np.unique(same,axis=0))==1
    camps=np.unique(split,axis=0)
    assert len(camps)==2 and (camps[0]!=camps[1]).all()


def test_projected_rays_use_simulated_vectors():
    from consensus.phase_plot import project
    from consensus.threshold import inputs
    data=json.loads((OUT/"profiles.json").read_text())
    n=data["agents"]
    x,*_=inputs(n,data["seed"],n*data["updates_per_agent"])
    w=np.array(data["directions"])
    t=np.array(data["signed_trust"])
    np.testing.assert_array_equal(w@x.T>=0, data["votes"])
    assert t.shape==(2,n,n) and n==48
    assert np.all(abs(t)<=1) and not np.diagonal(t,axis1=1,axis2=2).any()
    for vectors,minimum in ((w,.99),(t,.97)):
        for k,matrix in enumerate(vectors):
            xy=project(matrix)
            assert xy.shape==(n,2) and np.all(np.linalg.norm(xy,axis=1)<=1+1e-12)
            unit=matrix/np.linalg.norm(matrix,axis=1)[:,None]
            s=np.linalg.svd(unit,compute_uv=False)
            np.testing.assert_allclose(xy.T@xy,np.diag(s[:2]**2),atol=1e-11)
            assert np.sum(xy**2)/n>minimum
            assert len(np.unique(np.sign(xy[:,0])))==k+1


def test_temporal_targets_and_scores():
    data=cohort("unprompted")
    groups=table(OUT/"time_groups.csv")
    ratings=table(OUT/"time_ratings.csv")
    for row in table(OUT/"time_summary.csv"):
        cut=row["cut"]
        def sub(t):
            return t[(t["cut"]==cut)&(t["model"]==row["model"])]
        g,r=sub(groups),sub(ratings)
        assert row["count"]==pytest.approx(g["predicted"].sum())
        assert row["brier"]==pytest.approx(np.mean((g["predicted"]-g["observed"])**2))
        assert row["strict_count"]==pytest.approx(g["strict_predicted"].sum())
        assert row["strict_brier"]==pytest.approx(np.mean((g["strict_predicted"]-g["strict_observed"])**2))
        np.testing.assert_allclose(r["observed_pp"],100*data["post"][:,cut:].transpose(1,0,2).ravel())
        assert row["rmse_pp"]==pytest.approx(np.sqrt(np.mean((r["prediction_pp"]-r["observed_pp"])**2)))


@pytest.mark.parametrize("cut",[3,6])
def test_paused_cohort_matches_redacted_complete_data(tmp_path, cut):
    from consensus.phase_time import evaluate, population
    from consensus.initial_trust import roll
    for name in ("g01","g05"):
        folder=tmp_path/name
        folder.mkdir()
        src=ROOT/"initial_trust/groups"/name
        (folder/"design.json").write_bytes((src/"design.json").read_bytes())
        lines=(src/"replies.jsonl").read_text().splitlines(keepends=True)
        (folder/"replies.jsonl").write_text("".join(lines[:3*(cut+1)]))
    short,_=population(tmp_path,through=cut)
    original={k:v[[0,4]] for k,v in cohort("unprompted").items()}
    clean=redact(short,cut)
    for k,v in redact(original,cut).items():
        np.testing.assert_array_equal(v,clean[k])
    path=roll(clean,0.,autonomous=True,warmup=cut)
    partial=evaluate(short,cut,"test",path,score=False)
    full=evaluate(original,cut,"test",path)
    for a,b in zip(partial,full,strict=True):
        for x,y in zip(a,b,strict=True):
            assert all("observed" not in k and "brier" not in k for k in x)
            assert x=={k:y[k] for k in x}
    with (folder/"replies.jsonl").open("a") as f:
        f.write(lines[3*(cut+1)])
    with pytest.raises(ValueError,match="exactly"):
        population(tmp_path,through=cut)


def test_tied_and_strict_endpoint():
    from consensus.phase_time import strict_consensus, unanimous
    data=cohort("unprompted")
    p=data["state"][:,-1]
    signs=unanimous(p,data["ties"]).all(-1)
    strict=strict_consensus(p)
    np.testing.assert_array_equal(np.flatnonzero(signs)+1,[1,2,3,5])
    np.testing.assert_array_equal(np.flatnonzero(strict)+1,[1,2,3])
    for row in table(OUT/"time_groups.csv"):
        assert row["strict_observed"]==strict[row["group"]-1]
        assert row["strict_predicted"]<=row["predicted"]
