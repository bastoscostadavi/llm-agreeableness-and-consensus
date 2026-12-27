"""Locate unprompted Luna in the original (mean initial distrust, a) plane."""
import argparse
from copy import copy
import json
from pathlib import Path

import numpy as np

from .fit import write_csv
from .joint import Fit, Grid, Kernel, cohort, forecast_draws, select_nodes, summarize
from .joint_fit import discrete_masses, evidence_table
from .map_surface import OUT


def condition(p,grid,width_one,zero=False):
    """Select one nested model and renormalize without allocating another full grid."""
    a,_,_,w=grid.axes
    mid,one=len(a)//2,np.flatnonzero(np.isclose(w,1.))[0]
    v=p[mid:mid+1] if zero else p
    v=v[...,one:one+1] if width_one else v
    return v/v.sum(),mid if zero else 0,one if width_one else 0


def nodes(p,grid,width_one,zero,n,rng):
    v,i,j=condition(p,grid,width_one,zero)
    return select_nodes(v,n,rng)+np.array([i,0,0,j],np.int32)


def estimate(fit,out,store_mass=True):
    grid=fit.grid
    model="updating" if fit.learn else "fixed"
    priors=discrete_masses(grid,np.exp(grid.prior()))
    p,z=fit.posterior()
    full=evidence_table(grid,p,z,priors)
    results,mass={},[]
    for name,idx in (("diagram",2),("free_width",0)):
        for zero in (False,True):
            key=name+("_zero" if zero else "")
            q,i,j=condition(p,grid,idx==2,zero)
            padded=np.zeros_like(p)
            padded[i:i+q.shape[0],:,:,j:j+q.shape[3]]=q
            s=summarize(grid,padded)
            del padded
            if zero:
                s["p_positive"]=0.
            s["log_evidence"]=float(full[idx,int(zero)])
            results[key]=s
            if store_mass and idx==2:
                joint=q.sum((1,3))
                for ia,ib in zip(*np.where(joint>1e-12)):
                    mass.append(dict(model=key,a=grid.axes[0][ia+i],
                                     mean_mu=grid.axes[2][ib],mass=joint[ia,ib]))
            del q
    if mass:
        write_csv(out/"joint.csv",mass)
    del p
    rows,details=[],[]
    for g in range(len(fit.design)):
        # Remove the group's 18 later ratings, retaining only its six first contacts.
        p,z=fit.posterior(g)
        log_score=full-evidence_table(grid,p,z,priors)
        actual=fit.data["post"][g,3:]
        for name,idx in (("diagram",2),("free_width",0)):
            rng=np.random.default_rng([11783,g,idx])
            nd=nodes(p,grid,idx==2,False,4096,rng)
            predictions={}
            for gain in ([1.,0.] if fit.learn else [0.]):
                # Same calibrated directed values in the paired frozen ablation.
                other=copy(fit)
                other.learn=gain
                gen=np.random.default_rng([54231,g,idx])
                pred=sum(forecast_draws(other,g,block,gen).sum(0)
                         for block in np.array_split(nd,4))/len(nd)
                label=model if gain==fit.learn else "freeze_same_fit"
                predictions[label]=pred
            for label,pred in predictions.items():
                rows.append(dict(group=g+1,family=name,trust=label,
                    log_score=log_score[idx,0] if label==model else None,
                    zero_a_log_score=log_score[idx,1] if label==model else None,
                    mse_pp2=np.mean((100*(pred-actual))**2)))
            for t,r in np.ndindex(actual.shape):
                details.append(dict(group=g+1,family=name,round=t+4,listener="JKL"[r],
                    observed_pp=100*actual[t,r],**{k:100*v[t,r] for k,v in predictions.items()}))
        del p
    return results,rows,details


def compare(rows):
    report={}
    for name in ("diagram","free_width"):
        def vals(label,key):
            return np.array([r[key] for r in rows if r["family"]==name and r["trust"]==label])
        def gain(delta):
            return dict(total=delta.sum(),se=delta.std(ddof=1)*np.sqrt(len(delta)),
                        wins=int((delta>0).sum()))
        metrics={}
        for label in ("updating","fixed","freeze_same_fit"):
            metrics[label+"_rmse_pp"]=np.sqrt(vals(label,"mse_pp2").mean())
        scores=vals("updating","log_score")
        metrics["updating_vs_refitted_fixed"]=gain(scores-vals("fixed","log_score"))
        metrics["signed_a_vs_zero"]=gain(scores-vals("updating","zero_a_log_score"))
        metrics["updating_vs_fixed_at_zero_a"]=gain(
            vals("updating","zero_a_log_score")-vals("fixed","zero_a_log_score"))
        metrics["wins_vs_same_fit"]=int(np.sum(vals("updating","mse_pp2")<
                                               vals("freeze_same_fit","mse_pp2")))
        report[name]=metrics
    return report


def run(out=OUT):
    out.mkdir(parents=True,exist_ok=True)
    data=cohort("unprompted")
    kernel=Kernel()
    report,rows,details={},[],{}
    for mode,learn in (("updating",1.),("fixed",0.)):
        print("Fitting",mode,flush=True)
        fit=Fit(kernel,data,Grid(),robust=True,learn=learn)
        result,folds,values=estimate(fit,out,bool(learn))
        del fit
        report[mode]=result
        rows.extend(folds)
        for rec in values:
            key=tuple(rec[k] for k in ("family","group","round","listener"))
            details.setdefault(key,{}).update(rec)
        (out/(mode+".json")).write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
        print(mode,result["diagram"]["a"],result["diagram"]["center"],flush=True)
    report["comparison"]=compare(rows)
    write_csv(out/"folds.csv",rows)
    write_csv(out/"predictions.csv",details.values())
    (out/"comparison.json").write_text(json.dumps(report["comparison"],indent=2)+"\n")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,default=OUT)
    run(ap.parse_args().out)
