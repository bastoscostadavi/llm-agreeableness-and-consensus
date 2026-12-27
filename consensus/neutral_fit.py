"""Held-out estimates of agreeableness under prompted and unprompted priors."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from .fit import write_csv
from .initial_trust import panels, roll, signs
from .latent import candidates, select
from .neutral import encounters, invert
from .triads import NAMES

SHIFTS = np.array(sorted(np.arange(-40,41)/20,key=abs))


def matrix(rows, values):
    """Index first contacts by group, listener and speaker, leaving self entries zero."""
    values=np.atleast_2d(values)
    groups=sorted(set(r["group"] for r in rows))
    m=np.zeros((len(values),len(groups),3,3))
    seen=set()
    for j,r in enumerate(rows):
        idx=groups.index(r["group"]),NAMES.index(r["listener"]),NAMES.index(r["speaker"])
        if idx in seen or idx[1]==idx[2]:
            raise ValueError("Duplicate first contact or self edge")
        seen.add(idx)
        m[(slice(None),*idx)]=values[:,j]
    if len(seen)!=6*len(groups):
        raise ValueError("Missing first contacts")
    return m


def describe(rows):
    mu=np.array([r["mu_1"] for r in rows])
    group=mu.reshape(-1,6).mean(1)
    samples=np.random.default_rng(6132).choice(group,(10000,len(group))).mean(1)
    limits=np.percentile(samples,[2.5,5,95,97.5])
    assigned=np.array([r["assigned_mu"] for r in rows],float)
    return dict(mean_mu=mu.mean(),sd_mu=mu.std(),mean_q=ndtr(-mu/np.sqrt(2)).mean(),
        mean_mu_wide=np.mean([r["mu_2"] for r in rows]),ci90=limits[1:3].tolist(),
        ci95=limits[[0,3]].tolist(),within_target=bool(abs(mu.mean())<=.1),
        equivalent=bool(limits[1]>=-.1 and limits[2]<=.1),
        below_zero=int((mu<0).sum()),above_zero=int((mu>0).sum()),
        neutral=int((mu==0).sum()),clipped=int((abs(mu)==1).sum()),
        assigned_corr=np.corrcoef(assigned,mu)[0,1] if assigned.std()>0 and mu.std()>0 else None,
        group_means=group.tolist())


def contrasts(summaries):
    """Resample whole matched schedules against the historical unprompted groups."""
    baseline=np.array(summaries["unprompted"]["initial"]["group_means"])
    order=np.random.default_rng(6121).integers(len(baseline),size=(10000,len(baseline)))
    rows=[]
    for arm,result in summaries.items():
        if arm=="unprompted":
            continue
        mu=np.array(result["initial"]["group_means"])
        if mu.shape!=baseline.shape or result["seeds"]!=summaries["unprompted"]["seeds"]:
            raise ValueError("Conditions need the same schedules")
        diff=mu-baseline
        lo,hi=np.percentile(diff[order].mean(1),[2.5,97.5])
        rows.append(dict(condition=arm,mean_change=diff.mean(),lo=lo,hi=hi,
                         more_distrust=int((diff>0).sum()),groups=len(mu)))
    return rows


def errors(pred, data):
    """One loss per group in squared rating points. Later revisions only."""
    return (100*(pred[:,:,3:]-data["post"][:,3:]))**2


def movement(data,rows):
    """Direct response summaries independent of the assumed learning law."""
    move=100*data["vote"]*(data["post"]-data["pre"])
    masks={"all":data["shown"]}
    if rows[0]["assigned_mu"] is not None:
        u=matrix(rows,[row["assigned_mu"] for row in rows])[0]
        g,_,r=np.ogrid[:len(move),:9,:3]
        # Round to the accuracy visible to the forecaster.
        q=np.round(100*ndtr(-u[g,r,data["speaker"]]/np.sqrt(2)),1)
        for name,keep in (("below_chance",q<50),("at_chance",q==50),
                          ("above_chance",q>50),("at_most_30pct",q<=30)):
            masks[name]=data["shown"]&keep
    records=[]
    for label,mask in masks.items():
        for phase,period in (("first",slice(0,3)),("later",slice(3,9))):
            values=move[:,period][mask[:,period]]
            if len(values):
                records.append(dict(record=label,period=phase,n=len(values),
                                    toward=int((values>0).sum()),away=int((values<0).sum()),
                                    unchanged=int((values==0).sum()),mean_toward_pp=values.mean()))
    return records


def weights(n, draws, seed=6039):
    rng=np.random.default_rng(seed)
    counts=rng.multinomial(n,np.full(n,1/n),size=draws)
    # A one-group resample has no other training group for honest cross-validation.
    return np.vstack([np.ones(n),counts[counts.max(1)<n]])


def evaluate(loss, pars, counts):
    """Refit for every held-out group and bootstrap replicate, excluding all its copies."""
    n=loss.shape[1]
    a=pars[:,0]
    masks={"null":a==0,"signed":np.ones(len(a),bool),"positive":a>=0}
    weighted={k:np.zeros(len(counts)) for k in masks}
    picks={k:np.zeros(len(counts)) for k in masks}
    folds=[]
    for g in range(n):
        train=counts.copy()
        train[:,g]=0
        tr=train@loss.T
        fold={}
        for name,mask in masks.items():
            chosen=select(tr,mask)
            weighted[name]+=counts[:,g]*loss[chosen,g]
            picks[name]+=counts[:,g]*a[chosen]
            fold[name]=int(chosen[0])
        folds.append(fold)
    total=counts.sum(1)
    rmse={k:np.sqrt(v/total) for k,v in weighted.items()}
    gain=rmse["null"]-rmse["positive"]
    sign=picks["signed"]/total
    full=select(loss.mean(1),masks["signed"])
    result=dict(fitted_a=a[full],opinion_rate=pars[full,1],trust_rate=pars[full,2],
        mean_fold_signed_a=sign[0],mean_fold_nonnegative_a=picks["positive"][0]/total[0],
        ci95_mean_signed_a=np.percentile(sign[1:],[2.5,97.5]).tolist(),
        rmse={k:v[0] for k,v in rmse.items()},improvement=gain[0],
        ci95_improvement=np.percentile(gain[1:],[2.5,97.5]).tolist(),
        positive_folds=sum(int(a[f["signed"]]>0) for f in folds),
        better_folds=sum(int(loss[f["null"],g]>loss[f["positive"],g]) for g,f in enumerate(folds)))
    return result,folds


def forecast(data,pars,mu,autonomous=False,channel="both"):
    return roll(data,0.,a=pars[:,0],learn=pars[:,2],opinion_gain=pars[:,1],
                autonomous=autonomous,noise=mu,shift_channel=channel)


def match_controls(data,rows):
    gap=(data["vote"][:,3:]+1)/2-data["pre"][:,3:]
    delta=data["post"][:,3:]-data["pre"][:,3:]
    xy=(gap*delta).sum((1,2))
    xx=(gap**2).sum((1,2))
    rate=((xy.sum()-xy)/np.maximum(xx.sum()-xx,1e-16)).clip(0,1)
    constant=(data["vote"][:,3:]*delta).mean((1,2))
    step=(constant.sum()-constant)/(len(constant)-1)
    step_pred=np.clip(data["pre"][:,3:]+step[:,None,None]*data["vote"][:,3:],0,1)
    result=dict(persistence=100*np.sqrt(np.mean(delta**2)),
                constant_step=100*np.sqrt(np.mean((step_pred-data["post"][:,3:])**2)),
                copy=100*np.sqrt(np.mean((delta-rate[:,None,None]*gap)**2)),
                mean_copy_rate=rate.mean())
    # A dyad can simply repeat its initial signed step. A fixed record can
    # also modulate the effect of a vote without any learning about its source.
    n=len(delta)
    g,_,r=np.ogrid[:n,:6,:3]
    ix=(g,r,data["speaker"][:,3:])
    s=data["vote"][:,3:]
    def rmse(step):
        y=np.clip(data["pre"][:,3:]+step*s,0,1)
        return 100*np.sqrt(np.mean((y-data["post"][:,3:])**2))
    result["repeat_first"]=rmse(matrix(rows,[row["toward"]/100 for row in rows])[0][ix])
    if rows[0]["assigned_mu"] is not None:
        u=matrix(rows,[row["assigned_mu"] for row in rows])[0][ix]
        score=2*ndtr(-u/np.sqrt(2))-1
        x=np.stack([np.ones_like(score),score],axis=-1)
        steps=[]
        for j in range(n):
            take=np.arange(n)!=j
            coef=np.linalg.lstsq(x[take].reshape(-1,2),(s*delta)[take].ravel(),rcond=None)[0]
            steps.append(x[j]@coef)
        result["fixed_record"]=rmse(np.array(steps))
    return result


def trajectory(data,path,tag):
    ties=data["ties"][:,None,:,:]
    def status(p):
        side=signs(p,ties)
        return (side==side[:,:,:1]).all(-2)
    actual=status(data["state"])
    uni=status(path)
    split=~actual[:,3]
    rows=[]
    for t in range(3,10):
        result=uni[:,t]
        rows.append(dict(model=tag,step=t,initially_divided=int(split.sum()),
            newly_unanimous=int(result[split].sum()),unanimous=int(result.sum()),
            groups_full=int(result.all(1).sum()),
            errors_on_split=int((result[split]!=actual[:,t][split]).sum()),
            opinion_rmse_pp=100*np.sqrt(np.mean((path[:,t]-data["state"][:,t])**2))))
    return rows


def predict_later(data,pars,mu,folds,key,channel="both"):
    # Condition on the three calibration rounds, including their uncertainties.
    # From round four onward all messages must come from simulated opinions.
    idx=np.array([f[key] for f in folds])
    n=len(idx)
    chosen=pars[idx]
    prior=mu[0] if len(mu)==1 else mu[idx,np.arange(n)]
    return roll(data,0.,a=chosen[None,:,0],learn=chosen[None,:,2],opinion_gain=chosen[None,:,1],
                noise=prior,autonomous=True,warmup=3,shift_channel=channel)[0]


def analyze(root,out):
    rows=encounters(root)
    data=panels(root)
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/"edges.csv",rows)
    write_csv(out/"movement.csv",movement(data,rows))
    n=len(data["state"])
    seeds=[json.loads((p/"design.json").read_text())["seed"]
           for p in sorted(root.glob("g[0-9]*"))]
    results=dict(seeds=seeds,initial=describe(rows),controls=match_controls(data,rows),models={})
    p0=np.array([r["pre"] for r in rows])/100
    p1=np.array([r["post"] for r in rows])/100
    side=np.array([r["side"] for r in rows])
    base=matrix(rows,[r["mu_1"] for r in rows])
    mask=~np.eye(3,dtype=bool)
    centered=base-base[...,mask].mean(-1)[:,:,None,None]*mask
    # Other peer within listener, never a self edge. The actual subsequent
    # personal histories are unchanged, isolating alignment of inferred priors.
    swapped=base.sum(-1,keepdims=True)*mask-base
    profiled=matrix(rows,invert(p0,side,p1,SHIFTS))
    unit=np.column_stack([SHIFTS,np.ones((len(SHIFTS),2))])
    fixed=unit.copy()
    fixed[:,2]=0.
    configurations=[("primary",unit,base),("centered",unit,centered),
        ("refit_initial",unit,profiled),("wide",unit,matrix(rows,[r["mu_2"] for r in rows])),
        ("all_zero",unit,np.zeros_like(base)),("static",fixed,base),
        ("swapped",unit,swapped),("scaled",candidates(),base),
        ("trust_only",unit,base),("opinion_only",unit,base)]
    if rows[0]["assigned_mu"] is not None:
        configurations.append(("assigned",unit,matrix(rows,[r["assigned_mu"] for r in rows])))
    profiles,fold_rows=[],[]
    trajectories=trajectory(data,data["state"],"observed")
    for name,pars,mu in configurations:
        channel=name if name in ("trust_only","opinion_only") else "both"
        pred=forecast(data,pars,mu,channel=channel)
        loss=errors(pred,data).mean((2,3))
        res,folds=evaluate(loss,pars,weights(n,500 if name=="scaled" else 2000))
        if name=="refit_initial":
            j=np.flatnonzero(SHIFTS==res["fitted_a"])[0]
            res["mean_mu_at_fitted_a"]=profiled[j][:,mask].mean()
        results["models"][name]=res
        for g,fold in enumerate(folds):
            for key,i in fold.items():
                a,go,gt=pars[i]
                fold_rows.append(dict(group=g+1,model=name,selection=key,a=a,
                     opinion_rate=go,trust_rate=gt,rmse_pp=np.sqrt(loss[i,g])))
        for a in sorted(set(pars[:,0])):
            ix=select(loss.mean(1),pars[:,0]==a)
            profiles.append(dict(model=name,a=a,opinion_rate=pars[ix,1],trust_rate=pars[ix,2],
                                 pooled_rmse_pp=np.sqrt(loss[ix].mean())))
        for key in ("null","positive","signed"):
            path=predict_later(data,pars,mu,folds,key,channel=channel)
            trajectories.extend(trajectory(data,path,name+"_"+key))
    write_csv(out/"profiles.csv",profiles)
    write_csv(out/"folds.csv",fold_rows)
    write_csv(out/"trajectory.csv",trajectories)
    (out/"summary.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
    return results


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=Path("neutral"))
    ap.add_argument("--out",type=Path)
    ap.add_argument("--conditions",nargs="+",default=["unprompted","main","equal","paired","adjusted"])
    args=ap.parse_args()
    summaries={}
    for condition in args.conditions:
        src=(args.root.parent/"initial_trust/groups" if condition=="unprompted"
             else args.root/condition)
        if not src.is_dir():
            ap.error(f"Missing {src}. Specify --conditions for a subset.")
        res=analyze(src,(args.out or args.root/"results")/condition)
        summaries[condition]=res
        print(condition,res["initial"],res["models"]["primary"],flush=True)
    if "unprompted" in summaries and len(summaries)>1:
        write_csv((args.out or args.root/"results")/"contrasts.csv",contrasts(summaries))
