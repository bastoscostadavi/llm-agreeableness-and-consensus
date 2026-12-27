"""Infer initial peer effects and compare population priors on unseen respondents."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr, ndtri

from .fit import write_csv
from .latent import dataset, simulate
from .model import responses
from .threshold_fit import expected_q
from .triads import load, vote, NAMES

GRID = np.arange(-200,201)/100
CENTERS = np.arange(-30,31)/20
SHIFTS = np.arange(0,41)/20


def first_contacts(p, s, y, source, ids, out):
    """Each row is one independent cluster. Invert one observation per directed edge."""
    p,s,y = map(np.asarray, (p,s,y))
    pred = simulate(p.reshape(-1,1),s.reshape(-1,1),np.array([[0.,1.,1.]]),
                    np.broadcast_to(GRID,(1,p.size,len(GRID))))[0,:,:,0]
    loss = (pred.reshape(*p.shape,-1)-y[...,None])**2
    result = {}
    rows=[]
    for j, label in enumerate(ids):
        rows.append(dict(source=source,**label,pre=p.flat[j]*100,vote=s.flat[j],
                         post=y.flat[j]*100,move_pp=(y-p).flat[j]*s.flat[j]*100))
    boot = np.random.default_rng(23014).integers(len(p),size=(5000,len(p)))
    delta=100*s*(y-p)
    result.update(n=int(p.size),toward=int((delta>0).sum()),away=int((delta<0).sum()),
                  unchanged=int((delta==0).sum()),move_pp=float(delta.mean()),
                  move_ci=np.percentile(delta.mean(1)[boot].mean(1),[2.5,97.5]).tolist())
    for limit in [1,2]:
        mask = abs(GRID)<=limit
        mu = GRID[mask][loss[...,mask].argmin(-1)]
        q=ndtr(-mu/np.sqrt(2))
        group_loss=loss[...,mask].mean(axis=1)
        pooled=GRID[mask][group_loss.mean(0).argmin()]
        pooled_boot=GRID[mask][group_loss[boot].mean(1).argmin(1)]
        result[f"limit_{limit}"]=dict(mean_mu=float(mu.mean()),mean_q=float(q.mean()),
                mean_mu_ci=np.percentile(mu.mean(1)[boot].mean(1),[2.5,97.5]).tolist(),
                mean_q_ci=np.percentile(q.mean(1)[boot].mean(1),[2.5,97.5]).tolist(),
                boundaries=int((abs(mu)==limit).sum()),pooled_mu=float(pooled),
                pooled_q=float(ndtr(-pooled/np.sqrt(2))),
                pooled_mu_ci=np.percentile(pooled_boot,[2.5,97.5]).tolist())
        for j,row in enumerate(rows):
            row[f"mu0_limit_{limit}"]=mu.flat[j]
            row[f"q0_limit_{limit}"]=q.flat[j]
    write_csv(out/(source+"_edges.csv"),rows)
    return result


def panels(root, *, through=None):
    """Replay complete logs or require a cohort paused exactly at a forecast origin."""
    events, states, ties = [], [], []
    for path in sorted(root.glob("g[0-9]*")):
        d,h,pending=load(path,complete=through is None)
        if through is not None:
            if len(h)!=through+1 or pending or through>=len(d["rounds"]):
                raise ValueError(f"{path} must end exactly at round {through}")
            # Preserve the scheduled array shape. The forecast kernel masks this tail.
            h.extend([[[50]*3 for _ in NAMES] for _ in range(len(d["rounds"])-through)])
        states.append(h)
        ties.append(np.where(d["flip"],-1,1))
        group=[]
        for t,step in enumerate(d["rounds"]):
            group.append([[m["speaker"],int(m["shown"]),vote(d,h[t],m["speaker"],m["issue"])]
                          for m in step])
        events.append(group)
    state=np.array(states)/100
    e,shown,s=np.moveaxis(np.array(events),-1,0)
    ix=np.arange(state.shape[1]-1)
    before=np.stack([state[:,t,:,t%3] for t in ix],1)
    after=np.stack([state[:,t+1,:,t%3] for t in ix],1)
    return dict(state=state,ties=np.array(ties),speaker=e,shown=shown.astype(bool),
                vote=s,pre=before,post=after)


def signs(p,ties):
    return np.where(p==.5,ties,np.where(p>.5,1,-1))


def roll(panel, center, a=0., learn=1., autonomous=False, copy_rate=None, noise=0.,
         opinion_gain=1., warmup=0, shift_channel="both", innovations=None):
    """Independent opinion axes. Leading dimension is candidates, then groups and listeners."""
    if shift_channel not in ("both","opinion_only","trust_only"):
        raise ValueError("Invalid agreement shift channel")
    n=len(panel["state"])
    # Scalars or vectors specify candidate values. A matrix can vary by test group.
    def expand(x):
        x=np.asarray(x,dtype=float)
        return x.reshape(-1,1,1) if x.ndim<2 else x[...,None]
    center,a,learn,gain=np.broadcast_arrays(expand(center),expand(a),expand(learn),
                                            expand(opinion_gain))
    m=len(center)
    c=np.ones((m,n,3,3))
    mu=np.broadcast_to(-center[...,None],c.shape).copy()
    mu+=noise
    var=np.ones_like(mu)
    p=np.broadcast_to(panel["state"][:,0],c.shape).copy()
    batch,groups,actors=np.ogrid[:m,:n,:3]
    path=[p.copy()] if autonomous else []
    preds=[]
    for t in range(panel["speaker"].shape[1]):
        i=t%3
        emit=panel["speaker"][:,t]
        ix=(batch,groups,actors,emit)
        shown=panel["shown"][:,t]
        if autonomous and t>=warmup:
            # Synchronous use of a frozen pre-round population.
            s=signs(p[...,i],panel["ties"][...,i])[batch,groups,emit]
            pre=p[...,i].copy()
        else:
            s=panel["vote"][:,t]
            pre=panel["pre"][:,t]
        if copy_rate is None:
            z=ndtri(np.clip(pre,1e-6,1-1e-6))
            v=var[ix]
            old=c[...,i]
            frac=old/(1+old)
            k=mu[ix]/np.sqrt(1+v)
            fw,fm,fc,fv=responses(s*z+a,k)
            if shift_channel=="opinion_only":
                _,fm,_,fv=responses(s*z,k)
            if shift_channel=="trust_only":
                fw,_,fc,_=responses(s*z,k)
            post=ndtr((z+s*gain*frac*fw)/np.sqrt(1+gain*frac**2*fc))
            post=np.where(gain==0,pre,post)
            mu[ix]+=shown*learn*v*fm/np.sqrt(1+v)
            var[ix]+=shown*learn*fv*v**2/(1+v)
            c[...,i]=old+shown*gain*old*frac*fc
        else:
            post=pre+expand(copy_rate)*((s+1)/2-pre)
        if innovations is not None and t>=warmup:
            post=np.clip(post+innovations[:,:,t-warmup,:],0.,1.)
        p[...,i]=np.where(shown,post,pre)
        preds.append(p[...,i].copy())
        if autonomous and t<warmup:
            p[:]=panel["state"][:,t+1]
        if autonomous:
            path.append(p.copy())
    if autonomous:
        return np.stack(path,2)
    return np.stack(preds,2)


def estimate_models(pre, vote_arr, post, predict, first, later, train=None):
    """Conditional forecasts. No observed response enters that test group's parameters."""
    size=len(pre)
    test=np.arange(size) if train is None else np.flatnonzero(~train)
    use=(1-np.eye(size)) if train is None else np.broadcast_to(train,(len(test),size))
    use=use/use.sum(1,keepdims=True)
    # Masks always select the same number of within-group observations.
    def score(values,mask):
        return (values[:,mask].reshape(len(values),size,-1)**2).mean(2)
    parts=[]
    def fit(name, pred, c, a, learn, width, early=False):
        loss=score(pred-post,later)
        selection=score(pred-post,first) if early else loss
        select=(use@selection.T).argmin(1)
        parts.append(dict(label=name,rmses=np.sqrt(loss[select,test])*100,
                          center=c[select],a=a[select],learn=learn,width=width,
                          q=expected_q(c[select],width)))
    configs=sorted([(d,a) for d in CENTERS for a in SHIFTS],key=lambda z:(z[1],abs(z[0])))
    c,a=np.array(configs).T
    for width,kind in [(0,"common"),(1,"uniform")]:
        if width:
            nodes,weights=np.polynomial.legendre.leggauss(6 if train is None else 12)
            # Under orthogonal issues only the encounters with the focal peer
            # affect its trust. With repeated issues C also carries history, so
            # the real triads require independent integration over both peers.
            if train is None:
                direction=(np.arange(3)[None,:]-np.arange(3)[:,None])%3
                pred=sum(u*v*predict(c,a,1.,noise=np.where(direction==1,x,y))
                         for x,u in zip(nodes,weights/2) for y,v in zip(nodes,weights/2))
            else:
                pred=sum(w*predict(c+node,a,1.) for node,w in zip(nodes,weights/2))
        else:
            pred=predict(c,a,1.)
        zero,base=(c==0),(a==0)
        for name,mask in [("neutral",zero&base),("a_only",zero),("prior",base),
                          ("prior_and_a",np.ones_like(base))]:
            fit(kind+"_"+name,pred[mask],c[mask],a[mask],1.,width)
        fit(kind+"_first",pred[base],c[base],a[base],1.,width,early=True)
        # Keep the first-contact estimate fixed while fitting a on later rounds.
        initial=parts[-1]["center"]
        errors=score(pred-post,later)
        allowed=initial[:,None]==c
        idx=np.where(allowed,use@errors.T,np.inf).argmin(1)
        parts.append(dict(label=kind+"_first_and_a",rmses=100*np.sqrt(errors[idx,test]),
                          center=initial,a=a[idx],learn=1.,width=width,
                          q=expected_q(initial,width)))
    fit("fixed_trust",predict(c[base],a[base],0.),c[base],a[base],0.,0)
    gap=(vote_arr+1)/2-pre
    xy=(gap*(post-pre)*later).reshape(size,-1).mean(1)
    xx=(gap**2*later).reshape(size,-1).mean(1)
    rate=(use@xy/np.maximum(use@xx,1e-16)).clip(0,1)
    for name,fraction in [("copy",rate),("persistence",np.zeros_like(rate))]:
        loss=score(pre+gap*fraction[:,None,None,None]-post,later)
        parts.append(dict(label=name,rmses=100*np.sqrt(loss[np.arange(len(test)),test]),
                          rate=fraction))
    return parts,test


def score_table(parts,test,source,out):
    records=[]
    modelinfo={}
    for fit in parts:
        name=fit["label"]
        summary=dict(test_rmse_pp=float(np.sqrt(np.mean(fit["rmses"]**2))))
        for k in ["center","q","a","rate"]:
            if k in fit:
                summary[k]=float(fit[k].mean())
        modelinfo[name]=summary
        for i,j in enumerate(test):
            records.append(dict(source=source,test_index=j+1,model=name,
                **{k:val[i] for k,val in fit.items() if isinstance(val,np.ndarray)}))
    write_csv(out/(source+"_fits.csv"),records)
    return modelinfo


def previous(path,source,out):
    rows,train,p,s,y=dataset(path)
    ids=[dict(listener=seq[0]["listener"],speaker=seq[0]["speaker"]) for seq in rows]
    result=first_contacts(*(arr[:,0].reshape(-1,2) for arr in (p,s,y)),source,ids,out)
    def predict(c,a,learn):
        pars=np.column_stack([a,np.ones(len(c)),np.full(len(c),learn)])
        start=np.broadcast_to(-c[:,None,None],(len(c),len(p),1))
        pred=simulate(p,s,pars,start)[:,:,0]
        return pred.reshape(len(c),-1,2,8)
    first=np.broadcast_to(np.arange(8)==0,(len(train),2,8))
    late=np.broadcast_to(np.arange(8)>=4,first.shape)
    parts,test=estimate_models(*(v.reshape(first.shape) for v in (p,s,y)),predict,first,late,train)
    result["models"]=score_table(parts,test,source,out)
    return result


def population(panel,parts,out):
    """Roll out with no observed opinions or votes after initialization."""
    observed=panel["state"]
    ties=panel["ties"][:,None,:,:]
    def consensus(p):
        side=signs(p,ties)
        return (side==side[...,:1,:]).all(-2)
    actual=consensus(observed)
    split=~actual[:,0]
    rows=[]
    def add(name,path):
        uni=consensus(path)
        for t in range(10):
            prob=uni[:,:,t].mean(0)
            rows.append(dict(model=name,step=t,unanimous=uni[:,:,t].mean(),
                newly_unanimous=uni[:,:,t][:,split].mean() if split.any() else None,
                brier_on_split=((prob[split]-actual[:,t][split])**2).mean() if split.any() else None,
                full=uni[:,:,t].all(-1).mean(),
                opinion_rmse_pp=100*np.sqrt(((path[:,:,t]-observed[:,t])**2).mean()),
                mean_spread_pp=100*np.ptp(path[:,:,t],axis=-2).mean()))
    add("observed",observed[None])
    offsets=np.random.default_rng(348).uniform(-1,1,(512,len(observed),3,3))
    for fit in parts:
        if "rate" in fit:
            pred=roll(panel,np.zeros((1,len(observed))),autonomous=True,copy_rate=fit["rate"][None])
        else:
            noise=offsets if fit["width"] else 0.
            center=np.broadcast_to(fit["center"],(len(offsets) if fit["width"] else 1,len(observed)))
            pred=roll(panel,center,fit["a"][None],fit["learn"],autonomous=True,noise=noise)
        add(fit["label"],pred)
    write_csv(out/"rollouts.csv",rows)
    return dict(issues=int(split.size),initially_split=int(split.sum()),
        newly_unanimous=int(actual[:,-1][split].sum()),new_splits=int((~actual[:,-1][~split]).sum()),
        full_before=int(actual[:,0].all(1).sum()),full_after=int(actual[:,-1].all(1).sum()))


def triads(root,out):
    data=panels(root)
    shown=data["shown"]
    e=data["speaker"]
    m=len(shown)
    period=np.arange(9)[None,:,None]
    first=(period<3)&shown
    late=(period>=3)&shown
    ids=[]
    events=[]
    for g,t,r in np.ndindex(e.shape):
        idx=(g,t,r)
        label=dict(group=g+1,listener=NAMES[r],speaker=NAMES[e[idx]],step=t+1)
        events.append(dict(**label,issue=1+t%3,shown=int(shown[idx]),
                           **{k:data[k][idx]*(1 if k=="vote" else 100) for k in ("pre","vote","post")}))
        if first[idx]:
            ids.append(label)
    write_csv(out/"triad_events.csv",events)
    pre,s,post=(data[k] for k in ["pre","vote","post"])
    result=first_contacts(*(arr[first].reshape(m,-1) for arr in (pre,s,post)),"triads",ids,out)
    delta=100*(post-pre)*s
    withheld=delta[~shown].reshape(m,-1)
    diff=delta[first].reshape(m,-1).mean(1)-withheld.mean(1)
    rng=np.random.default_rng(348)
    result.update(withheld_mean_pp=float(withheld.mean()),withheld_n=int(withheld.size),
                  withheld_unchanged=int((withheld==0).sum()),contrast_pp=float(diff.mean()),
                  contrast_ci=np.percentile(rng.choice(diff,(5000,m)).mean(1),[2.5,97.5]).tolist())
    for key,mask in [("reinforcing",s*(pre-.5)>0),("contrary",s*(pre-.5)<0),("tie",pre==.5)]:
        x=delta[first&mask]
        result[key]=dict(n=int(x.size),mean_pp=float(x.mean()) if x.size else None,
                         toward=int((x>0).sum()),away=int((x<0).sum()))
    def predict(c,a,learn,noise=0.):
        return roll(data,c,a,learn,noise=noise)
    parts,test=estimate_models(pre,s,post,predict,first,late)
    result["models"]=score_table(parts,test,"triads",out)
    result["outcomes"]=population(data,parts,out)
    return result


def analyze(root,out):
    out.mkdir(exist_ok=True,parents=True)
    results={}
    for source,name in [("preferences","luna"),("forecast","forecast")]:
        results[source]=previous(root/"opinions"/name,source,out)
    results["triads"]=triads(root/"initial_trust/groups",out)
    (out/"summary.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
    return results


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=Path("."))
    ap.add_argument("--out",type=Path,default=Path("initial_trust/results"))
    args=ap.parse_args()
    report=analyze(args.root,args.out)
    print(json.dumps(report["triads"],indent=2))
