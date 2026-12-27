"""Sign patterns, persistence and dispersion in the extended Luna sessions."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from .continuation import DEST, END, FIRST, ROOT, WINDOW, replay
from .fit import write_csv
from .initial_trust import signs
from .triads import NAMES

LABELS = np.array(["mixed","consensus","polarized"])
RESULTS = ROOT/"persistence/results"


def classify(side):
    """Same two camps across all questions. Last axes are agents and issues."""
    same = side == side[..., :1, :]
    aligned = same.all(axis=(-1,-2))
    opposite = (same==same[..., :1]).all(axis=(-1,-2)) & ~aligned
    return aligned.astype(int)+2*opposite


def signature(side):
    return "/".join("".join("+" if x>0 else "-" for x in row) for row in side)


def states(dest=DEST):
    paths, ties = [], []
    for g in range(1,13):
        d, h, _ = replay(dest/f"g{g:02d}")
        if d["seed"]!=12100+g:
            raise ValueError("Unexpected group order")
        paths.append(h)
        ties.append(np.where(d["flip"],-1,1))
    return np.array(paths,float)/100,np.array(ties)


def summaries(p, side):
    """Metrics of each snapshot. Equal weights on all three questions."""
    phase = classify(side)
    unanimous = (side==side[..., :1, :]).all(axis=-2)
    distance = sum(np.abs(p[...,i,:]-p[...,j,:]).sum(axis=-1)
                   for i,j in ((0,1),(1,2),(2,0)))/9
    return dict(phase=phase, unanimous=unanimous.sum(-1),
                mean_gap=100*distance, mean_margin=100*abs(p-.5).mean(axis=(-2,-1)))


def ambiguity(final, thresholds=(0,2,5)):
    """Allow either sign at or within a specified distance from 50%."""
    all_sides=np.array(list(product((-1,1),repeat=9))).reshape(-1,3,3)
    phases=classify(all_sides)
    rows=[]
    for tol in thresholds:
        for g,pos in enumerate(final):
            free=abs(pos-.5)<=tol/100+1e-12
            ok=((np.sign(pos-.5)==all_sides)|free).all((1,2))
            possible=np.unique(phases[ok])
            rows.append(dict(tolerance_pp=tol, group=g+1, ambiguous_ratings=int(free.sum()),
                             possible=",".join(LABELS[possible]),
                             certain=LABELS[possible[0]] if len(possible)==1 else ""))
    return rows


def aggregate(p, side):
    n,times = p.shape[:2]
    metrics = summaries(p,side)
    phase=metrics["phase"]
    unanimous=(side==side[:,:,:1]).all(2)
    opposed=np.logical_or.reduce([(side[:,:,i]==-side[:,:,j]).all(-1)
                                  for i,j in ((0,1),(1,2),(2,0))])
    separated=(p.min(2)<=.25)&(p.max(2)>=.75)
    configs=(side[:,1:]!=side[:,:-1]).any((2,3))
    changes=np.column_stack([np.zeros(n,bool),configs])
    rows=[]
    for t in range(times):
        frozen=None if t<WINDOW else ~changes[:,t-WINDOW+1:t+1].any(1)
        rows.append(dict(round=t,visible_per_listener=max(0,t-1) if t>=3 else None,
                         **{str(k):int((phase[:,t]==j).sum()) for j,k in enumerate(LABELS)},
                         stable_groups=int(frozen.sum()) if frozen is not None else None,
                         unanimous_issues=int(unanimous[:,t].sum()),
                         issues_separated=int(separated[:,t].sum()),
                         groups_with_opposite_pair=int(opposed[:,t].sum()),
                         groups_all_issues_split=int((~unanimous[:,t]).all(1).sum()),
                         mean_gap_pp=float(metrics["mean_gap"][:,t].mean()),
                         mean_margin_pp=float(metrics["mean_margin"][:,t].mean()),
                         ties=int((p[:,t]==.5).sum()),groups_with_sign_change=int(changes[:,t].sum())))
    detail=[]
    for g, path in enumerate(phase):
        span = path[FIRST:]
        last = np.flatnonzero(changes[g])
        fixed = not changes[g,-WINDOW:].any()
        record=dict(group=g+1,at_9=LABELS[path[FIRST]],final=LABELS[path[-1]],
                    signs_at_9=signature(side[g,FIRST]),signs_final=signature(side[g,-1]),
                    unchanged_signs=bool(fixed),last_flip=int(last[-1]) if len(last) else None,
                    ever_consensus=bool((span==1).any()),ever_polarized=bool((span==2).any()),
                    consensus_visits=int((span==1).sum()),polarized_visits=int((span==2).sum()),
                    flips_final_window=int(changes[g,-WINDOW:].sum()),
                    unanimous_at_9=int(unanimous[g,FIRST].sum()),
                    unanimous_final=int(unanimous[g,-1].sum()),
                    opposite_pair_final=bool(opposed[g,-1]),
                    separated_final=int(separated[g,-1].sum()),
                    gap_at_9_pp=float(metrics["mean_gap"][g,FIRST]),
                    gap_final_pp=float(metrics["mean_gap"][g,-1]))
        detail.append(record)
    result=dict(groups=n, final=rows[-1], window=WINDOW, counts={})
    for j,label in enumerate(LABELS):
        final=phase[:,-1]==j
        visited=(phase[:,FIRST:]==j).any(1)
        stay=(phase[:,-WINDOW-1:]==j).all(1)
        stable=~changes[:,-WINDOW:].any(1)
        ci=binomtest(int(final.sum()),n).proportion_ci()
        result["counts"][str(label)]=dict(final=int(final.sum()),ever=int(visited.sum()),
            final_rate_interval=[ci.low,ci.high],continuous_class=int(stay.sum()),
            stable_configuration=int((stable&final).sum()))
    last=side[:,-1]
    first=unanimous[:,FIRST]
    final=unanimous[:,-1]
    same=(side[:,-WINDOW-1:]==last[:,None]).all((1,2))
    result["issues"]=dict(unanimous_at_9=int(first.sum()),unanimous_final=int(final.sum()),
                          split_to_unanimous=int((~first&final).sum()),
                          unanimous_to_split=int((first&~final).sum()),
                          stable_unanimous=int((same&final).sum()),
                          stable_split=int((same&~final).sum()),
                          separated_at_9=int(separated[:,FIRST].sum()),
                          separated_final=int(separated[:,-1].sum()),
                          never_unanimous=int((~unanimous[:,FIRST:]).all(1).sum()),
                          always_split_last_window=int((~unanimous[:,-WINDOW-1:]).all(1).sum()),
                          always_unanimous_last_window=int(unanimous[:,-WINDOW-1:].all(1).sum()))
    last_delta=100*np.abs(np.diff(p[:,-WINDOW-1:],axis=1))
    result["late"]=dict(reports=n*WINDOW*3,
        unchanged=int(n*WINDOW*3-np.count_nonzero(last_delta)),
        absolute_revision_pp=float(last_delta.sum()/(n*WINDOW*3)),
        sign_reversals=int(np.count_nonzero(np.diff(side[:,-WINDOW-1:],axis=1))))
    diff=metrics["mean_gap"][:,-1]-metrics["mean_gap"][:,FIRST]
    boot=np.random.default_rng(4109).choice(diff,size=(10000,n)).mean(1)
    result["gap_change_pp"]=dict(mean=float(diff.mean()),median=float(np.median(diff)),
        groups_increased=int((diff>1e-10).sum()),groups_decreased=int((diff< -1e-10).sum()),
        paired_bootstrap_95=np.percentile(boot,[2.5,97.5]).tolist())
    return result,rows,detail


def initial_means(family):
    """Finite-group averages of the six latent edges before the first message."""
    base = ROOT/"joint/results"
    if family=="student":
        base = base/"student"
    with np.load(base/"adjusted/draws.npz") as draws:
        mu = draws["mu_index"]*draws["step"]
    return mu[:,:,~np.eye(3,dtype=bool)].mean(-1)


def analyze(out=RESULTS,dest=DEST):
    p, ties = states(dest)
    side=signs(p,ties[:,None])
    results,rows,groups=aggregate(p,side)
    for family in ("student","gaussian"):
        means=initial_means(family)
        for group,v in zip(groups,means.T,strict=True):
            group[family+"_mu0_mean"]=float(v.mean())
            group[family+"_mu0_lo"],group[family+"_mu0_hi"]=np.quantile(v,[.025,.975])
            group[family+"_mu0_in_band"]=float((abs(v)<=.1+1e-12).mean())
    amb=ambiguity(p[:,-1])
    results["sensitivity"]={}
    for tol in sorted({r["tolerance_pp"] for r in amb}):
        sub=[r for r in amb if r["tolerance_pp"]==tol]
        results["sensitivity"][str(tol)]={str(label):dict(
            certain=sum(r["certain"]==label for r in sub),
            possible=sum(label in r["possible"].split(",") for r in sub)) for label in LABELS}
    ratings=[]
    for (g,t), phase in np.ndenumerate(classify(side)):
        ratings.append(dict(group=g+1,round=t,phase=LABELS[phase],signs=signature(side[g,t]),
            **{f"{actor}_{i+1}":round(100*p[g,t,r,i],6)
               for r,actor in enumerate(NAMES) for i in range(3)}))
    out.mkdir(parents=True,exist_ok=True)
    for fname,table in (("trajectory",rows),("groups",groups),("ambiguity",amb),("ratings",ratings)):
        write_csv(out/(fname+".csv"),table)
    (out/"summary.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
    return results


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,default=RESULTS)
    args=ap.parse_args()
    print(json.dumps(analyze(args.out),indent=2))
