"""Calibrate a one-time forecast briefing on independent three-round groups."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtri, ndtr

from .fit import write_csv
from .model import responses
from .triads import NAMES, init, load, vote

OFFSETS = (0., .45, -.45, -.45, .45, 0.)


def start(path, kind, offset=0.):
    pilot = kind == "calibration"
    offsets = OFFSETS if pilot else [offset]*12
    records = [dict(offset=b,equal=kind=="equal",pilot=pilot) for b in offsets]
    if kind in ("paired","adjusted"):
        for record in records:
            record["paired"]=True
    init(path/kind,len(offsets),13101 if pilot else 12101,records)


def invert(pre, side, post, shifts=(0.,), limit=1.):
    """Invert the unit-gain update from one fresh issue per directed edge."""
    grid = np.arange(-round(100*limit), round(100*limit)+1)/100
    z = ndtri(np.clip(np.asarray(pre),1e-6,1-1e-6)).ravel()[None,:,None]
    s = np.asarray(side).ravel()[None,:,None]
    h = s*z+np.array(shifts)[:,None,None]
    fw,_,fc,_ = responses(h,grid[None,None,:]/np.sqrt(2))
    pred = ndtr((z+s*fw/2)/np.sqrt(1+fc/4))
    loss = (pred-np.asarray(post).ravel()[None,:,None])**2
    return grid[loss.argmin(-1)].reshape(len(shifts),*np.shape(pre))


def encounters(path):
    rows = []
    for group in sorted(path.glob("g[0-9]*")):
        d,h,_ = load(group)
        for t,step in enumerate(d["rounds"][:3]):
            for r,evt in enumerate(step):
                if not evt["shown"]:
                    continue
                e,i=evt["speaker"],evt["issue"]
                prior=d.get("assigned_mu",[[None]*3]*3)[r][e]
                s=vote(d,h[t],e,i)
                rows.append(dict(group=group.name,listener=NAMES[r],speaker=NAMES[e],
                    offset=d.get("briefing",{}).get("offset"),assigned_mu=prior,
                    step=t+1,pre=h[t][r][i],side=s,post=h[t+1][r][i],
                    toward=s*(h[t+1][r][i]-h[t][r][i])))
    if not rows or len(rows)%6:
        raise ValueError("Need complete groups")
    for limit in (1,2):
        mus=invert(*[np.array([row[k] for row in rows])/scale for k,scale in
                     [("pre",100),("side",1),("post",100)]],limit=limit)[0]
        for row,mu in zip(rows,mus):
            row[f"mu_{limit}"]=mu
            row[f"q_{limit}"]=ndtr(-mu/np.sqrt(2))
    return rows


def calibrate(root,out):
    rows=encounters(root/"calibration")
    x=np.array([r["offset"] for r in rows]).reshape(-1,6)[:,0]
    if not np.array_equal(x,OFFSETS):
        raise ValueError("Calibration settings differ from plan")
    y=np.array([r["mu_1"] for r in rows]).reshape(-1,6).mean(1)
    slope,intercept=np.polyfit(x,y,1)
    if slope>0:
        offset=round(float(np.clip(-intercept/slope,x.min(),x.max())),2)
    else:
        offset=float(min(set(OFFSETS),key=lambda b:(abs(y[x==b].mean()),abs(b),b)))
    result=dict(group_means=y.tolist(),assignments=x.tolist(),slope=float(slope),
                intercept=float(intercept),offset=offset)
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/"calibration_edges.csv",rows)
    (out/"calibration.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


def recalibrate(root,out):
    """Estimate the population offset from paired prompts before seeing new groups."""
    rows=encounters(root/"paired")
    if len(rows)!=72 or any(row["offset"]!=0 for row in rows):
        raise ValueError("Expected 12 paired groups with zero assigned offset")
    x=np.array([row["assigned_mu"] for row in rows])
    y=np.array([row["mu_1"] for row in rows])
    slope,intercept=np.polyfit(x,y,1)
    if slope<=0:
        raise ValueError("Nonpositive calibration slope")
    offset=round(float(np.clip(-intercept/slope,-.8,.8)),2)
    result=dict(slope=float(slope),intercept=float(intercept),offset=offset)
    out.mkdir(parents=True,exist_ok=True)
    (out/"recalibration.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=["calibration","calibrate","main","equal","paired",
                                     "recalibrate","adjusted"])
    ap.add_argument("--root",type=Path,default=Path("neutral"))
    args=ap.parse_args()
    if args.action in ("calibrate","main"):
        result=calibrate(args.root,args.root/"results")
        print(result)
        if args.action=="main":
            start(args.root,"main",result["offset"])
    elif args.action in ("recalibrate","adjusted"):
        result=recalibrate(args.root,args.root/"results")
        print(result)
        if args.action=="adjusted":
            start(args.root,"adjusted",result["offset"])
    else:
        start(args.root,args.action)
