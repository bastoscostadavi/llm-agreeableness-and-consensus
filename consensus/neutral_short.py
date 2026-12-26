"""Forward simulations using the Luna task geometry, openings and interaction schedules."""
import argparse
from pathlib import Path

import numpy as np

from .fit import write_csv
from .initial_trust import panels, roll, signs


def short(root,out,replicates=1024):
    data=panels(root)
    n=len(data["state"])
    rng=np.random.default_rng(31712)
    noise=rng.uniform(-1,1,(replicates,n,3,3))
    ties=data["ties"]
    def unanimous(p):
        s=signs(p,ties)
        return (s==s[...,:1,:]).all(-2)
    split=~unanimous(data["state"][:,0])
    rows=[]
    for mu in (-.4,-.2,0.,.2,.4):
        for a in (-.5,0.,.2,.4,.6,.8,1.,1.5,2.):
            # The same uniform offsets are used in every setting.
            path=roll(data,-mu,a=np.full(replicates,a),noise=noise,autonomous=True)
            for t in (3,6,9):
                outcome=unanimous(path[:,:,t])
                rows.append(dict(mean_mu=mu,a=a,round=t,repeats=replicates,groups=n,
                    split_at_open=int(split.sum()),unanimous=outcome.mean(),
                    resolved=outcome[:,split].mean(),full=outcome.all(-1).mean()))
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/"short.csv",rows)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=Path("initial_trust/groups"))
    ap.add_argument("--out",type=Path,default=Path("neutral/results"))
    args=ap.parse_args()
    short(args.root,args.out)
