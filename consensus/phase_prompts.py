"""Analyze matched historical credibility prompts separately from the population fit."""
import numpy as np

from .fit import write_csv
from .joint import CONDITIONS, Fit, Kernel, cohort
from .map_surface import OUT
from .phase_fit import PhaseGrid, estimates, priors


def run(out=OUT):
    grid = PhaseGrid()
    kernel = Kernel()
    rows = []
    for arm in CONDITIONS:
        data = cohort(arm)
        fit = Fit(kernel,data,grid,robust=True,folds=False)
        s = estimates(fit, {"both":priors(grid)["both"]})["both"]
        first = data["shown"].copy()
        first[:,3:] = False
        signed = (data["post"]-data["pre"])[first]*data["vote"][first]
        row = dict(condition=arm, first_count=len(signed), toward=int((signed>0).sum()),
                   away=int((signed<0).sum()), unchanged=int((signed==0).sum()),
                   p_neutral_band=s["p_center_near_zero"])
        for key in ("center","a"):
            row[key] = s[key]["mean"]
            for j,q in enumerate(("p025","p05","p50","p95","p975")):
                row[key+"_"+q] = s[key]["quantiles"][j]
        rows.append(row)
        print(row,flush=True)
    write_csv(out/"prompts.csv",rows)


if __name__ == "__main__":
    run()
