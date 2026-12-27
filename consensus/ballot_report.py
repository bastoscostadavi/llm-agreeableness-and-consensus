"""Score both locked forecasts. Report reaction patterns and rankings without imputing ties."""
import hashlib
import json
from collections import Counter
from math import comb
import numpy as np

from .ballot_fit import BASE, PANELS, metrics, infer, predict
from .fit import write_csv
from .ten import N, NAMES
from .ten_ballot import PAIRS, coords
from .ten_run import read, replay


def changed(event):
    return int(event["before"] != event["after"])


def consistent_probability(counts, total_moves):
    """Exact conditional probability under independent exchangeable binary revision decisions."""
    ways = Counter({0:1})
    for m in counts:
        if m:
            ways.update({k+m:n for k,n in ways.items()})
    return ways[total_moves]/comb(sum(counts),total_moves)


def score(arm, spec, rows):
    fname = dict(free="forecast",poll="poll_forecast",repeat="repeat_forecast")[arm]
    data = json.loads((BASE/(fname+".json")).read_text())
    if arm == "repeat":
        cut = 0
        forecasts = data
    else:
        cut = data["cut"]
        digest = hashlib.sha256(json.dumps(rows[:N+cut],sort_keys=True).encode()).hexdigest()
        if digest != data["prefix_sha256"] or data["horizon"] != len(rows)-N:
            raise ValueError("Forecast does not match transcript")
        forecasts = {k:v["forecast"][str(data["horizon"])] for k,v in data["models"].items()}
        if arm == "free":
            # Retrospective alternative only. The locked forecasts are read verbatim above.
            _, sample = infer(rows[N:N+cut])
            forecasts["persistent_listener_posthoc"] = predict(
                spec, rows[:N+cut], len(rows)-N, sample, persistent=True)[str(len(rows)-N)]
    x = np.array(replay(spec,rows[:N+cut]).w)
    y = np.array(replay(spec,rows).w)
    forecasts["persistence"] = dict(mean_shares=x,moves=0,**metrics(x))
    out = []
    for model,result in forecasts.items():
        out.append(dict(panel=arm,model=model,cut=cut,observed_moves=sum(map(changed,rows[N+cut:])),
                        predicted_moves=result.get("moves",result.get("expected_moves")),
                        observed_overlap=metrics(y)["overlap"],forecast_overlap=result["overlap"],
                        rmse_pp=np.sqrt(np.mean((y-result["mean_shares"])**2)),
                        predicted_strict=result["strict"],predicted_unanimity=result["ranked"],
                        predicted_mixed=result.get("mixed_listeners"),outside=result.get("outside",0)))
    return out


def summarize(arm,spec,rows):
    sim = replay(spec,rows[:N],len(rows))
    events = rows[N:]
    stats, trajectory = [], []

    def observe(step):
        shares = np.asarray(sim.w)
        w = coords(shares)
        norm = np.linalg.norm(w,axis=1)
        valid = norm > 1e-12
        z = w[valid]/norm[valid,None]
        n = len(z)
        # If any agent gives all equal shares, the full-vector cosine is undefined.
        active = (np.sum(z.sum(0)**2)-n)/(n*(n-1)) if n>1 else None
        trajectory.append(dict(panel=arm,step=step,nonzero=n,C_w=active if n==N else None,
                               C_w_nonzero=active,**metrics(shares)))

    observe(0)
    for t,ev in enumerate(events,1):
        if sim.accept(ev["raw"]) != ev:
            raise ValueError("Replay failed")
        i,j = PAIRS[ev["issue"]]
        pre, post = (np.array(ev[q]) for q in ("before","after"))
        margin = ev["vote"]*(pre[i]-pre[j])
        delta = ev["vote"]*((post[i]-post[j])-(pre[i]-pre[j]))
        stats.append(dict(panel=arm,step=t,listener=ev["listener"],speaker=ev["speaker"],
                          moved=changed(ev),source_tie=ev["tie"],margin=margin,
                          signed_change=delta,max_change=float(np.max(abs(post-pre)))))
        observe(t)
    individuals = []
    for name in NAMES:
        v = [r["moved"] for r in stats if r["listener"]==name]
        individuals.append(dict(panel=arm,listener=name,listens=len(v),moves=sum(v),
                                mixed=int(0<sum(v)<len(v)),decisions="".join(map(str,v))))
    m = sum(r["moved"] for r in stats)
    counts = [r["listens"] for r in individuals]
    result = dict(panel=arm,moves=m,unchanged=len(events)-m,always=sum(r["moves"]==r["listens"]>0 for r in individuals),
                  never=sum(r["moves"]==0<r["listens"] for r in individuals),
                  mixed=sum(r["mixed"] for r in individuals),
                  later_decisions=sum(max(0,m-1) for m in counts),
                  matches_first=sum(r["decisions"][1:].count(r["decisions"][0])
                                    for r in individuals if r["listens"]),
                  conditional_p_all_or_none=consistent_probability(counts,m),
                  ties_sent=sum(r["source_tie"] for r in stats),
                  moves_excluding_tied_senders=sum(r["moved"] and not r["source_tie"] for r in stats),
                  strict_disagreements=sum(r["margin"]<0 and not r["source_tie"] for r in stats),
                  aligned_revisions=sum(r["signed_change"]>0 for r in stats),
                  agreeing_revisions=sum(r["margin"]>0 and r["moved"] for r in stats))
    return result,individuals,stats,trajectory


def study():
    out = BASE/"results"
    out.mkdir(exist_ok=True,parents=True)
    all_rows = {k:[] for k in ("activity","listeners","exchanges","trajectory","scores")}
    for arm,path in PANELS.items():
        spec, rows = read(path)
        result, individuals, stats, trajectory = summarize(arm,spec,rows)
        all_rows["activity"].append(result)
        all_rows["listeners"].extend(individuals)
        all_rows["exchanges"].extend(stats)
        all_rows["trajectory"].extend(trajectory)
        all_rows["scores"].extend(score(arm,spec,rows))
    for name,rows in all_rows.items():
        write_csv(out/(name+".csv"),rows)


if __name__ == "__main__":
    study()
