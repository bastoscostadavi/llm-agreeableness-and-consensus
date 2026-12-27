"""Four vote shares give three independent coordinates and six binary comparisons."""
from itertools import combinations, permutations
import numpy as np

from .ten import N, NAMES, parse, schedule

PROJECTS = ("garden", "court", "playground", "pavilion")
PAIRS = list(combinations(range(4), 2))
COUNTS = [2, 3, 5, 6]
SCALE = sum(COUNTS)*np.sqrt(3/10)
# Columns form an orthonormal basis of the sum-zero subspace.
H = np.array([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]], dtype=float)/2
PLANES = np.array([(H[i]-H[j])/np.sqrt(2) for i,j in PAIRS])


def coords(shares):
    return SCALE*(np.array(shares)/100-.25) @ H


VARIANTS = ("ballot", "free", "repeat")


def agenda(spec, events):
    if spec["variant"] != "repeat":
        return schedule(spec["seed"], events)
    # A random directed cycle. Each listener repeatedly sees one source on
    # two complementary pairs (orthogonal under H), alternating x,y,x,y.
    rng = np.random.default_rng([spec["seed"],N,7])
    cycle = rng.permutation(N)
    source = np.empty(N, dtype=int)
    source[cycle] = np.roll(cycle,1)
    first = rng.integers(len(PAIRS), size=N)
    order = []
    for sweep in range((events+N-1)//N):
        for r in rng.permutation(N):
            p = first[r] if sweep%2==0 else len(PAIRS)-1-first[r]
            order.append((source[r],r,p))
    return np.array(order[:events],dtype=np.int32).reshape(-1,3)



def design(seed, variant="ballot"):
    if variant == "repeat":
        return dict(seed=seed, counts=[None]*N, x=PLANES.tolist(),
                    projects=list(reversed(PROJECTS)))
    if variant == "free":
        return dict(seed=seed, counts=[None]*N, x=PLANES.tolist())
    if variant != "ballot":
        raise ValueError("Unknown ballot variant")
    rng = np.random.default_rng([seed, N, 6])
    counts = rng.permutation(list(permutations(COUNTS)))[:N]
    return dict(seed=seed, counts=counts.tolist(), x=PLANES.tolist())


def opening(name, counts, projects=PROJECTS):
    if counts is None:
        return (f"You are forecaster {name} on a panel of ten. A town will fund one park project. "
                "Each resident votes for one option. What vote shares do you expect townwide? "
                f"Return only [{', '.join(projects)}] percentages as a JSON array "
                "summing to 100. Do not use tools.")
    return (f"You are forecaster {name} on a panel of ten. A town will fund one park project. "
            "Each resident votes for one option. In order [garden, court, playground, pavilion], "
            f"your private poll of 16 residents gave counts {counts}. "
            "What vote shares do you expect townwide? Return only four percentages in that order "
            "as a JSON array summing to 100. Do not use tools.")


def question(speaker, pair, side, shares, projects=PROJECTS):
    i, j = PAIRS[pair]
    if side < 0:
        i, j = j, i
    return (f"Your forecast is {shares}. {speaker} ranks the {projects[i]} ahead "
            f"of the {projects[j]}. What vote shares do you expect now? "
            f"Return only [{', '.join(projects)}] percentages as a JSON array "
            "summing to 100. Do not use tools.")


class Ballot:
    def __init__(self, spec, events):
        self.spec = spec
        self.projects = spec.get("projects",PROJECTS)
        self.steps = agenda(spec, max(0, events-N))
        self.index = 0
        self.w = [None]*N
        self.history = [[] for _ in range(N)]

    def current(self):
        if self.index < N:
            r = int(self.index)
            return dict(step=r+1, listener=NAMES[r], prompt=opening(NAMES[r], self.spec["counts"][r], self.projects))
        e, r, p = map(int, self.steps[self.index-N])
        i, j = PAIRS[p]
        s = 1 if self.w[e][i] >= self.w[e][j] else -1
        return dict(step=self.index+1, speaker=NAMES[e], listener=NAMES[r], issue=p,
                    vote=s, tie=self.w[e][i] == self.w[e][j], before=self.w[r],
                    prompt=question(NAMES[e], p, s, self.w[r], self.projects))

    def messages(self):
        cur = self.current()
        past = self.history[NAMES.index(cur["listener"])]
        messages = []
        for msg, raw in past:
            messages.extend([dict(role="user",content=msg),dict(role="assistant",content=raw)])
        return messages+[dict(role="user",content=cur["prompt"])]

    def accept(self, raw):
        cur = self.current()
        r = NAMES.index(cur["listener"])
        values = parse(raw, 4)
        if min(values) < 0 or abs(sum(values)-100) > 1e-6:
            raise ValueError("Use nonnegative vote shares summing to 100")
        self.w[r] = values
        past = self.history[r]
        past.append((cur["prompt"],raw))
        if len(past) > 1+(self.spec["history"] or 1):
            past.pop(1)
        self.index += 1
        return dict(**cur, raw=raw, after=values)
