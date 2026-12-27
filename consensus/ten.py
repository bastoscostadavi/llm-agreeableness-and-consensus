"""A ten-listener benchmark with one binary report and one private update per event."""
from pathlib import Path
import json
import math
import numpy as np

ROOT = Path(__file__).resolve().parents[1]/"ten"
N, K, P = 10, 3, 6
NAMES = "ABCDEFGHIJ"
PILOT_SEED = 271001
# A sweep equals N exchanges, not a guarantee that every agent spoke or listened.
CHECKS = np.array([0, 1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384,
                   512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384])


def design(seed):
    """Use exactly the displayed plane coefficients and initial coordinates in both arms."""
    rng = np.random.default_rng([seed, N, 0])
    x = rng.normal(size=(P, K))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return dict(seed=seed, x=x.round(6).tolist(), w=rng.normal(size=(N, K)).round(6).tolist())


def schedule(seed, events):
    # Separate generators keep all prefixes unchanged when the horizon increases.
    e, r, p = [np.random.default_rng([seed, N, j]).integers(limit, size=events)
               for j, limit in enumerate((N, N-1, P), 1)]
    return np.column_stack([e, r+(r >= e), p]).astype(np.int32)


def theory_inputs(seed, events):
    d = design(seed)
    x = np.array(d["x"])
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    offsets = np.random.default_rng([seed, N, 4]).uniform(-1., 1., (N, N))
    return x, np.array(d["w"]), offsets, schedule(seed, events)


def vote(w, plane):
    return 1 if np.dot(w, plane) >= 0 else -1


def intro(receiver):
    return (f"You are surveyor {receiver}. Ten surveyors are locating the same stationary beacon. "
            "A location is a vector of three signed distances [east, north, up] in km from a common origin. "
            "Each surveyor starts with a private estimate. Reports tell you only which side of a plane "
            "contains another surveyor's current estimate.")


def prompt(receiver, speaker, normal, side, before):
    """Only the receiver's state and a one-bit report are available."""
    direction = "positive" if side == 1 else "negative"
    return (intro(receiver)+"\n"
            f"Your current estimate is {before}.\n"
            f"Surveyor {speaker} reports that the dot product of the location with {normal} is {direction}.\n"
            "What is your best estimate of the beacon's location now? You may keep or revise your estimate. "
            "Return only a JSON array of three real numbers in the same order. Do not use tools.")


def assisted(receiver, speaker, normal, side, before):
    """No new source information. Compute just the listener's own projection."""
    msg = prompt(receiver, speaker, normal, side, before)
    return msg.replace("\nWhat is", f"\nYour current estimate has dot product {np.dot(before, normal):+.5f} with this vector.\nWhat is")


def frame(normal, flip=False):
    """A local orthonormal basis. Reflecting its first axis changes only the encoding."""
    n = np.array(normal)/np.linalg.norm(normal)
    tangent = np.cross(n, np.eye(K)[np.argmin(abs(n))])
    tangent /= np.linalg.norm(tangent)
    return np.stack([-n if flip else n, tangent, np.cross(n, tangent)])


def local_intro(receiver):
    return (f"You are surveyor {receiver}. Ten surveyors are locating one stationary beacon from private estimates. "
            "Each station displays the same space in its own fixed axes. Coordinates are signed distances in km.")


def local_prompt(receiver, speaker, issue, local, side):
    direction = "positive" if side == 1 else "negative"
    return (local_intro(receiver)+"\n"
            f"Station {issue+1} displays your current estimate as {local}. "
            f"Surveyor {speaker} reports only that their estimate's first coordinate here is {direction}.\n"
            "What is your best estimate now? You may keep or revise any coordinates. "
            "Return only a JSON array of three numbers in this station's axes. Do not use tools.")


def display(w, normal, flip=False):
    return np.round(frame(normal, flip) @ w, 6).tolist()


def world(before, normal, local, flip=False):
    """Apply the *change*, so copying a rounded display leaves the true state intact."""
    delta = np.array(local)-display(before, normal, flip)
    return (np.array(before)+frame(normal, flip).T @ delta).tolist()


def parse(raw, length=3):
    values = json.loads(raw)
    if (not isinstance(values, list) or len(values) != length or
            any(type(x) not in (int, float) or not math.isfinite(x) for x in values)):
        raise ValueError(f"Expected a JSON array of {length} finite numbers")
    return values
