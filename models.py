"""Two models of what repetition does to stopping: it only gets harder, or it can lock.  usage: models.py OUT_DIR

One person, one residue h between 0 and 1: how strongly acting on the pull has become second nature. At every swipe:
    pause    with probability q = logistic((v (1 - h) - c) / T)      v worth of stopping to think, c its cost, T noise
    stop     with probability s, but only if there was a pause
    learn    h rises to h + a (1 - h) after going on, and falls to h (1 - b) after stopping
That residue makes a pause less likely is ASSUMED here. It is the step both of al-Ghazali's descriptions (Ihya 4:367) share.
The two models are the same equations with different numbers: "harder" has one resting place, "locked" has two.
An aid (someone else puts the question, so c = 0) runs on one swipe in five for a while and is then taken away.
"""
import sys

import numpy as np

from common import save

OUT = sys.argv[1]
A, B = 0.02, 0.06
logistic = lambda x: 1 / (1 + np.exp(-x))
GRID = np.concatenate([[0], logistic(np.linspace(-16, 16, 4000)), [1]])  # both ends included and very fine near them: firm locks sit there


def resting_places(T, c, s, a=A, b=B, v=1.0, grid=GRID, feedback=1.0):
    """Number of values of h that the average person settles at. Arguments may be arrays (one entry per person)."""
    T, c, s, a, b, v = (np.atleast_1d(np.asarray(x, float))[:, None] for x in (T, c, s, a, b, v))
    h = grid[None, :]
    q = logistic((v * (1 - feedback * h) - c) / T)
    drift = a * (1 - h) * (1 - q * s) - q * s * b * h
    up = np.sign(drift)
    return ((up[:, :-1] > 0) & (up[:, 1:] < 0)).sum(1)


def simulate(T, c, s, before=500, aid=1000, after=(2500,), every=5, people=4000, seed=1, spread=0.12):
    """Each person's chance of pausing WITHOUT help: before the aid, at its end, and a number of swipes after it is gone."""
    r = np.random.default_rng(seed)
    v = 1 + r.normal(0, spread, people)
    h = np.full(people, 0.97)
    marks = {before - 1: "before", before + aid - 1: "end_of_aid", **{before + aid + n - 1: n for n in after}}
    seen = {"v": v}
    for t in range(-1500, max(marks) + 1):  # the first 1,500 swipes let everyone settle
        free = logistic((v * (1 - h) - c) / T)
        if t in marks:
            seen[marks[t]] = free.copy()
        q = logistic(v * (1 - h) / T) if (before <= t < before + aid and t % every == 0) else free
        stop = (r.random(people) < q) & (r.random(people) < s)
        h = np.where(stop, h * (1 - B), h + A * (1 - h))
    return seen


rarely = lambda x: (x < 0.2).mean()
mostly = lambda x: (x > 0.8).mean()


def summary(T, c, s):
    x = simulate(T, c, s)
    start, end_aid, late = x["before"], x["end_of_aid"], x[2500]
    return {
        "before": start.mean(), "end_of_aid": end_aid.mean(), "long_after": late.mean(),
        "rarely": rarely(late), "between": 1 - rarely(late) - mostly(late), "mostly": mostly(late),
        "changed": (np.abs(late - start) > 0.2).mean(),  # each person against their own earlier level
        "people_with_two_resting_places": (resting_places(T, c, s, v=x["v"]) > 1).mean(),
        "histogram": {k: np.histogram(y, bins=20, range=(0, 1))[0] / len(y) for k, y in (("before", start), ("end_of_aid", end_aid), ("long_after", late))},
    }


CASES = {"harder": {"T": 0.20, "c": 0.50}, "locked": {"T": 0.06, "c": 0.36}, "harder_cheap": {"T": 0.25, "c": 0.36}, "harder_costly": {"T": 0.25, "c": 0.70}}
res = {"parameters": {"a": A, "b": B, "v": 1.0, "spread_v": 0.12, "s": 0.36, **CASES}}
for name in CASES:
    p = res["parameters"][name]
    res[name] = {"resting_places": int(resting_places(p["T"], p["c"], 0.36)[0]), **summary(p["T"], p["c"], 0.36)}
    x = res[name]
    print(f"{name:<14} resting places {x['resting_places']} | unaided pausing {x['before']:.0%} -> {x['end_of_aid']:.0%} -> {x['long_after']:.0%} | rarely/between/mostly {x['rarely']:.0%}/{x['between']:.0%}/{x['mostly']:.0%} | people with two resting places {x['people_with_two_resting_places']:.0%}")

# The locked model again: does the pausing group last, and does a weak or a short aid do anything?
T, c = CASES["locked"]["T"], CASES["locked"]["c"]
later = simulate(T, c, 0.36, after=(10_000, 40_000))
res["locked_checks"] = {
    "mostly_after_10000": mostly(later[10_000]), "mostly_after_40000": mostly(later[40_000]),
    "rarely_after_weak_aid": rarely(simulate(T, c, 0.36, every=20)[2500]),  # the question at one swipe in twenty instead of five
    "rarely_after_short_aid": rarely(simulate(T, c, 0.36, aid=100)[2500]),  # 100 swipes of help instead of 1,000
}
print({k: round(float(x), 3) for k, x in res["locked_checks"].items()})

# How special is locking? Draw the numbers blindly and count. The answer depends on the ranges, so a second range for T is shown.
r = np.random.default_rng(11)
N = 20_000
a = 10 ** r.uniform(-3, -1, N)
draw = dict(a=a, b=a * 10 ** r.uniform(-1, 1, N), s=r.uniform(0.05, 0.95, N), T=r.uniform(0.02, 0.3, N), c=r.uniform(0, 1, N))


def places(d, **more):
    n = np.concatenate([resting_places(**{k: x[i:i + 500] for k, x in d.items()}, **more) for i in range(0, N, 500)])
    assert n.min() >= 1, "every version must settle somewhere"
    return n


res["blind_draws"] = {
    "n": N,
    "can_lock": (places(draw) > 1).mean(),
    "can_lock_without_feedback": (places(draw, feedback=0.0) > 1).mean(),
    "can_lock_if_chance_is_small": (places({**draw, "T": 0.02 + (draw["T"] - 0.02) * 0.08 / 0.28}) > 1).mean(),  # T from 0.02 to 0.1
}
print(res["blind_draws"])
save(OUT, "models", res)
