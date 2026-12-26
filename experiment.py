"""Would the proposed experiment work? A simulation of the three-version test.  usage: experiment.py OUT_DIR   (needs feed.json)

Before a session a person says how long they want it to be (W minutes). Distance = |ln(minutes spent / W)|.
Each person has six sessions in each version: nothing added, a silent wait every three minutes, the same wait with a question.
Left alone, a session lasts W x exp(the person's tendency to overrun + scatter). At every pause the person may press "stop".
The accounts differ in how often people do that before and after their wished time is over:
    a missing choice   the question makes people stop, but only once the wished time is over
    mere nagging       the question makes people stop at any pause, whatever they had wished
    growing nagging    the same, but each question annoys a little more than the one before
Two tests, both needed:
    distance   the question brings people closer to their wish than the wait does
    timing     when asked, people stop more often at a pause after the wished time than at an equally late pause before it
               (a log-rank type score that only compares pauses with the same number in the session)
Two readings of "82 percent over the wish", the estimate for a short-drama app (Bao 2025, who compared averages):
    typical    the middle session runs 82 percent over
    average    all sessions together take 82 percent more time than wished; with this much scatter the middle session then hits the wish
All effect sizes are ASSUMPTIONS, chosen to see what the tests can and cannot tell apart. The scatter is the spread of session
length within one person in the KuaiRand logs, which is probably wider than the spread around a stated wish.
"""
import json
import pathlib
import sys

import numpy as np
from scipy import stats

from common import save

OUT = sys.argv[1]
NOISE = json.loads((pathlib.Path(OUT) / "feed.json").read_text())["session_minutes"]["within_person_sd_log"]
SPREAD, EVERY, SESSIONS = 0.4, 3.0, 6  # spread of people's tendencies; minutes between pauses; sessions per person and version
OVER = {"typical": float(np.log(1.82))}
OVER["average"] = OVER["typical"] - (NOISE**2 + SPREAD**2) / 2  # the mean of exp(normal) lies above its middle
WISH = (np.log(10), 0.5)  # wished minutes: around 10
PAUSES = 100  # the timing test looks at the first 100 pauses of a session, five hours
r = np.random.default_rng(3)


def sessions(shape, before, after, over=OVER["typical"], spread=SPREAD, own=None, grow=0.0, rng=r):
    """Play sessions. before, after: chance of stopping at a pause before and after the wished time is over.
    grow: instead, stop at the k-th pause with chance grow x k, whatever the wish."""
    own = rng.normal(over, spread, (*shape[:-1], 1)) if own is None else own
    W = np.exp(rng.normal(*WISH, shape))
    alone = W * np.exp(own + rng.normal(0, NOISE, shape))  # when they would leave by themselves
    early = np.floor(np.minimum(alone, W) / EVERY).astype(int)  # pauses met before the wished time is over
    every = np.floor(alone / EVERY).astype(int)
    if grow:
        stay = np.cumprod(1 - np.minimum(grow * np.arange(1, 2001), 1))
        k = np.searchsorted(-stay, -rng.random(shape), side="left") + 1
    else:
        draw = lambda p: rng.geometric(p, shape) if p > 0 else np.full(shape, 1 << 40)
        a, b = draw(before), draw(after)
        k = np.where(a <= early, a, early + b)
    stopped = k <= every
    spent = np.where(stopped, EVERY * np.where(stopped, k, 0), alone)
    return {"x": np.log(spent / W), "spent": spent, "wish": W, "stop": np.where(stopped, k, 0), "met": np.where(stopped, k, every), "early": early}


def chance(share, reading="typical", kind="after"):
    """The chance of stopping at a pause that removes this share of the overrun."""
    big, over = (200_000, 1), OVER[reading]

    def left(p):
        s = sessions(big, p if kind == "any" else 0.0, p, over=over, grow=p if kind == "grow" else 0.0, rng=np.random.default_rng(7))
        return s["x"].mean() if reading == "typical" else s["spent"].sum() / s["wish"].sum() - 1

    full, lo, hi = left(0.0), 0.0, 1.0
    for _ in range(18):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if left(mid) / full > 1 - share else (lo, mid)
    return (lo + hi) / 2


def timing(s):
    """One score per run: at equally late pauses, do people stop more often when the wished time is over?"""
    runs, people, n = s["stop"].shape
    cell = np.repeat(np.arange(runs * people), n)
    stop, met, early = (s[k].ravel() for k in ("stop", "met", "early"))
    u = np.zeros((runs, people))
    count = lambda pick: np.bincount(cell[pick], minlength=runs * people).reshape(runs, people)
    for k in range(1, PAUSES + 1):
        at = met >= k
        cell, stop, met, early = cell[at], stop[at], met[at], early[at]
        after, now = k > early, stop == k
        na, nb, sa, sb = count(after), count(~after), count(after & now), count(~after & now)
        total = np.maximum((na + nb).sum(1), 1)
        rate, part = ((sa + sb).sum(1) / total)[:, None], (na.sum(1) / total)[:, None]
        u += (1 - part) * (sa - rate * na) - part * (sb - rate * nb)
    return u.sum(1) / np.sqrt(np.maximum((u**2).sum(1), 1e-12))


def trial(people, wait, question, over=OVER["typical"], spread=SPREAD, grow=0.0, runs=400):
    """wait, question: (chance of stopping before the wished time, and after it) at a pause."""
    shape = (runs, people, SESSIONS)
    own = r.normal(over, spread, (runs, people, 1))
    a, b = (sessions(shape, *p, own=own) for p in ((0, 0), wait))
    c = sessions(shape, *question, own=own, grow=grow)
    d = [np.abs(s["x"]).mean(2) for s in (a, b, c)]
    diff = d[1] - d[2]
    closer = (stats.ttest_1samp(diff, 0, axis=1).pvalue < 0.05) & (diff.mean(1) > 0)
    timed = timing(c) > 1.96
    return {"nothing": d[0].mean(), "wait": d[1].mean(), "question": d[2].mean(), "closer": closer.mean(), "timed": timed.mean(), "found": (closer & timed).mean()}


P = {k: {s: chance(s, k) for s in (0.25, 0.35, 0.5)} for k in OVER}
NAG, GROW = chance(0.25, kind="any"), chance(0.25, kind="grow")
alone = sessions((1_000_000, 1), 0, 0, rng=np.random.default_rng(9))
res = {
    "noise_sd_log": NOISE, "overrun_log": OVER, "sessions_per_version": SESSIONS,
    "total_time_over_total_wish_if_typical": alone["spent"].sum() / alone["wish"].sum(),
    "stop_chance": {"nagging": NAG, "growing": GROW, **{str(k): v for k, v in P["typical"].items()}},
    "stop_chance_if_average": {str(k): v for k, v in P["average"].items()},
}
p = P["typical"]
res["accounts"] = {  # what each account predicts, with 400 people
    "nothing is lost": trial(400, (0, 0), (0, 0), over=0.0, spread=0.0),
    "a halt is enough": trial(400, (0, p[0.5]), (0, p[0.5])),
    "a missing choice": trial(400, (0, p[0.25]), (0, p[0.5])),
    "a weak will": trial(400, (0, 0), (0, 0)),
    "mere nagging": trial(400, (0, 0), (NAG, NAG)),
    "growing nagging": trial(400, (0, 0), (0, 0), grow=GROW),
}
print("chance of stopping at a pause:", {k: round(v, 4) for k, v in res["stop_chance"].items()})
for k, x in res["accounts"].items():
    print(f"{k:<17} distance: nothing {x['nothing']:.2f}, wait {x['wait']:.2f}, question {x['question']:.2f}; closer {x['closer']:.0%}, timed {x['timed']:.0%}, both {x['found']:.0%} of runs")
res["power"] = []
for reading, over in OVER.items():
    p = P[reading]
    for people in (50, 100, 200, 400):
        for total, more in ((0.35, 0.1), (0.5, 0.25)):  # the wait removes a quarter of the overrun, the question this much more
            x = trial(people, (0, p[0.25]), (0, p[total]), over=over)
            res["power"].append({"reading": reading, "people": people, "question_removes": more, "power": x["found"]})
            print(f"{reading} session over by 82%: {people} people, question removes a further {more:.0%}: found in {x['found']:.0%} of runs")
save(OUT, "experiment", res)
