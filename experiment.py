"""Would the proposed experiment work? A simulation of the three-version test.  usage: experiment.py OUT_DIR   (needs feed.json)

Before a session a person says how long they want it to be (W minutes). Distance = |ln(minutes spent / W)|.
Each person has six sessions in each version: nothing added, a silent wait every three minutes, the same wait with a question.
Left alone, a session lasts W x exp(the person's tendency to overrun + scatter). At every pause the person may press "stop".
The accounts differ in how often people do that before and after their wished time is over:
    a missing choice   the question makes people stop, but only once the wished time is over
    mere nagging       the question makes people stop at any pause, whatever they had wished
Two tests, both needed:
    distance   the question brings people closer to their wish than the wait does
    timing     when asked, people stop at a larger share of pauses after the wished time than before it (a log-rank type score)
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
OVER = float(np.log(1.82))  # sessions run 82 percent over the wish, the estimate for a short-drama app (Bao 2025)
SPREAD, EVERY, SESSIONS = 0.4, 3.0, 6  # spread of people's tendencies; minutes between pauses; sessions per person and version
WISH = (np.log(10), 0.5)  # wished minutes: around 10
r = np.random.default_rng(3)


def sessions(shape, before, after, over=OVER, spread=SPREAD, own=None, rng=r):
    """Play sessions. before, after: chance of stopping at a pause before and after the wished time is over."""
    own = rng.normal(over, spread, (*shape[:-1], 1)) if own is None else own
    W = np.exp(rng.normal(*WISH, shape))
    alone = W * np.exp(own + rng.normal(0, NOISE, shape))  # when they would leave by themselves
    early = np.floor(np.minimum(alone, W) / EVERY).astype(int)  # pauses met before the wished time is over
    late = np.floor(alone / EVERY).astype(int) - early
    draw = lambda p: rng.geometric(p, shape) if p > 0 else np.full(shape, 1 << 40)
    a, b = draw(before), draw(after)
    stop_early, stop_late = a <= early, (a > early) & (b <= late)
    spent = np.where(stop_early, EVERY * a, np.where(stop_late, EVERY * (early + b), alone))
    return {"x": np.log(spent / W), "stops": (stop_early, stop_late), "pauses": (np.minimum(a, early), np.where(stop_early, 0, np.minimum(b, late)))}


def chance(share, everywhere=False):
    """The chance of stopping at a pause that removes this share of the average overrun."""
    if share == 0:
        return 0.0
    big = (200_000, 1)
    left = lambda p: sessions(big, p if everywhere else 0.0, p, rng=np.random.default_rng(7))["x"].mean() / OVER
    lo, hi = 0.0, 1.0
    for _ in range(18):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if left(mid) > 1 - share else (lo, mid)
    return (lo + hi) / 2


def timing(s):
    """One score per run: do stops come at a larger share of pauses after the wished time than before it?"""
    (sb, sa), (nb, na) = ([y.sum(2) for y in s[k]] for k in ("stops", "pauses"))  # one row per person
    rate = ((sb + sa).sum(1) / (nb + na).sum(1))[:, None]
    part = (na.sum(1) / (nb + na).sum(1))[:, None]
    u = (1 - part) * (sa - rate * na) - part * (sb - rate * nb)
    return u.sum(1) / np.sqrt(np.maximum((u ** 2).sum(1), 1e-12))


def trial(people, wait, question, over=OVER, spread=SPREAD, runs=400):
    """wait, question: (chance of stopping before the wished time, and after it) at a pause."""
    shape = (runs, people, SESSIONS)
    own = r.normal(over, spread, (runs, people, 1))
    a, b, c = (sessions(shape, *p, own=own) for p in ((0, 0), wait, question))
    d = [np.abs(s["x"]).mean(2) for s in (a, b, c)]
    diff = d[1] - d[2]
    closer = (stats.ttest_1samp(diff, 0, axis=1).pvalue < 0.05) & (diff.mean(1) > 0)
    timed = timing(c) > 1.96
    return {"nothing": d[0].mean(), "wait": d[1].mean(), "question": d[2].mean(), "closer": closer.mean(), "timed": timed.mean(), "found": (closer & timed).mean()}


P = {s: chance(s) for s in (0.25, 0.35, 0.5)}
NAG = chance(0.25, everywhere=True)
res = {"noise_sd_log": NOISE, "overrun_log": OVER, "sessions_per_version": SESSIONS, "stop_chance": {"nagging": NAG, **{str(k): v for k, v in P.items()}}}
res["accounts"] = {  # what each account predicts, with 400 people
    "nothing is lost": trial(400, (0, 0), (0, 0), over=0.0, spread=0.0),
    "a halt is enough": trial(400, (0, P[0.5]), (0, P[0.5])),
    "a missing choice": trial(400, (0, P[0.25]), (0, P[0.5])),
    "a weak will": trial(400, (0, 0), (0, 0)),
    "mere nagging": trial(400, (0, 0), (NAG, NAG)),
}
print("chance of stopping at a pause:", {k: round(v, 3) for k, v in res["stop_chance"].items()})
for k, x in res["accounts"].items():
    print(f"{k:<17} distance: nothing {x['nothing']:.2f}, wait {x['wait']:.2f}, question {x['question']:.2f}; closer {x['closer']:.0%}, timed {x['timed']:.0%}, both {x['found']:.0%} of runs")
res["power"] = []
for people in (50, 100, 200, 400):
    for total, more in ((0.35, 0.1), (0.5, 0.25)):  # the wait removes a quarter of the overrun, the question this much more
        x = trial(people, (0, P[0.25]), (0, P[total]))
        res["power"].append({"people": people, "question_removes": more, "power": x["found"]})
        print(f"{people} people, question removes a further {more:.0%} of the overrun: found in {x['found']:.0%} of runs")
save(OUT, "experiment", res)
