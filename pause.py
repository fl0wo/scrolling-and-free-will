"""What happens when people are asked (the "one sec" study; Gruning, Riedel & Lorenz-Spreen 2023, doi 10.1073/pnas.2213114120).

usage: pause.py ONE_SEC_DIR OUT_DIR      (main_dataset_beh.csv, dataset_exp.csv, dataset_survey.csv from osf.io/p4wy6)

Field study   280 people used an app for six weeks that interrupts the opening of apps they had picked, makes them wait a
              few seconds, and lets them turn back. Each row is one attempt: went ahead, or turned back.
Experiment    500 people watched four clips. All could skip a clip at any time. By chance they got nothing more, a message,
              a 10-second wait, or one of two versions that offered a way out BEFORE each clip.
Caution       The paper's Methods and its Results seem to swap the names of the last two conditions, so we report both as
              "a way out before the start" and never say which one was stronger.
"""
import sys

import numpy as np
import polars as pl
from scipy.stats import spearmanr

from common import check, ratio, save

SRC, OUT = sys.argv[1:3]
res = {}

# ---------------------------------------------------------------- 1. the experiment
e = pl.read_csv(f"{SRC}/dataset_exp.csv", separator=";", decimal_comma=True).select("cond", "skip")
check("people in the experiment", len(e), 500, 0)
skips = {c: e.filter(pl.col("cond") == c)["skip"].to_numpy() for c in range(1, 6)}
check("larger difference between a way-out condition and the wait, in clips", skips[5].mean() - skips[3].mean(), 0.57, 0.005)
check("smaller difference between a way-out condition and the wait, in clips", skips[4].mean() - skips[3].mean(), 0.30, 0.005)
names = {1: "nothing", 2: "message", 3: "wait", 4: "way_out_a", 5: "way_out_b"}
res["experiment"] = {names[c]: ratio(s, np.full(len(s), 4), 10 + c) for c, s in skips.items()}
way_out = np.concatenate([skips[4], skips[5]])
rng = np.random.default_rng(20)
boot = lambda s: s[rng.integers(0, len(s), (4000, len(s)))].mean(1) / 4
b0, bw, bo = boot(skips[1]), boot(skips[3]), boot(way_out)
part = (bw - b0) / (bo - b0)
res["experiment"]["way_out_both"] = ratio(way_out, np.full(len(way_out), 4), 21)
res["experiment"]["share_of_effect_from_waiting"] = {
    "est": (skips[3].mean() - skips[1].mean()) / (way_out.mean() - skips[1].mean()), "lo": np.percentile(part, 2.5), "hi": np.percentile(part, 97.5)}
gap = bo - bw
res["experiment"]["way_out_minus_wait"] = {"est": (way_out.mean() - skips[3].mean()) / 4, "lo": np.percentile(gap, 2.5), "hi": np.percentile(gap, 97.5)}

# ---------------------------------------------------------------- 2. the field study, as published
f = pl.read_csv(f"{SRC}/main_dataset_beh.csv", separator=";", infer_schema_length=20_000)
f = f.rename({"participantUuid": "who", "secondsSinceOneSecSetup": "t"}).with_row_index("i").sort(["who", "t", "i"])
f = f.with_columns((pl.col("action") == "dismissedAppOpening").alias("no"))
check("people in the field study", f["who"].n_unique(), 280, 0)
wk = f.group_by("week").agg(pl.len().alias("n"), pl.col("no").mean().alias("no")).sort("week")
check("attempts per person, week 1", wk["n"][0] / 280, 166, 0.5)
check("attempts per person, week 6", wk["n"][5] / 280, 105, 0.5)
check("turned back overall, percent", 100 * f["no"].mean(), 36, 0.6)
check("turned back in week 1, percent", 100 * wk["no"][0], 43, 0.6)
res["published"] = {"attempts_week1": wk["n"][0] / 280, "attempts_week6": wk["n"][5] / 280, "turned_back": f["no"].mean(), "turned_back_by_week": wk["no"].to_list(), "rows": len(f)}

# ---------------------------------------------------------------- 3. refusals that look logged twice
prev = lambda c: pl.col(c).shift(1).over("who")
after = lambda c: pl.col(c).shift(-1).over("who")
f = f.with_columns((pl.col("t") - prev("t")).alias("since"), prev("no").alias("prev_no"), (after("t") - pl.col("t")).alias("until"), after("no").alias("next_no"))
no = f.filter("no")
soon = no.filter(pl.col("until") < 5)
res["repeats"] = {"same_second": (no["until"] == 0).fill_null(False).mean(), "within_5s": len(soon), "of_those_again_refusals": soon["next_no"].mean()}
clean = {}
for s in (1, 5, 10):
    k = f.filter(~((pl.col("since") < s) & pl.col("prev_no") & pl.col("no")).fill_null(False))
    clean[s] = k
    res["repeats"][f"turned_back_if_dropped_within_{s}s"] = k["no"].mean()
k = clean[5].select("who", "t", "week", "no")


def share(x):
    a = x.group_by("who").agg(pl.col("no").sum().alias("a"), pl.len().alias("n")).sort("who")
    return a["a"].to_numpy(), a["n"].to_numpy()


res["field"] = {"attempts": len(k), "turned_back": ratio(*share(k), 30)}
res["field"]["by_week"] = [ratio(*share(k.filter(pl.col("week") == w)), 30 + w) for w in range(1, 7)]
res["field"]["weeks_3_to_6"] = ratio(*share(k.filter(pl.col("week") >= 3)), 38)
res["field"]["went_ahead_per_person_by_week"] = [(k.filter((pl.col("week") == w) & ~pl.col("no"))).height / 280 for w in range(1, 7)]

# ---------------------------------------------------------------- 4. does a refusal last?
x = k.sort(["who", "t"]).with_columns(pl.when(~pl.col("no")).then(pl.col("t")).alias("went")).with_columns(pl.col("went").backward_fill().over("who") - pl.col("t")).filter("no")
for minutes in (1, 10, 60):
    a = x.group_by("who").agg((pl.col("went") <= 60 * minutes).fill_null(False).sum().alias("a"), pl.len().alias("n")).sort("who")
    res["field"][f"undone_within_{minutes}_min"] = ratio(a["a"], a["n"], 40 + minutes)

# for comparison: how often does another opening follow within ten minutes of an opening that went ahead?
y = k.sort(["who", "t"]).with_columns(pl.when(~pl.col("no")).then(pl.col("t")).alias("went")).with_columns(pl.col("went").shift(-1).over("who").backward_fill().over("who").alias("next"))
y = y.filter(~pl.col("no")).group_by("who").agg((pl.col("next") - pl.col("t") <= 600).fill_null(False).sum().alias("a"), pl.len().alias("n")).sort("who")
res["field"]["opened_again_within_10_min_of_an_opening"] = ratio(y["a"], y["n"], 60)

# ---------------------------------------------------------------- 5. do heavy users turn back less?
one = k.filter(pl.col("week") == 1).group_by("who").agg(pl.len().alias("n"), pl.col("no").mean().alias("no")).filter(pl.col("n") >= 10).sort("who")
rho, p = spearmanr(one["n"].to_numpy(), one["no"].to_numpy())
z = np.arctanh(rho) + np.array([-1.96, 1.96]) / np.sqrt(len(one) - 3)
res["field"]["heavy_users"] = {"rho": rho, "p": p, "lo": np.tanh(z[0]), "hi": np.tanh(z[1]), "people": len(one)}

# ---------------------------------------------------------------- 6. what people said was wrong, in the first survey (new users)
q = pl.read_csv(f"{SRC}/dataset_survey.csv", separator=";", infer_schema_length=0, encoding="utf8-lossy")
new = q.filter(pl.col("new_old") == "1").filter(pl.col("problem").is_not_null() & (pl.col("problem") != "NA"))
res["survey"] = {"people": len(new)}
for key, text in (("automatic", "Automatic consumption"), ("excessive", "Excessive consumption"), ("no_control", "Feeling of no control")):
    n = int(new["problem"].str.contains(text, literal=True).sum())
    res["survey"][key] = {"n": n, "share": n / len(new)}
for key, text in (("less", "Less consumption"), ("aware", "More awareness of consumption"), ("selective", "Consuming selectively")):
    n = int(new["goal"].fill_null("").str.contains(text, literal=True).sum())
    res["survey"][key] = {"n": n, "share": n / len(new)}
save(OUT, "pause", res)
