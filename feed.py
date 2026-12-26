"""What the swipe logs show (KuaiRand; Gao et al. 2022, doi 10.1145/3511808.3557624).

usage: feed.py KUAIRAND_1K_DATA_DIR KUAIRAND_PURE_DATA_DIR OUT_DIR

Terms
  feed      tab 1 of the app, where clips start by themselves (99% play). Tab 0 is a page of covers that must be tapped
            (11% play). The dataset does not document the tabs; this is read off from the share of clips that never play.
  rejected  a clip at least 6 s long that played, and was left before 3 s.
  exit      the person watches nothing more in the feed for GAP minutes. Clips are requested in batches of about six and
            time_ms is the time of the request, so a break is measured from request time + time watched to the next request.
"""
import glob
import sys

import numpy as np
import polars as pl
from scipy.stats import rankdata

from common import check, ratio, save

K1, PURE, OUT = sys.argv[1:4]
COLS = ["user_id", "video_id", "time_ms", "play_time_ms", "duration_ms", "long_view", "is_rand", "tab"]
INTS = {c: pl.Int64 for c in COLS}


def logs(folder, pattern):
    return pl.concat([pl.read_csv(f, columns=COLS, schema_overrides=INTS).select(COLS) for f in sorted(glob.glob(f"{folder}/{pattern}"))])


standard = logs(K1, "log_standard*.csv")
random_ = logs(K1, "log_random*.csv")
check("people", standard["user_id"].n_unique(), 1000, 0)
check("interactions", len(standard), 11_713_045, 0)
check("interactions with randomly inserted clips", len(random_), 43_028, 0)

d = pl.concat([standard, random_]).unique(subset=["user_id", "video_id", "time_ms"]).sort(["user_id", "time_ms", "video_id"])
played = pl.col("play_time_ms") > 0
d = d.with_columns(
    (played & (pl.col("play_time_ms") < 3000) & (pl.col("duration_ms") >= 6000)).alias("rejected"),
    (played & (pl.col("duration_ms") >= 6000)).alias("could_reject"),
    ((pl.col("play_time_ms") >= pl.col("duration_ms")) & (pl.col("duration_ms") >= 6000)).alias("finished"),
)
res = {"people": 1000, "interactions": len(standard)}
res["share_played"] = {str(t): v for t, v in d.group_by("tab").agg(played.mean().alias("p")).filter(pl.col("tab") < 2).rows()}

# ---------------------------------------------------------------- 1. rejecting a clip against leaving the feed
feed = d.filter(pl.col("tab") == 1)


def sessions(x, gap_minutes):
    """Give each row its session number, its place in the session, and whether it is in the session's last batch."""
    b = x.group_by(["user_id", "time_ms"]).agg(pl.len().alias("k"), pl.col("play_time_ms").sum().alias("watched")).sort(["user_id", "time_ms"])
    end = pl.col("time_ms") + pl.col("watched")
    b = b.with_columns(((pl.col("time_ms") - end.shift(1).over("user_id")) > gap_minutes * 60_000).fill_null(True).cum_sum().over("user_id").alias("s"))
    b = b.with_columns(
        (pl.col("k").cum_sum().over(["user_id", "s"]) - pl.col("k")).alias("place"),
        pl.col("k").sum().over(["user_id", "s"]).alias("length"),
        (pl.col("time_ms") == pl.col("time_ms").max().over(["user_id", "s"])).alias("last_batch"),
    )
    return x.join(b.select("user_id", "time_ms", "s", "place", "length", "last_batch"), on=["user_id", "time_ms"])


for gap in (2, 10, 30):
    x = sessions(feed, gap)
    u = x.group_by("user_id").agg(
        pl.len().alias("clips"), pl.col("rejected").sum(), pl.col("could_reject").sum(), pl.col("s").n_unique().alias("exits"),
        (~pl.col("last_batch")).sum().alias("stayed"),
        (pl.col("rejected") & ~pl.col("last_batch")).sum().alias("rejected_stayed"),
        (pl.col("finished") & ~pl.col("last_batch")).sum().alias("finished_stayed"), pl.col("finished").sum(),
    ).filter(pl.col("clips") >= 100).sort("user_id")
    c = {k: u[k].to_numpy().astype(float) for k in u.columns}
    long = x.group_by(["user_id", "s"]).agg(pl.len().alias("n"), pl.col("rejected").sum()).filter(pl.col("n") >= 20)
    res[f"gap{gap}"] = {
        "people": len(u), "clips": int(c["clips"].sum()), "clips_that_count": int(c["could_reject"].sum()), "exits": int(c["exits"].sum()),
        "rejected_share": ratio(c["rejected"], c["could_reject"], 1),
        "rejections_per_exit": ratio(c["rejected"], c["exits"], 2),
        "rejections_per_exit_median_person": float(np.median(c["rejected"] / c["exits"])),
        "still_there_after_any_clip": ratio(c["stayed"], c["clips"], 5),
        "still_there_after_rejecting": ratio(c["rejected_stayed"], c["rejected"], 3),
        "still_there_after_finishing": ratio(c["finished_stayed"], c["finished"], 4),
        "long_sessions_without_rejection": float((long["rejected"] == 0).mean()),
    }

# who these people are, and how fast they scroll
label = pl.read_csv(f"{K1}/user_features_1k.csv", columns=["user_id", "user_active_degree"])["user_active_degree"]
days = feed.filter(played).group_by(["user_id", pl.col("time_ms") // 86_400_000]).len().group_by("user_id").agg(pl.col("len").mean())["len"]
res["activity"] = {"in_the_two_most_active_groups": int(label.is_in(["full_active", "high_active"]).sum()), "clips_per_active_day_median_person": days.median()}

# ---------------------------------------------------------------- 2. the same clips, tapped or fed
t = d.filter(pl.col("tab").is_in([0, 1]) & (pl.col("is_rand") == 0) & (pl.col("duration_ms") > 0))
both = t.group_by("user_id").agg((pl.col("tab") == 0).sum().alias("a"), (pl.col("tab") == 1).sum().alias("b")).filter((pl.col("a") >= 100) & (pl.col("b") >= 100))
t = t.join(both.select("user_id"), on="user_id", how="semi").filter(played)
v = t.group_by(["video_id", "tab"]).agg((pl.col("play_time_ms") < 3000).mean().alias("left"), pl.col("long_view").mean().alias("long"))
v = v.pivot(on="tab", index="video_id", values=["left", "long"]).drop_nulls()
res["tapped_or_fed"] = {"people": len(both), "videos": len(v), "left_tapped": v["left_0"].mean(), "left_fed": v["left_1"].mean(), "long_tapped": v["long_0"].mean(), "long_fed": v["long_1"].mean()}

# ---------------------------------------------------------------- 3. faster or blinder? randomly inserted clips only
# How good a clip is comes from other people: about 160 random exposures per clip in the separate KuaiRand-Pure release.
KEY = ["video_type", "upload_dt", "upload_type", "video_duration", "server_width", "server_height", "music_id", "music_type", "tag"]
NUM = ["video_duration", "server_width", "server_height", "music_id", "music_type"]


def described(path):
    return pl.read_csv(path, infer_schema_length=0, columns=["video_id"] + KEY).with_columns([pl.col(c).cast(pl.Float64, strict=False).round(3) for c in NUM])


pure_random = pl.concat([pl.read_csv(f, columns=["video_id", "long_view"], schema_overrides={"video_id": pl.Int64, "long_view": pl.Int64}) for f in glob.glob(f"{PURE}/log_random*.csv")])
score = pure_random.group_by("video_id").agg(pl.len().alias("n"), pl.col("long_view").mean().alias("liked"))
ids = random_["video_id"].unique().cast(pl.String)
one = described(f"{K1}/video_features_basic_1k.csv").filter(pl.col("video_id").is_in(ids.implode()))
two = described(f"{PURE}/video_features_basic_pure.csv")
one, two = (x.filter(~x.select(KEY).is_duplicated()) for x in (one, two))
link = one.join(two, on=KEY, suffix="_pure", nulls_equal=True).select(pl.col("video_id").cast(pl.Int64), pl.col("video_id_pure").cast(pl.Int64)).join(score, left_on="video_id_pure", right_on="video_id").filter(pl.col("n") >= 20)
r = sessions(feed, 30).filter(pl.col("is_rand") == 1).join(link, on="video_id").sort(["user_id", "time_ms"])
person, place = r["user_id"].to_numpy(), r["place"].to_numpy()
long_view = r["long_view"].to_numpy().astype(float)
others = (r["n"].to_numpy() * r["liked"].to_numpy() - long_view) / (r["n"].to_numpy() - 1)  # leave this very view out


def auc(yes, x):
    a, b = yes.sum(), (~yes).sum()
    return (rankdata(x)[yes].sum() - a * (a + 1) / 2) / (a * b)


who, idx = np.unique(person, return_inverse=True)
rows_of = [np.flatnonzero(idx == i) for i in range(len(who))]
rng = np.random.default_rng(5)
bands = {"early": place < 20, "late": place >= 150}
draws = {k: [] for k in bands}
for _ in range(400):
    i = np.concatenate([rows_of[j] for j in rng.integers(0, len(who), len(who))])
    for k, m in bands.items():
        s = i[m[i]]
        draws[k].append(auc(long_view[s] == 1, others[s]))
res["faster_not_blinder"] = {"people": len(who), "random_views": len(r)}
for k, m in bands.items():
    lo, hi = np.percentile(draws[k], [2.5, 97.5])
    res["faster_not_blinder"][k] = {"auc": auc(long_view[m] == 1, others[m]), "lo": lo, "hi": hi, "views": int(m.sum()), "watched_long": int(long_view[m].sum())}

# time given to a random clip, within the same long session, per doubling of its place in the session
w = r.filter(pl.col("length") >= 150)
g = np.unique(w["user_id"].to_numpy() * 100_000 + w["s"].to_numpy(), return_inverse=True)[1]
size = np.bincount(g)
y = np.log(w["play_time_ms"].to_numpy() / 1000 + 0.5)
z = np.log2(1 + w["place"].to_numpy() / 20)
y, z = y - (np.bincount(g, y) / size)[g], z - (np.bincount(g, z) / size)[g]
slope = (z * y).sum() / (z * z).sum()
cl = np.unique(w["user_id"].to_numpy(), return_inverse=True)[1]
se = np.sqrt((np.bincount(cl, z * (y - slope * z)) ** 2).sum()) / (z * z).sum()
res["faster_not_blinder"]["change_per_doubling"] = {"est": np.exp(slope) - 1, "lo": np.exp(slope - 1.96 * se) - 1, "hi": np.exp(slope + 1.96 * se) - 1, "views": len(w)}

# spread of session length, used as noise in experiment.py
m = sessions(feed, 10).group_by(["user_id", "s"]).agg((pl.col("play_time_ms").sum() / 60_000).alias("minutes")).filter(pl.col("minutes") >= 1)
m = m.with_columns(pl.col("minutes").log().alias("l")).with_columns((pl.col("l") - pl.col("l").mean().over("user_id")).alias("dev"), pl.len().over("user_id").alias("n")).filter(pl.col("n") >= 10)
res["session_minutes"] = {"median": m["minutes"].median(), "within_person_sd_log": float(np.sqrt((m["dev"] ** 2 * m["n"] / (m["n"] - 1)).mean())), "sessions": len(m)}
save(OUT, "feed", res)
