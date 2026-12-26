"""Turn the results into LaTeX macros, so that no number in the paper is typed by hand.  usage: macros.py RESULTS_DIR NUMBERS_TEX"""
import json
import pathlib
import sys

RES, TEX = map(pathlib.Path, sys.argv[1:3])
feed, pause, models, trial = (json.loads((RES / f"{n}.json").read_text()) for n in ("feed", "pause", "models", "experiment"))
whole = lambda x: f"{int(abs(x) + 0.5):,}"
pct = lambda x: whole(100 * x)
share = lambda x: ">99" if x >= 0.995 else pct(x)  # a simulation never shows that something always happens
m = {}


def interval(name, r, f=pct):
    m[name], m[name + "Lo"], m[name + "Hi"] = f(r["est"]), f(r["lo"]), f(r["hi"])


m["FeedInteractions"] = f"{feed['interactions'] / 1e6:.1f} million"
g, h = feed["gap10"], feed["gap30"]
m["FeedPeople"], m["FeedClips"], m["FeedExits"] = whole(g["people"]), f"{g['clips'] / 1e6:.1f} million", whole(g["exits"])
interval("RejShare", g["rejected_share"])
for name, x in (("RejPerExit", g), ("RejPerExitShort", feed["gap2"]), ("RejPerExitLong", h)):
    interval(name, x["rejections_per_exit"], whole)
    m[name + "Median"] = whole(x["rejections_per_exit_median_person"])
m["StayAfterReject"], m["StayAfterFinish"], m["StayAfterAny"] = (pct(g[f"still_there_after_{k}"]["est"]) for k in ("rejecting", "finishing", "any_clip"))
m["VeryActive"], m["ClipsPerDay"] = whole(feed["activity"]["in_the_two_most_active_groups"]), whole(feed["activity"]["clips_per_active_day_median_person"])
t = feed["tapped_or_fed"]
m["TapPeople"], m["TapVideos"] = whole(t["people"]), whole(t["videos"])
m["TapLeft"], m["FedLeft"], m["TapLong"], m["FedLong"] = pct(t["left_tapped"]), pct(t["left_fed"]), pct(t["long_tapped"]), pct(t["long_fed"])
b = feed["faster_not_blinder"]
two = lambda x: f"{x:.2f}"
for name, k in (("AucEarly", "early"), ("AucLate", "late")):
    m[name], m[name + "Lo"], m[name + "Hi"] = two(b[k]["auc"]), two(b[k]["lo"]), two(b[k]["hi"])
c = b["change_per_doubling"]
m["Faster"], m["FasterLo"], m["FasterHi"] = (f"{abs(100 * x):.1f}" for x in (c["est"], c["hi"], c["lo"]))
m["RejBase"], m["AucEarlyViews"], m["AucLateViews"] = f"{g['clips_that_count'] / 1e6:.1f} million", whole(b["early"]["views"]), whole(b["late"]["views"])
m["RandomViews"], m["LongViews"] = whole(b["random_views"]), whole(c["views"])
e = pause["experiment"]
for name, k in (("ExpNothing", "nothing"), ("ExpMessage", "message"), ("ExpWait", "wait"), ("ExpOutA", "way_out_a"), ("ExpOutB", "way_out_b"), ("ExpOut", "way_out_both"), ("ExpHalf", "share_of_effect_from_waiting"), ("ExpGap", "way_out_minus_wait")):
    interval(name, e[k])
p, f = pause["published"], pause["field"]
m["PubWeekOne"], m["PubWeekSix"], m["PubTurned"], m["PubFall"] = whole(p["attempts_week1"]), whole(p["attempts_week6"]), f"{100 * p['turned_back']:.1f}", pct(1 - p["attempts_week6"] / p["attempts_week1"])
m["FieldAttempts"], m["FieldRows"] = whole(f["attempts"]), whole(p["rows"])
interval("FieldAll", f["turned_back"])
interval("FieldFirst", f["by_week"][0])
interval("FieldLast", f["by_week"][5])
interval("FieldLater", f["weeks_3_to_6"])
w = f["went_ahead_per_person_by_week"]
m["WentOne"], m["WentSix"], m["WentFall"] = whole(w[0]), whole(w[5]), pct(1 - w[5] / w[0])
interval("Reopened", f["opened_again_within_10_min_of_an_opening"])
interval("UndoneOne", f["undone_within_1_min"])
interval("UndoneTen", f["undone_within_10_min"])
interval("UndoneSixty", f["undone_within_60_min"])
u = f["heavy_users"]
m["HeavyRho"], m["HeavyLo"], m["HeavyHi"], m["HeavyP"], m["HeavyPeople"] = f"$-${abs(u['rho']):.2f}", f"$-${abs(u['lo']):.2f}", two(u["hi"]), two(u["p"]), whole(u["people"])
q = pause["repeats"]
m["RepeatSame"], m["RepeatAgain"] = f"{100 * q['same_second']:.1f}", f"{100 * q['of_those_again_refusals']:.1f}"
m["RepeatOne"], m["RepeatFive"], m["RepeatTen"] = (f"{100 * q[f'turned_back_if_dropped_within_{s}s']:.1f}" for s in (1, 5, 10))
v = pause["survey"]
m["SurveyPeople"] = whole(v["people"])
for name, k in (("SurveyAuto", "automatic"), ("SurveyExcess", "excessive"), ("SurveyNoControl", "no_control"), ("SurveyLess", "less")):
    m[name] = pct(v[k]["share"])
for name, k in (("Harder", "harder"), ("Locked", "locked"), ("HarderCheap", "harder_cheap"), ("HarderCostly", "harder_costly")):
    x = models[k]
    for part, key in (("Before", "before"), ("Aid", "end_of_aid"), ("After", "long_after"), ("Rarely", "rarely"), ("Between", "between"), ("Mostly", "mostly"), ("Changed", "changed")):
        m[name + part] = pct(x[key])
x = models["locked_checks"]
for name, key in (("LockedMostlyLater", "mostly_after_10000"), ("LockedMostlyLatest", "mostly_after_40000"), ("WeakAidRarely", "rarely_after_weak_aid"), ("ShortAidRarely", "rarely_after_short_aid")):
    m[name] = pct(x[key])
x = models["blind_draws"]
m["BlindLock"], m["BlindLockSmall"] = pct(x["can_lock"]), pct(x["can_lock_if_chance_is_small"])
word = {50: "Fifty", 100: "One", 200: "Two", 400: "Four"}
for x in trial["power"]:
    m[f"Power{'Avg' if x['reading'] == 'average' else ''}{word[x['people']]}{'Tenth' if x['question_removes'] == 0.1 else 'Quarter'}"] = share(x["power"])
for name, k in (("AccNone", "nothing is lost"), ("AccHalt", "a halt is enough"), ("AccChoice", "a missing choice"), ("AccWeak", "a weak will"), ("AccNag", "mere nagging"), ("AccGrow", "growing nagging")):
    x = trial["accounts"][k]
    m[name + "Nothing"], m[name + "Wait"], m[name + "Question"], m[name + "Closer"], m[name + "Found"] = two(x["nothing"]), two(x["wait"]), two(x["question"]), share(x["closer"]), share(x["found"])
for name, k in (("StopQuarter", "0.25"), ("StopThird", "0.35"), ("StopHalf", "0.5"), ("StopNag", "nagging")):
    m[name] = f"{trial['stop_chance'][k]:.3f}"
m["TimesWish"], m["GrowFirst"], m["GrowSixth"] = f"{trial['total_time_over_total_wish_if_typical']:.1f}", f"{trial['stop_chance']['growing']:.3f}", f"{6 * trial['stop_chance']['growing']:.3f}"
m["NoiseSd"], m["SessionMedian"] = two(trial["noise_sd_log"]), f"{feed['session_minutes']['median']:.0f}"
bad = [k for k in m if not k.isalpha()]
assert not bad, bad
TEX.write_text("% Written by analysis/macros.py. Do not edit by hand.\n" + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items()))
print(f"wrote {len(m)} numbers to {TEX}")
