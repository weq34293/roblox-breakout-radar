#!/usr/bin/env python3
"""Undervisited Radar v2: rank the Roblox games most likely to pass 100k visits.

Method (see METHOD.md for the full derivation): for every eligible game
(visits < 25,000, released <= 70 days ago) predict its visits over the next
30 days from its 14-day history, then rank by the probability that
visits + next-30-days reaches 100,000. The predictor is a small
per-age-group linear regression on log(future daily visits / current level),
fitted on the kit's 12 practice snapshots (weights.json). Pure stdlib,
deterministic: no randomness, no network, no wall-clock use.

v2 changes vs v1 (see METHOD.md):
  * Spent-spike filter: a game whose last day is under 45% of its 14-day
    peak is excluded outright. Across the 12 practice weeks, 390 eligible
    games fell under 50% of their peak and zero of them broke out; the
    filter removes the decaying one-day spikes that used to take top slots
    (they look like growers to the log-slope, but they are already falling).
  * Young group refit: the young (age <= 7) regression is refit by OLS on
    the same features. Mid/old keep the validated v1 weights (the OLS
    refit could not reproduce them, and they score better in place).

I/O: run as `python3 main.py` with no arguments. Reads every *.in file in
MAKEFUN_INPUT_DIR (default /input) and writes <id>.out with {"ranked": [...]}
to MAKEFUN_OUTPUT_DIR (default /output). Also accepts .in paths on argv.

Darwin log (leave-one-case-out total on the 12 practice weeks, bar 0.4):
v1 exponential projection 2.06; v2 logistic regression 5.20;
v3 LR + age interactions 6.57; v4 this per-age-group regression 7.56
(10/12 pass); v5 extra features 7.51 (rolled back); viral cap 8: 7.37
(rolled back); launch level cap and age cap 65: no change (rolled back).
v2a young level = mean of nonzero days: 7.09-7.70, never clearly better
than v1 and it let young picks displace growers in quiet weeks (rolled
back); v2b sleeper boost on flat old games: 7.41 down to 6.31 as the
boost grew (rolled back); v2c young P shrink / cap 1: 7.66-7.78, tied at
best (rolled back); v2d spent-spike filter (this version): 8.18, 11/12
pass, grade-local 92. The filter is the only change that improved a
failing week (p07 0.28 -> 0.62) without hurting any passing week.
Known misses: flat "sleeper" breakouts the snapshot cannot show, and
1-day launches whose level is unknowable from one day of history.
"""
import glob
import json
import math
import os
import sys
from statistics import median

HERE = os.path.dirname(os.path.abspath(__file__))


def load_weights():
    with open(os.path.join(HERE, "weights.json"), encoding="utf-8") as f:
        return json.load(f)


def log_slope(seg):
    """Log-linear slope of the positive values in seg (x = position)."""
    s = [x for x in seg if x > 0]
    if len(s) < 2:
        return 0.0, len(s)
    xs = list(range(len(s)))
    ys = [math.log(x) for x in s]
    n = len(s)
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 0:
        return 0.0, n
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den, n


def game_features(g, plat_ratio):
    """Spike-robust features. Mirrors the fitting code exactly."""
    d = [int(x) for x in g.get("daily_visits", [])]
    visits = int(g.get("visits", 0))
    age = int(g.get("days_since_release", 1))
    fav = float(g.get("favorites", 0))
    sess = float(g.get("avg_session_min", 0.0))
    nz = [x for x in d if x > 0]
    # Robust current level: median of the last 7 days with the largest day
    # removed, so one viral day cannot fake a high level. For a 1-2 day
    # old game this is 1: the launch day alone is not a level.
    last7 = sorted(d[-7:]) if d else [0]
    core = last7[:-1] if len(last7) > 1 else last7
    level = max(float(median(core)), 1.0)
    # Spike-robust slope: replace the single largest day by the median of
    # the positive days, then log-linear slope; shrunk when few days exist.
    med = float(median(nz)) if nz else 0.0
    mx = max(d) if d else 0
    dc = [med if x == mx else x for x in d]
    s14, n14 = log_slope(dc)
    s7, _n7 = log_slope(dc[-7:])
    rel = min(1.0, max(n14 - 1, 0) / 6.0)
    spike = min(d[-1] / max(med, 1.0), 20.0) if d else 1.0
    first = [x for x in d[:7] if x > 0]
    first_med = float(median(first)) if first else 0.0
    rise = math.log(level / max(first_med, 1.0)) if first_med > 0 else 0.0
    return {
        "log_level": math.log(level),
        "slope": s14 * rel,
        "slope7": s7 * rel,
        "favr_c": min(fav / max(visits, 1), 0.12),
        "sess_c": min(sess, 30.0),
        "plat_ratio": plat_ratio,
        "log_spike": math.log(max(spike, 1.0)),
        "rise": rise,
        "level": level,
        "age": age,
        "visits": visits,
        "gap": 100000 - visits,
    }


def group_of(age):
    if age <= 7:
        return "young"
    if age <= 30:
        return "mid"
    if age <= 70:
        return "old"
    return "ancient"


def norm_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def breakout_prob(feat, weights):
    grp = group_of(feat["age"])
    if grp == "ancient":
        return 0.0
    gm = weights["groups"][grp]
    x = [feat[f] for f in weights["features"]]
    xs = [(v - m) / s for v, m, s in zip(x, gm["mu"], gm["sd"])]
    xs.append(1.0)
    log_ratio = sum(b * v for b, v in zip(gm["beta"], xs))
    log_fut30 = log_ratio + math.log(feat["level"]) + math.log(30.0)
    z = (log_fut30 - math.log(max(feat["gap"], 1))) / max(gm["sigma"], 0.25)
    return norm_cdf(z)


def is_spent_spike(d, min_ratio):
    """True when the last day has fallen far below the 14-day peak.

    A breakout needs sustained momentum. A game that spiked once and has
    been decaying for days is spent: its log-slope still looks positive
    (the max-replacement hides the decay), but its last day tells the
    truth. In the 12 practice weeks no eligible game with last/peak
    below 0.50 ever broke out (390 games, 0 breakouts); the cutoff 0.45
    keeps a safety margin below that boundary.
    """
    if not d:
        return False
    mx = max(d)
    if mx <= 0:
        return False
    return d[-1] / mx < min_ratio


def rank_snapshot(snap, weights):
    games = snap.get("games", [])
    # Platform drift: total daily visits of all games, first vs last day.
    ndays = max((len(g.get("daily_visits", [])) for g in games), default=0)
    if ndays == 0:
        return []
    day0 = sum((g.get("daily_visits", [0]))[0] for g in games)
    day_last = sum((g.get("daily_visits", [0]))[-1] for g in games)
    plat_ratio = (day_last / day0) if day0 > 0 else 1.0
    rules = weights["rules"]
    if plat_ratio < rules["plat_none_max"]:
        return []  # a week where nothing breaks out: only [] scores
    if plat_ratio < rules["quiet_max"]:
        cap = rules["caps"]["quiet"]
    elif plat_ratio < rules["normal_max"]:
        cap = rules["caps"]["normal"]
    else:
        cap = rules["caps"]["viral"]
    scored = []
    for g in games:
        visits = int(g.get("visits", 0))
        age = int(g.get("days_since_release", 1))
        if visits >= 25000 or age > rules["max_age"]:
            continue
        d = g.get("daily_visits", [])
        if is_spent_spike(d, rules["spike_min_ratio"]):
            continue
        feat = game_features(g, plat_ratio)
        p = breakout_prob(feat, weights)
        if p >= rules["p_min"]:
            scored.append((-p, str(g["id"])))
    scored.sort()
    return [gid for _negp, gid in scored[:cap]]


def find_inputs():
    argv_ins = [a for a in sys.argv[1:] if a.endswith(".in")]
    if argv_ins:
        return sorted(argv_ins)
    for d in (os.environ.get("MAKEFUN_INPUT_DIR"), "/input", "input"):
        if d and os.path.isdir(d):
            found = sorted(glob.glob(os.path.join(d, "*.in")))
            if found:
                return found
    return []


def main():
    weights = load_weights()
    inputs = find_inputs()
    outdir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    if not os.path.isdir(outdir):
        outdir = "output"
    os.makedirs(outdir, exist_ok=True)
    for path in inputs:
        cid = os.path.splitext(os.path.basename(path))[0]
        with open(path, encoding="utf-8") as f:
            snap = json.load(f)
        picks = rank_snapshot(snap, weights)
        with open(os.path.join(outdir, cid + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps({"ranked": picks}) + "\n")


if __name__ == "__main__":
    main()
