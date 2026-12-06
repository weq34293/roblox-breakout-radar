#!/usr/bin/env python3
"""Undervisited Radar v3 -- rank Roblox games likeliest to reach 100k visits.

Each snapshot lists games with 14 days of daily visits. A game "breaks out"
when its snapshot visits are under 25,000 and its total reaches 100,000
within 30 days. The entry answers with a ranked list of up to 10 ids; a hit
at rank i earns 1/log2(i+1), and the sum is divided by the same weights
summed to max(len(list), min(breakouts, 10)). An empty list scores 1 exactly
when no game breaks out.

Model: for each age group (young <= 7 days, mid 8-30, old 31-70) two ridge
models fitted on the 12 practice snapshots are combined by geometric mean:
a logistic regression on the breakout label, and a regression on
log(future daily visits / level) turned into P(total + 30d >= 100k) through
a normal CDF. Features describe the spike-robust level and trend of the
14-day series, launch volume, the last days' strength, the growth multiple
still needed, staying-power signals (favorites ratio, session length and
their interactions) and the week's platform-wide movement.

Rules around the model: games whose last day fell below 45% of their
14-day peak are spent spikes and never break out in practice, so they are
dropped; games older than 70 days likewise. A week whose platform total
barely moved (last/first day < 1.05) has no breakouts, so the answer is an
empty list. Games with at most two nonzero days carry mostly noise, so
their probability is halved.

The list length is chosen to maximise the exact expected score: with the
Poisson-binomial distribution of the breakout count over all candidate
games, E[score(k)] is computed in closed form for k = 0..10 (k = 0 is the
empty list, worth P(no breakout)), and the best k wins. In a viral week
the denominator is capped at 10 breakouts, so the optimum naturally fills
all ten slots.

Pure standard library, deterministic: no clock, no randomness, ties broken
by game id. Reads *.in snapshots from MAKEFUN_INPUT_DIR (default /input)
or from argv paths; writes {"ranked": [...]} per case to
MAKEFUN_OUTPUT_DIR (default /output).
"""

import glob
import json
import math
import os
import sys
from statistics import median

HERE = os.path.dirname(os.path.abspath(__file__))
TARGET = 100000
HORIZON = 30.0
ELIGIBLE_VISITS = 25000


def load_weights():
    with open(os.path.join(HERE, "weights.json"), encoding="utf-8") as f:
        return json.load(f)


def log_trend(series):
    """Least-squares slope of log visits over the days that saw any."""
    pts = [(i, math.log(x)) for i, x in enumerate(series) if x > 0]
    if len(pts) < 2:
        return 0.0
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    den = sum((p[0] - mx) ** 2 for p in pts)
    if den <= 0:
        return 0.0
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / den


def game_features(game, plat_ratio):
    daily = [int(x) for x in game.get("daily_visits", [])]
    visits = int(game.get("visits", 0))
    age = int(game.get("days_since_release", 1))
    favorites = float(game.get("favorites", 0))
    session = float(game.get("avg_session_min", 0.0))

    nonzero = [x for x in daily if x > 0]
    # Spike-robust level: median of the last 7 days with the best day dropped.
    last7 = sorted(daily[-7:]) if daily else [0]
    core = last7[:-1] if len(last7) > 1 else last7
    level = max(float(median(core)), 1.0)
    # Trend on a copy whose peak day is replaced by the typical day, so one
    # launch spike cannot fake a slope; shrunk when few days carry signal.
    med = float(median(nonzero)) if nonzero else 0.0
    peak = max(daily) if daily else 0
    flattened = [med if x == peak else x for x in daily]
    reliability = min(1.0, max(len(nonzero) - 1, 0) / 6.0)
    slope = log_trend(flattened) * reliability
    slope7 = log_trend(flattened[-7:]) * reliability

    spike = min(daily[-1] / max(med, 1.0), 20.0) if daily else 1.0
    first_week = [x for x in daily[:7] if x > 0]
    first_med = float(median(first_week)) if first_week else 0.0
    rise = math.log(level / max(first_med, 1.0)) if first_med > 0 else 0.0
    fav_ratio = min(favorites / max(visits, 1), 0.12)
    session_c = min(session, 30.0)
    last3 = [x for x in daily[-3:] if x > 0]
    flat = 1.0 if (abs(slope) < 0.02 and age >= 8) else 0.0
    stay = fav_ratio * 10 + session_c / 10
    steps = [1 if nonzero[i + 1] > nonzero[i] else 0 for i in range(len(nonzero) - 1)]
    launch = math.log(max(sum(nonzero) / len(nonzero), 1.0)) if nonzero else 0.0

    return {
        "log_level": math.log(level),
        "slope": slope,
        "slope7": slope7,
        "favr_c": fav_ratio,
        "sess_c": session_c,
        "plat_ratio": plat_ratio,
        "log_spike": math.log(max(spike, 1.0)),
        "rise": rise,
        "log_launch": launch,
        "log_last": math.log(max(daily[-1], 1)) if daily else 0.0,
        "log_last3": math.log(max(sum(last3) / len(last3), 1.0)) if last3 else 0.0,
        "nz_days": float(len(nonzero)),
        "accel": slope7 - slope,
        "need": math.log(max((TARGET - visits) / HORIZON, 1.0) / level),
        "fav_sess": fav_ratio * session_c,
        "last_peak": (daily[-1] / peak) if peak else 0.0,
        "recent_share": sum(daily[-3:]) / max(sum(daily), 1),
        "up_frac": (sum(steps) / len(steps)) if steps else 0.5,
        "log_visits": math.log(max(visits, 1)),
        "flat_fav": flat * fav_ratio * 10,
        "flat_sess": flat * session_c / 10,
        "stay": stay,
        "slope_x_stay": slope * stay,
        "young1": 1.0 if age <= 2 else 0.0,
        "launch_stay": launch * stay if age <= 7 else 0.0,
        "_level": level,
        "_age": age,
        "_visits": visits,
        "_nz": len(nonzero),
    }


def age_group(age):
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
    group = age_group(feat["_age"])
    if group == "ancient":
        return 0.0
    x = [feat[name] for name in weights["features"]]

    logi = weights["logistic"][group]
    z = logi["beta"][-1] + sum(
        b * (v - m) / s for b, v, m, s in zip(logi["beta"][:-1], x, logi["mu"], logi["sd"])
    )
    p_logistic = 1.0 / (1.0 + math.exp(-max(min(z, 30.0), -30.0)))

    ridge = weights["ridge"][group]
    log_ratio = ridge["y_mean"] + sum(
        b * (v - m) / s for b, v, m, s in zip(ridge["beta"], x, ridge["mu"], ridge["sd"])
    )
    gap = TARGET - feat["_visits"]
    z2 = (log_ratio + math.log(feat["_level"]) + math.log(HORIZON)
          - math.log(max(gap, 1))) / max(ridge["sigma"], 0.25)
    p_regression = norm_cdf(z2)

    p = math.sqrt(max(p_logistic, 1e-6) * max(p_regression, 1e-6))
    if feat["_nz"] <= 2:
        p *= weights["rules"]["nz_shrink"]
    return p


def is_spent_spike(daily, min_ratio):
    if not daily:
        return False
    peak = max(daily)
    return peak > 0 and daily[-1] / peak < min_ratio


# Denominator weights: W_DEN[k] = sum_{i=1..k} 1/log2(i+1).
W_DEN = [sum(1.0 / math.log2(i + 1) for i in range(1, k + 1)) for k in range(11)]


def poisson_binomial(probs):
    dist = [1.0]
    for p in probs:
        nxt = [0.0] * (len(dist) + 1)
        for t, dt in enumerate(dist):
            nxt[t] += dt * (1.0 - p)
            nxt[t + 1] += dt * p
        dist = nxt
    return dist


def best_list_length(candidate_idx, probs):
    """k in 0..10 maximising the exact expected score.

    score(k) = gain / W_DEN[max(k, min(t, 10))] where gain sums the rank
    weights of the picks that break out and t is the week's breakout count.
    By linearity, E[score(k)] = sum over picks i of
    w_i * p_i * E[1 / W_DEN[max(k, min(t, 10))] | pick i breaks out],
    and the conditional expectation uses the Poisson-binomial law of the
    other games' breakout count. k = 0 (empty list) is worth P(t = 0).
    """
    dist_all = poisson_binomial(probs)
    # The empty list's value P(t = 0) is only a trustworthy "no breakout
    # week" signal on a full snapshot; on a handful of candidates the
    # platform-ratio rule alone decides emptiness, so k = 0 needs a real
    # candidate population to win.
    best_k, best_value = 0, dist_all[0] if len(probs) >= 20 else -1.0
    k_max = min(10, len(candidate_idx))
    excl = {}
    for ci in candidate_idx[:k_max]:
        excl[ci] = poisson_binomial([p for j, p in enumerate(probs) if j != ci])
    for k in range(1, k_max + 1):
        value = 0.0
        for rank, ci in enumerate(candidate_idx[:k], start=1):
            weight = 1.0 / math.log2(rank + 1)
            inv_ideal = 0.0
            for s, ps in enumerate(excl[ci]):
                inv_ideal += ps / W_DEN[max(k, min(s + 1, 10))]
            value += weight * probs[ci] * inv_ideal
        if value > best_value:
            best_value, best_k = value, k
    return best_k


def rank_snapshot(snapshot, weights):
    games = snapshot.get("games", [])
    if not games or max(len(g.get("daily_visits", [])) for g in games) == 0:
        return []
    rules = weights["rules"]
    first_day = sum(g["daily_visits"][0] for g in games)
    last_day = sum(g["daily_visits"][-1] for g in games)
    plat_ratio = last_day / first_day if first_day > 0 else 1.0
    if plat_ratio < rules["plat_none_max"]:
        return []

    ids = []
    probs = []
    for game in games:
        if int(game.get("visits", 0)) >= ELIGIBLE_VISITS:
            continue
        if int(game.get("days_since_release", 1)) > rules["max_age"]:
            continue
        if is_spent_spike(game.get("daily_visits", []), rules["spike_min_ratio"]):
            continue
        feat = game_features(game, plat_ratio)
        ids.append(str(game["id"]))
        probs.append(breakout_prob(feat, weights))
    if not ids:
        return []

    order = sorted(range(len(ids)), key=lambda i: (-probs[i], ids[i]))
    k = best_list_length(order[:10], probs)
    return [ids[i] for i in order[:k]]


def find_inputs():
    from_argv = [a for a in sys.argv[1:] if a.endswith(".in")]
    if from_argv:
        return sorted(from_argv)
    for directory in (os.environ.get("MAKEFUN_INPUT_DIR"), "/input", "input"):
        if directory and os.path.isdir(directory):
            found = sorted(glob.glob(os.path.join(directory, "*.in")))
            if found:
                return found
    return []


def main():
    weights = load_weights()
    outdir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    if not os.path.isdir(outdir):
        outdir = "output"
    os.makedirs(outdir, exist_ok=True)
    for path in find_inputs():
        case_id = os.path.splitext(os.path.basename(path))[0]
        with open(path, encoding="utf-8") as f:
            snapshot = json.load(f)
        picks = rank_snapshot(snapshot, weights)
        with open(os.path.join(outdir, case_id + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps({"ranked": picks}) + "\n")


if __name__ == "__main__":
    main()
