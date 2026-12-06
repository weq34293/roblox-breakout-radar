#!/usr/bin/env python3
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
    d = [int(x) for x in g.get("daily_visits", [])]
    visits = int(g.get("visits", 0))
    age = int(g.get("days_since_release", 1))
    fav = float(g.get("favorites", 0))
    sess = float(g.get("avg_session_min", 0.0))
    nz = [x for x in d if x > 0]
    last7 = sorted(d[-7:]) if d else [0]
    core = last7[:-1] if len(last7) > 1 else last7
    level = max(float(median(core)), 1.0)
    med = float(median(nz)) if nz else 0.0
    mx = max(d) if d else 0
    dc = [med if x == mx else x for x in d]
    s14, n14 = log_slope(dc)
    s7, _n7 = log_slope(dc[-7:])
    rel = min(1.0, max(n14 - 1, 0) / 6.0)
    slope = s14 * rel
    slope7 = s7 * rel
    spike = min(d[-1] / max(med, 1.0), 20.0) if d else 1.0
    first = [x for x in d[:7] if x > 0]
    first_med = float(median(first)) if first else 0.0
    rise = math.log(level / max(first_med, 1.0)) if first_med > 0 else 0.0
    favr = min(fav / max(visits, 1), 0.12)
    sess_c = min(sess, 30.0)
    last3 = [x for x in d[-3:] if x > 0]
    flat = 1.0 if (abs(slope) < 0.02 and age >= 8) else 0.0
    stay = favr * 10 + sess_c / 10
    pairs = [1 if nz[i + 1] > nz[i] else 0 for i in range(len(nz) - 1)]
    return {
        "log_level": math.log(level),
        "slope": slope,
        "slope7": slope7,
        "favr_c": favr,
        "sess_c": sess_c,
        "plat_ratio": plat_ratio,
        "log_spike": math.log(max(spike, 1.0)),
        "rise": rise,
        "log_launch": math.log(max(sum(nz) / len(nz), 1.0)) if nz else 0.0,
        "log_last": math.log(max(d[-1], 1)) if d else 0.0,
        "log_last3": math.log(max(sum(last3) / len(last3), 1.0)) if last3 else 0.0,
        "nz_days": len(nz),
        "accel": slope7 - slope,
        "need": math.log(max((100000 - visits) / 30.0, 1.0) / level),
        "fav_sess": favr * sess_c,
        "last_peak": (d[-1] / mx) if mx else 0.0,
        "recent_share": sum(d[-3:]) / max(sum(d), 1),
        "up_frac": (sum(pairs) / len(pairs)) if pairs else 0.5,
        "log_visits": math.log(max(visits, 1)),
        "flat_fav": flat * favr * 10,
        "flat_sess": flat * sess_c / 10,
        "stay": stay,
        "slope_x_stay": slope * stay,
        "young1": 1.0 if age <= 2 else 0.0,
        "launch_stay": (math.log(max(sum(nz) / len(nz), 1.0)) * stay) if (nz and age <= 7) else 0.0,
        "level": level,
        "age": age,
        "visits": visits,
        "gap": 100000 - visits,
        "nz_count": len(nz),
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
    x = [feat[f] for f in weights["features"]]
    lg = weights["logistic"][grp]
    xs = [(v - m) / s for v, m, s in zip(x, lg["mu"], lg["sd"])]
    z = lg["beta"][-1] + sum(b * v for b, v in zip(lg["beta"][:-1], xs))
    p_log = 1.0 / (1.0 + math.exp(-max(min(z, 30.0), -30.0)))
    rg = weights["ridge"][grp]
    xs = [(v - m) / s for v, m, s in zip(x, rg["mu"], rg["sd"])]
    log_ratio = rg["y_mean"] + sum(b * v for b, v in zip(rg["beta"], xs))
    log_fut30 = log_ratio + math.log(feat["level"]) + math.log(30.0)
    zz = (log_fut30 - math.log(max(feat["gap"], 1))) / max(rg["sigma"], 0.25)
    p_reg = norm_cdf(zz)
    p = math.sqrt(max(p_log, 1e-6) * max(p_reg, 1e-6))
    if feat["nz_count"] <= 2:
        p *= weights["rules"]["nz_shrink"]
    return p


def is_spent_spike(d, min_ratio):
    if not d:
        return False
    mx = max(d)
    if mx <= 0:
        return False
    return d[-1] / mx < min_ratio


W_DEN = [sum(1.0 / math.log2(i + 1) for i in range(1, k + 1)) for k in range(11)]


def choose_k(cand_probs, all_probs, plat_ratio, rules):
    if plat_ratio >= rules["viral_min"]:
        return min(10, len(cand_probs))
    dist = [1.0]
    for p in all_probs:
        nd = [0.0] * (len(dist) + 1)
        for t, dt in enumerate(dist):
            nd[t] += dt * (1.0 - p)
            nd[t + 1] += dt * p
        dist = nd
    best_val, best_k = 0.0, 0
    num = 0.0
    for k in range(1, 11):
        if k > len(cand_probs):
            break
        num += cand_probs[k - 1] / math.log2(k + 1)
        eden = 0.0
        for t in range(1, len(dist)):
            eden += dist[t] * W_DEN[max(k, min(t, 10))]
        val = num / eden if eden > 0 else 0.0
        if val > best_val:
            best_val, best_k = val, k
    return best_k


def rank_snapshot(snap, weights):
    games = snap.get("games", [])
    ndays = max((len(g.get("daily_visits", [])) for g in games), default=0)
    if ndays == 0:
        return []
    day0 = sum((g.get("daily_visits", [0]))[0] for g in games)
    day_last = sum((g.get("daily_visits", [0]))[-1] for g in games)
    plat_ratio = (day_last / day0) if day0 > 0 else 1.0
    rules = weights["rules"]
    if plat_ratio < rules["plat_none_max"]:
        return []
    scored = []
    all_probs = []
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
        all_probs.append(p)
        scored.append((-p, str(g["id"]), p))
    scored.sort()
    cand_probs = [p for _n, _i, p in scored]
    k = choose_k(cand_probs, all_probs, plat_ratio, rules)
    return [gid for _n, gid, _p in scored[:k]]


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
