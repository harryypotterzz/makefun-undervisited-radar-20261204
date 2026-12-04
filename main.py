#!/usr/bin/env python3
"""Undervisited Radar: rank the eligible Roblox games most likely to pass
100,000 visits within 30 days after the snapshot.

Method (fitted on the 12 public practice snapshots, 2,325 eligible games,
68 breakouts): a logistic model over 11 per-game features -- recent level,
7-day growth, late acceleration, projected 30-day coverage of the 100k bar
(from a log-linear daily slope with decay), favorites rate, session length,
age (old games almost never break out), the slope itself, how close the last
day sits to the recent max (sustained level, not a faded spike), and recent
consistency -- plus a week-type gate.  The week type is read off the median
daily log-slope of the established (ineligible) games, which tracks the
platform drift: viral weeks drift up, normal weeks are flat, quiet weeks
drift down, empty weeks drift down hardest.  In an empty week the answer is
[], because any pick scores 0 there.  The list length also adapts to the
week type (quiet 3 / normal 7 / viral 10): with only 2-4 breakouts in a
quiet week, a long list dilutes the NDCG-like score -- even a correct first
pick scores 0.39 with 4 picks but 0.47 with 3.  A one-day spike guard
demotes games whose last day is over 10x their own earlier baseline
(a flat game with a single huge day; such spikes fade within days), but
never touches new launches, which have no baseline to spike against.

Reads /input/<id>.in, writes /output/<id>.out (argv input/output paths also
accepted, for local testing).  Python 3.13 standard library only.
Deterministic: fixed weights, ties broken by game id.
"""

import json
import math
import os
import sys

# Logistic model fitted on the 12 public practice snapshots (see docstring).
# Features, in order: log_lastday, log_growth, log_accel, log_cover, fav,
# sess, log_age, old, slope, lastmax, cons.
MU = [4.727516, 0.752965, 0.448062, -1.944304, 0.052467, 13.89871,
      3.572775, 0.375054, 0.015494, 0.738581, 0.854009]
SD = [1.571009, 1.310189, 1.300301, 1.186442, 0.029847, 7.748136,
      1.581743, 0.484137, 0.081916, 0.243095, 0.260347]
W = [0.339429, -0.084469, 0.256286, 0.722676, 0.333877, 0.273896,
     -0.361026, -0.548849, 0.335402, 0.675523, 0.458541]
B = -4.997813

GATE = 0.15          # minimum model probability to be picked
# A quiet week holds only 2-4 breakouts, and the score's denominator grows
# with the list length: even a correct first pick scores just 1/2.56 = 0.39
# with 4 picks (below the 0.4 bar) but 1/2.13 = 0.47 with 3, so quiet weeks
# list 3.  On the practice quiet weeks this lifts p02/p03 0.64 -> 0.77.
MAX_PICK = {"quiet": 3, "normal": 7, "viral": 10}
# Median log-slope of established games: empty < -0.017 <= quiet < -0.002
# <= normal < 0.014 <= viral (practice weeks: empty -0.025..-0.022,
# quiet -0.012..-0.003, normal -0.000..+0.003, viral +0.026..+0.027).
EMPTY_BELOW = -0.017
VIRAL_AT = 0.014
NORMAL_AT = -0.002


def slope_of(daily):
    """Log-linear slope of daily visits over the nonzero days."""
    xs = []
    ys = []
    for i, v in enumerate(daily):
        if v > 0:
            xs.append(i)
            ys.append(math.log(v))
    if len(xs) < 4:
        return 0.0
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    s = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    return max(-0.3, min(0.5, s))


def spike_ratio(game):
    """Last day vs the game's own earlier baseline: the median of its
    nonzero daily counts before the last day.  None when fewer than 7
    nonzero prior days -- a new launch has no baseline a spike could sit
    on, so launches are never penalised here.  A game flat for a week
    whose last day is 10x its own baseline had one day's spike, and the
    rules say such spikes fade within days: across the 12 practice
    snapshots, 52 eligible games sit above 10x and none broke out."""
    daily = list(game.get("daily_visits") or [])
    if len(daily) < 14:  # brief's example carries only 7 counts
        daily = [0] * (14 - len(daily)) + daily
    prior = sorted(v for v in daily[:-1] if v > 0)
    if len(prior) < 7:
        return None
    base = prior[len(prior) // 2]
    if base <= 0:
        return None
    return daily[-1] / base


def features(game):
    daily = list(game.get("daily_visits") or [])
    if len(daily) < 14:  # brief's example carries only 7 counts
        daily = [0] * (14 - len(daily)) + daily
    first = daily[:7]
    last = daily[7:]
    s1 = sum(first)
    s2 = sum(last)
    lastday = daily[-1]
    last3 = sum(daily[-3:])
    prev3 = sum(daily[-6:-3])
    slope = slope_of(daily)
    visits = game.get("visits") or 0
    fav = (game.get("favorites") or 0) / max(1, visits)
    need = max(1.0, (100000 - visits) / 30.0)
    # Projected 30-day visits if the daily slope persists at 70% strength.
    eff = slope * 0.7
    if abs(eff) < 1e-9:
        proj = lastday * 30.0
    else:
        proj = lastday * (((1.0 + eff) ** 30 - 1.0) / eff)
    cover = (visits + proj) / 100000.0
    mx = max(last) if last else 0
    mean7 = s2 / 7.0
    cons = (sum(1 for x in last if x >= 0.5 * mean7) / 7.0) if mean7 > 0 else 0.0
    age = game.get("days_since_release") or 1
    return [
        math.log1p(lastday),
        math.log((s2 + 50.0) / (s1 + 50.0)),
        math.log((last3 + 15.0) / (prev3 + 15.0)),
        math.log(max(0.05, cover)),
        fav,
        game.get("avg_session_min") or 0.0,
        math.log(age),
        1.0 if age >= 60 else 0.0,
        slope,
        lastday / max(1, mx),
        cons,
    ], slope


def probability(feat):
    z = B
    for x, mu, sd, w in zip(feat, MU, SD, W):
        z += w * (x - mu) / sd
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def week_type(games):
    """Platform drift from the established games' median daily slope."""
    slopes = []
    for g in games:
        if (g.get("visits") or 0) >= 25000:
            daily = list(g.get("daily_visits") or [])
            if len(daily) < 14:
                daily = [0] * (14 - len(daily)) + daily
            slopes.append(slope_of(daily))
    if not slopes:  # no established games: fall back to all games
        for g in games:
            daily = list(g.get("daily_visits") or [])
            if len(daily) < 14:
                daily = [0] * (14 - len(daily)) + daily
            slopes.append(slope_of(daily))
    if not slopes:
        return "normal"
    slopes.sort()
    med = slopes[len(slopes) // 2] if len(slopes) % 2 else (
        slopes[len(slopes) // 2 - 1] + slopes[len(slopes) // 2]) / 2.0
    if med < EMPTY_BELOW:
        return "empty"
    if med >= VIRAL_AT:
        return "viral"
    if med >= NORMAL_AT:
        return "normal"
    return "quiet"


def solve(snapshot):
    games = snapshot.get("games") or []
    wtype = week_type(games)
    if wtype == "empty":
        return []
    scored = []
    for g in games:
        if (g.get("visits") or 0) >= 25000:
            continue
        feat, _ = features(g)
        p = probability(feat)
        # One-day spike on a flat baseline: the last day is a fluke that
        # fades within days, not a trend -- demote it hard.  New launches
        # (no baseline) are untouched: spike_ratio returns None for them.
        r = spike_ratio(g)
        if r is not None and r > 10.0:
            p *= 0.2
        scored.append((p, str(g.get("id"))))
    scored.sort(key=lambda t: (-t[0], t[1]))
    limit = MAX_PICK[wtype]
    return [gid for p, gid in scored if p >= GATE][:limit]


def main(argv):
    if len(argv) >= 3:
        in_path, out_path = argv[1], argv[2]
    else:
        in_dir = "/input"
        out_dir = "/output"
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
        if not names:
            return 1
        in_path = os.path.join(in_dir, names[0])
        out_path = os.path.join(out_dir, names[0][:-3] + ".out")
    with open(in_path, "r", encoding="utf-8") as f:
        snapshot = json.load(f)
    ranked = solve(snapshot)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"ranked": ranked}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
