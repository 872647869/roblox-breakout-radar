"""Rank the Roblox games most likely to break out.

The snapshot holds a few hundred games. Each game gets a score from a
small logistic model over ten hand-built features (growth, spike,
session length and the like). The top few are returned, with the count
adjusted to how confident the model is and to the overall mood of the
platform that week. Two selection rules guard the list: when the
platform as a whole is not growing (recent-vs-early daily visits under
7%), the answer is empty, and a broad k=10 list is used when at least
six games clear a 0.2 probability (or eight clear 0.3, or the leader
tops 0.7). Only standard-library modules are used and the program is
fully deterministic.
"""

import json
import math
import os

# Logistic-regression constants. W[0] is the intercept; W[1:] line up
# with the ten features, and MU / SD standardise each feature.
W = [-5.603159, 0.942407, -0.665742, 0.775814, -1.804988, 0.302408,
     0.429847, 0.317384, 1.365733, -0.659549, 0.195349]
MU = [0.285199, 0.04043, 0.968517, 3.393792, 0.447677, 0.052467,
      0.694935, 4.737977, 3.572775, 8.059432]
SD = [0.559612, 0.196966, 3.054156, 6.408934, 0.224214, 0.029847,
      0.387407, 1.593303, 1.581743, 1.316321]

MAX_VISITS = 25000
WEAK_TOP = 0.27
STRONG_TOP = 0.7
MID_TOP = 0.45
PROB_HIGH = 0.3
PROB_LOW = 0.2
COUNT_HIGH = 8
COUNT_LOW = 6
COUNT_MID = 3
PLATFORM_FLOOR = 0.07
MAX_PICKS = 10


def _average(values):
    return sum(values) / len(values)


def features(game):
    """Build the ten features for one game, or None if it has none."""
    daily = game["daily_visits"]
    first = 0
    while first < len(daily) and daily[first] == 0:
        first += 1
    if first == len(daily):
        return None
    vals = daily[first:]
    n = len(vals)

    recent7 = _average(vals[-min(7, n):])
    early7 = _average(vals[:min(7, n)])
    gr = (recent7 - early7) / max(early7, 1.0)

    first3 = _average(vals[:min(3, n)])
    last3 = _average(vals[-min(3, n):])
    gr3 = (last3 - first3) / max(first3, 1.0)

    ordered = sorted(vals)
    med = ordered[n // 2]
    spike = max(vals) / max(med, 1.0)

    # Only the tail of the series counts: compare each of the last six
    # steps with the one before it, so a flat early history cannot
    # dilute a recent run of rises.
    lo = max(1, n - 6)
    rises = 0
    for i in range(lo, n):
        if vals[i] > vals[i - 1]:
            rises += 1
    incfrac = rises / max(n - lo, 1)

    visits = max(game["visits"], 1)
    favr = game["favorites"] / visits

    return [
        math.log(1.0 + max(gr, 0.0)),
        1.0 if gr > 5.0 else 0.0,
        gr3,
        spike,
        incfrac,
        favr,
        game["avg_session_min"] / 20.0,
        math.log(max(recent7, 1.0)),
        math.log(max(game["days_since_release"], 1)),
        math.log(max(visits, 1)),
    ]


def probability(feats):
    """Sigmoid of the standardised linear score."""
    z = W[0]
    for i in range(10):
        z += W[i + 1] * (feats[i] - MU[i]) / SD[i]
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def platform_growth(games):
    """Recent-vs-early daily-visit growth across the whole snapshot."""
    recent = 0.0
    early = 0.0
    for game in games:
        daily = game["daily_visits"]
        if not daily:
            continue
        # Short histories are padded at the FRONT with zeros, so a game
        # released days ago counts its pre-release days as empty rather
        # than shifting its recent week into the early slot.
        if len(daily) < 14:
            daily = [0] * (14 - len(daily)) + daily
        recent += sum(daily[-7:]) / 7.0
        early += sum(daily[:7]) / 7.0
    return (recent - early) / max(early, 1.0)


def rank(games):
    """Return the ranked list of game ids for one snapshot."""
    scored = []
    for game in games:
        if game["visits"] >= MAX_VISITS:
            continue
        feats = features(game)
        if feats is None:
            continue
        scored.append((probability(feats), game["id"]))
    if not scored:
        return []
    if platform_growth(games) < PLATFORM_FLOOR:
        return []
    scored.sort(key=lambda item: item[0], reverse=True)
    top = scored[0][0]
    if top < WEAK_TOP and len(scored) > 1:
        return []
    cnt30 = sum(1 for p, _ in scored if p > PROB_HIGH)
    cnt20 = sum(1 for p, _ in scored if p > PROB_LOW)
    if top > STRONG_TOP or cnt30 >= COUNT_HIGH or cnt20 >= COUNT_LOW:
        k = MAX_PICKS
    elif top > MID_TOP or cnt30 >= COUNT_MID:
        k = 5
    else:
        k = 3
    return [game_id for _, game_id in scored[:k]]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(os.listdir(in_dir))
    in_name = None
    for name in names:
        if name.endswith(".in"):
            in_name = name
            break
    if in_name is None:
        raise SystemExit("no .in file in input directory")
    with open(os.path.join(in_dir, in_name)) as handle:
        snapshot = json.load(handle)
    ranked = rank(snapshot["games"])
    os.makedirs(out_dir, exist_ok=True)
    out_name = in_name[:-3] + ".out"
    with open(os.path.join(out_dir, out_name), "w") as handle:
        json.dump({"ranked": ranked}, handle)


if __name__ == "__main__":
    main()
