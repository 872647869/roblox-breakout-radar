"""Rank the Roblox games most likely to break out.

The snapshot holds a few hundred games. Each game gets a score from a
small logistic model over ten hand-built features (growth, spike,
session length and the like). The top few are returned, with the count
adjusted to how confident the model is and to the overall mood of the
platform that week. Two selection rules guard the list: when the
platform as a whole is not growing (recent-vs-early daily visits under
7%), the answer is empty, and a broad k=10 list is used when at least
six games clear a 0.2 probability (or eight clear 0.3, or the leader
tops 0.7).

Version 3 adds a rescue for very young games. A game that only just
started (three or four days of non-zero visits) and is already pulling
real volume is easy for the ten features to miss, because its short
history looks flat once the leading zeros are stripped. When such a
game clears a hard bar -- at least 1,500 visits in its active days, the
latest day no lower than the first, a rise of 1.3x or more, and its last
two days averaging above the days before them -- its logit gets +1.5,
and if the list would otherwise be a short k=3 it is widened to take
up to two rescued games. Only standard-library modules are used and
the program is fully deterministic.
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

# Rescue bar for a game that only just started.
RESCUE_DAYS_MIN = 3
RESCUE_DAYS_MAX = 4
RESCUE_ACTIVE_MIN = 1500
RESCUE_RISE_MIN = 1.3
RESCUE_LOGIT_BONUS = 1.5
RESCUE_APPEND_MAX = 2


def _average(values):
    return sum(values) / len(values)


def _active_series(game):
    """Daily visits with the leading zeros stripped, or None."""
    daily = game["daily_visits"]
    first = 0
    while first < len(daily) and daily[first] == 0:
        first += 1
    if first == len(daily):
        return None
    return daily[first:]


def features(game):
    """Build the ten features for one game, or None if it has none."""
    vals = _active_series(game)
    if vals is None:
        return None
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


def _logit(feats):
    """The standardised linear score before the sigmoid."""
    z = W[0]
    for i in range(10):
        z += W[i + 1] * (feats[i] - MU[i]) / SD[i]
    return z


def probability(feats, rescue=False):
    """Sigmoid of the standardised linear score."""
    z = _logit(feats)
    if rescue:
        z += RESCUE_LOGIT_BONUS
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _is_rescue(game):
    """True when a just-started game clears the rescue bar.

    Only a short active history counts (three or four days), so a
    long-running game never takes this path. The bar is deliberately
    hard: real volume in the active days, the latest day no lower than
    the first, a clear rise, and the last two days averaging above the
    days before them, which keeps a one-day spike out.
    """
    vals = _active_series(game)
    if vals is None:
        return False
    n = len(vals)
    if n < RESCUE_DAYS_MIN or n > RESCUE_DAYS_MAX:
        return False
    if sum(vals) < RESCUE_ACTIVE_MIN:
        return False
    if vals[-1] < vals[0]:
        return False
    rise = vals[-1] / max(vals[0], 1)
    if rise < RESCUE_RISE_MIN:
        return False
    recent2 = _average(vals[-2:])
    # Everything before the last two days: for a three-day series this
    # is just the first day, for a four-day series the first two.
    prev2 = _average(vals[:-2])
    if not recent2 > prev2:
        return False
    return True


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
        rescue = _is_rescue(game)
        scored.append((probability(feats, rescue), game["id"], rescue))
    if not scored:
        return []
    if platform_growth(games) < PLATFORM_FLOOR:
        return []
    scored.sort(key=lambda item: item[0], reverse=True)
    top = scored[0][0]
    if top < WEAK_TOP and len(scored) > 1:
        return []
    cnt30 = sum(1 for p, _game_id, _r in scored if p > PROB_HIGH)
    cnt20 = sum(1 for p, _game_id, _r in scored if p > PROB_LOW)
    if top > STRONG_TOP or cnt30 >= COUNT_HIGH or cnt20 >= COUNT_LOW:
        k = MAX_PICKS
    elif top > MID_TOP or cnt30 >= COUNT_MID:
        k = 5
    else:
        k = 3
    picks = [game_id for _p, game_id, _r in scored[:k]]
    # A short k=3 list is widened to take rescued games that the
    # probability order left out, at most two of them. A k=5 or k=10
    # list is left alone: swapping its tail for a rescue costs more
    # than it gains.
    if k == 3:
        extra = [game_id for _p, game_id, r in scored
                 if r and game_id not in picks]
        picks = picks + extra[:RESCUE_APPEND_MAX]
    return picks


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
