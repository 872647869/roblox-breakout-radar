"""Rank the Roblox games most likely to break out.

Reads one snapshot of game statistics, scores each eligible game with a
small logistic model over ten hand-built features, and writes a ranked
shortlist (at most ten ids) for the games most likely to reach 100k
visits within thirty days.

Only the standard library is used. The program is fully deterministic:
no randomness anywhere, and every ordering is explicit.
"""

import json
import math
import os

# Eligibility: a game is only a candidate while it is still small.
VISIT_CAP = 25000

# Logistic model constants (intercept first, then one weight per feature).
W = [
    -5.603159,
    0.942407,
    -0.665742,
    0.775814,
    -1.804988,
    0.302408,
    0.429847,
    0.317384,
    1.365733,
    -0.659549,
    0.195349,
]
MU = [
    0.285199,
    0.04043,
    0.968517,
    3.393792,
    0.447677,
    0.052467,
    0.694935,
    4.737977,
    3.572775,
    8.059432,
]
SD = [
    0.559612,
    0.196966,
    3.054156,
    6.408934,
    0.224214,
    0.029847,
    0.387407,
    1.593303,
    1.581743,
    1.316321,
]

# Decision thresholds.
WEAK_TOP = 0.27
STRONG_TOP = 0.7
MID_TOP = 0.45
PROB_HIGH = 0.3
PROB_LOW = 0.2
CNT_HIGH_NEEDED = 8
CNT_LOW_NEEDED = 6
CNT_MID_NEEDED = 3
PLATFORM_GATE = 0.07


def _average(values):
    """Mean of a non-empty list of numbers."""
    return sum(values) / len(values)


def _features(game):
    """Build the ten model features for one game, or None if unusable.

    The daily series is trimmed of leading zeros (days before release),
    so every feature below is computed on the live portion only.
    """
    daily = game["daily_visits"]
    first_live = None
    for idx, value in enumerate(daily):
        if value > 0:
            first_live = idx
            break
    if first_live is None:
        return None

    vals = daily[first_live:]
    n = len(vals)

    window7 = min(7, n)
    recent7 = _average(vals[-window7:])
    early7 = _average(vals[:window7])
    gr = (recent7 - early7) / max(early7, 1.0)

    window3 = min(3, n)
    first3 = _average(vals[:window3])
    last3 = _average(vals[-window3:])
    gr3 = (last3 - first3) / max(first3, 1.0)

    ordered = sorted(vals)
    med = ordered[n // 2]
    spike = max(vals) / max(med, 1.0)

    # Fraction of recent day-to-day steps that went up, over the last
    # six steps (fewer when the live series is short).
    start = max(1, n - 6)
    steps = list(range(start, n))
    rises = sum(1 for i in steps if vals[i] > vals[i - 1])
    incfrac = rises / max(len(steps), 1)

    visits = max(game["visits"], 1)
    favr = game["favorites"] / visits

    return [
        math.log1p(max(gr, 0.0)),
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


def _probability(features):
    """Logistic score for a feature vector, with a stable sigmoid."""
    z = W[0]
    for i in range(10):
        z += W[i + 1] * (features[i] - MU[i]) / SD[i]
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    exp_z = math.exp(z)
    return exp_z / (1.0 + exp_z)


def _platform_growth(games):
    """Whole-snapshot growth: recent week vs the week before it.

    Every game's series is front-padded with zeros to fourteen entries
    (days before release count as zero), then the per-game weekly means
    are summed across the snapshot. A flat or shrinking platform means
    no week can be trusted to produce a breakout.
    """
    recent_total = 0.0
    early_total = 0.0
    for game in games:
        daily = game["daily_visits"]
        if not daily:
            continue
        if len(daily) < 14:
            daily = [0] * (14 - len(daily)) + list(daily)
        recent_total += sum(daily[-7:]) / 7.0
        early_total += sum(daily[:7]) / 7.0
    return (recent_total - early_total) / max(early_total, 1.0)


def rank_games(snapshot):
    """Return the ranked list of game ids for one snapshot."""
    games = snapshot["games"]

    scored = []
    for game in games:
        if game["visits"] >= VISIT_CAP:
            continue
        feats = _features(game)
        if feats is None:
            continue
        scored.append((game["id"], _probability(feats)))

    if not scored:
        return []

    # A stagnant platform week produces no credible breakout at all.
    if _platform_growth(games) < PLATFORM_GATE:
        return []

    scored.sort(key=lambda item: item[1], reverse=True)
    top = scored[0][1]

    # A weak best candidate on a multi-candidate week is a pass, but a
    # lone candidate is always named.
    if top < WEAK_TOP and len(scored) > 1:
        return []

    cnt30 = sum(1 for _, p in scored if p > PROB_HIGH)
    cnt20 = sum(1 for _, p in scored if p > PROB_LOW)

    if top > STRONG_TOP or cnt30 >= CNT_HIGH_NEEDED or cnt20 >= CNT_LOW_NEEDED:
        k = 10
    elif top > MID_TOP or cnt30 >= CNT_MID_NEEDED:
        k = 5
    else:
        k = 3

    return [game_id for game_id, _ in scored[:k]]


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")

    names = sorted(os.listdir(input_dir))
    in_name = None
    for name in names:
        if name.endswith(".in"):
            in_name = name
            break
    if in_name is None:
        raise SystemExit("no .in file found in input directory")

    with open(os.path.join(input_dir, in_name), "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)

    ranked = rank_games(snapshot)

    out_name = in_name[:-3] + ".out"
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, out_name), "w", encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)


if __name__ == "__main__":
    main()
