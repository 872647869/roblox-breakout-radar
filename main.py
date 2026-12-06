import json
import math
import os

# Logistic weights fitted on the practice snapshots.
INTERCEPT = -5.603159
WEIGHTS = [0.942407, -0.665742, 0.775814, -1.804988, 0.302408,
           0.429847, 0.317384, 1.365733, -0.659549, 0.195349]
MEANS = [0.285199, 0.04043, 0.968517, 3.393792, 0.447677,
         0.052467, 0.694935, 4.737977, 3.572775, 8.059432]
DEVS = [0.559612, 0.196966, 3.054156, 6.408934, 0.224214,
        0.029847, 0.387407, 1.593303, 1.581743, 1.316321]

# Short-series new-launch rescue. A game with only 3-4 active days looks
# flat to the logistic model (its growth and rise-fraction features are
# near zero), so a genuine launch is missed. A logit bonus lifts the
# rising ones; the list-expansion below catches any the bonus misses.
# Only the rising (main) shape is rescued: the high-volume-but-flat
# backup shape was tried and lifted false launches in p01/p05/p06,
# dropping the dev total, so it is deliberately not used here.
NEW_LAUNCH_BONUS = 1.5
RESCUE_MIN_ACTIVE = 1500
RESCUE_MIN_RISE = 1.3
PLATFORM_GATE = 0.07


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def strip_leading_zeros(daily):
    s = list(daily)
    while s and s[0] == 0:
        s = s[1:]
    return s


def features(game, s):
    n = len(s)
    recent7 = s[-min(7, n):]
    early7 = s[:min(7, n)]
    recent3 = s[-min(3, n):]
    early3 = s[:min(3, n)]
    m_r7 = mean(recent7)
    m_e7 = mean(early7)
    m_r3 = mean(recent3)
    m_e3 = mean(early3)
    growth7 = (m_r7 - m_e7) / m_e7 if m_e7 else 0.0
    growth3 = (m_r3 - m_e3) / m_e3 if m_e3 else 0.0
    start = max(1, n - 6)
    steps = range(start, n)
    incfrac = sum(1 for i in steps if s[i] > s[i - 1]) / max(1, n - start)
    med = median(s)
    spike = max(s) / med if med else 0.0
    visits = game["visits"]
    return [
        math.log1p(max(growth7, 0.0)),
        1.0 if growth7 > 5 else 0.0,
        growth3,
        spike,
        incfrac,
        game["favorites"] / visits if visits else 0.0,
        game["avg_session_min"] / 20.0,
        math.log(m_r7) if m_r7 > 0 else 0.0,
        math.log(game["days_since_release"]),
        math.log(visits),
    ]


def score_game(game):
    """Return (probability, info) or None when the game is ineligible."""
    if game["visits"] >= 25000:
        return None
    s = strip_leading_zeros(game["daily_visits"])
    if not s:
        return None
    f = features(game, s)
    z = INTERCEPT
    for w, x, mu, sd in zip(WEIGHTS, f, MEANS, DEVS):
        z += w * (x - mu) / sd
    n = len(s)
    first, last = s[0], s[-1]
    active = sum(s)
    rise = last / max(first, 1)
    zeros_first7 = sum(1 for x in game["daily_visits"][:7] if x == 0)
    new_launch = n in (3, 4) and zeros_first7 >= 5
    is_main = active >= RESCUE_MIN_ACTIVE and last >= first and rise >= RESCUE_MIN_RISE
    # Recent two days still above the two before them: the launch is
    # holding, not a one-day spike that already faded.
    recent2 = mean(s[-2:])
    prior2 = mean(s[-4:-2]) if n >= 4 else mean(s[:1])
    holding = recent2 > prior2
    if new_launch and is_main and holding:
        z += NEW_LAUNCH_BONUS
    p = 1.0 / (1.0 + math.exp(-z))
    info = {
        "id": game["id"],
        "p": p,
        "rescue": bool(new_launch and is_main and holding),
    }
    return p, info


def platform_growth(games):
    recent = 0
    prior = 0
    for g in games:
        dv = g["daily_visits"]
        padded = ([0] * (14 - len(dv)) + list(dv)) if len(dv) < 14 else list(dv)
        recent += sum(padded[-7:])
        prior += sum(padded[:7])
    if prior == 0:
        return float("inf") if recent > 0 else 0.0
    return (recent - prior) / prior


def rank_games(games):
    if platform_growth(games) < PLATFORM_GATE:
        return []
    scored = []
    for g in games:
        r = score_game(g)
        if r is not None:
            scored.append(r[1])
    if not scored:
        return []
    scored.sort(key=lambda a: -a["p"])
    top = scored[0]["p"]
    if top < 0.27 and len(scored) > 1:
        return []
    n30 = sum(1 for a in scored if a["p"] > 0.3)
    n20 = sum(1 for a in scored if a["p"] > 0.2)
    if top > 0.7 or n30 >= 8 or n20 >= 6:
        k = 10
    elif top > 0.45 or n30 >= 3:
        k = 5
    else:
        k = 3
    picks = [a["id"] for a in scored[:k]]
    if k == 3:
        # A short-series launch the model still ranks low: widen the
        # list to 5 with up to two of them, best first.
        extra = [a for a in scored if a["rescue"] and a["id"] not in picks]
        for a in extra[:2]:
            picks.append(a["id"])
        picks = picks[:5]
    return picks


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), encoding="utf-8") as fh:
            snap = json.load(fh)
        ranked = rank_games(snap.get("games", []))
        stem = name[:-3]
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as fh:
            json.dump({"ranked": ranked}, fh)
            fh.write("\n")


if __name__ == "__main__":
    main()
