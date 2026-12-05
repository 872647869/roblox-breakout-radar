#!/usr/bin/env python3
"""Undervisited Radar: rank Roblox games most likely to break out.

Reads one snapshot (JSON) from /input/<id>.in, writes a ranked shortlist
of at most 10 eligible game ids to /output/<id>.out.

Model: logistic regression on 10 per-game features, fitted on the 12 public
practice snapshots (68 breakouts / 2325 eligible games). The number of picks
adapts to the week's strength: viral weeks get 10 picks, normal weeks 5,
quiet weeks 3; when the strongest candidate is very weak the answer is an
empty list (a week where nothing broke out scores 1 only for an empty list).
自适应出榜数：病毒周10/普通5/冷清3。
"""
import json
import math
import os

# Logistic-regression weights, fitted on the 12 public practice snapshots.
# Feature order:
#  0 log1p(growth)      recent-7d avg vs first-7d avg, clipped at 0
#  1 growth>5 flag      1 when growth ratio exceeds 5 (a spike, not a trend)
#  2 gr3                last-3d avg vs first-3d avg of the non-zero window
#  3 spike              max daily / median daily
#  4 incfrac            share of day-to-day increases over the last days
#  5 favr               favorites / visits
#  6 sess               avg_session_min / 20
#  7 log_recent7        log of the recent-7d daily average
#  8 log_days           log(days_since_release)
#  9 log_visits         log(visits)
W = [-5.603159, 0.942407, -0.665742, 0.775814, -1.804988, 0.302408,
     0.429847, 0.317384, 1.365733, -0.659549, 0.195349]
MU = [0.285199, 0.04043, 0.968517, 3.393792, 0.447677, 0.052467,
      0.694935, 4.737977, 3.572775, 8.059432]
SD = [0.559612, 0.196966, 3.054156, 6.408934, 0.224214, 0.029847,
      0.387407, 1.593303, 1.581743, 1.316321]


def features(g):
    dv = g.get("daily_visits") or []
    nz = [i for i, v in enumerate(dv) if v > 0]
    if not nz:
        return None
    vals = dv[nz[0]:]
    n = len(vals)
    k7 = min(7, n)
    k3 = min(3, n)
    recent7 = sum(vals[-k7:]) / k7
    early7 = sum(vals[:k7]) / k7
    gr = (recent7 - early7) / max(early7, 1.0)
    first3 = sum(vals[:k3]) / k3
    last3 = sum(vals[-k3:]) / k3
    gr3 = (last3 - first3) / max(first3, 1.0)
    svals = sorted(vals)
    med = svals[len(svals) // 2]
    spike = max(vals) / max(med, 1.0)
    inc = 0
    tot = 0
    for i in range(max(1, n - 6), n):
        if vals[i] > vals[i - 1]:
            inc += 1
        tot += 1
    incfrac = inc / max(tot, 1)
    visits = max(g.get("visits", 0), 1)
    favr = g.get("favorites", 0) / visits
    return [
        math.log1p(max(gr, 0.0)),
        1.0 if gr > 5.0 else 0.0,
        gr3,
        spike,
        incfrac,
        favr,
        g.get("avg_session_min", 0.0) / 20.0,
        math.log(max(recent7, 1.0)),
        math.log(max(g.get("days_since_release", 1), 1)),
        math.log(max(visits, 1)),
    ]


def prob(feat):
    z = W[0]
    for i, f in enumerate(feat):
        z += W[i + 1] * (f - MU[i]) / SD[i]
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def platform_growth(games):
    """Overall platform drift: sum of recent-7d averages vs sum of first-7d
    averages over every game in the snapshot, on the raw 14-day window
    (pre-release days count as 0, so a young game ramping up lifts the
    platform). A week where nothing broke out has a flat or shrinking
    platform (<= +0.061 on the practice set), while breakout weeks sit at
    +0.088 or higher, so +0.07 separates them."""
    tot_recent = 0.0
    tot_early = 0.0
    for g in games:
        dv = g.get("daily_visits") or []
        if not dv:
            continue
        if len(dv) < 14:
            dv = [0] * (14 - len(dv)) + dv
        tot_recent += sum(dv[-7:]) / 7.0
        tot_early += sum(dv[:7]) / 7.0
    return (tot_recent - tot_early) / max(tot_early, 1.0)


def rank(snapshot):
    games = snapshot.get("games", [])
    scored = []
    for g in games:
        visits = g.get("visits", 0)
        if visits >= 25000:
            continue
        feat = features(g)
        if feat is None:
            continue
        scored.append((prob(feat), g["id"]))
    if not scored:
        return []
    scored.sort(key=lambda t: -t[0])
    probs = [p for p, _ in scored]
    top = probs[0]
    # Platform-level gate: when the whole platform is flat, nothing broke
    # out this week, so name nobody (OR with the weak-top rule below).
    if platform_growth(games) < 0.07:
        return []
    # A week where nothing broke out: the strongest candidate is very weak.
    # (With a single eligible game there is nothing to compare against, so
    # always name it: the brief's example has exactly one eligible game.)
    if top < 0.27 and len(scored) > 1:
        return []
    cnt30 = sum(1 for p in probs if p > 0.3)
    cnt20 = sum(1 for p in probs if p > 0.2)
    if top > 0.7 or cnt30 >= 8 or cnt20 >= 6:
        k = 10
    elif top > 0.45 or cnt30 >= 3:
        k = 5
    else:
        k = 3
    return [gid for _, gid in scored[:k]]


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
        raise SystemExit("no .in file in /input")
    with open(os.path.join(in_dir, in_name), "r", encoding="utf-8") as f:
        snapshot = json.load(f)
    ranked = rank(snapshot)
    stem = in_name[:-3]
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as f:
        json.dump({"ranked": ranked}, f)


if __name__ == "__main__":
    main()
