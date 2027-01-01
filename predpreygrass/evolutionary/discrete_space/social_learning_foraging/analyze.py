"""How long does "prey were caught here" stay true, and is another's kill site worth walking to? See PREREG.md."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from predpreygrass.evolutionary.discrete_space.social_learning_foraging.record import ASK_EVERY, REC_STEPS, TRACKS
from predpreygrass.evolutionary.discrete_space.social_learning_foraging.warmup import PILOT_SEEDS, SEEDS

HERE = Path(__file__).parent
RADIUS = 6  # the carnivores' sight
LAGS = [5, 10, 25, 50, 100, 200, 400, 800]
FAR = 1500  # a kill site this much earlier or later shows what the place itself is worth
MEMORY = 50  # others' kills of the last 50 steps count as news
D_MIN, D_MAX = RADIUS + 1, 60  # nearer is in sight or almost; farther is over two thirds of a typical crossing
MIN_TRIPS, MAX_EDGE = 20, 10.0  # a world counts for a test with 20 trips; the edge is capped (own sites may hold no food)
BAR_NEWS, FLOOR_NEWS, BAR_OWN, ALPHA, MIN_WORLDS = 1.25, 1.10, 1.10, 0.01, 16


def window_sum(x):
    """Sum over the (2 RADIUS + 1)^2 square around every cell, cut off at the edges."""
    n, m = x.shape
    c = np.zeros((n + 1, m + 1))
    c[1:, 1:] = x.cumsum(0).cumsum(1)
    r0, r1 = np.maximum(np.arange(n) - RADIUS, 0), np.minimum(np.arange(n) + RADIUS + 1, n)
    c0, c1 = np.maximum(np.arange(m) - RADIUS, 0), np.minimum(np.arange(m) + RADIUS + 1, m)
    return c[r1][:, c1] - c[r0][:, c1] - c[r1][:, c0] + c[r0][:, c0]


def fields(pos, counts, open_cells, amount=None):
    """Local density around every cell at every step: amount in the square per open cell in it."""
    pos = pos.astype(int)
    amount = np.ones(len(pos)) if amount is None else amount
    area = np.maximum(window_sum(open_cells.astype(float)), 1)
    out, i = np.zeros((len(counts), *open_cells.shape), np.float32), 0
    for k, n in enumerate(counts):
        g = np.zeros(open_cells.shape)
        np.add.at(g, (pos[i:i + n, 0], pos[i:i + n, 1]), amount[i:i + n])
        out[k] = window_sum(g) / area
        i += n
    return out


def ring(r, c, d, open_cells):
    """Open cells at walking distance d (ignoring obstacles) from (r, c)."""
    a = np.arange(-d, d + 1)
    b = d - np.abs(a)
    rr, cc = np.concatenate([r + a, r + a]), np.concatenate([c + b, c - b])
    ok = (rr >= 0) & (rr < open_cells.shape[0]) & (cc >= 0) & (cc < open_cells.shape[1])
    cells = np.unique(np.stack([rr[ok], cc[ok]], 1), axis=0)
    return cells[open_cells[cells[:, 0], cells[:, 1]]]


def analyse(tr):
    open_cells = ~tr["wall"]
    food = fields(tr["food"][:, :2], tr["food_n"], open_cells, tr["food"][:, 2])
    carn = fields(tr["carn"][:, 1:3], tr["carn_n"], open_cells)
    n_snap = len(tr["food_n"])
    avg = food[:, open_cells].mean(1)
    kills = tr["kills"]
    out = dict(snapshots=n_snap, kills=len(kills), prey_food=float(np.mean(tr["food_n"])),
               carnivores=float(np.mean(tr["carn_n"])), life=float(tr["ages"][:, 1].mean()) if len(tr["ages"]) else None)
    # 1. what a kill site is worth after a lag, against an average place at that moment
    out["decay"] = {}
    for lag in LAGS:
        k = kills[:, 0] + lag
        ok = k < n_snap
        out["decay"][lag] = float(food[k[ok], kills[ok, 2], kills[ok, 3]].sum() / avg[k[ok]].sum())
    far = np.abs(np.arange(n_snap)[None] - kills[:, :1]) >= FAR
    num = den = 0.0
    for x, f in zip(kills, far):
        num += food[f, x[2], x[3]].sum()
        den += avg[f].sum()
    out["place_itself"] = float(num / den) if den else None
    # 2. searchers: walk to the nearest fresh kill site of another, or to the own last one, against a random place
    #    equally far away; everything read at the moment of arrival
    start = np.concatenate([[0], np.cumsum(tr["carn_n"])])
    rows, asked, no_own = [], 0, 0
    for k in range(0, n_snap, ASK_EVERY):
        past = kills[kills[:, 0] <= k]
        for cid, r, c, searching in tr["carn"][start[k]:start[k + 1]]:
            if not searching:
                continue
            asked += 1

            def trip(sites):
                if not len(sites):
                    return None
                d = np.abs(sites[:, 2] - r) + np.abs(sites[:, 3] - c)
                j = d.argmin()
                ka = k + int(d[j])
                if not D_MIN <= d[j] <= D_MAX or ka >= n_snap or avg[ka] == 0:  # no food anywhere: no trip
                    return None
                cells = ring(r, c, int(d[j]), open_cells)
                at = (ka, sites[j, 2], sites[j, 3])
                return (food[at], food[ka, cells[:, 0], cells[:, 1]].mean(), carn[at],
                        carn[ka, cells[:, 0], cells[:, 1]].mean(), d[j], avg[ka])

            mine = past[past[:, 1] == cid]
            no_own += not len(mine)
            news = trip(past[(past[:, 1] != cid) & (past[:, 0] > k - MEMORY)])
            own = trip(mine[-1:])
            rows.append([*(news or [np.nan] * 6), *(own or [np.nan] * 6)])
    a = np.array(rows, float).reshape(-1, 12)
    n_ok, o_ok = ~np.isnan(a[:, 0]), ~np.isnan(a[:, 6])
    both = n_ok & o_ok

    def ratio(m, i):
        return float(a[m, i].sum() / a[m, i + 1].sum()) if m.any() and a[m, i + 1].sum() > 0 else None

    # the same predators' two destinations, each against the average place at its moment of arrival
    at_news, at_own = (a[both, 0] / a[both, 5]).sum(), (a[both, 6] / a[both, 11]).sum()
    edge = None
    if both.sum() >= MIN_TRIPS and at_news + at_own > 0:
        edge = float(min(at_news / at_own, MAX_EDGE)) if at_own > 0 else MAX_EDGE

    out.update(searchers=asked, share_no_own_kill=no_own / max(asked, 1), trips_news=int(n_ok.sum()),
               trips_own=int(o_ok.sum()), trips_both=int(both.sum()), news=ratio(n_ok, 0) if n_ok.sum() >= MIN_TRIPS else None,
               own=ratio(o_ok, 6), edge=edge, rivals_at_news=ratio(n_ok, 2),
               news_distance=float(np.median(a[n_ok, 4])) if n_ok.any() else None,
               own_distance=float(np.median(a[o_ok, 10])) if o_ok.any() else None,
               news_by_distance={f"{lo}-{hi}": ratio(n_ok & (a[:, 4] >= lo) & (a[:, 4] <= hi), 0)
                                 for lo, hi in ((7, 12), (13, 24), (25, 60))})
    # 3. does local food predict kills? kills in the next 50 steps, top against bottom third of local food
    loc, got = [], []
    when = {}
    for s, cid, *_ in kills:
        when.setdefault(cid, []).append(s)
    for k in range(0, n_snap - 50, ASK_EVERY):
        for cid, r, c, _ in tr["carn"][start[k]:start[k + 1]]:
            loc.append(food[k, r, c] / avg[k])
            got.append(sum(k < s <= k + 50 for s in when.get(cid, [])))
    loc, got = np.array(loc), np.array(got)
    if len(loc) >= 30:
        q = np.quantile(loc, [1 / 3, 2 / 3])
        out["kills_low_food"], out["kills_high_food"] = float(got[loc <= q[0]].mean()), float(got[loc >= q[1]].mean())
    return out


def more_than(x, bar):
    return float(wilcoxon(np.array(x) - bar, alternative="greater").pvalue)


def judge(worlds):
    news = [w["news"] for w in worlds if w["news"] is not None]
    edge = [w["edge"] for w in worlds if w["edge"] is not None]
    if min(len(news), len(edge)) < MIN_WORLDS:
        return dict(verdict="INVALID", worlds_news=len(news), worlds_edge=len(edge))
    res = dict(worlds_news=len(news), worlds_edge=len(edge), news=float(np.mean(news)), p_news=more_than(news, FLOOR_NEWS),
               edge=float(np.mean(edge)), p_edge=more_than(edge, 1.0))
    res["fresh"] = bool(res["news"] >= BAR_NEWS and res["p_news"] < ALPHA)
    res["beats_own"] = bool(res["edge"] >= BAR_OWN and res["p_edge"] < ALPHA)
    res["verdict"] = "STOP" if not res["fresh"] else "GO" if res["beats_own"] else "FRESH, NOT SHOWN BETTER THAN OWN"
    return res


def lasted(tr):
    """Followed to the end, with living prey (sheltered ones too) and predators still there."""
    steps, prey, carnivores = tr["left"]
    return bool(steps == REC_STEPS and prey > 0 and carnivores > 0)


def main(pilot):
    worlds = []
    for s in PILOT_SEEDS if pilot else SEEDS:
        p = TRACKS / f"track_{s}.npz"
        if p.exists():
            tr = dict(np.load(p))
            if lasted(tr):
                worlds.append(dict(seed=s, **analyse(tr)))
    if pilot:
        print(json.dumps(worlds, indent=1))
        return
    res = judge(worlds)
    (HERE / "data").mkdir(exist_ok=True)
    (HERE / "data" / "results.json").write_text(json.dumps(dict(result=res, worlds=worlds), indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:] == ["pilot"])
