"""Compiled copy of restrained_grazing_screen's world (World.step with Grass in "grazed" mode), about 20-50x faster.

Same rules, same order of random draws; tests/test_fast.py feeds both the same draws and compares the final state and
event counts. The
draws come from numba's own generator, so a run is not the same run as World with the same seed.
Additions: each gatherer carries its own stop level, which may mutate as a continuous trait (sd > 0); `birth_dist`,
the distance from the parent at which a child is placed (World: 2 x radius = 32).
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from predpreygrass.evolutionary.continuous_space.restrained_grazing_screen.grass import MATURE
from predpreygrass.evolutionary.continuous_space.restrained_grazing_screen.world import Config, World

MAXN = 4_000  # living gatherers; exceeding it raises
MAXID = 200_000
REGROW = {None: 0, "disperse": 1, "centre": 2}


@njit(cache=True)
def seed_stream(s):
    np.random.seed(s)


@njit(cache=True)
def unif():
    return np.random.random()


@njit(cache=True)
def norm():
    return np.random.normal()


@njit(cache=True)
def _wrap(d, size):
    """Offset of two positions in [0, size), wrapped to [-size / 2, size / 2)."""
    if d >= size / 2:
        return d - size
    if d < -size / 2:
        return d + size
    return d


@njit(cache=True)
def _cell_of(x, y, W, H, cols, rows):
    return min(int(y / (H / rows)), rows - 1) * cols + min(int(x / (W / cols)), cols - 1)


@njit(cache=True)
def _place(k, gx, gy, bio, ready, short, clu, reg, ccx, ccy, tick, W, H, spread, disp):
    """Grass.place: position a patch that regrows now."""
    cx, cy, sd = ccx[clu[k]], ccy[clu[k]], spread
    if reg[k] == 1:
        n = 0
        for j in range(gx.shape[0]):
            if j != k and clu[j] == clu[k] and ready[j] <= tick and reg[j] == 0 and bio[j] >= MATURE:
                n += 1
        if n:
            pick = int(unif() * n)
            for j in range(gx.shape[0]):
                if j != k and clu[j] == clu[k] and ready[j] <= tick and reg[j] == 0 and bio[j] >= MATURE:
                    if pick == 0:
                        cx, cy, sd = gx[j], gy[j], disp
                        break
                    pick -= 1
    gx[k] = (cx + sd * norm()) % W
    gy[k] = (cy + sd * norm()) % H
    reg[k] = 0
    short[k] = tick


@njit(cache=True)
def _run(
    gx,
    gy,
    bio,
    ready,
    short,
    clu,
    reg,
    ccx,
    ccy,
    collapsed,
    tick,
    x0,
    y0,
    h0,
    e0,
    typ0,
    stop0,
    stops,
    fpar,
    ipar,
    steps,
    seed,
    mu,
    sd,
    watch,
    every,
    track,
):
    """Runs on copies. Returns grass arrays, gatherer arrays, counts every `every` steps, steps run and tracking."""
    (
        W,
        H,
        spread,
        reach,
        disp,
        growth,
        root,
        bite,
        speed,
        view,
        rest,
        scost,
        gain,
        e_init,
        e_max,
        thr,
        bcost,
        turn,
        bdist,
    ) = fpar
    clustered, over_delay, dieback, cols, rows, randplace = ipar
    if seed >= 0:
        np.random.seed(seed)
    gx, gy, bio, ready, short = gx.copy(), gy.copy(), bio.copy(), ready.copy(), short.copy()
    reg, ccx, ccy, collapsed = reg.copy(), ccx.copy(), ccy.copy(), collapsed.copy()
    P, C = gx.shape[0], ccx.shape[0]
    x, y, head, e = np.empty(MAXN), np.empty(MAXN), np.empty(MAXN), np.empty(MAXN)
    stop = np.empty(MAXN)
    typ, ident = np.empty(MAXN, np.int64), np.empty(MAXN, np.int64)
    n = n0 = x0.shape[0]
    x[:n], y[:n], head[:n], e[:n], typ[:n] = x0, y0, h0, e0, typ0
    stop[:n] = stop0
    for i in range(n):
        ident[i] = i
    size = MAXID if track else 1
    nb, died, parent = np.zeros(size, np.int64), -np.ones(size, np.int64), -np.ones(size, np.int64)
    next_id = n0
    out = np.zeros((steps // every if every > 0 else 1, 2), np.int64)
    mean_stop, low = np.zeros(out.shape[0]), np.zeros(out.shape[0])
    births = collapses = diebacks = 0
    reached_half = False
    best, tgt = np.empty(MAXN), np.empty(MAXN, np.int64)
    spd, eaten, parents = np.empty(MAXN), np.empty(MAXN), np.empty(MAXN, np.int64)
    near = reach + 1e-6
    free_k = np.empty(P, np.int64)
    s = 0
    for s in range(1, steps + 1):
        # targets: nearest usable patch above the own stop level, in view, whose closest gatherer in reach is oneself.
        # A gatherer with such a patch in reach stays (which one does not matter); all other patches it may go to have
        # no gatherer in reach.
        for i in range(n):
            best[i], tgt[i] = np.inf, -1
        nfree = 0
        for k in range(P):
            if reg[k] != 0 or ready[k] > tick:
                continue
            od, who = np.inf, -1
            for i in range(n):
                dx = _wrap(gx[k] - x[i], W)
                if abs(dx) <= near:
                    dy = _wrap(gy[k] - y[i], H)
                    if abs(dy) <= near:
                        d = math.hypot(dx, dy)
                        if d <= reach and d < od:
                            od, who = d, i
            if who < 0:
                free_k[nfree] = k
                nfree += 1
            elif bio[k] > stop[who] and od <= view and od < best[who]:
                best[who], tgt[who] = od, k
        for i in range(n):
            if tgt[i] >= 0:
                continue
            for q in range(nfree):
                k = free_k[q]
                if bio[k] > stop[i]:
                    dx = _wrap(gx[k] - x[i], W)
                    dy = _wrap(gy[k] - y[i], H)
                    if abs(dx) > view or abs(dy) > view or abs(dx) > best[i] or abs(dy) > best[i]:
                        continue
                    d = math.hypot(dx, dy)
                    if d <= view and d < best[i]:
                        best[i], tgt[i] = d, k
        for i in range(n):
            spd[i] = 0.0
            if tgt[i] < 0:
                head[i] += turn * norm()
                spd[i] = speed
            elif best[i] > reach:
                k = tgt[i]
                head[i] = math.atan2(_wrap(gy[k] - y[i], H), _wrap(gx[k] - x[i], W))
                spd[i] = min(speed, best[i])
        for i in range(n):
            x[i] = (x[i] + spd[i] * math.cos(head[i])) % W
            y[i] = (y[i] + spd[i] * math.sin(head[i])) % H
            eaten[i] = 0.0
        # grass: regrowth placement, growth, grazing, collapse, die-back
        tick += 1
        for k in range(P):
            if reg[k] != 0 and ready[k] <= tick:
                _place(k, gx, gy, bio, ready, short, clu, reg, ccx, ccy, tick, W, H, spread, disp)
        for k in range(P):
            if reg[k] == 0 and ready[k] <= tick:
                b = bio[k]
                bio[k] = min(1.0, b + growth * (b + root) * (1.0 - b))
                if bio[k] >= MATURE:
                    short[k] = tick
        for k in range(P):
            if ready[k] > tick:
                continue
            od, who = np.inf, -1
            for i in range(n):
                dx = _wrap(gx[k] - x[i], W)
                if abs(dx) <= near and bio[k] > stop[i]:
                    dy = _wrap(gy[k] - y[i], H)
                    if abs(dy) <= near:
                        d = math.hypot(dx, dy)
                        if d <= reach and d < od:
                            od, who = d, i
            if who >= 0:
                take = min(bite, bio[k] - stop[who])
                eaten[who] += take
                bio[k] -= take
        if clustered:
            for c in range(C):
                living = 0
                for k in range(P):
                    if clu[k] == c and ready[k] <= tick and reg[k] == 0 and bio[k] >= MATURE:
                        living += 1
                if collapsed[c]:
                    if living > 0:
                        collapsed[c] = False
                elif living == 0:
                    collapsed[c] = True
                    collapses += 1
                    used = np.zeros(cols * rows, np.bool_)
                    for j in range(C):
                        used[_cell_of(ccx[j], ccy[j], W, H, cols, rows)] = True
                    if used.all():  # every cell taken: any cell but its own
                        used[:] = False
                        used[_cell_of(ccx[c], ccy[c], W, H, cols, rows)] = True
                        if used.all():
                            used[:] = False
                    free = np.flatnonzero(~used)
                    cell = free[int(unif() * free.shape[0])]
                    ccx[c] = (cell % cols + (0.25 + 0.5 * unif())) * (W / cols)
                    ccy[c] = (cell // cols + (0.25 + 0.5 * unif())) * (H / rows)
                    for k in range(P):
                        if clu[k] == c:
                            ready[k], reg[k], bio[k] = tick + over_delay, 2, 0.0
        for k in range(P):
            if reg[k] != 0 or ready[k] > tick or bio[k] >= MATURE:
                short[k] = tick
            elif tick - short[k] >= dieback:
                bio[k] = 0.0
                diebacks += 1
                if clustered:
                    reg[k] = 1
                    _place(k, gx, gy, bio, ready, short, clu, reg, ccx, ccy, tick, W, H, spread, disp)
                short[k] = tick
        # energy and starvation
        m = 0
        for i in range(n):
            e[i] = min(e_max, e[i] + eaten[i] * gain) - (rest + scost * spd[i])
            if e[i] > 0:
                if m != i:
                    x[m], y[m], head[m], e[m], typ[m], ident[m] = x[i], y[i], head[i], e[i], typ[i], ident[i]
                    stop[m] = stop[i]
                m += 1
            elif track:
                died[ident[i]] = s
        n = m
        # births at the threshold
        m = 0
        for i in range(n):
            if e[i] >= thr:
                parents[m] = i
                m += 1
        if m:
            if n + m > MAXN:
                raise ValueError("too many gatherers")
            if randplace:
                for j in range(m):
                    x[n + j] = W * unif()
                for j in range(m):
                    y[n + j] = H * unif()
            else:
                for j in range(m):
                    a = 2 * math.pi * unif()
                    x[n + j] = (x[parents[j]] + bdist * math.cos(a)) % W
                    y[n + j] = (y[parents[j]] + bdist * math.sin(a)) % H
            for j in range(m):
                typ[n + j], stop[n + j] = typ[parents[j]], stop[parents[j]]
            if mu > 0:
                for j in range(m):
                    if unif() < mu:
                        if sd > 0:  # the stop level as a continuous trait
                            stop[n + j] = min(0.95, max(0.0, stop[n + j] + sd * norm()))
                        else:
                            typ[n + j] = 1 - typ[n + j]
                            stop[n + j] = stops[typ[n + j]]
            for j in range(m):
                i = parents[j]
                e[i] -= bcost
                head[n + j], e[n + j] = 2 * math.pi * unif(), e_init
                if track:
                    if next_id >= MAXID:
                        raise ValueError("id store full")
                    nb[ident[i]] += 1
                    parent[next_id] = ident[i]
                    ident[n + j] = next_id
                next_id += 1
            n += m
            births += m
        ones = 0
        for i in range(n):
            ones += typ[i]
        if every > 0 and s % every == 0:
            out[s // every - 1, 0], out[s // every - 1, 1] = n - ones, ones
            mean_stop[s // every - 1] = stop[:n].mean() if n else np.nan
            low[s // every - 1] = np.mean(stop[:n] < MATURE) if n else np.nan
        if n == 0:
            break
        if watch >= 0:
            w = ones if watch == 1 else n - ones
            reached_half = reached_half or 2 * w >= n
            if w == 0 or w == n:
                break
        if track:
            alive = False
            for i in range(n):
                if ident[i] < n0 or parent[ident[i]] < n0:
                    alive = True
                    break
            if not alive:
                break
    done = out[: s // every] if every > 0 else out[:0]
    return (
        (gx, gy, bio, ready, short, clu, reg, ccx, ccy, collapsed, tick),
        (x[:n].copy(), y[:n].copy(), head[:n].copy(), e[:n].copy(), typ[:n].copy(), stop[:n].copy()),
        done,
        mean_stop[: done.shape[0]],
        low[: done.shape[0]],
        s,
        births,
        collapses,
        diebacks,
        reached_half,
        nb[:next_id],
        died[:next_id],
        parent[:next_id],
    )


def pack(w: World) -> dict:
    """World state as arrays."""
    g = w.grass
    p = g.patches
    n = len(p)
    grass = (
        np.array([q.position.x for q in p]),
        np.array([q.position.y for q in p]),
        np.array([q.biomass for q in p]),
        np.array([q.ready_at for q in p], np.int64),
        np.array([q.short_since for q in p], np.int64),
        np.array([0 if q.cluster is None else q.cluster for q in p], np.int64),
        np.array([REGROW[q.regrow] for q in p], np.int64),
        np.array([c.x for c in g.centres] or [0.0]),
        np.array([c.y for c in g.centres] or [0.0]),
        np.array(g.collapsed or [False]),
        g.tick,
    )
    assert n
    return {
        "cfg": w.cfg,
        "grass": grass,
        "agents": (w.x.copy(), w.y.copy(), w.heading.copy(), w.energy.copy(), w.typ.copy(), w.stops().astype(float)),
    }


def new(cfg: Config, seed: int) -> dict:
    return pack(World(cfg, seed))


def run(
    st: dict,
    steps: int,
    seed: int,
    mu: float = 0.0,
    sd: float = 0.0,
    watch: int = -1,
    every: int = 0,
    track: bool = False,
    birth_dist: float | None = None,
) -> dict:
    """Run from a packed state (not modified). seed < 0 keeps the current stream (tests)."""
    c = st["cfg"]
    fpar = (
        c.width,
        c.height,
        c.cluster_spread,
        c.consume_radius,
        c.dispersal_distance,
        c.growth_rate,
        c.root_reserve,
        c.bite,
        c.speed,
        c.view,
        c.resting_cost,
        c.speed_cost,
        c.grass_gain,
        c.e_init,
        c.e_max,
        c.threshold,
        c.birth_cost,
        c.turn_sd,
        2 * c.radius if birth_dist is None else float(birth_dist),
    )
    cols = math.ceil(math.sqrt(c.cluster_count * c.width / c.height))
    ipar = (
        c.clustered,
        c.overgrazing_delay,
        c.dieback_delay,
        cols,
        math.ceil(c.cluster_count / cols),
        c.random_placement,
    )
    stops = np.array((c.stop_restrained, c.stop_over), float)
    o = _run(
        *st["grass"], *st["agents"], stops, tuple(map(float, fpar)), ipar, steps, seed, mu, sd, watch, every, track
    )
    keys = (
        "counts",
        "mean_stop",
        "low",
        "steps",
        "births",
        "collapses",
        "diebacks",
        "reached_half",
        "nb",
        "died",
        "parent",
    )
    return {"cfg": c, "grass": o[0], "agents": o[1], **dict(zip(keys, o[2:], strict=True))}


def clusters(st: dict, radius: float) -> np.ndarray:
    """Cluster of the nearest grass patch within `radius` of each gatherer, or -1 (World.groups)."""
    c = st["cfg"]
    gx, gy, clu = st["grass"][0], st["grass"][1], st["grass"][5]
    x, y = st["agents"][:2]
    if not c.clustered or not len(x):
        return np.full(len(x), -1, np.int64)
    dx = (gx[:, None] - x[None, :] + c.width / 2) % c.width - c.width / 2
    dy = (gy[:, None] - y[None, :] + c.height / 2) % c.height - c.height / 2
    d = np.hypot(dx, dy)
    k = np.argmin(d, 0)
    return np.where(d[k, np.arange(len(x))] <= radius, clu[k], -1)
