# ruff: noqa: E702, E731, E402, E741
"""Rule-based predators that live on food arriving at a fixed rate, with or without rescue gifts (PREREG.md, "World").

One step: food arrives; every predator walks to the nearest food in view (or wanders) and eats what it reaches; it pays
its cost and starves at 0; births; then gifts. All numbers are PredPreyGrass's or measured in its recorded plays.
"""

from __future__ import annotations

import json
import math
from typing import NamedTuple

import numpy as np
from numba import njit

from predpreygrass.non_evolutionary.continuous_space.time_limited_births_screen import screen as base

CAL = json.loads((base.RESULTS / "calibration.json").read_text())
GAINS = np.asarray(CAL["gains"], float)  # energy of a catch
COST = float(CAL["m"])  # per step
SIDE = 1600.0  # four PredPreyGrass arenas
FOOD = 50 * COST / float(GAINS.mean())  # arrivals per step: feeds 50 predators if nothing is wasted
SPEED, VIEW, REACH, CHILD_AT, TURN = 5.0, 200.0, 32.0, 32.0, 0.3
import os

CAP, THRESHOLD, BIRTH_COST, NEWBORN = 24.0, 12.0, float(os.environ["BC"]), 5.0
MAXN, MAXF = 1000, 5000


class Rule(NamedTuple):
    gift: float
    rescue: float  # due when the receiver's energy falls below this
    keep: float  # a giver has at least this much before giving


@njit(cache=False)
def seed_stream(s):
    np.random.seed(s)


@njit(cache=False)
def _wrap(d):
    if d >= SIDE / 2:
        return d - SIDE
    if d < -SIDE / 2:
        return d + SIDE
    return d


@njit(cache=False)
def _next(state):
    """Uniform draw from the food's own stream (splitmix64), so that two copies of a world get the same food."""
    state[0] += np.uint64(0x9E3779B97F4A7C15)
    z = state[0]
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return float(z >> np.uint64(11)) / 9007199254740992.0


@njit(cache=False)
def _giver(x, y, e, old, i, keep):
    """The nearest other within view with at least `keep`, or -1."""
    bd, b = VIEW, -1
    for j in range(old):
        if j == i or e[j] < keep:
            continue
        dx = abs(x[j] - x[i])
        dx = min(dx, SIDE - dx)
        dy = abs(y[j] - y[i])
        dy = min(dy, SIDE - dy)
        d = math.hypot(dx, dy)
        if d <= bd:
            bd, b = d, j
    return b


@njit(cache=False)
def _gifts(x, y, e, before, old, first, gift, rescue, keep, giving, p_stop):
    """Gifts of one step, in order, from receiver `first` on. Stops before a sampled gift.
    Returns falls, gifts due, gifts made, and the sampled receiver and giver (or -1, -1)."""
    falls = due = made = 0
    for i in range(first, old):
        if not (before[i] >= rescue and e[i] < rescue):
            continue
        falls += 1
        b = _giver(x, y, e, old, i, keep)
        if b < 0:
            continue
        due += 1
        if p_stop > 0 and np.random.random() < p_stop:
            return falls, due, made, i, b
        if giving:
            e[b] -= gift
            e[i] = min(CAP, e[i] + gift)
            made += 1
    return falls, due, made, -1, -1


@njit(cache=False)
def _run(
    before,
    food_state,
    x,
    y,
    h,
    e,
    tau,
    ident,
    label,
    n,
    fx,
    fy,
    fg,
    nf,
    next_id,
    wait,
    steps,
    food,
    gift,
    rescue,
    keep,
    giving,
    p_stop,
    focal_r,
    focal_g,
    marks,
    watch,
    trace,
):
    """Changes the arrays in place. Stops after `steps`, at a sampled gift event (probability p_stop each), when nobody
    is left, or (watch) when one label is left."""
    born = np.zeros((marks.shape[0], 3), np.int64)  # births so far of receiver, giver, everybody, at each mark
    br = bg = births = deaths = gifts = due = at_risk = 0
    people = wasted = eaten_e = rich = 0.0
    er = eg = -1
    best, tgt = np.empty(MAXN), np.empty(MAXN, np.int64)
    series = np.zeros((steps // trace if trace > 0 else 0, 2), np.int64)
    s = 0
    mark = old = 0
    none_arrive = math.exp(-food)
    while s < steps:
        s += 1
        p = _next(food_state)
        while p > none_arrive:  # Poisson number of arrivals
            p *= _next(food_state)
            if nf >= MAXF:
                raise ValueError("too much food")
            fx[nf], fy[nf] = SIDE * _next(food_state), SIDE * _next(food_state)
            fg[nf] = GAINS[int(_next(food_state) * GAINS.shape[0])]
            nf += 1
        for i in range(n):
            before[i] = e[i]
            bd, b = VIEW, -1
            for k in range(nf):
                dx = abs(fx[k] - x[i])
                dx = min(dx, SIDE - dx)
                if dx > bd:
                    continue
                dy = abs(fy[k] - y[i])
                dy = min(dy, SIDE - dy)
                d = math.hypot(dx, dy)
                if d <= bd:
                    bd, b = d, k
            best[i], tgt[i] = bd, b
        for i in range(n):
            v = SPEED
            if tgt[i] >= 0:
                h[i] = math.atan2(_wrap(fy[tgt[i]] - y[i]), _wrap(fx[tgt[i]] - x[i]))
                v = min(v, best[i])
            else:
                h[i] += TURN * np.random.normal()
            x[i] = (x[i] + v * math.cos(h[i])) % SIDE
            y[i] = (y[i] + v * math.sin(h[i])) % SIDE
        # each food item goes to the nearest predator that reaches it
        k = 0
        while k < nf:
            bd, b = REACH, -1
            for i in range(n):
                dx = abs(fx[k] - x[i])
                dx = min(dx, SIDE - dx)
                if dx > bd:
                    continue
                dy = abs(fy[k] - y[i])
                dy = min(dy, SIDE - dy)
                d = math.hypot(dx, dy)
                if d <= bd:
                    bd, b = d, i
            if b < 0:
                k += 1
                continue
            got = min(fg[k], CAP - e[b])
            eaten_e += fg[k]
            wasted += fg[k] - got
            e[b] += got
            nf -= 1
            fx[k], fy[k], fg[k] = fx[nf], fy[nf], fg[nf]
        m = 0
        for i in range(n):
            left = e[i] - COST
            if left > 0:
                x[m], y[m], h[m], tau[m], ident[m], label[m] = x[i], y[i], h[i], tau[i], ident[i], label[i]
                before[m], e[m] = before[i], left
                m += 1
            else:
                deaths += 1
        n = m
        old = n
        for i in range(old):
            if e[i] >= THRESHOLD and tau[i] == 0:
                if n >= MAXN:
                    raise ValueError("too many predators")
                a = 2 * math.pi * np.random.random()
                x[n], y[n] = (x[i] + CHILD_AT * math.cos(a)) % SIDE, (y[i] + CHILD_AT * math.sin(a)) % SIDE
                h[n], e[n], tau[n], ident[n], label[n] = 2 * math.pi * np.random.random(), NEWBORN, 0, next_id, label[i]
                before[n] = NEWBORN
                e[i] -= BIRTH_COST
                tau[i] = wait
                n += 1
                next_id += 1
                births += 1
                br += ident[i] == focal_r
                bg += ident[i] == focal_g
            elif tau[i] > 0:
                tau[i] -= 1
        falls, d, made, er, eg = _gifts(x, y, e, before, old, 0, gift, rescue, keep, giving, p_stop)
        at_risk += falls
        due += d
        gifts += made
        people += n
        for i in range(n):
            rich += e[i] >= keep
        if trace > 0 and s % trace == 0:
            series[s // trace - 1, 0], series[s // trace - 1, 1] = n, label[:n].sum()
        while mark < marks.shape[0] and s == marks[mark]:
            born[mark, 0], born[mark, 1], born[mark, 2] = br, bg, births
            mark += 1
        if er >= 0 or n == 0:
            break
        if watch:
            c = label[:n].sum()
            if c == 0 or c == n:
                break
    while mark < marks.shape[0]:  # ended early: nobody left, so no more births
        born[mark, 0], born[mark, 1], born[mark, 2] = br, bg, births
        mark += 1
    return (
        n,
        nf,
        next_id,
        s,
        old,
        er,
        eg,
        born,
        series,
        np.array([people, births, deaths, eaten_e, wasted, at_risk, due, gifts, rich], np.float64),
    )


NO_RULE = Rule(0.0, -1.0, 1e9)
STATS = ("people", "births", "deaths", "eaten", "wasted", "at_risk", "due", "gifts", "rich")


def new(seed: int, n: int = 40) -> dict:
    """n predators with energy from 5 to 12 and no birth wait, and no food yet."""
    r = np.random.default_rng(seed)
    a = {
        "x": np.zeros(MAXN),
        "y": np.zeros(MAXN),
        "h": np.zeros(MAXN),
        "e": np.zeros(MAXN),
        "tau": np.zeros(MAXN, np.int64),
        "ident": np.zeros(MAXN, np.int64),
        "label": np.zeros(MAXN, np.int64),
        "before": np.zeros(MAXN),
        "old": 0,
        "fx": np.zeros(MAXF),
        "fy": np.zeros(MAXF),
        "fg": np.zeros(MAXF),
        "n": n,
        "nf": 0,
        "next_id": n,
    }
    a["x"][:n], a["y"][:n] = r.uniform(0, SIDE, n), r.uniform(0, SIDE, n)
    a["h"][:n], a["e"][:n] = r.uniform(0, 2 * math.pi, n), r.uniform(NEWBORN, THRESHOLD, n)
    a["ident"][:n] = np.arange(n)
    return a


def copy(st: dict) -> dict:
    return {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in st.items()}


def run(
    st: dict,
    steps: int,
    wait: int,
    seed: int,
    rule: Rule = NO_RULE,
    giving: bool = False,
    p_stop: float = 0.0,
    focal=(-1, -1),
    marks=(),
    watch: bool = False,
    trace: int = 0,
    food: float = FOOD,
) -> dict:
    """Runs `st` in place. With p_stop, stops after a step in which a gift was due and sampled; `event` then holds the
    receiver's and giver's index, and neither that gift nor the later ones of the step have been made (see `finish`)."""
    if seed >= 0:
        seed_stream(seed)
    n, nf, nid, s, old, er, eg, born, series, stats = _run(
        st["before"],
        np.array([max(seed, 0)], np.uint64),
        st["x"],
        st["y"],
        st["h"],
        st["e"],
        st["tau"],
        st["ident"],
        st["label"],
        st["n"],
        st["fx"],
        st["fy"],
        st["fg"],
        st["nf"],
        st["next_id"],
        wait,
        steps,
        food,
        *map(float, rule),
        giving,
        p_stop,
        int(focal[0]),
        int(focal[1]),
        np.asarray(marks, np.int64),
        watch,
        trace,
    )
    st["n"], st["nf"], st["next_id"], st["old"] = n, nf, nid, old
    return {
        "steps": s,
        "event": (er, eg) if er >= 0 else None,
        "born": born,
        "series": series,
        **dict(zip(STATS, stats.tolist(), strict=True)),
    }


def finish(st: dict, event, rule: Rule, make: bool, giving: bool) -> None:
    """Completes the step in which `event` was sampled: that gift if `make`, then the others of the step if `giving`."""
    r, g = event
    if make:
        st["e"][g] -= rule.gift
        st["e"][r] = min(CAP, st["e"][r] + rule.gift)
    _gifts(st["x"], st["y"], st["e"], st["before"], st["old"], r + 1, *map(float, rule), giving, 0.0)
