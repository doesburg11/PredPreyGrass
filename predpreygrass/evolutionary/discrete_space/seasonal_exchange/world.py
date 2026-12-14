"""A simple two-food world with hunters, gatherers and seasons: predators need meat and fruit, breed alone, and may give food to one another.

Cloned from `evolutionary/discrete_space/specialist_exchange/world.py`; new is only what `year` switches on (0: that world, exactly): fruit ripens
faster and slower in turn, and so do grass growth and the arrival of prey, in opposite seasons or in the same one. The yearly mean does not change.

Cloned from `evolutionary/discrete_space/direct_reciprocity_two_foods/world.py`; new is only what `kinds` switches on (off: that world, exactly).
A predator is born a hunter or a gatherer, at random. An attempt at its own food succeeds with chance `skill + gap`, at the other food with
`skill - gap`; a failed attempt leaves the food where it was. Partners are always one of each.

Food rules after `non_evolutionary/discrete_space/predator_bands` (two stores, death when either is empty, a birth needs enough of both,
scripted prey that flee and graze), without sexes, bands, learning or sharing by rule. Grid without edges. Compiled with numba.

Predator traits (columns of `gene`): P0, PC, PD = chance to give when the partner was never asked / gave last time / refused last time;
KEEP = it gives only when it holds at least this much; BIAS = it looks for meat when meat < fruit + BIAS.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numba import njit

SIZE = 100  # side of the default grid
NMAX, PMAX = 2000, 6000  # room for predators and prey per 100 x 100 cells
P0, PC, PD, KEEP, BIAS = range(5)
GAVE, REFUSED, UNKNOWN = 1, 0, -1


class Par(NamedTuple):
    """Calibrated: alert, arrive, ripen, fruits. The rest is fixed."""

    alert: float = 0.95  # chance per step that a prey notices the predators near it
    ripen: int = 200  # steps until a picked fruit is ripe again
    fruits: int = 800  # fruit plants
    arrive: float = 1.0  # prey arriving per step on random cells
    grasses: int = 1600  # as predator_bands: 100 per 625 cells
    grass_cap: float = 2.0
    grass_grow: float = 0.04
    fruit_gain: float = 3.0
    cost: float = 0.045  # per step and per food; half of predator_bands (0.18 in all for a moving predator)
    prey_cost: float = 0.07
    prey_birth: float = 8.0
    prey_child: float = 3.0
    success: float = 0.9  # of an attack
    birth: float = 6.0  # needed of each food
    child: float = 2.5  # of each food, paid by the parent
    cap: float = 12.0  # of each store
    sight: int = 3
    prey_view: int = 4
    flee: int = 2
    reach: int = 3  # cells between giver and receiver; also where partners are found
    lose: int = 15  # partners further apart lose each other
    short: float = 3.0  # below this a predator asks
    spare: float = 5.0  # from this on a predator can be asked
    gift: float = 2.0
    wait: int = 5  # steps between two requests of one predator
    error: float = 0.05  # an intended gift fails and counts as refused
    size: int = SIZE  # side of the grid; fruits, grasses and arrive are totals, not densities
    hear: int = 0  # a call for help carries this far; the partner then walks over. 0: only within reach
    trip: int = 30  # steps after which a helper that has not arrived gives up
    local: bool = True  # newborn next to its parent, or on a random cell
    shuffled: bool = False  # control: the record read is that of another pair
    mu: float = 0.0  # chance per trait and birth
    mu_bias: float = 0.0
    kinds: bool = False  # hunters (kind 0) and gatherers (kind 1)
    skill: float = 0.5  # mean chance that an attempt succeeds
    gap: float = 0.0  # added for the own food, subtracted for the other
    year: int = 0  # steps; 0: no seasons
    swing: float = 0.0  # growth varies between 1 - swing and 1 + swing times its mean
    opposite: bool = True  # meat is scarce when fruit is plentiful, or both are scarce together
    fruit_cap: float = 12.0  # of the fruit store; fruit keeps, meat does not
    ahead: bool = False  # with enough meat (`spare`), go for fruit as long as it fits in the store
    rest: int = 0  # steps after a birth before the parent can breed again


@njit(cache=True)
def _seed(s):
    np.random.seed(s)


@njit(cache=True)
def _near(a, b, size):
    d = abs(a - b)
    return min(d, size - d)


@njit(cache=True)
def _step_to(a, b, size):
    """One cell from a towards b, the short way round."""
    d = (b - a) % size
    return a if d == 0 else (a + 1) % size if d <= size // 2 else (a - 1) % size


@njit(cache=True)
def _find(pi, n, who):
    """Index of the predator with id `who`, or -1. Ids rise along the array."""
    lo, hi = 0, n - 1
    while lo <= hi:
        k = (lo + hi) // 2
        if pi[k, 0] == who:
            return k
        if pi[k, 0] < who:
            lo = k + 1
        else:
            hi = k - 1
    return -1


@njit(cache=True)
def _seen(pi, n, b, shuffled):
    """What giver b believes its partner did last time. Control: the whole record, "never asked" included, of a random other predator
    that has a partner."""
    if not shuffled:
        return pi[b, 9]
    seen, others = UNKNOWN, 0
    for j in range(n):
        if j != b and pi[j, 8] >= 0:
            others += 1
            if np.random.random() * others < 1:
                seen = pi[j, 9]
    return seen


@njit(cache=True)
def _run(pi, pf, gene, prey, pe, grass, fruit, n, q, next_id, now, steps, p, force, watch, blocks, marks_end, log):
    """pi: id, parent, x, y, heading, born, next request, label, partner id (-1: none), last act of the partner when asked,
    food it is bringing to its partner + 1 (0: none), step at which it gives that up, kind,
    step from which it can breed again. pf: meat, fruit. Changes everything in place.

    force: (donor id, receiver id, 1 or 0): in the first step this request is granted or refused whatever the donor wants; donor < 0: none. watch: two ids whose births are counted.
    Returns n, q, next_id, now, per-block sums, births of the watched, log length, sums of lives.
    Block columns: predators, gifts asked, made, meat gifts, births, deaths, prey, sum of five traits (7-11), minimum of predators (12),
    predators that could swap by their own stores (13), short of meat (14), short of fruit (15), caught (16), picked (17), label 1 (18),
    starved of meat (19), starved of fruit (20), refused (21), helpers setting out (22), arrived (23), no longer needed (24),
    asked from beyond reach (25), short of the other food while holding spare of the own (26), short of the own with spare of the other (27)."""
    size = grass.shape[0]
    out = np.zeros((blocks, 28))
    out[:, 12] = 1e9
    born = np.zeros(2)
    lives = np.zeros(3)  # deaths, summed age at death, births
    nlog = 0
    pgrid = np.zeros((size, size), np.int32)  # prey index + 1
    hunters = np.zeros((size, size), np.int32)
    for j in range(q):
        pgrid[prey[j, 0], prey[j, 1]] = j + 1
    for i in range(n):
        hunters[pi[i, 2], pi[i, 3]] += 1
    done = 0
    for s in range(steps):
        done += 1
        now += 1
        c = s * blocks // steps
        # ---- plants, by season
        wave = p.swing * np.sin(2 * np.pi * now / p.year) if p.year else 0.0
        meat_season, fruit_season = 1 - wave if p.opposite else 1 + wave, 1 + wave
        for x in range(size):
            for y in range(size):
                if grass[x, y] >= 0:
                    grass[x, y] = min(p.grass_cap, grass[x, y] + p.grass_grow * meat_season)
                if fruit[x, y] > 0:
                    fruit[x, y] -= 1 if not p.year else int(fruit_season) + (np.random.random() < fruit_season - int(fruit_season))
                    fruit[x, y] = max(fruit[x, y], 0)
        # ---- prey: flee if they notice a predator, else graze; blocked by other prey
        first = np.random.randint(0, q) if q > 0 else 0
        for jj in range(q):
            j = (jj + first) % q
            x, y = prey[j, 0], prey[j, 1]
            near = 99
            if np.random.random() < p.alert:
                for dx in range(-p.flee, p.flee + 1):
                    for dy in range(-p.flee, p.flee + 1):
                        if hunters[(x + dx) % size, (y + dy) % size] > 0:
                            near = min(near, max(abs(dx), abs(dy)))
            bx, by, best, ties = x, y, -1e9, 0
            if near < 99:
                for mx in range(-1, 2):
                    for my in range(-1, 2):
                        tx, ty = (x + mx) % size, (y + my) % size
                        if (mx != 0 or my != 0) and pgrid[tx, ty] > 0:
                            continue
                        d = 99
                        for dx in range(-p.flee, p.flee + 1):
                            for dy in range(-p.flee, p.flee + 1):
                                if hunters[(x + dx) % size, (y + dy) % size] > 0:
                                    d = min(d, max(abs(dx - mx), abs(dy - my)))
                        if d > best:
                            best, ties, bx, by = d, 1, tx, ty
                        elif d == best:
                            ties += 1
                            if np.random.random() * ties < 1:
                                bx, by = tx, ty
            elif grass[x, y] <= 0:
                gx = gy = 0
                gd = 99
                for dx in range(-p.prey_view, p.prey_view + 1):
                    for dy in range(-p.prey_view, p.prey_view + 1):
                        if grass[(x + dx) % size, (y + dy) % size] > 0.5:
                            d = max(abs(dx), abs(dy))
                            if d < gd:
                                gd, ties, gx, gy = d, 1, dx, dy
                            elif d == gd:
                                ties += 1
                                if np.random.random() * ties < 1:
                                    gx, gy = dx, dy
                if gd == 99:
                    gx, gy = np.random.randint(-1, 2), np.random.randint(-1, 2)
                tx = (x + (gx > 0) - (gx < 0)) % size
                ty = (y + (gy > 0) - (gy < 0)) % size
                if pgrid[tx, ty] == 0:
                    bx, by = tx, ty
            pgrid[x, y] = 0
            prey[j, 0], prey[j, 1] = bx, by
            pgrid[bx, by] = j + 1
            pe[j] -= p.prey_cost
            if grass[bx, by] > 0:
                pe[j] += grass[bx, by]
                grass[bx, by] = 0.0
        # ---- predators: go for the food they are shortest of
        first = np.random.randint(0, n) if n > 0 else 0
        for ii in range(n):
            i = (ii + first) % n
            x, y = pi[i, 2], pi[i, 3]
            dm = df = 99
            mx = my = fx = fy = 0
            tm = tf = 0
            for dx in range(-p.sight, p.sight + 1):
                for dy in range(-p.sight, p.sight + 1):
                    u, v = (x + dx) % size, (y + dy) % size
                    d = max(abs(dx), abs(dy))
                    if pgrid[u, v] > 0:
                        tm = 1 if d < dm else tm + (d == dm)
                        if d < dm or (d == dm and np.random.random() * tm < 1):
                            dm, mx, my = d, u, v
                    if fruit[u, v] == 0:
                        tf = 1 if d < df else tf + (d == df)
                        if d < df or (d == df and np.random.random() * tf < 1):
                            df, fx, fy = d, u, v
            # no interest in food that does not fit in the store
            if pf[i, 0] + 3.0 > p.cap:
                dm = 99
            if pf[i, 1] + p.fruit_gain > p.fruit_cap:
                df = 99
            meat = pf[i, 0] < pf[i, 1] + gene[i, BIAS] and not (p.ahead and pf[i, 0] >= p.spare)
            helped = -1
            if pi[i, 10] > 0:
                b = _find(pi, n, pi[i, 8])
                if b >= 0 and max(_near(x, pi[b, 2], size), _near(y, pi[b, 3], size)) > p.reach:
                    helped = b
            if helped >= 0:  # on its way to a partner that called: no search for food
                tx, ty = _step_to(x, pi[helped, 2], size), _step_to(y, pi[helped, 3], size)
            elif dm == 99 and df == 99:
                b = _find(pi, n, pi[i, 8]) if pi[i, 8] >= 0 else -1
                if b >= 0 and max(_near(x, pi[b, 2], size), _near(y, pi[b, 3], size)) > p.reach:  # back to the partner
                    tx, ty = _step_to(x, pi[b, 2], size), _step_to(y, pi[b, 3], size)
                else:
                    if np.random.random() < 0.1:
                        pi[i, 4] = np.random.randint(0, 8)
                    h = pi[i, 4] + (pi[i, 4] >= 4)
                    tx, ty = (x + h // 3 - 1) % size, (y + h % 3 - 1) % size
            elif dm < 99 and (meat or df == 99):
                tx, ty = _step_to(x, mx, size), _step_to(y, my, size)
            else:
                tx, ty = _step_to(x, fx, size), _step_to(y, fy, size)
            hunters[x, y] -= 1
            hunters[tx, ty] += 1
            pi[i, 2], pi[i, 3] = tx, ty
            hunts, picks = p.success, 1.0
            if p.kinds:
                hunts, picks = p.skill + p.gap * (1 - 2 * pi[i, 12]), p.skill - p.gap * (1 - 2 * pi[i, 12])
            if fruit[tx, ty] == 0 and pf[i, 1] + p.fruit_gain <= p.fruit_cap and (picks >= 1 or np.random.random() < picks):
                pf[i, 1] += p.fruit_gain
                fruit[tx, ty] = p.ripen
                out[c, 17] += 1
            j = pgrid[tx, ty] - 1
            if j >= 0 and pf[i, 0] + 3.0 <= p.cap and np.random.random() < hunts:
                pf[i, 0] = min(p.cap, pf[i, 0] + pe[j])
                pgrid[tx, ty] = 0
                q -= 1
                if j != q:
                    prey[j] = prey[q]
                    pe[j] = pe[q]
                    pgrid[prey[j, 0], prey[j, 1]] = j + 1
                out[c, 16] += 1
        # ---- partners: lost by death or distance; two free predators within reach become partners
        for i in range(n):
            if pi[i, 8] >= 0:
                b = _find(pi, n, pi[i, 8])
                if b < 0 or max(_near(pi[i, 2], pi[b, 2], size), _near(pi[i, 3], pi[b, 3], size)) > p.lose:
                    pi[i, 8], pi[i, 9], pi[i, 10] = -1, UNKNOWN, 0
                    if b >= 0:
                        pi[b, 8], pi[b, 9], pi[b, 10] = -1, UNKNOWN, 0
        for ii in range(n):
            i = (ii + first) % n
            if pi[i, 8] >= 0:
                continue
            b, best, ties = -1, p.reach + 1, 0
            for j in range(n):
                if j == i or pi[j, 8] >= 0 or (p.kinds and pi[j, 12] == pi[i, 12]):
                    continue
                d = max(_near(pi[i, 2], pi[j, 2], size), _near(pi[i, 3], pi[j, 3], size))
                if d < best:
                    b, best, ties = j, d, 1
                elif d == best and d <= p.reach:
                    ties += 1
                    if np.random.random() * ties < 1:
                        b = j
            if b >= 0:
                pi[i, 8], pi[b, 8] = pi[b, 0], pi[i, 0]
                pi[i, 9] = pi[b, 9] = UNKNOWN
        # ---- helpers that were called: give on arrival; the caller only sees whether help came
        for ii in range(n):
            b = (ii + first) % n
            if pi[b, 10] == 0:
                continue
            i, k = _find(pi, n, pi[b, 8]), pi[b, 10] - 1
            if pf[i, k] >= p.short:  # found food in the meantime: the call is withdrawn, no record
                out[c, 24] += 1
            elif max(_near(pi[i, 2], pi[b, 2], size), _near(pi[i, 3], pi[b, 3], size)) <= p.reach and pf[b, k] > p.gift + p.cost:
                pf[b, k] -= p.gift
                pf[i, k] += p.gift
                pi[i, 9] = GAVE
                out[c, 2] += 1
                out[c, 3] += k == 0
                out[c, 23] += 1
            elif now >= pi[b, 11]:
                pi[i, 9] = REFUSED
            else:
                continue
            pi[b, 10] = 0
        # ---- gifts: a predator short of a food asks its partner, if that one has spare and is within reach
        for ii in range(n):
            i = (ii + first) % n
            if pi[i, 8] < 0 or pi[i, 6] > now:
                continue
            k = 0 if pf[i, 0] <= pf[i, 1] else 1
            b = _find(pi, n, pi[i, 8])
            away = max(_near(pi[i, 2], pi[b, 2], size), _near(pi[i, 3], pi[b, 3], size))
            if pf[i, k] >= p.short or pf[b, k] < p.spare or away > max(p.reach, p.hear) or pi[b, 10] > 0:
                continue
            pi[i, 6] = now + p.wait
            r = _seen(pi, n, b, p.shuffled)
            chance = gene[b, PC] if r == GAVE else gene[b, PD] if r == REFUSED else gene[b, P0]
            gives = np.random.random() < chance and pf[b, k] >= gene[b, KEEP]
            if np.random.random() < p.error:
                gives = False
            if s == 0 and pi[b, 0] == force[0] and pi[i, 0] == force[1]:
                gives = force[2] == 1
            out[c, 1] += 1
            out[c, 25] += away > p.reach
            if gives and away > p.reach:
                pi[b, 10], pi[b, 11] = k + 1, now + p.trip
                out[c, 22] += 1
            elif gives:
                pf[b, k] -= p.gift
                pf[i, k] += p.gift
                out[c, 2] += 1
                out[c, 3] += k == 0
            else:
                out[c, 21] += 1
            if not gives or away <= p.reach:
                pi[i, 9] = GAVE if gives else REFUSED
            if nlog < len(log):
                kin = pi[i, 1] == pi[b, 0] or pi[b, 1] == pi[i, 0] or (pi[i, 1] == pi[b, 1] and pi[i, 1] >= 0)
                log[nlog, 0], log[nlog, 1], log[nlog, 2] = now, pi[b, 0], pi[i, 0]
                log[nlog, 3], log[nlog, 4], log[nlog, 5] = gives, k, kin
                nlog += 1
        # ---- upkeep and deaths
        keep = 0
        for i in range(n):
            pf[i, 0] -= p.cost
            pf[i, 1] -= p.cost
            if pf[i, 0] <= 0 or pf[i, 1] <= 0:
                hunters[pi[i, 2], pi[i, 3]] -= 1
                out[c, 5] += 1
                out[c, 19 if pf[i, 0] <= pf[i, 1] else 20] += 1
                lives[0] += 1
                lives[1] += now - pi[i, 5]
                continue
            if keep != i:
                pi[keep] = pi[i]
                pf[keep] = pf[i]
                gene[keep] = gene[i]
            keep += 1
        n = keep
        j = 0
        while j < q:
            if pe[j] <= 0:
                pgrid[prey[j, 0], prey[j, 1]] = 0
                q -= 1
                if j != q:
                    prey[j] = prey[q]
                    pe[j] = pe[q]
                    pgrid[prey[j, 0], prey[j, 1]] = j + 1
            else:
                j += 1
        # ---- births
        for i in range(n):
            if n == len(pi) or pf[i, 0] < p.birth or pf[i, 1] < p.birth or pi[i, 13] > now:
                continue
            k = n
            n += 1
            pf[i, 0] -= p.child
            pf[i, 1] -= p.child
            pf[k, 0] = pf[k, 1] = p.child
            gene[k] = gene[i]
            for t in range(5):
                if np.random.random() < (p.mu_bias if t == BIAS else p.mu):
                    lo, hi = (0.0, 1.0) if t <= PD else (p.spare, p.cap) if t == KEEP else (-p.cap, p.cap)
                    if np.random.random() < 0.5:
                        gene[k, t] = lo + (hi - lo) * np.random.random()
                    else:
                        gene[k, t] = min(hi, max(lo, gene[k, t] + 0.1 * (hi - lo) * np.random.standard_normal()))
            pi[k] = pi[i]
            pi[k, 0], pi[k, 1], pi[k, 5], pi[k, 6] = next_id, pi[i, 0], now, now
            next_id += 1
            if p.local:
                h = np.random.randint(0, 8)
                h += h >= 4
                pi[k, 2], pi[k, 3] = (pi[i, 2] + h // 3 - 1) % size, (pi[i, 3] + h % 3 - 1) % size
            else:
                pi[k, 2], pi[k, 3] = np.random.randint(0, size), np.random.randint(0, size)
            hunters[pi[k, 2], pi[k, 3]] += 1
            pi[k, 8], pi[k, 9], pi[k, 10] = -1, UNKNOWN, 0
            pi[i, 13], pi[k, 13] = now + p.rest, 0
            if p.kinds:
                pi[k, 12] = np.random.randint(0, 2)
            out[c, 4] += 1
            lives[2] += 1
            for w in range(2):
                born[w] += pi[i, 0] == watch[w]
        for j in range(q):
            if q == len(prey) or pe[j] < p.prey_birth:
                continue
            h0 = np.random.randint(0, 8)
            for hh in range(8):
                h = (h0 + hh) % 8
                h += h >= 4
                tx, ty = (prey[j, 0] + h // 3 - 1) % size, (prey[j, 1] + h % 3 - 1) % size
                if pgrid[tx, ty] == 0:
                    pe[j] -= p.prey_child
                    prey[q, 0], prey[q, 1] = tx, ty
                    pe[q] = p.prey_child
                    q += 1
                    pgrid[tx, ty] = q
                    break
        # ---- prey from outside
        come = p.arrive * meat_season
        k = int(come) + (np.random.random() < come - int(come))
        for _ in range(k):
            tx, ty = np.random.randint(0, size), np.random.randint(0, size)
            if q < len(prey) and pgrid[tx, ty] == 0:
                prey[q, 0], prey[q, 1] = tx, ty
                pe[q] = p.prey_child
                q += 1
                pgrid[tx, ty] = q
        # ---- counts
        out[c, 0] += n
        out[c, 6] += q
        out[c, 12] = min(out[c, 12], n)
        ones = 0
        alive = 0
        for i in range(n):
            for t in range(5):
                out[c, 7 + t] += gene[i, t]
            m, f = pf[i, 0], pf[i, 1]
            out[c, 13] += (m >= p.spare and f < p.short) or (f >= p.spare and m < p.short)
            own, other = (m, f) if pi[i, 12] == 0 else (f, m)
            out[c, 26] += own >= p.spare and other < p.short
            out[c, 27] += other >= p.spare and own < p.short
            out[c, 14] += m < p.short
            out[c, 15] += f < p.short
            ones += pi[i, 7]
            alive += pi[i, 0] == watch[0] or pi[i, 0] == watch[1]
        out[c, 18] += ones
        if n == 0 or (q == 0 and p.arrive == 0) or (marks_end and (ones == 0 or ones == n)) or (watch[0] >= 0 and alive == 0):
            break
    return n, q, next_id, now, done, out, born, nlog, lives


NEVER = (0.0, 0.0, 0.0, 5.0, 0.0)
ALWAYS = (1.0, 1.0, 1.0, 5.0, 0.0)
RECIP = (1.0, 1.0, 0.0, 5.0, 0.0)
NO_LOG = np.zeros((0, 6), np.int64)


def new(seed: int, p: Par, gene=NEVER, n: int = 150, q: int = 1000) -> dict:
    r, size = np.random.default_rng(seed), p.size
    nmax, pmax = (round(x * (size / SIZE) ** 2) for x in (NMAX, PMAX))
    pi = np.zeros((nmax, 14), np.int64)
    pi[:n, 0], pi[:n, 1] = np.arange(n), -1
    pi[:n, 2:4] = r.integers(0, size, (n, 2))
    pi[:n, 4] = r.integers(0, 8, n)
    pi[:, 8:10] = -1
    pf = np.zeros((nmax, 2))
    pf[:n] = r.uniform(p.child, p.birth, (n, 2))
    g = np.zeros((nmax, 5))
    g[:n] = gene
    cells = r.permutation(size * size)
    prey = np.zeros((pmax, 2), np.int64)
    prey[:q, 0], prey[:q, 1] = cells[:q] // size, cells[:q] % size
    pe = np.zeros(pmax)
    pe[:q] = p.prey_child
    grass = np.full(size * size, -1.0)
    grass[r.permutation(size * size)[: p.grasses]] = p.grass_cap
    fruit = np.full(size * size, -1, np.int64)
    fruit[r.permutation(size * size)[: p.fruits]] = r.integers(0, p.ripen + 1, p.fruits)
    if p.kinds:
        pi[:n, 12] = r.permutation(n) % 2
    return {"pi": pi, "pf": pf, "gene": g,
            "prey": prey, "pe": pe, "grass": grass.reshape(size, size), "fruit": fruit.reshape(size, size), "n": n, "q": q, "next_id": n,
            "now": 0}


def copy(st: dict) -> dict:
    return {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in st.items()}


def run(st: dict, steps: int, seed: int, p: Par, force=(-1, -1, 0), watch=(-1, -1), blocks=1, marks_end=False, log=0) -> dict:
    """Runs `st` in place."""
    _seed(seed)
    buf = np.zeros((log, 6), np.int64) if log else NO_LOG
    n, q, nid, now, done, out, born, nlog, lives = _run(
        *(st[k] for k in ("pi", "pf", "gene", "prey", "pe", "grass", "fruit", "n", "q", "next_id", "now")), steps, p,
        np.array(force, np.int64), np.array(watch, np.int64), blocks, marks_end, buf)
    st.update(n=n, q=q, next_id=nid, now=now)
    return {"steps": done, "out": out, "born": born, "log": buf[:nlog], "lives": lives}
