"""Compiled copy of `base_environment_discrete` for large worlds, with predators that have ancestry and genes.

Same rules, same order of events, same floating-point numbers as the engine when order="engine" (test_fast_world.py replays
the engine's runs). Options that are NOT the engine's: order="random" (within a species the animals act in a new random
order every step, instead of the alphabetical order of their names), random birth places for predators, and an allele that
halves its bearer's energy loss. IDs never run out.

order="keyed" is order="random" with each animal's own random numbers: its place in the acting order, its random birth place
and (in `keyed_noise`) its choice of action come from a hash of its key and the step, not from one shared stream. A child's
key is a hash of its mother's key and her number of children. Two copies of a world then stay identical except where a
difference actually reaches (used for removal experiments, KS-03).
"""
import numpy as np
from numba import njit

from predpreygrass.non_evolutionary.discrete_space.base_environment_discrete.config_env import config_env as C

PRED, PREY = 0, 1
LOSS = np.array([C["energy_loss_per_step_predator"], C["energy_loss_per_step_prey"]])
THRESHOLD = np.array([C["predator_creation_energy_threshold"], C["prey_creation_energy_threshold"]])
START = np.array([C["initial_energy_predator"], C["initial_energy_prey"]])
GRASS_MAX, GRASS_GAIN = C["initial_energy_grass"], C["energy_gain_per_step_grass"]
RANGE = (C["predator_obs_range"], C["prey_obs_range"])
BASE_GRID = C["grid_size"]
INT = ("species", "num", "x", "y", "allele", "lineage", "mother", "genome", "born", "key", "kids", "ready")
KEY, KIDS, READY = 9, 10, 11
MASK = (1 << 62) - 1
EVENTS = ("births", "caught", "starved", "steps_lived", "old_age")

# Humanlike ageing of predators (option `ageing`; prey do not age). Ages in years = steps / STEPS_PER_YEAR.
# Fertility relative to ages 20-24: Coale & Trussell (1974) natural-fertility standard, by five-year group (20-24 1, 25-29 0.937,
# 30-34 0.859, 35-39 0.700, 40-44 0.363, 45-49 0.052), placed at group midpoints and interpolated; 0 before 15, 0.5 at 17.5
# (adolescent subfecundity, an assumption), 0 from 50. A birth attempt at the energy threshold succeeds with that chance; after a
# failed attempt the predator waits a random time (exponential, mean RETRY steps) and keeps its energy. Death of old age: Gompertz
# hazard a * exp(b * years), doubling every 8 years and with its mode at 72 years (Gurven & Kaplan 2007, foragers). After every
# birth a random wait (exponential, mean POSTPARTUM steps) before the next attempt.
# Option `ageing` = True (fertility ends at 50) or the age in years at which fertility ends: an end below 50 makes the decline
# after DECLINE years steeper (ages above DECLINE are stretched onto the standard), the curve before DECLINE is unchanged.
STEPS_PER_YEAR = 2.5
FERTILITY_AGE = np.array([15.0, 17.5, 22.5, 27.5, 32.5, 37.5, 42.5, 47.5, 50.0])
FERTILITY = np.array([0.0, 0.5, 1.0, 0.937, 0.859, 0.700, 0.363, 0.052, 0.0])
RETRY = 30.0
POSTPARTUM = 3.0 * STEPS_PER_YEAR  # mean wait after a birth (exponential), as no new pregnancy while nursing; about 2-3 years in foragers
DECLINE, END = 32.5, 50.0
GOMPERTZ_B = np.log(2) / 8
GOMPERTZ_A = GOMPERTZ_B * np.exp(-GOMPERTZ_B * 72)  # hazard per year; the mode of deaths is where the hazard equals b


@njit(cache=True)
def fertility(years, end=END):
    if end != END and years > DECLINE:
        years = DECLINE + (years - DECLINE) * (END - DECLINE) / (end - DECLINE)
    if years < FERTILITY_AGE[0] or years >= FERTILITY_AGE[-1]:
        return 0.0
    return np.interp(years, FERTILITY_AGE, FERTILITY)


@njit(cache=True)
def _mix(z):
    """splitmix64 finaliser on uint64."""
    z = z + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


@njit(cache=True)
def _hash(a, b, c):
    """A non-negative 62-bit hash of three whole numbers (a, b, c >= 0)."""
    return np.int64(_mix(_mix(_mix(np.uint64(a)) ^ np.uint64(b)) ^ np.uint64(c)) & np.uint64(MASK))


@njit(cache=True)
def _uniform(a, b, c):
    """A number in (0, 1) from a hash."""
    return (np.float64(_hash(a, b, c) >> 9) + 0.5) / 2.0**53


@njit(cache=True)
def keyed_noise(keys, t, k):
    """Gumbel noise per key and action at step t: argmax(logits + noise) samples the policy."""
    out = np.empty((len(keys), k), np.float32)
    for i in range(len(keys)):
        for j in range(k):
            out[i, j] = -np.log(-np.log(_uniform(keys[i], t, 16 + j)))
    return out


@njit(cache=True)
def _name_key(species, k):
    """Sorts numbers as the engine sorts names: predators first, then "10" before "2"."""
    d, p = 1, 10
    while p <= k:
        d, p = d + 1, p * 10
    return species * 10**15 + k * 10 ** (12 - d) * 100 + d


@njit(cache=True)
def _order(a, n, random, numeric, rng, keyed, now):
    key = np.empty(n)
    for i in range(n):
        s, k = a[0, i], a[1, i]
        if keyed:
            key[i] = s + _uniform(a[KEY, i], now, 1) / 2
        else:
            key[i] = s + rng.random() / 2 if random else s * 1e15 + k if numeric else _name_key(s, k)
    return np.argsort(key)


@njit(cache=True)
def _step(a, e, n, g, has_grass, occ, nxt, action, now, random, numeric, loss_factor, scatter, mutation, rng, forced, events, keyed, eaten, ageing):
    """a: whole numbers per animal (rows INT); e: energy; g: the engine's grid channels 1-3. Animals are kept in order of
    birth. events[species, allele, kind]; eaten[predator number]: prey energy eaten. Returns the number of animals and of forced birth places used."""
    G = g.shape[1]
    old_n = n
    order = _order(a, n, random, numeric, rng, keyed, now)
    dead = np.zeros(n, np.bool_)
    for i in order:  # costs; the engine writes the grid in the same order
        s = a[0, i]
        e[i] += LOSS[s] * loss_factor if s == PRED and a[4, i] == 1 and loss_factor > 0 else 0.0
        e[i] -= LOSS[s]
        g[s, a[2, i], a[3, i]] = e[i]
        events[s, a[4, i], 3] += 1
    for x in range(G):
        for y in range(G):
            if has_grass[x, y]:
                g[2, x, y] = min(g[2, x, y] + GRASS_GAIN, GRASS_MAX)
    for i in order:
        s, x0, y0 = a[0, i], a[2, i], a[3, i]
        x = min(max(x0 + action[i] // 3 - 1, 0), G - 1)
        y = min(max(y0 + action[i] % 3 - 1, 0), G - 1)
        if g[s, x, y] > 0:
            x, y = x0, y0
        a[2, i], a[3, i] = x, y
        g[s, x0, y0] = 0
        g[s, x, y] = e[i]
        occ[x0, y0] -= 1
        occ[x, y] += 1
    first, later = np.full((G, G), -1, np.int64), np.full(n, -1, np.int64)  # prey per cell, oldest first
    for i in range(n - 1, -1, -1):
        if a[0, i] == PREY:
            later[i] = first[a[2, i], a[3, i]]
            first[a[2, i], a[3, i]] = i
    for i in order:
        if dead[i]:
            continue
        s, x, y = a[0, i], a[2, i], a[3, i]
        old = False
        if ageing and s == PRED and e[i] > 0:
            years = (now - a[8, i]) / STEPS_PER_YEAR
            hazard = GOMPERTZ_A * np.exp(GOMPERTZ_B * years) / STEPS_PER_YEAR
            old = (_uniform(a[KEY, i], now, 2002) if keyed else rng.random()) < hazard
        if e[i] <= 0 or old:
            dead[i] = True
            events[s, a[4, i], 4 if old else 2] += 1
            g[s, x, y] = 0
            occ[x, y] -= 1
        elif s == PRED:
            j = first[x, y]
            if j >= 0:
                first[x, y] = later[j]
                e[i] += e[j]
                eaten[a[1, i]] += e[j]
                g[PRED, x, y] = e[i]
                dead[j] = True
                events[PREY, a[4, j], 1] += 1
                g[PREY, x, y] = 0
                occ[x, y] -= 1
        elif has_grass[x, y]:
            e[i] += g[2, x, y]
            g[PREY, x, y] = e[i]
            g[2, x, y] = 0
    used = 0
    for i in order:
        s = a[0, i]
        if dead[i] or e[i] < THRESHOLD[s]:
            continue
        if ageing and s == PRED:
            if now < a[READY, i]:
                continue
            if (_uniform(a[KEY, i], now, 2000) if keyed else rng.random()) >= fertility((now - a[8, i]) / STEPS_PER_YEAR, ageing):
                u = _uniform(a[KEY, i], now, 2001) if keyed else rng.random()
                a[READY, i] = now + 1 + np.int64(-np.log(u) * RETRY)
                continue
        if n >= a.shape[1]:
            raise ValueError("too many animals")
        x, y = -1, -1
        if not (scatter and s == PRED):
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                u, v = a[2, i] + dx, a[3, i] + dy
                if 0 <= u < G and 0 <= v < G and occ[u, v] == 0:
                    x, y = u, v
                    break
        if x < 0 and used < forced.shape[0]:
            x, y = forced[used, 0], forced[used, 1]
            used += 1
        if x < 0:
            free = 0
            for u in range(G):
                for v in range(G):
                    free += occ[u, v] == 0
            if free == 0:
                continue
            tries = 0
            while True:
                if keyed:
                    h = _hash(a[KEY, i], now, 1000 + tries)
                    x, y, tries = h % G, (h // G) % G, tries + 1
                else:
                    x, y = rng.integers(0, G), rng.integers(0, G)
                if occ[x, y] == 0:
                    break
        e[n], e[i] = START[s], e[i] - START[s]
        a[:, n] = a[:, i]
        a[1, n], a[2, n], a[3, n], a[6, n], a[8, n] = nxt[s], x, y, a[1, i], now
        a[KEY, n], a[KIDS, n], a[READY, n] = _hash(a[KEY, i], a[KIDS, i], 7), 0, 0
        a[KIDS, i] += 1
        if ageing and s == PRED:
            a[READY, i] = now + 1 + np.int64(-np.log(_uniform(a[KEY, i], now, 2004) if keyed else rng.random()) * POSTPARTUM)
        if s == PRED and mutation > 0 and (_uniform(a[KEY, n], 0, 3) if keyed else rng.random()) < mutation:
            a[4, n] = 1 - a[4, n]
        nxt[s] += 1
        occ[x, y] += 1
        g[s, x, y] = START[s]
        g[s, a[2, i], a[3, i]] = e[i]
        events[s, a[4, i], 0] += 1
        n += 1
    m = 0
    for i in range(n):
        if i >= old_n or not dead[i]:
            if m != i:
                a[:, m], e[m] = a[:, i], e[i]
            m += 1
    return m, used


@njit(cache=True)
def _observe(a, n, g, species, size):
    k = 0
    for i in range(n):
        k += a[0, i] == species
    G, h = g.shape[1], size // 2
    out, who = np.zeros((k, 4, size, size), np.float32), np.empty(k, np.int64)
    k = 0
    for i in range(n):
        if a[0, i] != species:
            continue
        for u in range(size):
            for v in range(size):
                x, y = a[2, i] + u - h, a[3, i] + v - h
                if 0 <= x < G and 0 <= y < G:
                    for c in range(3):
                        out[k, c + 1, u, v] = g[c, x, y]
                else:
                    out[k, 0, u, v] = 1
        who[k] = i
        k += 1
    return out, who


class FastWorld:
    """`scale` multiplies the side of the world; numbers of founders and grass grow with its area."""

    def __init__(self, seed, scale=1, order="random", loss_factor=0.0, scatter=False, mutation=0.0, ageing=False):
        if order not in ("random", "engine", "keyed"):
            raise ValueError(order)
        self.rng = np.random.default_rng([seed, 11])
        self.keyed, self.ageing = order == "keyed", (END if ageing is True else float(ageing or 0.0))
        if self.ageing and not DECLINE < self.ageing <= END:
            raise ValueError(ageing)
        self.random, self.loss_factor, self.scatter, self.mutation = order == "random", loss_factor, scatter, mutation
        G, area = BASE_GRID * scale, scale * scale
        n0, n1, ng = (area * C[k] for k in ("n_initial_active_predator", "n_initial_active_prey", "initial_num_grass"))
        cells = np.stack(np.unravel_index(self.rng.permutation(G * G)[: n0 + n1 + ng], (G, G)), 1)
        self._place(G, cells[:n0], cells[n0 : n0 + n1], cells[n0 + n1 :])
        self.a[4, :n0] = self.rng.permutation(np.arange(n0) % 2)
        self.a[KEY, : self.n] = [_hash(seed, s, k) for s, k in self.a[:2, : self.n].T]
        if self.ageing:  # founders are adults of 15 to 40 years (uniform), so that births start at once
            u = np.array([_uniform(k, 0, 2003) for k in self.a[KEY, :n0]])
            self.a[8, :n0] = -np.round((15 + 25 * u) * STEPS_PER_YEAR).astype(np.int64)

    def _place(self, G, predators, prey, grass):
        n0, n1 = len(predators), len(prey)
        self.a, self.e, self.n = np.zeros((len(INT), 2 * G * G), np.int64), np.zeros(2 * G * G), n0 + n1
        self.a[0, n0 : self.n] = PREY
        self.a[1, : self.n] = np.r_[np.arange(n0), np.arange(n1)]
        self.a[2:4, : self.n] = np.r_[predators, prey].T
        self.a[5, : self.n], self.a[6, : self.n] = self.a[1, : self.n], -1
        self.e[: self.n] = START[self.a[0, : self.n]]
        self.g, self.has_grass, self.occ = np.zeros((3, G, G)), np.zeros((G, G), np.bool_), np.zeros((G, G), np.int64)
        self.g[self.a[0, : self.n], self.a[2, : self.n], self.a[3, : self.n]] = self.e[: self.n]
        self.occ[self.a[2, : self.n], self.a[3, : self.n]] = 1
        self.has_grass[tuple(np.asarray(grass).T)] = True
        self.g[2][self.has_grass] = GRASS_MAX
        self.next, self.t = np.array([n0, n1]), 0
        self.events = np.zeros((2, 2, len(EVENTS)), np.int64)  # cumulative: species, allele, kind
        self.eaten = np.zeros(1 << 16)  # prey energy eaten, by predator number

    def observe(self, species):
        """Observations (as the engine's) and the animals' places in the arrays."""
        return _observe(self.a, self.n, self.g, species, RANGE[species])

    def step(self, action, forced=np.zeros((0, 2), np.int64)):
        self.t += 1
        if self.next[PRED] + self.n >= len(self.eaten):
            self.eaten = np.r_[self.eaten, np.zeros(len(self.eaten))]
        self.n, used = _step(self.a, self.e, self.n, self.g, self.has_grass, self.occ, self.next, action, self.t, self.random, self.t == 1,
                             self.loss_factor, self.scatter, self.mutation, self.rng, forced, self.events, self.keyed, self.eaten, self.ageing)
        return used

    def get(self, name, species=PRED):
        a = self.a[:, : self.n]
        return a[INT.index(name), a[0] == species]

    def counts(self):
        k = int((self.a[0, : self.n] == PRED).sum())
        return k, self.n - k
