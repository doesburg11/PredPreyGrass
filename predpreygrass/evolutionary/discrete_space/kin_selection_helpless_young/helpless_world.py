"""World with helpless infants (PREREG_HI.md): the keyed discrete world of eco_evolutionary_kin_selection (fast_world, unchanged and imported)
with one change of life history. For DEPEND steps after birth a predator is an infant:
  * it cannot catch prey (the one change inside the step function, copied here from fast_world._step and marked CHANGED);
  * it does not move by itself; after each step it is carried: put on a free cell next to its mother if it is not already next to her;
  * its mother feeds it: before each step, if she is alive and has more than RESERVE + its need, she gives it its energy loss for the step
    (LOSS), so it keeps its energy; otherwise it lives on its own energy and starves when that runs out (an orphan always does).
Everything else is as in fast_world (births at the energy threshold, 5 energy to the newborn, newborn next to the mother, prey frozen).
"""
import numpy as np
from numba import njit

from ..eco_evolutionary_kin_selection import competition as c
from ..eco_evolutionary_kin_selection import fast_world as f
from ..eco_evolutionary_kin_selection.fast_world import (END, EVENTS, KEY, KIDS, LOSS, POSTPARTUM, PRED, PREY, READY, RETRY, START,
                                                         STEPS_PER_YEAR, THRESHOLD, GOMPERTZ_A, GOMPERTZ_B, GRASS_GAIN, GRASS_MAX,
                                                         _hash, _order, _uniform, fertility)
from ..eco_evolutionary_kin_selection.networks import load_weights
from ..eco_evolutionary_kin_selection.predators import Genomes, same

import torch

DEPEND, RESERVE = 60, 3.0
STAY = 4  # action (0, 0)
NEAR = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))


@njit(cache=True)
def _step(a, e, n, g, has_grass, occ, nxt, action, now, random, numeric, loss_factor, scatter, mutation, rng, forced, events, keyed, eaten, ageing, depend):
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
            j = first[x, y] if not (a[8, i] > 0 and now - a[8, i] <= depend) else -1  # CHANGED: a dependent infant cannot catch prey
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




class HelplessWorld(f.FastWorld):
    def __init__(self, seed, depend=DEPEND, reserve=RESERVE, **kw):
        super().__init__(seed, **kw)
        self.depend, self.reserve = depend, reserve
        self.infant_deaths = self.weaned = self.feeds = 0

    def dependent(self, now=None):
        """Indices (in the arrays) of living infants dependent at step `now` (default: the coming step, t + 1)."""
        a = self.a[:, : self.n]
        now = self.t + 1 if now is None else now
        return np.flatnonzero((a[0] == PRED) & (a[8] > 0) & (now - a[8] <= self.depend))

    def index(self):
        a = self.a[:, : self.n]
        p = np.flatnonzero(a[0] == PRED)
        return dict(zip(a[1, p].tolist(), p.tolist()))

    def feed(self):
        """Mothers pay their infants' loss for the coming step while they have more than RESERVE + LOSS."""
        where = self.index()
        for i in self.dependent():
            m = where.get(int(self.a[6, i]))
            if m is not None and self.e[m] > self.reserve + LOSS[PRED]:
                self.e[m] -= LOSS[PRED]
                self.e[i] += LOSS[PRED]
                self.g[PRED, self.a[2, m], self.a[3, m]] = self.e[m]
                self.g[PRED, self.a[2, i], self.a[3, i]] = self.e[i]
                self.feeds += 1

    def carry(self):
        """Infants not next to their living mother are put on a free cell next to her (first free in a keyed order), if any."""
        G, where = self.g.shape[1], self.index()
        for i in self.dependent(self.t):  # infants that were dependent in the step just done (also in their last dependent step)
            m = where.get(int(self.a[6, i]))
            if m is None:
                continue
            mx, my, x, y = self.a[2, m], self.a[3, m], self.a[2, i], self.a[3, i]
            if max(abs(mx - x), abs(my - y)) <= 1:
                continue
            k0 = int(_hash(self.a[KEY, i], self.t, 3000) % 8)
            for k in range(8):
                dx, dy = NEAR[(k0 + k) % 8]
                u, v = mx + dx, my + dy
                if 0 <= u < G and 0 <= v < G and self.occ[u, v] == 0:
                    self.g[PRED, x, y] = 0
                    self.occ[x, y] -= 1
                    self.a[2, i], self.a[3, i] = u, v
                    self.occ[u, v] += 1
                    self.g[PRED, u, v] = self.e[i]
                    break

    def step(self, action, forced=np.zeros((0, 2), np.int64)):
        before = {int(self.a[1, i]) for i in self.dependent()}
        self.feed()
        action = action.copy()
        action[self.dependent()] = STAY
        self.t += 1
        if self.next[PRED] + self.n >= len(self.eaten):
            self.eaten = np.r_[self.eaten, np.zeros(len(self.eaten))]
        self.n, used = _step(self.a, self.e, self.n, self.g, self.has_grass, self.occ, self.next, action, self.t, self.random, self.t == 1,
                             self.loss_factor, self.scatter, self.mutation, self.rng, forced, self.events, self.keyed, self.eaten, self.ageing,
                             self.depend)
        self.carry()
        alive = set(self.index())
        for num in before:
            if num not in alive:
                self.infant_deaths += 1
            elif self.t - self.tree_born(num) == self.depend:  # survived its last dependent step
                self.weaned += 1
        return used

    def tree_born(self, num):
        a = self.a[:, : self.n]
        return int(a[8, np.flatnonzero((a[0] == PRED) & (a[1] == num))[0]])


class Sim(c.Sim):
    """competition.Sim on a HelplessWorld."""

    def __init__(self, runs_dir, policy, seed, scale, sigma, device="cpu", depend=DEPEND, reserve=RESERVE, **world):
        self.w = HelplessWorld(seed, depend=depend, reserve=reserve, scale=scale, order="keyed", **world)
        self.device = device
        self.net = {s: load_weights(runs_dir, policy, n, device) for s, n in ((PRED, "predator"), (PREY, "prey"))}
        gen = torch.Generator(device).manual_seed(seed + 2**32)
        k = self.w.counts()[0]
        self.bank = Genomes(self.net[PRED], same(np.zeros(k), self.net[PRED], gen), sigma, 60 + 45 * scale * scale * 3, gen, keyed=True)
        self.w.a[7, :k] = np.arange(k)
        self.tree = {int(n): (-1, 0) for n in self.w.get("num")}
        self.kids = {}
