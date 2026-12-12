"""Rule-based gatherers on PredPreyGrass grass (PREREG.md, section "World").

Grass: the frozen copy of deer_stag_hunt's grass in "grazed" mode (logistic biomass, bites, die-back of patches
kept short, collapse of clusters with no mature patch, dispersal within a cluster). Gatherers: PredPreyGrass
energy rules (resting and speed costs, energy cap, birth at a threshold, the parent pays the birth cost, the child
placed two body radii from the parent) with the constants of that world's grass eater, the deer (a pilot with the
predator's constants, about three times costlier, gave no viable population: PREREG.md), and a fixed foraging rule
instead of a policy:
go to the nearest patch in view that is edible for you and not occupied by a closer gatherer; graze while there.

The one heritable trait is the stop level: a gatherer bites a patch only while its biomass is above that level.
Restrained gatherers stop at 0.6 (the patch stays mature: it neither dies back nor lets its cluster collapse);
over-grazers stop at PredPreyGrass's stubble, 0.2.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np

from predpreygrass.evolutionary.continuous_space.restrained_grazing_screen.grass import MATURE, Grass

RESTRAINED = 0
OVER = 1


@dataclass
class Config:
    width: float = 800.0
    height: float = 800.0
    # grass (deer_stag_hunt defaults, "grazed" mode)
    grass_count: int = 100
    clustered: bool = True  # False: grass spread evenly (mechanism-off control)
    cluster_count: int = 20
    cluster_spread: float = 24.0
    consume_radius: float = 12.0
    dispersal_distance: float = 24.0
    overgrazing_delay: int = 400
    growth_rate: float = 0.0187
    root_reserve: float = 0.01
    bite: float = 0.1
    dieback_delay: int = 400
    # stop levels (the heritable trait)
    stop_restrained: float = 0.6
    stop_over: float = 0.2  # PredPreyGrass stubble
    # gatherers: deer_stag_hunt's deer constants (the grass eater of this grass model)
    radius: float = 16.0
    speed: float = 6.0  # deer max velocity
    view: float = 267.0  # deer view distance (all directions: a rule needs no field of view)
    resting_cost: float = 0.25 * 0.05 / 8
    speed_cost: float = 0.75 * 0.05 / 8 / 5
    grass_gain: float = 2.0
    e_init: float = 2.0
    e_max: float = 16.0
    threshold: float = 7.0
    birth_cost: float = 3.0  # reproduction_deer_cost
    turn_sd: float = 0.3  # heading noise (radians per step) while searching
    random_placement: bool = False  # True: a child is placed at a uniform random spot
    mu: float = 0.0  # probability that a child takes the other type
    # rates of the two labels: neutral arms give both the same stop level
    n_restrained: int = 20
    n_over: int = 20


class World:
    def __init__(self, cfg: Config, seed: int):
        self.cfg = cfg
        c = cfg
        self.grass = Grass(
            c.width, c.height, count=c.grass_count, consume_radius=c.consume_radius, clustered=c.clustered,
            cluster_count=c.cluster_count, cluster_spread=c.cluster_spread, dispersal=c.clustered,
            dispersal_distance=c.dispersal_distance, overgrazing=c.clustered, overgrazing_threshold=0.0,
            overgrazing_delay=c.overgrazing_delay, regrowth="grazed", growth_rate=c.growth_rate,
            root_reserve=c.root_reserve, bite=c.bite, stubble=min(c.stop_restrained, c.stop_over),
            dieback_delay=c.dieback_delay)
        self.grass.reset(seed)
        self.rng = np.random.default_rng(seed)
        n = c.n_restrained + c.n_over
        self.x = self.rng.uniform(0, c.width, n)
        self.y = self.rng.uniform(0, c.height, n)
        self.heading = self.rng.uniform(0, 2 * math.pi, n)
        self.energy = np.full(n, c.e_init)
        self.typ = np.array([RESTRAINED] * c.n_restrained + [OVER] * c.n_over, dtype=np.int64)
        self.ids = np.arange(n, dtype=np.int64)
        self.next_id = n
        self.own_births: dict[int, int] = {}  # id -> births so far
        self.died_at: dict[int, int] = {}  # id -> step of death
        self.t = 0
        self.births = 0
        self.deaths = 0

    # ---- helpers ----
    def stops(self) -> np.ndarray:
        return np.where(self.typ == RESTRAINED, self.cfg.stop_restrained, self.cfg.stop_over)

    def counts(self) -> tuple[int, int]:
        return int(np.sum(self.typ == RESTRAINED)), int(np.sum(self.typ == OVER))

    def _offsets(self, px, py):
        """Wrapped offsets (patches x gatherers) from each gatherer to each patch."""
        w, h = self.cfg.width, self.cfg.height
        dx = (px[:, None] - self.x[None, :] + w / 2) % w - w / 2
        dy = (py[:, None] - self.y[None, :] + h / 2) % h - h / 2
        return dx, dy

    def reseed(self, seed: int) -> None:
        self.grass.rng.seed(seed)
        self.rng = np.random.default_rng(seed)

    def clone(self) -> World:
        return copy.deepcopy(self)

    # ---- one physics step: move, graze, energy and starvation, births ----
    def step(self) -> None:
        c, g = self.cfg, self.grass
        n = len(self.x)
        stop = self.stops()
        speed = np.zeros(n)
        if n:
            patches = g.patches
            px = np.array([p.position.x for p in patches])
            py = np.array([p.position.y for p in patches])
            bio = np.array([p.biomass for p in patches])
            usable = np.array([p.regrow is None and g.available(p) for p in patches], dtype=bool)
            dx, dy = self._offsets(px, py)
            dist = np.hypot(dx, dy)
            # occupant: the closest gatherer within reach of each patch
            inreach = dist <= c.consume_radius
            occ = np.where(inreach.any(1), np.argmin(np.where(inreach, dist, np.inf), 1), -1)
            free = (occ[:, None] == -1) | (occ[:, None] == np.arange(n)[None, :])
            ok = usable[:, None] & (bio[:, None] > stop[None, :]) & free & (dist <= c.view)
            dmask = np.where(ok, dist, np.inf)
            if not len(patches):
                dmask = np.full((1, n), np.inf)
                dist = dx = dy = np.zeros((1, n))
            tgt = np.argmin(dmask, 0)
            ar = np.arange(n)
            has = np.isfinite(dmask[tgt, ar])
            d = dist[tgt, ar]
            go = has & (d > c.consume_radius)  # with a target in reach: graze, stay put
            self.heading[go] = np.arctan2(dy[tgt[go], ar[go]], dx[tgt[go], ar[go]])
            search = ~has
            self.heading[search] += self.rng.normal(0, c.turn_sd, int(search.sum()))
            speed[go] = np.minimum(c.speed, d[go])
            speed[search] = c.speed
            self.x = (self.x + speed * np.cos(self.heading)) % c.width
            self.y = (self.y + speed * np.sin(self.heading)) % c.height
        eaten = self._advance_grass(stop)
        # energy: grazing gain (capped), resting and speed costs, starvation
        self.energy = np.minimum(c.e_max, self.energy + eaten * c.grass_gain)
        self.energy -= c.resting_cost + c.speed_cost * speed
        alive = self.energy > 0
        self.deaths += int(np.sum(~alive))
        for i in self.ids[~alive].tolist():
            self.died_at[i] = self.t
        self._keep(alive)
        # births at the threshold
        parents = np.flatnonzero(self.energy >= c.threshold)
        if len(parents):
            m = len(parents)
            if c.random_placement:
                cx = self.rng.uniform(0, c.width, m)
                cy = self.rng.uniform(0, c.height, m)
            else:
                ang = self.rng.uniform(0, 2 * math.pi, m)
                cx = (self.x[parents] + 2 * c.radius * np.cos(ang)) % c.width
                cy = (self.y[parents] + 2 * c.radius * np.sin(ang)) % c.height
            ctyp = self.typ[parents].copy()
            if c.mu > 0:
                flip = self.rng.random(m) < c.mu
                ctyp[flip] = 1 - ctyp[flip]
            self.energy[parents] -= c.birth_cost
            self.x = np.concatenate([self.x, cx])
            self.y = np.concatenate([self.y, cy])
            self.heading = np.concatenate([self.heading, self.rng.uniform(0, 2 * math.pi, m)])
            self.energy = np.concatenate([self.energy, np.full(m, c.e_init)])
            self.typ = np.concatenate([self.typ, ctyp])
            for i in self.ids[parents].tolist():
                self.own_births[i] = self.own_births.get(i, 0) + 1
            self.ids = np.concatenate([self.ids, np.arange(self.next_id, self.next_id + m, dtype=np.int64)])
            self.next_id += m
            self.births += m
        self.t += 1

    def _keep(self, mask) -> None:
        self.x, self.y, self.heading = self.x[mask], self.y[mask], self.heading[mask]
        self.energy, self.typ, self.ids = self.energy[mask], self.typ[mask], self.ids[mask]

    def _advance_grass(self, stop: np.ndarray) -> np.ndarray:
        """Grass.advance in "grazed" mode, with each gatherer's own stop level: each edible patch is bitten by the
        closest gatherer within reach for which the patch is above its stop level (ties by index)."""
        g = self.grass
        g.tick += 1
        for patch in g.patches:
            if patch.regrow is not None and g.available(patch):
                g.place(patch)
        g.grow()
        for patch in g.patches:
            if patch.regrow is None and g.available(patch) and patch.biomass >= MATURE:
                patch.short_since = g.tick
        eaten = np.zeros(len(self.x))
        if len(self.x):
            px = np.array([p.position.x for p in g.patches])
            py = np.array([p.position.y for p in g.patches])
            dx, dy = self._offsets(px, py)
            dist = np.hypot(dx, dy)
            inr = dist <= g.consume_radius
            for k in np.flatnonzero(inr.any(1)):
                patch = g.patches[k]
                if not g.edible(patch):
                    continue
                cand = np.flatnonzero(inr[k])
                for i in cand[np.lexsort((cand, dist[k, cand]))]:
                    if patch.biomass > stop[i]:
                        take = min(g.bite, patch.biomass - stop[i])
                        eaten[i] += take
                        patch.biomass -= take
                        g.total_consumed += 1
                        break
        if g.overgrazing:
            g.check_overgrazing()
        g.die_back()
        return eaten

    def groups(self, radius: float) -> np.ndarray:
        """Cluster of the nearest grass patch within `radius` of each gatherer, or -1 (none, or grass unclustered)."""
        g = self.grass
        if not len(self.x) or not g.patches or not g.clustered:
            return np.full(len(self.x), -1, dtype=np.int64)
        px = np.array([p.position.x for p in g.patches])
        py = np.array([p.position.y for p in g.patches])
        dx, dy = self._offsets(px, py)
        dist = np.hypot(dx, dy)
        k = np.argmin(dist, 0)
        cl = np.array([g.patches[i].cluster for i in k], dtype=np.int64)
        return np.where(dist[k, np.arange(len(self.x))] <= radius, cl, -1)

    def run_until_all_dead(self, idents: list[int], cap: int) -> int:
        """Run until every gatherer in `idents` has died, or `cap` steps. Returns the steps run."""
        for s in range(cap):
            if all(i in self.died_at for i in idents):
                return s
            self.step()
        return cap

    def run_until_dead(self, ident: int, cap: int) -> tuple[int, bool]:
        """Run until gatherer `ident` dies or `cap` steps. Returns (its births so far, censored)."""
        for _ in range(cap):
            if ident in self.died_at:
                break
            self.step()
        return self.own_births.get(ident, 0), ident not in self.died_at

    def run(self, steps: int, watch: int = -1, record_every: int = 0):
        """Run up to `steps`; with watch >= 0 stop once either type has no gatherer. Returns (steps run, series)."""
        series = []
        for s in range(steps):
            self.step()
            if record_every and (s + 1) % record_every == 0:
                series.append((self.t, *self.counts()))
            if len(self.x) == 0:
                return s + 1, series
            if watch >= 0:
                r, d = self.counts()
                if r == 0 or d == 0:
                    return s + 1, series
        return steps, series
