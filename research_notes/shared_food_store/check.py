"""The sum behind README.md: is a shared food store for a lean season worth having in PredPreyGrass, and does cheating on it pay?

One autumn and one lean season in groups of n predators. Not a world: nobody searches, moves or catches. Energy numbers of the base worlds: birth
at 12, the child gets 5, the parent keeps 7. Each predator gains the same energy per step in the good season and loses the same in the lean one
(`lean` in total). A strategy is (stop, fill, gives):
  stop   it does not breed while the last `stop` units of the good season are gained (0: breeds as always)
  fill   how much it then keeps in its body, at most the body's `cap`
  gives  True: what is above `fill` goes into the store of its group; False: what is above `cap` is wasted
In the lean season whoever is empty eats from the store until that is empty, then dies. What is left is shared by the living members.
Fitness: descendants alive after the lean season, weighted by how close each is to its next births, per unit of growth in the good season."""
import os
import sys
from functools import lru_cache
from itertools import product
from multiprocessing import Pool

import numpy as np

BIRTH, CHILD, KEEP, DE = 12.0, 5.0, 7.0, 0.25  # DE: energy per step of the sum
STOPS, FILLS = (0.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 20.0), (9.0, 12.0, 18.0, 24.0)
EATER = (0.0, BIRTH, False)
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 1


def growth():
    """x: descendants grow as exp(x * energy gained). Solves exp(-5x) + exp(-7x) = 1 (the parent needs 5 more, the child 7)."""
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if np.exp(-5 * mid) + np.exp(-7 * mid) > 1 else (lo, mid)
    return lo


X = growth()


def value(e):
    """Worth of a living predator holding e, in units of one holding 0. From 12 on it breeds at once."""
    e, out = np.array(e, float), 0.0
    while (e >= BIRTH).any():
        out = out + np.where(e >= BIRTH, np.exp(X * CHILD), 0)
        e = np.where(e >= BIRTH, e - CHILD, e)
    return out + np.exp(X * e)


def autumn(rng, shape):
    """Body energy in a steadily growing population: children start at 5, parents at 7, both thin out as exp(-x e)."""
    grid = np.arange(CHILD, BIRTH, 0.01)
    dens = np.exp(-X * (grid - 5)) + np.where(grid >= KEEP, np.exp(-X * (grid - 7)), 0)
    return rng.choice(grid, shape, p=dens / dens.sum())


@lru_cache(None)
def season(members, lean, cap, keeps=1.0, barred=(), groups=1500, seed=SEED):
    """Mean fitness of each member with its children. keeps: share of the stored food that is not spoiled or stolen. barred: may not eat from it."""
    rng, n = np.random.default_rng(seed), len(members)
    stop, fill = (np.array([m[i] for m in members])[None, :, None] for i in (0, 1))
    gives = np.array([m[2] for m in members])[None, :, None]
    late = float(stop.max())
    e = np.full((groups, n, 3 + int(3 * np.exp(X * late))), -1.0)  # -1: nobody
    e[:, :, 0] = autumn(rng, (groups, n))
    used, store = np.ones((groups, n), int), np.zeros(groups)
    for t in range(round(late / DE)):
        e = np.where(e >= 0, e + DE, e)
        open_ = late - t * DE > stop
        for g, m, k in zip(*np.nonzero(open_ & (e >= BIRTH))):
            e[g, m, k] -= CHILD
            e[g, m, used[g, m]] = CHILD
            used[g, m] += 1
        over = np.where(~open_ & gives, np.maximum(e - fill, 0), 0)
        store += keeps * over.sum((1, 2))
        e = np.where(open_, e, np.minimum(e - over, cap))
    may = np.ones(n, bool)
    may[list(barred)] = False
    may = may[None, :, None]
    e = e[:, :, : used.max()]
    for _ in range(round(lean / DE)):
        e = np.where(e >= 0, e - DE, e)
        short = (e < -1e-9) & (e > -1)
        want = np.where(short & may, -e, 0).reshape(groups, -1)
        fed = np.zeros_like(want, bool)
        if (store > 0).any():
            o = rng.random(want.shape).argsort(1)  # who comes first when food runs out is chance
            np.put_along_axis(fed, o, np.take_along_axis(want, o, 1).cumsum(1) <= store[:, None] + 1e-9, 1)
            fed &= want > 0
            store = store - np.where(fed, want, 0).sum(1)
        e = np.where(fed.reshape(e.shape), 0.0, np.where(short, -1.0, e))
    eats = (e >= 0) & may
    e = e + np.where(eats, (store / np.maximum(eats.sum((1, 2)), 1))[:, None, None], 0)
    return np.where(e >= 0, value(np.maximum(e, 0)), 0).sum(2).mean(0) / np.exp(X * late)


def keepers(cap, most=99.0):
    """Strategies that give nothing."""
    return [(s, cap, False) for s in STOPS if s <= most]


def case(args):
    n, lean, cap, keeps = args
    kw = dict(lean=lean, cap=cap)
    alone = lambda s: season((s,), **kw)[0]  # without a store the others do not matter
    eater = alone(EATER)
    saver = max(keepers(cap), key=alone)
    givers = [(s, f, True) for s in STOPS[1:] for f in FILLS if f <= cap]
    team = max(givers, key=lambda s: season((s,) * n, keeps=keeps, **kw).mean())
    # a store of one's own: a group of one (7,500 of them), its loss the same as that of the shared store, or half
    own, own_half = (max(season((g,), keeps=k, groups=7500, **kw)[0] for g in givers) for k in (keeps, 0.5))
    kw["keeps"] = keeps
    together = season((team,) * n, **kw).mean()
    cheat = max(keepers(cap, team[0]), key=lambda c: season((c,) + (team,) * (n - 1), **kw)[0])
    cheats = season((cheat,) + (team,) * (n - 1), **kw)
    shut = season((cheat,) + (team,) * (n - 1), barred=(0,), **kw)
    lone = max(season((g,) + (saver,) * (n - 1), **kw)[0] for g in givers)
    guard = (shut[1:].mean() - cheats[1:].mean()) / (X * cheats[1:].mean())  # one storer's gain from barring the cheater, in energy
    return (n, lean, cap, keeps, eater, alone(saver), saver[0], together, team, cheats[0], cheat[0], shut[0], lone, guard, own, own_half, cheats[1:].mean())


if __name__ == "__main__":
    os.environ["OMP_NUM_THREADS"] = "1"
    assert abs(value(12.0) - value(7.0) - value(5.0)) < 1e-9 and abs(value(12.0) - np.exp(12 * X)) < 1e-6
    # a mild lean season kills nobody: breeding always is then worth exactly exp(-x * lean) per unit of value
    start = np.exp(X * autumn(np.random.default_rng(SEED), (1500, 1))).mean()
    assert abs(season((EATER,), 4.0, np.inf)[0] / start / np.exp(-X * 4.0) - 1) < 1e-9
    cells = [(n, l, c, k) for c, k, n, l in product((np.inf, 24.0, 12.0), (1.0, 0.7), (5, 10), (6.0, 10.0, 14.0, 20.0))]
    np.seterr(divide="ignore", invalid="ignore")  # a guard's gain where no storer is left alive
    with Pool(min(12, os.cpu_count() // 2)) as pool:
        rows = pool.map(case, cells, chunksize=1)
    print(f"x = {X:.4f}. Fitness columns: 1 = the best predator without any store ('saver'), or plain values where it dies out (0.000); ! = more than 2% better than all storing together")
    print(" cap good  n lean | eater | saver (stop) | all store (stop, fill) | best cheater (stop) | cheater barred | lone storer | a guard gains | own store, same loss / half lost | storers beside the cheater")
    for n, lean, cap, keeps, eater, save, s0, tog, team, ch, s1, shut, lone, guard, own, half, mates in rows:
        u = save or 1.0
        print(f"{cap:4.0f} {keeps:4.1f} {n:2d} {lean:4.0f} | {eater / u:5.2f} | {save:5.3f} ({s0:2.0f}) | {tog / u:5.2f} ({team[0]:2.0f}, {team[1]:2.0f}) | "
              f"{ch / u:5.2f}{'!' if ch > 1.02 * tog else ' '} ({s1:2.0f}) | {shut / u:5.2f} | {lone / u:5.2f} | {guard:6.2f} | {own / u:5.2f} / {half / u:5.2f} | {mates / u:5.2f}")
