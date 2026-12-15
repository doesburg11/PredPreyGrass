"""KS-03: how relatedness affects competition between predators for prey (PREREG_KS03.md).

Removal experiments. A world with predators that inherit (as KS-01b, sigma 0.03, from the trained network) runs in the keyed mode
of fast_world, where every animal has its own random numbers. At a fork, a copy is made and a few predators far apart (the
focals) are taken out of the copy. Both copies then run on. The extra children that the other predators near a focal get in
the copy are the competition that the focal caused. They are split by distance and by kinship (same ancestor a fixed time back,
from the family tree). Nothing here helps or prefers relatives; this only measures competition.
"""
import copy

import numpy as np
import torch

from . import fast_world as f
from .networks import load_weights, logits, logits_each
from .predators import Genomes, same

RMAX = 20  # recipients: predators alive at the fork within this many cells (Chebyshev) of a focal
DEPTHS = (250, 500, 1000)
BATCH = 512  # networks always run on batches of exactly this many rows, so that a row's result does not depend on how many others there are


def fixed_batches(w, obs, rows=None):
    """Logits per observation: `rows` None means one network (w) for all, else animal k uses row rows[k] of the bank w.
    Padded to whole batches of BATCH rows (graphics-card results can depend on the batch size in the last digits)."""
    n = len(obs)
    pad = -n % BATCH
    obs = torch.cat([obs, obs.new_zeros((pad, *obs.shape[1:]))])
    if rows is not None:
        rows = torch.cat([rows, rows.new_zeros(pad)])
    out = []
    for k in range(0, n + pad, BATCH):
        x = obs[k : k + BATCH]
        out.append(logits(w, x) if rows is None else logits_each([p[rows[k : k + BATCH]] for p in w], x))
    return torch.cat(out)[:n]  # kin: same ancestor this many steps before the fork; and "founder" (same founder)


class Sim:
    """One keyed world with its genome bank and family tree."""

    def __init__(self, runs_dir, policy, seed, scale, sigma, device="cuda", **world):
        self.w = f.FastWorld(seed, scale=scale, order="keyed", **world)
        self.device = device
        self.net = {s: load_weights(runs_dir, policy, n, device) for s, n in ((f.PRED, "predator"), (f.PREY, "prey"))}
        gen = torch.Generator(device).manual_seed(seed + 2**32)
        k = self.w.counts()[0]
        self.bank = Genomes(self.net[f.PRED], same(np.zeros(k), self.net[f.PRED], gen), sigma, 60 + 45 * scale * scale, gen, keyed=True)
        self.w.a[7, :k] = np.arange(k)
        self.tree = {int(n): (-1, 0) for n in self.w.get("num")}  # predator number -> (mother's number, step born)
        self.kids = {}  # predator number -> children born since the last `reset`

    def step(self):
        w = self.w
        act = np.empty(w.n, np.int64)
        for s in (f.PRED, f.PREY):
            obs, who = w.observe(s)
            if not len(who):
                continue
            x = torch.from_numpy(obs).to(self.device)
            if s == f.PREY:
                out = fixed_batches(self.net[s], x)
            else:
                out = fixed_batches(self.bank.w, x, torch.as_tensor(w.a[7, who], device=self.device))
            noise = torch.from_numpy(f.keyed_noise(w.a[f.KEY, who], w.t + 1, out.shape[1])).to(self.device)
            act[who] = (out + noise).argmax(1).cpu().numpy()
        w.step(act)
        self.bank.births(w)
        a = w.a[:, : w.n]
        for i in np.flatnonzero((a[0] == f.PRED) & (a[8] == w.t)):
            self.tree[int(a[1, i])] = (int(a[6, i]), w.t)
            m = int(a[6, i])
            self.kids[m] = self.kids.get(m, 0) + 1

    def fork(self):
        new = copy.copy(self)
        new.w, new.bank, new.tree, new.kids = copy.deepcopy(self.w), self.bank.copy(), dict(self.tree), dict(self.kids)
        return new

    def remove(self, nums):
        """Takes these predators out of the world, as if they had never been there from now on."""
        w = self.w
        a = w.a[:, : w.n]
        out = (a[0] == f.PRED) & np.isin(a[1], nums)
        for i in np.flatnonzero(out):
            w.g[f.PRED, a[2, i], a[3, i]] = 0
            w.occ[a[2, i], a[3, i]] -= 1
        keep = np.flatnonzero(~out)
        w.a[:, : len(keep)], w.e[: len(keep)] = a[:, keep], w.e[keep]
        w.n = len(keep)

    def reset(self):
        self.kids = {}

    def ancestor(self, num, before):
        """The most recent ancestor (or the animal itself) born at or before step `before`."""
        while self.tree[num][1] > before and self.tree[num][0] >= 0:
            num = self.tree[num][0]
        return num


def spaced(x, y, spacing, rng):
    """Indices of predators, in random order, each more than `spacing` cells (Chebyshev) from the ones chosen before."""
    chosen = []
    for i in rng.permutation(len(x)):
        if all(max(abs(x[i] - x[j]), abs(y[i] - y[j])) > spacing for j in chosen):
            chosen.append(i)
    return np.array(chosen, np.int64)


def kin_labels(sim, nums):
    """For each depth (and the founder): an ancestor label per predator, and the chance that a random pair shares it."""
    t = sim.w.t
    labels = [np.array([sim.ancestor(int(n), t - d) for n in nums]) for d in DEPTHS]
    labels.append(sim.w.get("lineage"))
    shared = []
    for lab in labels:
        _, c = np.unique(lab, return_counts=True)
        shared.append(float((c * (c - 1)).sum() / max(len(lab) * (len(lab) - 1), 1)))
    return labels, shared


WINDOWS = (0.5, 1.0)  # prey eaten is read at these parts of the window after the fork


def one_fork(sim, steps, spacing, copies, rng):
    """Forks the world `copies` times; each copy loses its own set of focals (no predator is a focal twice). All run on for
    `steps` steps. Returns the per-focal tallies, or None on extinction in any of them."""
    w = sim.w
    nums, x, y = w.get("num"), w.get("x"), w.get("y")
    labels, shared = kin_labels(sim, nums)
    D, used, sets = len(labels), np.zeros(len(nums), bool), []
    for _ in range(copies):
        free = np.flatnonzero(~used)
        focal = free[spaced(x[free], y[free], spacing, rng)]
        used[focal] = True
        near = np.full(len(nums), -1)  # which focal's region (none: -1)
        dist = np.zeros(len(nums), np.int64)
        for k, i in enumerate(focal):
            d = np.maximum(np.abs(x - x[i]), np.abs(y - y[i]))
            inside = (d <= RMAX) & (d > 0)
            near[inside], dist[inside] = k, d[inside]
        near[focal] = -1
        alt = sim.fork()
        alt.remove(nums[focal])
        alt.reset()
        sets.append((focal, near, dist, alt, alt.w.eaten[nums].copy()))
    sim.reset()
    start = sim.w.eaten[nums].copy()
    food = [[] for _ in sets]  # per copy and window: extra prey energy eaten in the copy, per predator
    own = []  # per window: prey energy eaten in the untouched world, per predator
    for t in range(1, steps + 1):
        sim.step()
        for alt in (z[3] for z in sets):
            alt.step()
        if any(0 in z.w.counts() for z in (sim, *(z[3] for z in sets))):
            return None
        if t in [round(v * steps) for v in WINDOWS]:
            own.append(sim.w.eaten[nums] - start)
            for c, (_, _, _, alt, s0) in enumerate(sets):
                food[c].append((alt.w.eaten[nums] - s0) - own[-1])
    base = np.array([sim.kids.get(int(n), 0) for n in nums])
    out = {"count": [], "delta": [], "eaten": [], "focal_eaten": [], "focal_children": []}
    for c, (focal, near, dist, alt, _) in enumerate(sets):
        gain = np.array([alt.kids.get(int(n), 0) for n in nums]) - base
        count = np.zeros((len(focal), RMAX + 1, D, 2), np.int64)
        delta = np.zeros((len(focal), RMAX + 1, D, 2), np.int64)
        eaten = np.zeros((len(WINDOWS), len(focal), RMAX + 1, D, 2))
        for j in np.flatnonzero(near >= 0):
            k = near[j]
            for q in range(D):
                kin = int(labels[q][j] == labels[q][focal[k]])
                count[k, dist[j], q, kin] += 1
                delta[k, dist[j], q, kin] += gain[j]
                for v in range(len(WINDOWS)):
                    eaten[v, k, dist[j], q, kin] += food[c][v][j]
        out["count"].append(count)
        out["delta"].append(delta)
        out["eaten"].append(eaten)
        out["focal_eaten"].append(own[-1][focal])
        out["focal_children"].append(base[focal])
    out = {k: np.concatenate(v, axis=1 if k == "eaten" else 0) for k, v in out.items()}
    return {"step": int(w.t) - steps, "window": steps, "focals": len(out["count"]), "shared": shared, "predators": sim.w.counts()[0], "prey": sim.w.counts()[1],
            **out}


def run(runs_dir, policy, seed, scale=8, sigma=0.03, burn=1000, forks=20, steps=100, spacing=2 * RMAX + 5, copies=3, device="cuda", **world):
    """Burn-in, then `forks` forks one after another, each `steps` long (the untouched world is the one that goes on)."""
    sim = Sim(runs_dir, policy, seed, scale, sigma, device, **world)
    for _ in range(burn):
        sim.step()
        if 0 in sim.w.counts():
            return {"policy": policy, "seed": seed, "end": "extinct", "forks": []}
    rng = np.random.default_rng([seed, 21])
    out = []
    for _ in range(forks):
        r = one_fork(sim, steps, spacing, copies, rng)
        if r is None:
            return {"policy": policy, "seed": seed, "end": "extinct", "forks": out}
        out.append(r)
    return {"policy": policy, "seed": seed, "end": "step limit", "forks": out}
