"""KS-04: an inherited help gene with kin recognition (PROPOSAL_KS04.md; approved by the user 2026-12-15).

Keyed world with humanlike ageing (fast_world, `ageing=True`), predators inheriting their moving network (sigma 0.03, trained
start), prey frozen. On top, every predator carries three inherited help traits, copied from its mother with mutation:
  onset   age in years from which it helps (founders 60: nobody helps at first),
  g_kin   energy per gift to a young predator its cue marks as "my descendant",
  g_other energy per gift to other young predators (g_kin and g_other start equal, so selection decides whether the cue is used).
After each world step, every predator at or above its onset age with energy above RESERVE gives one gift to one young predator
(YOUNG years old) in its view, chosen at random. The cue: true children and grandchildren are marked with chance 1 - MISS, others
with chance FALSE_ALARM. Arms: "kin" (cue as is), "random" (each label drawn from the recent labels of the whole population, so it
keeps their frequency but carries no information on kinship), "sham" (gifts decided and logged, no energy moves), and "scatter"
(cue as is, newborns on a random free cell). Nothing here is fitted to the screens.
"""
import argparse
import gzip
import json
from collections import deque
from pathlib import Path

import numpy as np

from . import competition as c
from . import fast_world as f

TRAITS = ("onset", "g_kin", "g_other")
START = np.array([60.0, 0.0, 0.0])
LOW, HIGH = np.array([15.0, 0.0, 0.0]), np.array([60.0, 5.0, 5.0])
MUTATE, STEP = 0.2, np.array([2.0, 0.1, 0.1])  # chance per trait per birth; normal step size
RESERVE = 5.0  # a helper keeps at least this much energy (about two screen gifts)
YOUNG = (20.0, 30.0)  # ages of receivers (young mothers, as in the screens)
VIEW = 3  # half-width of the 7 x 7 view
MISS, FALSE_ALARM = 0.10, 0.05
POOL = 500  # recent labels the random cue draws from
ARMS = ("kin", "random", "sham", "scatter")
LOG = ("encounters", "encounters true kin", "applied mark", "applied mark true kin", "gifts kin", "gifts other", "energy given")
WINDOW, SPACING, FORKS, FOCALS = 200, 45, 3, 5  # withhold experiments at the end of a run


class KinSim(c.Sim):
    def __init__(self, runs_dir, policy, seed, arm="kin", scale=8, sigma=0.03, device="cuda", start=START, **world):
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__(runs_dir, policy, seed, scale, sigma, device, ageing=True, scatter=arm == "scatter", **world)
        self.arm = arm
        self.traits = {n: np.array(start, float) for n in self.tree}
        self.labels = deque(maxlen=POOL)
        self.log = dict.fromkeys(LOG, 0)
        self.skip = set()  # predators (numbers) that do not help in this copy (withhold experiments)
        self.gave = {}  # predator number -> energy given in the last step

    def fork(self):
        new = super().fork()
        new.traits = {n: v.copy() for n, v in self.traits.items()}
        new.labels, new.log, new.skip, new.gave = deque(self.labels, maxlen=POOL), dict(self.log), set(self.skip), dict(self.gave)
        return new

    def inherit(self):
        """Traits of this step's newborns: the mother's, each trait mutated with chance MUTATE by a normal step (keyed draws)."""
        w = self.w
        a = w.a[:, : w.n]
        for i in np.flatnonzero((a[0] == f.PRED) & (a[8] == w.t)):
            rng = np.random.default_rng(int(a[f.KEY, i]) ^ 0x5EED)
            t = self.traits[int(a[6, i])].copy()
            hit = rng.random(3) < MUTATE
            t = np.clip(t + hit * rng.standard_normal(3) * STEP, LOW, HIGH)
            self.traits[int(a[1, i])] = t

    def kin(self, helper, young):
        """True if `young` is a child or grandchild of `helper`."""
        m = self.tree[young][0]
        return m == helper or (m >= 0 and self.tree[m][0] == helper)

    def help(self):
        """One gift per eligible helper, helpers in a keyed random order. Returns the number of gifts."""
        w, now = self.w, self.w.t
        a = w.a[:, : w.n]
        pred = np.flatnonzero(a[0] == f.PRED)
        years = (now - a[8, pred]) / f.STEPS_PER_YEAR
        young = pred[(years >= YOUNG[0]) & (years < YOUNG[1])]
        cell = {}
        for i in young:
            cell.setdefault((int(a[2, i]), int(a[3, i])), []).append(i)
        onset = np.array([self.traits[int(a[1, i])][0] for i in pred])
        able = pred[(years >= onset) & (w.e[pred] > RESERVE)]
        order = able[np.argsort([f._uniform(a[f.KEY, i], now, 3000) for i in able])]
        G = w.g.shape[1]
        gifts, self.gave = 0, {}
        for i in order:
            x, y, num = int(a[2, i]), int(a[3, i]), int(a[1, i])
            near = [j for u in range(x - VIEW, x + VIEW + 1) for v in range(y - VIEW, y + VIEW + 1)
                    if 0 <= u < G and 0 <= v < G for j in cell.get((u, v), ()) if j != i]
            if not near:
                continue
            j = near[int(f._uniform(a[f.KEY, i], now, 3001) * len(near))]
            true = self.kin(num, int(a[1, j]))
            cue = bool(f._uniform(a[f.KEY, i], now, 3002) < (1 - MISS if true else FALSE_ALARM))
            if self.arm == "random":  # a label of an earlier encounter in this world: same frequency, no information on this pair
                if self.labels:
                    mark = self.labels[int(f._uniform(a[f.KEY, i], now, 3003) * len(self.labels))]
                else:  # first encounter of the run
                    mark = bool(f._uniform(a[f.KEY, i], now, 3004) < FALSE_ALARM)
            else:
                mark = cue
            self.labels.append(cue)  # after drawing, so the current pair's label is never its own source
            L = self.log
            L["encounters"] += 1
            L["encounters true kin"] += true
            L["applied mark"] += mark
            L["applied mark true kin"] += mark and true
            g_kin, g_other = self.traits[num][1:]
            amount = min(g_kin if mark else g_other, w.e[i] - RESERVE)
            if amount <= 0 or num in self.skip:
                continue
            gifts += 1
            self.gave[num] = amount
            L["gifts kin" if mark else "gifts other"] += 1
            L["energy given"] += amount
            if self.arm != "sham":
                w.e[i] -= amount
                w.e[j] += amount
                w.g[f.PRED, x, y] = w.e[i]
                w.g[f.PRED, a[2, j], a[3, j]] = w.e[j]
        return gifts

    def step(self):
        super().step()
        self.inherit()
        return self.help()

    def living_traits(self):
        nums = self.w.get("num")
        return np.array([self.traits[int(n)] for n in nums]) if len(nums) else np.zeros((0, 3))


def withhold(sim, rng, window=WINDOW, spacing=SPACING, focals=FOCALS):
    """Help versus withhold: up to `focals` predators that gave in the last step (far apart) each stop helping in their own copy for
    `window` steps; the base world runs on unchanged. Per focal, copy minus base: own children born in the window and alive at its
    end (positive: helping cost surviving children), own children born, and all descendants born.
    Returns (results, status), status "done", "no givers" or "extinct"."""
    w = sim.w
    givers = np.array([n for n in map(int, w.get("num")) if n in sim.gave])
    if not len(givers):
        return [], "no givers"
    idx = {int(n): q for q, n in enumerate(w.get("num"))}
    x, y = w.get("x"), w.get("y")
    pos = np.array([idx[n] for n in givers])
    chosen = givers[c.spaced(x[pos], y[pos], spacing, rng)][:focals]
    t0, alts = w.t, []
    for n in map(int, chosen):
        alt = sim.fork()
        alt.skip = {n}
        alts.append(alt)
    for _ in range(window):
        for s in (sim, *alts):
            s.step()
            if 0 in s.w.counts():
                return [], "extinct"
    out = []
    for n, alt in zip(map(int, chosen), alts):
        own, alive = [], []
        for s in (sim, alt):
            kids = [m for m, (mo, b) in s.tree.items() if mo == n and b > t0]
            living = set(map(int, s.w.get("num")))
            own.append(len(kids))
            alive.append(sum(k in living for k in kids))
        desc = [_descendants(s, n, t0) for s in (sim, alt)]
        out.append({"num": n, "traits": sim.traits[n].tolist(), "age": (t0 - sim.tree[n][1]) / f.STEPS_PER_YEAR,
                    "surviving children lost": alive[1] - alive[0], "own children lost": own[1] - own[0],
                    "descendants lost": desc[1] - desc[0]})
    return out, "done"


def _descendants(sim, n, t0):
    """Descendants of n born after t0 (each counted once)."""
    count = 0
    for m, b in sim.tree.values():
        if b > t0:
            while m >= 0 and m != n:
                m = sim.tree[m][0]
            count += m == n
    return count


def run(runs_dir, policy, seed, arm, steps=20000, every=250, scale=8, device="cuda", start=START, forks=FORKS):
    sim = KinSim(runs_dir, policy, seed, arm, scale=scale, device=device, start=start)
    rows = []
    for t in range(1, steps + 1):
        sim.step()
        k = sim.w.counts()
        if 0 in k:
            return {"policy": policy, "seed": seed, "arm": arm, "end": "extinct", "step": t, "rows": rows}
        if t % every == 0:
            T = sim.living_traits()
            years = (t - sim.w.get("born")) / f.STEPS_PER_YEAR
            rows.append({"t": t, "predators": k[0], "prey": k[1], **{f"mean {n}": float(T[:, q].mean()) for q, n in enumerate(TRAITS)},
                         "share helping": float(((years >= T[:, 0]) & (T[:, 1:].max(1) > 0)).mean()),
                         "kin minus other": float((T[:, 1] - T[:, 2]).mean()), **{q: float(v) for q, v in sim.log.items()}})
            sim.log = dict.fromkeys(sim.log, 0)
            keep = set(map(int, sim.w.get("num"))) | _mothers(sim)
            sim.traits = {n: v for n, v in sim.traits.items() if n in keep}
    rng, tests, status = np.random.default_rng([seed, 41]), [], []
    for _ in range(forks if arm != "sham" else 0):  # sham gifts move nothing, so withholding them changes nothing
        res, st = withhold(sim, rng)
        tests += res
        status.append(st)
        if st == "extinct":
            break
    return {"policy": policy, "seed": seed, "arm": arm, "end": "step limit", "rows": rows, "withhold": tests, "withhold status": status}


def _mothers(sim):
    """Mothers and grandmothers of living predators (their traits are no longer needed once they are dead, but kept for safety)."""
    out = set()
    for n in map(int, sim.w.get("num")):
        m = sim.tree[n][0]
        out.add(m)
        if m >= 0:
            out.add(sim.tree[m][0])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--policy", type=int, default=43)
    ap.add_argument("--seed", type=int, default=41)
    ap.add_argument("--arm", choices=ARMS, default="kin")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--start", type=float, nargs=3, default=list(START), help="onset g_kin g_other of the founders")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    r = run(a.runs_dir, a.policy, a.seed, a.arm, a.steps, device=a.device, start=np.array(a.start))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(a.out, "at") as fh:
        fh.write(json.dumps(r) + "\n")
    last = r["rows"][-1] if r["rows"] else {}
    print(r["end"], json.dumps(last))


if __name__ == "__main__":
    main()
