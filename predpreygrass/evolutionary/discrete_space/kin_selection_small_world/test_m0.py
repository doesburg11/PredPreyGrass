"""M0 (m0.py, m0_runs.py)."""
import os
from types import SimpleNamespace

import numpy as np
import pytest

from ..eco_evolutionary_kin_selection import competition as c
from . import m0
from . import m0_runs as R

RUNS = os.environ.get("PPG_BASE_RUNS")
needs = pytest.mark.skipif(not RUNS, reason="needs PPG_BASE_RUNS (trained policies)")


def descends_or_is(sim, n, root):
    while n >= 0:
        if n == root:
            return True
        n = sim.tree[n][0]
    return False


@needs
def test_marker_carriers_match_the_family_tree():
    sim = c.Sim(RUNS, 43, 7, m0.SCALE, m0.SIGMA, "cpu")
    for _ in range(200):
        sim.step()
    tr, checked = m0.Trials(), 0
    marker = None
    for _ in range(600):
        sim.step()
        tr.update(sim)
        if tr.carriers is not None:
            if marker is None or tr.start == sim.w.t:
                marker = min(tr.carriers, key=lambda n: sim.tree[n][1])  # the earliest-born carrier is the marker
            living = [int(n) for n in sim.w.get("num")]
            assert sum(n in tr.carriers for n in living) == sum(descends_or_is(sim, n, marker) for n in living)
            checked += 1
        else:
            marker = None
    assert checked > 100 and tr.done
    for t in tr.done:
        assert t["end"] in ("lost", "fixed", "censored") and t["steps"] > 0 and t["n0"] > 0


def test_relatedness_formula():
    """Two clusters of six, each from one ancestor, far apart: neighbours are always relatives, r = 1; shuffled ancestors give r < 0.5."""
    nums = np.arange(1, 13)
    xs = np.r_[np.zeros(6), np.full(6, 40)].astype(int) + np.r_[np.arange(6) % 3, np.arange(6) % 3]
    ys = np.r_[np.arange(6) // 3, np.arange(6) // 3]
    w = SimpleNamespace(t=1000, get=lambda k: {"num": nums, "x": xs, "y": ys}[k])
    anc = {n: (10 if n <= 6 else 20) for n in nums}
    sim = SimpleNamespace(w=w, ancestor=lambda n, before: anc[n])
    assert np.isclose(m0.relatedness(sim), 1.0)
    anc = {n: (10 if n % 2 else 20) for n in nums}  # relatives spread over both clusters
    assert m0.relatedness(sim) < 0.5
    sim.w = SimpleNamespace(t=1000, get=lambda k: {"num": nums[:3], "x": xs[:3], "y": ys[:3]}[k])
    assert m0.relatedness(sim) is None  # fewer than 10 neighbour pairs


def fake(alive=True, resolved_per_run=40, seconds=1000.0, r_near=0.3, r_scatter=0.0, censored=0, seeds=range(R.SEEDS), tmrca=8000):
    rows = []
    for k, i, s in R.jobs(seeds):
        trials = [{"end": "lost", "steps": 100, "n0": 77, "t0": 0}] * resolved_per_run + [{"end": "censored", "steps": 40000, "n0": 77, "t0": 0}] * censored
        rows.append({"policy": k, "i": i, "seed": R.seed_of(k, i), "scatter": s, "end": "step limit" if alive else "extinct",
                     "trials": trials, "relatedness": [r_scatter if s else r_near] * 3, "tmrca": [tmrca] * 12, "rows": [{"predators": 77, "prey": 80}],
                     "seconds": seconds, "world steps": 31500})
    return rows


def test_judge_bars():
    # 40 resolved per 1000 s per run -> 0.04/s x 1,008,000 core-s / 4 arms = 10,080 per arm: met
    v = R.judge(fake())
    assert v["M0 passed"] and v["P2 trials per arm per night"]["met"]
    assert not R.judge(fake(resolved_per_run=5))["P2 trials per arm per night"]["met"]  # 1,260 < 2,000
    assert not R.judge(fake(r_near=0.05))["P4 neighbours related by place"]["met"]
    assert not R.judge(fake(r_scatter=0.1))["P4 neighbours related by place"]["met"]
    assert not R.judge(fake(censored=3))["P3 censored share"]["met"]  # 3 / 43 > 5%
    rows = fake()
    for r in rows[:6]:
        r["end"] = "extinct"  # 3 near-mother and 3 scatter runs lost: 17 of 20 each
    assert not R.judge(rows)["P1 predators persist"]["met"]
    assert not R.judge(fake(tmrca=20000))["P5 takeover time"]["met"]
    assert not R.judge(fake(tmrca=None))["P5 takeover time"]["met"]  # not coalesced: longer than any bar
    with pytest.raises(ValueError):
        R.judge(fake()[:-1])


def test_halfway():
    assert not R.futile(fake(seeds=range(2)))
    assert R.futile(fake(resolved_per_run=3, seeds=range(2)))  # 756 < 1,000
    rows = fake(seeds=range(2))
    for r in [r for r in rows if not r["scatter"]][:3]:
        r["end"] = "extinct"
    assert R.futile(rows)  # 17 of 20 at most


class FakeWorld:
    """Rows used by Trials: 0 species, 1 number, 6 mother, 8 step born; KEY for the keyed choice."""

    def __init__(self):
        self.t, self.rows = 0, []  # (num, mother, born)

    @property
    def a(self):
        a = np.zeros((max(m0.f.KEY, 8) + 1, max(len(self.rows), 1)), np.int64)
        for q, (n, mo, b) in enumerate(self.rows):
            a[0, q], a[1, q], a[6, q], a[8, q], a[m0.f.KEY, q] = m0.f.PRED, n, mo, b, n + 1
        return a

    @property
    def n(self):
        return len(self.rows)

    def get(self, k):
        assert k == "num"
        return np.array([r[0] for r in self.rows], np.int64)

    def counts(self):
        return len(self.rows), 0


def test_trials_deterministic_cases():
    w = FakeWorld()
    sim = SimpleNamespace(w=w)
    tr = m0.Trials()
    # step 1: predators 1, 2 alive; 3 born to 1: marker is 3 (the only newborn)
    w.t, w.rows = 1, [(1, -1, 0), (2, -1, 0), (3, 1, 1)]
    tr.update(sim)
    assert tr.carriers == {3} and tr.start == 1
    # step 2: marker 3 dies, but its newborn 4 is born the same step: still carried
    w.t, w.rows = 2, [(1, -1, 0), (2, -1, 0), (4, 3, 2)]
    tr.update(sim)
    assert tr.carriers == {3, 4} and not tr.done
    # step 3: 1 and 2 die, only carriers are left: fixed (on this step)
    w.t, w.rows = 3, [(4, 3, 2)]
    tr.update(sim)
    assert tr.done[-1]["end"] == "fixed" and tr.done[-1]["steps"] == 2
    # new trial needs a newborn; step 4: 5 born to 4, becomes marker; step 5: all carriers die: lost
    w.t, w.rows = 4, [(4, 3, 2), (5, 4, 4), (6, -1, 0)]
    tr.update(sim)
    assert tr.carriers == {5}
    w.t, w.rows = 5, [(6, -1, 0)]
    tr.update(sim)
    assert tr.done[-1]["end"] == "lost"
    # censored exactly at CAP
    w.t, w.rows = 6, [(6, -1, 0), (7, 6, 6), (8, -1, 0)]
    tr.update(sim)
    assert tr.carriers == {7}
    w.t = 6 + m0.CAP - 1
    tr.update(sim)
    assert tr.carriers == {7}
    w.t = 6 + m0.CAP
    tr.update(sim)
    assert tr.done[-1]["end"] == "censored" and tr.done[-1]["steps"] == m0.CAP


def test_relatedness_uses_the_ancestor_at_the_depth():
    """Real pedigree walk (Sim.ancestor): two cousins share a grandmother born before the cutoff, but not a mother."""
    tree = {1: (-1, 0), 2: (1, 100), 3: (1, 100), 4: (2, 900), 5: (3, 900)}
    fake_sim = SimpleNamespace(tree=tree)
    anc = lambda n, before: c.Sim.ancestor(fake_sim, n, before)  # noqa: E731
    assert anc(4, 950) == 4 and anc(4, 500) == 2 and anc(5, 500) == 3 and anc(4, 50) == 1
    w = SimpleNamespace(t=1000)
    assert anc(4, w.t - m0.DEPTH) != anc(5, w.t - m0.DEPTH)  # depth 500: ancestors born by step 500 are 2 and 3


def test_tmrca():
    tree = {1: (-1, 0), 2: (1, 100), 3: (1, 100), 4: (2, 900), 5: (3, 900), 6: (-1, 0)}
    w = SimpleNamespace(t=1000, get=lambda k: np.array(living))
    sim = SimpleNamespace(w=w, tree=tree)
    living = [4, 5]
    assert m0.tmrca(sim) == 1000  # common ancestor 1, born at 0
    living = [4, 2]
    assert m0.tmrca(sim) == 900  # 2 is itself the common ancestor, born at 100
    living = [4, 6]
    assert m0.tmrca(sim) is None  # two founder lines
