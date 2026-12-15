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


def fake(alive=True, markers=40, seconds=5000.0, r_near=0.3, r_scatter=0.0, seeds=range(R.SEEDS), spread=0.5):
    """World w's markers all grow by 1 + spread or 1 - spread (alternating worlds): world means 0.5 / 1.5, sd about 0.5."""
    rows = []
    for w_, (k, i, s) in enumerate(R.jobs(seeds)):
        ratio = 1 + spread * (-1) ** ((w_ // 2) % 2)
        growth = [{"start": 0, "n0": 80, "marks": {"750": {"carriers": round(ratio * 10), "predators": 800}}} for q in range(markers)]
        rows.append({"policy": k, "i": i, "seed": R.seed_of(k, i), "scatter": s, "end": "step limit" if alive else "extinct",
                     "trials": [], "growth": growth, "relatedness": [r_scatter if s else r_near] * 3, "tmrca": [8000] * 12,
                     "rows": [{"predators": 77, "prey": 80}], "seconds": seconds, "world steps": 31500})
    return rows


def test_judge_bars():
    # world means 0.5 / 1.5 (sd ~0.51): needed = 2 x 2.8^2 x 0.263 / 0.04 = ~103 worlds; projected = 20 / (20 x 5000 s) x 1,008,000 / 4
    # = 50.4 worlds: not met; with 500 s per world 504: met
    p = R.judge(fake())["P2 growth test has power"]
    assert not p["met"] and 95 < p["needed"] < 110 and abs(p["projected"] - 50.4) < 0.1
    v = R.judge(fake(seconds=500.0))
    assert v["M0 passed"] and v["P2 growth test has power"]["met"]
    assert R.judge(fake(seconds=500.0, spread=0.0))["P2 growth test has power"]["needed"] == 0
    rows = fake(seconds=500.0)
    for r in rows[:2]:
        r["end"] = "extinct"  # their time still counts
    p2 = R.judge(rows)["P2 growth test has power"]
    assert abs(p2["projected"] - 19 / (20 * 500.0) * R.NIGHT / R.ARMS) < 1e-6
    assert not R.judge(fake(r_near=0.05, seconds=500.0))["P4 neighbours related by place"]["met"]
    assert not R.judge(fake(r_scatter=0.1))["P4 neighbours related by place"]["met"]
    rows = fake()
    for r in rows[:6]:
        r["end"] = "extinct"  # 3 near-mother and 3 scatter runs lost: 17 of 20 each
    assert not R.judge(rows)["P1 predators persist"]["met"]
    with pytest.raises(ValueError):
        R.judge(fake()[:-1])


def test_halfway():
    assert not R.futile(fake(seconds=500.0, seeds=range(2)))
    assert R.futile(fake(seconds=5000.0, seeds=range(2)))  # projected 50 < half of ~103
    rows = fake(seconds=500.0, seeds=range(2))
    for r in [r for r in rows if not r["scatter"]][:3]:
        r["end"] = "extinct"
    assert R.futile(rows)  # 17 of 20 at most


def test_growth_markers():
    w = FakeWorld()
    sim = SimpleNamespace(w=w)
    g = m0.Growth()
    w.t, w.rows = 1, [(1, -1, 0), (2, -1, 0), (3, 1, 1)]
    assert g.update(sim, True) is False and g.active[0]["carriers"] == {3} and g.active[0]["n0"] == 3
    w.t, w.rows = 2, [(1, -1, 0), (2, -1, 0), (4, 3, 2)]  # marker dies, its newborn carries on
    g.update(sim, False)
    assert g.active[0]["carriers"] == {3, 4}
    w.t = 3
    assert g.update(sim, True) is True and len(g.active) == 1  # launch asked, no newborn this step: retry next step
    for t in range(4, 1 + m0.HORIZON + 1):
        w.t = t
        g.update(sim, False)
    assert not g.active and len(g.done) == 1
    assert set(g.done[0]["marks"]) == {str(m) for m in m0.MARKS}
    assert g.done[0]["marks"]["750"] == {"carriers": 1, "predators": 3}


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
