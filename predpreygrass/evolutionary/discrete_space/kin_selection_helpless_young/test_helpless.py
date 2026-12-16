"""World with helpless infants (helpless_world.py) and the infant-value screen (infant_value.py, hi_runs.py)."""
import os

import numpy as np
import pytest

from ..eco_evolutionary_kin_selection import competition as c
from ..eco_evolutionary_kin_selection import fast_world as f
from . import helpless_world as h
from . import hi_runs as R
from . import infant_value as iv

RUNS = os.environ.get("PPG_BASE_RUNS")
needs = pytest.mark.skipif(not RUNS, reason="needs PPG_BASE_RUNS (trained policies)")


@needs
def test_no_dependency_is_the_original_world():
    a, b = c.Sim(RUNS, 43, 5, 2, 0.03, "cpu"), h.Sim(RUNS, 43, 5, 2, 0.03, "cpu", depend=0)
    for _ in range(300):
        a.step()
        b.step()
    assert np.array_equal(a.w.a[:, : a.w.n], b.w.a[:, : b.w.n]) and np.allclose(a.w.e[: a.w.n], b.w.e[: b.w.n])


def grid_ok(w):
    """No energy on the grid where no animal of that species stands, and occupancy as the animals' places (energy values on occupied cells
    can lag briefly in the original world too, an engine quirk it replays)."""
    a = w.a[:, : w.n]
    for s in (f.PRED, f.PREY):
        on = np.zeros(w.g.shape[1:], bool)
        on[a[2, a[0] == s], a[3, a[0] == s]] = True
        if (w.g[s][~on] != 0).any():
            return False
    occ = np.zeros(w.g.shape[1:], int)
    np.add.at(occ, (a[2], a[3]), 1)
    return np.array_equal(occ, w.occ)


@needs
def test_infants_do_not_feed_themselves_are_carried_and_the_grid_stays_consistent():
    sim = h.Sim(RUNS, 43, 6, 2, 0.03, "cpu", depend=40)
    births = checked = carried = 0
    for _ in range(600):
        w = sim.w
        before = {int(w.a[1, i]): w.e[i] for i in w.dependent()}
        sim.step()
        assert grid_ok(w)
        where = w.index()
        for num, e0 in before.items():
            i = where.get(num)
            if i is not None:
                assert w.e[i] <= e0 + 1e-9  # fed (kept) or lost its own energy; never caught prey or ate grass
                checked += 1
        for i in w.dependent(w.t):  # dependent in the step just done, including its last one
            m = where.get(int(w.a[6, i]))
            if m is None:
                continue
            near = max(abs(w.a[2, m] - w.a[2, i]), abs(w.a[3, m] - w.a[3, i])) <= 1
            free = any(0 <= w.a[2, m] + dx < w.g.shape[1] and 0 <= w.a[3, m] + dy < w.g.shape[1] and w.occ[w.a[2, m] + dx, w.a[3, m] + dy] == 0
                       for dx, dy in h.NEAR)
            assert near or not free
            carried += near
        births = w.weaned + w.infant_deaths
    assert checked > 200 and carried > 100 and births > 0 and w.feeds > 0


def test_eligible_excludes_the_own_mother_and_needs_place():
    t0, depend = 1000, 60
    born = np.array([990, 990, 500, 500, 500])  # 0, 1 infants; 2-4 adults
    nums = np.array([10, 11, 20, 21, 22])
    mother = np.array([20, 22, -1, -1, -1])
    x = np.array([0, 30, 1, 30, 31])
    y = np.zeros(5, int)
    energy = np.array([3, 3, 8, 8, 8.0])
    young, old = iv.eligible(t0, born, x, y, energy, nums, mother, depend)
    # infant 0 has only its own mother (20) nearby: not eligible; infant 1 has adult 21 (not its mother 22) nearby
    assert list(young) == [1] and list(old) == [3]


def fake(policy, i, gains, losses, end="done"):
    fork = {"marks": {m: {"gain": gains, "loss": losses, "others, gift copy": 0.0, "others, cost copy": 0.0} for m in ("200", "750")},
            "pairs (not mother-child), own descendant, same ancestor": [4, 1, 2], "infant energy": [3.0], "adult energy": [9.0], "k": 1, "predators": 75,
            "treated infants with a living mother": 1}
    return {"policy": policy, "i": i, "seed": R.seed_of(policy, i), "end": end, "forks": [fork] * 6, "seconds": 1.0,
            "infants died, weaned (original copy, whole run)": [30, 70]}


def test_judge():
    rows = [fake(k, i, [1.0, 0.8], [0.1, 0.1]) for i in range(R.SEEDS) for k in R.POLICIES]
    v = R.judge(rows)
    assert v["screen passed"] and np.isclose(v["described"]["infants that died before weaning (share, original copies, whole runs)"], 0.3)
    rows = [fake(k, i, [0.3], [0.2]) for i in range(R.SEEDS) for k in R.POLICIES]
    assert not R.judge(rows)["screen passed"] and R.futile(rows[: len(rows) // 2])


def test_hungry_filter_keeps_only_hungry_infants_and_their_helpers():
    t0, depend = 1000, 60
    born = np.array([990, 990, 500, 500])  # 0, 1 infants; 2, 3 adults
    nums = np.array([10, 11, 20, 21])
    mother = np.array([-1, -1, -1, -1])
    x = np.array([0, 30, 1, 31])
    y = np.zeros(4, int)
    energy = np.array([4.0, 1.0, 8, 8])
    young, old = iv.eligible(t0, born, x, y, energy, nums, mother, depend, hungry=2.5)
    assert list(young) == [1] and list(old) == [3]  # the fed infant 0 and its only helper 2 drop out
    young, old = iv.eligible(t0, born, x, y, energy, nums, mother, depend)
    assert list(young) == [0, 1] and list(old) == [2, 3]


def test_hungry_runner_uses_new_seeds_and_the_filter():
    from . import hungry_runs as H

    assert H.HUNGRY == 2.5 and H.FORKS == 15 and H.FIRST_SEED not in (R.FIRST_SEED, 20000)
    rows = [fake(k, i, [1.0, 0.8], [0.1, 0.1]) for i in range(H.SEEDS) for k in H.POLICIES]
    for r in rows:
        r["seed"] = H.seed_of(r["policy"], r["i"])
    assert H.judge(rows)["screen passed"]


def test_hungry_boundary_and_runner_forwarding(monkeypatch):
    from . import hungry_runs as H

    born, nums, mother = np.array([990, 500]), np.array([10, 20]), np.array([-1, -1])
    x, y = np.array([0, 1]), np.zeros(2, int)
    young, _ = iv.eligible(1000, born, x, y, np.array([2.5, 8.0]), nums, mother, 60, hungry=2.5)
    assert len(young) == 0  # exactly 2.5 is not hungry
    seen = {}
    monkeypatch.setattr(iv, "run", lambda runs, k, seed, **kw: seen.update(kw, seed=seed) or {"policy": k, "seed": seed})
    H.one(("runs", (43, 2)))
    assert seen == {"forks": 15, "hungry": 2.5, "seed": H.seed_of(43, 2)}
