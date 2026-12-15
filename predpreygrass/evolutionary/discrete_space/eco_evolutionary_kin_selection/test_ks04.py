"""KS-04 help step (ks04.py)."""
import os

import numpy as np
import pytest

from . import competition as c
from . import fast_world as f
from . import ks04 as k

RUNS = os.environ.get("PPG_BASE_RUNS")
needs = pytest.mark.skipif(not RUNS, reason="needs PPG_BASE_RUNS (trained policies)")
DEV = "cpu"


def state(sim):
    w = sim.w
    return w.a[:, : w.n].copy(), w.e[: w.n].copy(), w.g.copy()


@needs
def test_sham_and_no_help_leave_the_world_as_without_help():
    """Helpers that give 0 (founders) or sham gifts change nothing: the world equals a plain Sim step for step."""
    plain = c.Sim(RUNS, 43, 5, 2, 0.03, DEV, ageing=True)
    sham = k.KinSim(RUNS, 43, 5, "sham", scale=2, device=DEV, start=np.array([15.0, 2.0, 2.0]))
    none = k.KinSim(RUNS, 43, 5, "kin", scale=2, device=DEV)
    gifts = 0
    for _ in range(80):
        plain.step()
        gifts += sham.step()
        none.step()
        for s in (sham, none):
            for x, y in zip(state(plain), state(s)):
                assert np.array_equal(x, y)
    assert gifts > 0 and sham.log["energy given"] > 0


@needs
def test_gifts_move_energy_and_keep_the_reserve():
    sim = k.KinSim(RUNS, 43, 5, "kin", scale=2, device=DEV, start=np.array([15.0, 1.0, 1.0]))
    total = lambda: sim.w.e[: sim.w.n][sim.w.a[0, : sim.w.n] == f.PRED].sum()  # noqa: E731
    seen = 0
    for _ in range(150):
        c.Sim.step(sim)
        sim.inherit()
        before = total()
        lowest = min(sim.w.e[: sim.w.n][sim.w.a[0, : sim.w.n] == f.PRED])
        gifts = sim.help()  # help alone: energy only moves between predators
        seen += gifts
        assert total() == pytest.approx(before)
        a = sim.w.a[:, : sim.w.n]
        pred = np.flatnonzero(a[0] == f.PRED)
        assert sim.w.e[pred].min() >= min(lowest, k.RESERVE) - 1e-9  # no helper goes below the reserve
    assert seen > 0
    assert np.allclose(sim.w.g[f.PRED, a[2, pred], a[3, pred]], sim.w.e[pred])


@needs
def test_children_inherit_traits_with_bounded_mutation_and_copies_stay_equal():
    sim = k.KinSim(RUNS, 43, 6, "kin", scale=2, device=DEV, start=np.array([40.0, 1.0, 1.0]))
    for _ in range(60):
        sim.step()
    copy = sim.fork()
    for _ in range(30):
        sim.step()
        copy.step()
    for x, y in zip(state(sim), state(copy)):
        assert np.array_equal(x, y)
    T = sim.living_traits()
    assert (T >= k.LOW).all() and (T <= k.HIGH).all()
    born = [n for n, (m, b) in sim.tree.items() if m >= 0]
    assert born and any(not np.array_equal(sim.traits[n], [40.0, 1.0, 1.0]) for n in born if n in sim.traits)


def test_kin_cue_reads_children_and_grandchildren():
    class S:
        tree = {1: (-1, 0), 2: (1, 5), 3: (2, 9), 4: (3, 12), 5: (-1, 0)}

    kin = k.KinSim.kin
    assert kin(S, 1, 2) and kin(S, 1, 3) and not kin(S, 1, 4) and not kin(S, 5, 2) and not kin(S, 2, 1)


@needs
def test_random_cue_carries_no_kinship_the_kin_cue_does():
    """P(applied mark | true kin) - P(applied mark | not kin): large with the kin cue, about 0 with the random cue; same mark frequency."""
    out = {}
    for arm in ("kin", "random"):
        sim = k.KinSim(RUNS, 43, 7, arm, scale=4, device=DEV, start=np.array([15.0, 1.0, 0.5]))
        for _ in range(200):
            sim.step()
        L = sim.log
        n, nk = L["encounters"], L["encounters true kin"]
        assert nk > 30 and n - nk > 30
        out[arm] = (L["applied mark true kin"] / nk - (L["applied mark"] - L["applied mark true kin"]) / (n - nk), L["applied mark"] / n)
    assert out["kin"][0] > 0.7 and abs(out["random"][0]) < 0.15
    assert abs(out["kin"][1] - out["random"][1]) < 0.1


@needs
def test_forks_do_not_share_traits():
    sim = k.KinSim(RUNS, 43, 5, "kin", scale=2, device=DEV)
    alt = sim.fork()
    n = next(iter(alt.traits))
    alt.traits[n][1:] = 3.0
    assert sim.traits[n][1] == 0.0


@needs
def test_withhold_measures_focals_and_leaves_the_base_world_its_own():
    sim = k.KinSim(RUNS, 43, 5, "kin", scale=4, device=DEV, start=np.array([30.0, 1.0, 1.0]))
    for _ in range(200):
        sim.step()
        if len(sim.gave) >= 3:
            break
    assert len(sim.gave) >= 3
    ref = sim.fork()
    out, status = k.withhold(sim, np.random.default_rng(0), window=40, spacing=20, focals=2)
    assert status == "done" and 1 <= len(out) <= 2
    assert all(set(r) >= {"surviving children lost", "own children lost", "descendants lost", "age", "traits"} for r in out)
    for _ in range(40):
        ref.step()
    for x, y in zip(state(ref), state(sim)):  # the base world ran on as if nothing was done
        assert np.array_equal(x, y)


def test_descendants_counted_once():
    class S:
        tree = {1: (-1, 0), 2: (1, 5), 3: (2, 9), 4: (3, 12), 5: (-1, 0), 6: (5, 20)}

    assert k._descendants(S, 1, 6) == 2 and k._descendants(S, 2, 0) == 2 and k._descendants(S, 5, 0) == 1
