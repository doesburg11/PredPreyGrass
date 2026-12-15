"""Tests for the humanlike ageing option of fast_world.py."""
import copy

import numpy as np
import pytest

from . import fast_world as f
from .test_competition import keyed_actions, state


def fed(w, steps):
    """Random moves, and predators kept fed (energy topped up to 13), so that they live until old age and try to give birth."""
    mothers = []
    for _ in range(steps):
        pred = w.a[0, : w.n] == f.PRED
        w.e[: w.n][pred] = np.maximum(w.e[: w.n][pred], 13.0)
        w.g[f.PRED, w.a[2, : w.n][pred], w.a[3, : w.n][pred]] = w.e[: w.n][pred]
        ages = {int(n): w.t + 1 - int(b) for n, b in zip(w.get("num"), w.get("born"), strict=True)}
        w.step(keyed_actions(w))
        a = w.a[:, : w.n]
        for i in np.flatnonzero((a[0] == f.PRED) & (a[8] == w.t)):
            mothers.append(ages[int(a[6, i])])
    return mothers


def test_fertility_curve():
    assert f.fertility(14.9) == 0 and f.fertility(22.5) == 1 and f.fertility(50) == 0 and f.fertility(70) == 0
    assert np.isclose(f.fertility(45), (0.363 + 0.052) / 2)
    assert np.isclose(f.GOMPERTZ_A * np.exp(f.GOMPERTZ_B * 72), f.GOMPERTZ_B)  # deaths peak at 72 years
    assert np.isclose(np.exp(f.GOMPERTZ_B * 8), 2)


def test_founders_are_adults_and_off_means_unchanged():
    w = f.FastWorld(3, scale=2, order="keyed", ageing=True)
    years = -w.get("born") / f.STEPS_PER_YEAR
    assert years.min() >= 15 and years.max() <= 40
    plain, off = f.FastWorld(3, scale=2, order="keyed"), f.FastWorld(3, scale=2, order="keyed", ageing=False)
    for _ in range(50):
        plain.step(keyed_actions(plain))
        off.step(keyed_actions(off))
    assert state(plain) == state(off)


def test_births_only_at_fertile_ages_and_old_age_deaths():
    w = f.FastWorld(4, scale=2, order="keyed", ageing=True)
    ages = np.array(fed(w, 500)) / f.STEPS_PER_YEAR
    assert len(ages) > 50
    assert ages.min() >= 15 and ages.max() < 50
    assert (ages >= 40).sum() < (ages < 30).sum()  # fertility fades
    assert w.events[f.PRED, :, 4].sum() > 0 and w.events[f.PREY, :, 4].sum() == 0  # only predators die of old age
    b, c, d, _, o = w.events[f.PRED].sum(0)
    assert w.counts()[0] == 4 * f.C["n_initial_active_predator"] + b - c - d - o  # books balance (scale 2: 4 times the founders)


def test_ageing_keyed_copies_stay_equal():
    w = f.FastWorld(5, scale=2, order="keyed", ageing=True)
    fed(w, 100)
    w2 = copy.deepcopy(w)
    for _ in range(100):
        w.step(keyed_actions(w))
        w2.step(keyed_actions(w2))
    assert state(w) == state(w2)


def test_credit_counts_grandchildren_through_living_children():
    """Grandmother 1 and mother 2 alive at t0 = 10; one grandchild 3 born later: it counts for both. Daughter 4 of 5 (dead before t0) counts for 5's mother 1."""
    from types import SimpleNamespace

    from .ageing import credit

    tree = {0: (-1, -100), 1: (0, -50), 2: (1, 0), 5: (1, 2), 3: (2, 20), 4: (5, 30), 6: (-1, 0), 7: (6, 40)}
    sim = SimpleNamespace(tree=tree)
    assert credit(sim, np.array([1, 2, 6]), 10).tolist() == [2, 1, 1]


def test_fertility_end_moves_only_the_decline():
    assert f.fertility(25.0, 45.0) == f.fertility(25.0) and f.fertility(32.5, 45.0) == f.fertility(32.5)
    assert f.fertility(44.9, 45.0) > 0 and f.fertility(45.0, 45.0) == 0 and f.fertility(49.0) > 0
    assert f.fertility(40.0, 45.0) < f.fertility(40.0)
    assert f.FastWorld(3, scale=1, order="keyed", ageing=True).ageing == 50.0
    with pytest.raises(ValueError):
        f.FastWorld(3, scale=1, order="keyed", ageing=60)
