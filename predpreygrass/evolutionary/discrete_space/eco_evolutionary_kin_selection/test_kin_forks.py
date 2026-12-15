"""Kin-only forks (kin_forks.py, kin_forks_runs.py)."""
import os
from types import SimpleNamespace

import numpy as np
import pytest

from . import competition as c
from . import fast_world as f
from . import kin_forks as K
from . import kin_forks_runs as R

RUNS = os.environ.get("PPG_BASE_RUNS")
needs = pytest.mark.skipif(not RUNS, reason="needs PPG_BASE_RUNS (trained policies)")
DEV = "cpu"


def state(sim):
    w = sim.w
    return w.a[:, : w.n].copy(), w.e[: w.n].copy(), w.g.copy()


def test_family_tree():
    # 1 founder; 2, 3 its children; 4 child of 2; 5 child of 4; 6 child of 3; 7 another founder
    sim = SimpleNamespace(tree={1: (-1, 0), 2: (1, 1), 3: (1, 1), 4: (2, 2), 5: (4, 3), 6: (3, 3), 7: (-1, 0)})
    assert K.family_root(sim, 5) == 2 and K.family_root(sim, 4) == 1 and K.family_root(sim, 2) == 1 and K.family_root(sim, 1) == 1
    assert K.descends(sim, 5, 2) and K.descends(sim, 6, 1) and not K.descends(sim, 6, 2)
    assert not K.descends(sim, 2, 2) and not K.descends(sim, 7, 1)
    # helper 4: family = descendants of 1 (siblings' line 3, 6 included: cousins), never founder 7
    root = K.family_root(sim, 4)
    assert [m for m in sim.tree if K.descends(sim, m, root)] == [2, 3, 4, 5, 6]


@needs
def test_no_rule_leaves_the_world_as_without_help():
    plain = c.Sim(RUNS, 43, 5, 2, 0.03, DEV, ageing=True)
    sim = K.ForkSim(RUNS, 43, 5, scale=2)
    for _ in range(60):
        plain.step()
        assert sim.step() == 0
        for x, y in zip(state(plain), state(sim)):
            assert np.array_equal(x, y)


@needs
@pytest.mark.parametrize("rule", K.RULES)
def test_gifts_go_where_the_rule_says_and_conserve_energy(rule):
    sim = K.ForkSim(RUNS, 43, 5, scale=2)
    for _ in range(150):
        sim.step()
    total = lambda: sim.w.e[: sim.w.n][sim.w.a[0, : sim.w.n] == f.PRED].sum()  # noqa: E731
    gifts = 0
    for _ in range(40):
        sim.rule = {int(n): rule for n in sim.w.get("num")}
        c.Sim.step(sim)
        before = total()
        gifts += sim.help()
        assert np.isclose(total(), before)
        pred = sim.w.a[0, : sim.w.n] == f.PRED
        assert (sim.w.e[: sim.w.n][pred] >= 0).all()
    assert gifts > 0
    s = list(sim.stats.values())
    if rule == "kin":
        assert all(x["gifts to family"] == x["gifts"] for x in s)
    assert all(x["energy given"] <= K.GIFT * x["gifts"] + 1e-9 for x in s)


@needs
def test_round_leaves_the_base_world_unchanged():
    a, b = K.ForkSim(RUNS, 43, 5, scale=2), K.ForkSim(RUNS, 43, 5, scale=2)
    for _ in range(300):
        a.step()
        b.step()
    old = K.WINDOW, K.HORIZONS
    K.WINDOW, K.HORIZONS = 20, (10, 20)
    try:
        res, status = K.one_round(a, np.random.default_rng(0))
    finally:
        K.WINDOW, K.HORIZONS = old
    for _ in range(20):
        b.step()
    for x, y in zip(state(a), state(b)):
        assert np.array_equal(x, y)
    assert status in ("done", "no helpers")
    if status == "done":
        assert res and all("kin minus none, family, 20" in x and "any gifts" in x for x in res)


def fake(effect, seeds=range(R.SEEDS)):
    rows = []
    for k, i in R.jobs(seeds):
        f_ = []
        for q in range(3):
            x = {f"{r} minus none, {who}, {t}": 0.0 for r in K.RULES for who in ("family", "own") for t in K.HORIZONS}
            x.update({f"{r} {g}": 1 for r in K.RULES for g in ("gifts", "gifts to family", "gifts to own descendants", "energy given")})
            x.update({"kin minus none, family, 200": effect + 0.1 * q, "age": 55.0, "base family": 10, "base own": 3})
            f_.append(x)
        rows.append({"policy": k, "i": i, "seed": R.seed_of(k, i), "end": "step limit", "focals": f_, "status": ["done"]})
    return rows


def test_judge_and_futility():
    v = R.judge(fake(1.0))
    assert v["F1 kin-only giving raises family"]["verdict"] == "met"
    assert v["F2 kin-only beats giving to anyone"]["verdict"] == "met"
    v = R.judge(fake(-1.0))
    assert v["F1 kin-only giving raises family"]["verdict"] == "not met"
    assert R.futile(fake(-1.0, range(2))) and not R.futile(fake(1.0, range(2)))
    rows = fake(1.0)
    for r in rows[:3]:
        r["focals"] = []
    assert R.judge(rows)["F1 kin-only giving raises family"]["verdict"] == "invalid"
    with pytest.raises(ValueError):
        R.judge(rows[:-1])


def test_f2_differs_from_f1_and_boundaries():
    rows = fake(1.0)
    for r in rows:
        for x in r["focals"]:
            x["any minus none, family, 200"] = 2.0  # giving to anyone does better: F2 negative, F1 positive
    v = R.judge(rows)
    assert v["F1 kin-only giving raises family"]["verdict"] == "met"
    assert v["F2 kin-only beats giving to anyone"]["verdict"] == "not met"
    rows = fake(1.0)
    for r in rows:  # one policy negative: 4 of 5 still met; two negative: not met
        if r["policy"] in (43, 44):
            for x in r["focals"]:
                x["kin minus none, family, 200"] = -0.2 if r["policy"] == 43 else 0.5
    assert R.judge(rows)["F1 kin-only giving raises family"]["policies"] == 4
    for r in rows:
        if r["policy"] == 44:
            for x in r["focals"]:
                x["kin minus none, family, 200"] = -0.2
    assert R.judge(rows)["F1 kin-only giving raises family"]["verdict"] == "not met"


def test_extinct_worlds_are_excluded_and_count_against_validity():
    rows = fake(1.0)
    rows[0]["end"] = "extinct"
    rows[1]["end"] = "extinct"
    v = R.judge(rows)
    assert v["F1 kin-only giving raises family"]["worlds"] == 18 and v["F1 kin-only giving raises family"]["verdict"] == "met"
    rows[2]["end"] = "extinct"
    assert R.judge(rows)["F1 kin-only giving raises family"]["verdict"] == "invalid"
    half = fake(1.0, range(2))
    for r in half[:3]:
        r["end"] = "extinct"
    assert R.futile(half)  # 17 worlds at most: 18 unreachable
    half = fake(0.0, range(2))
    for r in half:
        for x in r["focals"]:
            x["kin minus none, family, 200"] = 0.0
    assert R.futile(half)  # mean exactly 0 is not above 0
