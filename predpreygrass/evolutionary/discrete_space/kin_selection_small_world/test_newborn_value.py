"""Newborn-value screen (newborn_value.py, nv_runs.py)."""
import os

import numpy as np
import pytest

from ..eco_evolutionary_kin_selection import competition as c
from . import newborn_value as nv
from . import nv_runs as R

RUNS = os.environ.get("PPG_BASE_RUNS")
needs = pytest.mark.skipif(not RUNS, reason="needs PPG_BASE_RUNS (trained policies)")


def test_eligible_by_place_age_and_energy():
    t0 = 1000
    born = np.array([995, 995, 980, 900, 900, 900])  # 0, 1 newborns; 2 too old for a newborn, too young for an adult; 3-5 adults
    x = np.array([0, 20, 1, 2, 21, 40])
    y = np.zeros(6, int)
    energy = np.array([5, 5, 5, 8, 1, 8.0])  # adult 4 has too little energy; adult 5 has no newborn in view
    young, old = nv.eligible(t0, born, x, y, energy)
    assert list(young) == [0] and list(old) == [3]


@needs
def test_zero_gift_changes_nothing_and_gift_moves_energy(monkeypatch):
    sim = c.Sim(RUNS, 43, 11, nv.SCALE, nv.SIGMA, "cpu")
    for _ in range(300):
        sim.step()
    monkeypatch.setattr(nv, "GIFT", 0.0)
    rng = np.random.default_rng(0)
    r = "none"
    while r == "none":
        r = nv.one_fork(sim, rng, window=40, marks=(20, 40))
        if r == "none":
            sim.step()
    assert r is not None and r["k"] >= 1
    for m in r["marks"].values():
        assert all(v == 0 for v in m["gain"] + m["loss"]) and m["others, gift copy"] == 0 and m["others, cost copy"] == 0
    monkeypatch.setattr(nv, "GIFT", 2.5)
    while True:  # find a step with an eligible pair, so the energy check cannot skip
        w = sim.w
        en = w.e[: w.n][w.a[0, : w.n] == 0]
        if len(nv.eligible(w.t, w.get("born"), w.get("x"), w.get("y"), en)[0]):
            break
        sim.step()
    sim2 = sim.fork()
    w = sim2.w
    energy = w.e[: w.n][w.a[0, : w.n] == 0].copy()
    young, old = nv.eligible(w.t, w.get("born"), w.get("x"), w.get("y"), energy)
    g = sim2.fork()
    nv.shift(g, young[:1], nv.GIFT)
    after = g.w.e[: g.w.n][g.w.a[0, : g.w.n] == 0]
    assert len(young)  # the world was just at an eligible fork, so newborns are there
    assert np.isclose(after[young[0]] - energy[young[0]], 2.5)
    others = np.setdiff1d(np.arange(len(energy)), young[:1])
    assert np.allclose(after[others], energy[others])


def fake(policy, i, gains, losses, end="done"):
    fork = {"marks": {"750": {"gain": gains, "loss": losses, "others, gift copy": 0.0, "others, cost copy": 0.0},
                      "200": {"gain": gains, "loss": losses, "others, gift copy": 0.0, "others, cost copy": 0.0}},
            "pairs, own descendant, same ancestor": [4, 1, 2], "newborn energy": [5.0], "adult energy": [9.0], "k": 1, "predators": 75}
    return {"policy": policy, "i": i, "seed": R.seed_of(policy, i), "end": end, "forks": [fork] * 6, "seconds": 1.0}


def test_estimate_and_judge():
    rows = [fake(k, i, [1.0, 0.8], [0.1, 0.1]) for i in range(R.SEEDS) for k in R.POLICIES]  # b 0.9, c 0.1: ratio 9
    v = R.judge(rows)
    e = v["estimate at 750"]
    assert np.isclose(e["b"], 0.9) and np.isclose(e["c"], 0.1) and np.isclose(e["b/c"], 9.0)
    assert v["enough data"] and v["screen passed"]
    rows = [fake(k, i, [0.3, 0.3], [0.2, 0.2]) for i in range(R.SEEDS) for k in R.POLICIES]  # ratio 1.5
    v = R.judge(rows)
    assert v["N1 the cost is real (c > 0)"]["met"] and not v["N2 b/c at least the corrected bar"]["met"] and not v["screen passed"]
    with pytest.raises(ValueError):
        R.judge(rows[:-1])


def test_futile_and_ratio():
    half = [fake(k, i, [0.3], [0.2]) for i in range(R.SEEDS // 2) for k in R.POLICIES]
    assert R.futile(half)  # b/c 1.5 < 3.3
    half = [fake(k, i, [1.0], [0.2]) for i in range(R.SEEDS // 2) for k in R.POLICIES]
    assert not R.futile(half)  # b/c 5
    half = [fake(k, i, [1.0], [-0.2]) for i in range(R.SEEDS // 2) for k in R.POLICIES]
    assert R.futile(half)  # c wholly below 0
    assert R.ratio(1, 0) == -np.inf and R.ratio(-1, 0) == -np.inf and R.ratio(1, 0.5) == 2  # undefined ratios fail a lower bar


def test_undefined_ratio_and_extinct_worlds():
    rows = [fake(k, i, [0.5], [0.1 if (k + i) % 2 else -0.15]) for i in range(R.SEEDS) for k in R.POLICIES]
    e = R.estimate(rows)
    assert all(np.isfinite(v) or np.isneginf(v) for v in e["b/c interval"]) and not np.isnan(e["b/c interval"]).any()
    assert 0 < e["share of resamples with c <= 0"] < 1
    rows = [fake(k, i, [1.0, 0.8], [0.1, 0.1]) for i in range(R.SEEDS) for k in R.POLICIES]
    rows[0] = {**rows[0], "end": "extinct", "lost fork": {"extinct": ["original", "gift", "cost"], "step": 1, "after": 5}}
    v = R.judge(rows)  # its finished forks still count; one lost world is allowed when all copies died
    assert v["estimate at 750"]["worlds"] == 40 and v["forks lost to extinction, by copies that died"] == ["original, gift, cost"] and v["screen passed"]
    rows[0] = {**rows[0], "lost fork": {"extinct": ["gift"], "step": 1, "after": 5}}
    v = R.judge(rows)  # only the gift copy died: treatment-dependent, invalid
    assert v["forks lost where only a treated copy died"] == 1 and not v["enough data"] and not v["screen passed"]
    for j in range(5):
        rows[j] = {**rows[j], "end": "extinct"}
    assert not R.judge(rows)["enough data"]  # 35 of 40 worlds done
