import numpy as np
import pytest

from predpreygrass.non_evolutionary.continuous_space.rescue_gift_screen import screen as s
from predpreygrass.non_evolutionary.continuous_space.time_limited_births_screen.model import Chain, Params

CAL = {"lam": 0.02, "gains": [1.0, 2.0, 4.0], "m": 0.03, "T": 60}


def small(world="B", T=60, H=400):
    return Chain(Params(lam=0.02, gains=np.array([1.0, 2.0, 4.0]), m=0.03, T=T, H=H, dx=0.05), world)


def test_rescue_events_match_a_simulation():
    """Falls below energy 1 per life, and the energy then."""
    chain = small()
    rows, demo = s.policies(chain, 1.0)
    got = next(p for p in rows if p["rescue"] == 1.0)["events"]
    rng = np.random.default_rng(0)
    n = 40_000
    e, tau, alive = np.full(n, 5.0), np.zeros(n, int), np.ones(n, bool)
    falls = births = 0
    for _ in range(400):
        before = e.copy()
        e += (rng.random(n) < 0.02) * rng.choice([1.0, 2.0, 4.0], n)
        e = np.minimum(e, 24)
        e -= 0.05 * (rng.random(n) < 0.6)
        alive &= e > 1e-9
        born = alive & (e >= 12 - 1e-9) & (tau == 0)
        e[born] -= 5
        tau = np.where(born, 60, np.maximum(tau - 1, 0))
        births += born.sum()
        falls += (alive & (before >= 1 - 1e-9) & (e < 1 - 1e-9)).sum()
    assert got == pytest.approx(falls / n, rel=0.03)
    assert demo["births"] == pytest.approx(births / n, rel=0.05)


def test_policy_by_hand():
    chain = small()
    V = chain.backward()
    occ, _, births = chain.forward()
    rows, _ = s.policies(chain, 0.5)
    p = next(q for q in rows if (q["gift"], q["rescue"], q["keep"], q["wait"]) == (2.0, 1.0, 9.0, 0.5))
    num = den = 0.0
    for t in range(30, 61):
        for i in range(180, chain.N):
            num += occ[t, i] * (V[t, i] - V[t, i - 40])
            den += occ[t, i]
    assert p["cost"] == pytest.approx(num / den)
    assert p["giver_share"] == pytest.approx(den / occ[:, 1:].sum())
    assert p["at_hand"] == pytest.approx(1 - (1 - 0.5 * p["giver_share"]) ** 2)
    assert p["effect"] == pytest.approx(p["events"] * p["at_hand"] * p["benefit"] / births)
    lone = chain.step_forward(np.where(np.arange(chain.N) >= 20, occ, 0))[0][:, 19]
    assert p["events"] == pytest.approx(lone.sum())  # one grid step down at most
    assert p["benefit"] == pytest.approx((lone * (V[:, 59] - V[:, 19])).sum() / lone.sum())


def test_food_factor_restores_births():
    target = s.chain_for(CAL, "A", horizon=400).forward()[2]
    f = s.food_factor(CAL, "B", horizon=400)
    assert f >= 1
    assert s.chain_for(CAL, "B", lam_factor=f, horizon=400).forward()[2] == pytest.approx(target, rel=0.02)
    assert s.food_factor(CAL, "A") == 1.0


def test_worlds():
    assert [s.chain_for(CAL, w).T for w in s.WORLDS] == [0, 60, 120]
    assert s.chain_for(CAL, "A").world == "A" and s.chain_for(CAL, "B2").world == "B"


def test_bars():
    p = {"ratio": 4.0, "cost": 0.01, "effect": 0.02}
    assert s.meets(p)
    for key in p:
        assert not s.meets({**p, key: p[key] * 0.99})
    q = {"ratio": 9.0, "cost": 0.001, "effect": 0.5}  # nearly free: not a candidate
    assert s.best([p, q]) is p and s.best([q]) is None


def _episode(energies):
    """energies[pid][t], all alive throughout."""
    n, steps = len(energies), len(energies[0])
    t = np.tile(np.arange(steps), n)
    return {"t": t, "pid": np.repeat(np.arange(n), steps), "e_before": np.concatenate(energies).astype(float)}


def test_joint_factor():
    # one falls below 1 at step 1, when neither of the other two is rich; they are rich at steps 0 and 2
    j = s.joint_factor([_episode([[1.5, 0.5, 0.4], [9, 3, 9], [9, 3, 9]])])
    assert j["events"] == 1 and j["factor"] == 0 and j["others_alive_at_events"] == 2
    j = s.joint_factor([_episode([[1.5, 0.5, 0.4], [9, 9, 3], [9, 9, 3]])])
    assert j["ratio"] > 1 and j["factor"] == 1
    with pytest.raises(ValueError):
        s.joint_factor([_episode([[5, 5, 5], [9, 9, 9]])])  # nobody falls


def test_unreachable_births_are_unresolved(monkeypatch):
    monkeypatch.setattr(s, "FOOD_MAX", 1.01)
    poor = {**CAL, "T": 390}
    assert np.isnan(s.food_factor(poor, "B", horizon=400))
    r = s.world_result((poor, 1.0, "B", s.DX, 400, None))
    assert r["resolved"] is False and s.status(r["resolved"], {}) == "unresolved"


def _rule(keep, ratio=5.0, effect=0.1):
    return {"gift": 2.0, "rescue": 1.0, "keep": keep, "wait": 0.0, "ratio": ratio, "cost": 0.02, "effect": effect}


def test_same_rule_must_pass_on_both_grids():
    r = s.on_both([_rule(9), _rule(10, ratio=3)], [_rule(9, ratio=3), _rule(10)])
    assert r["candidate"] is None and s.status(True, r) == "unresolved"
    r = s.on_both([_rule(9), _rule(10)], [_rule(9), _rule(10, effect=0.2), _rule(11, effect=0.9)])
    assert r["candidate"]["keep"] == 10 and r["rules_both"] == 2
    assert s.status(True, {**r, "bootstrap_share": 0.95}) == "passed"
    assert s.status(True, {**r, "bootstrap_share": 0.94}) == "not passed"
    assert s.status(True, s.on_both([_rule(9, ratio=3)], [_rule(9, ratio=3)])) == "not passed"


def test_outcome():
    assert s.outcome(["not passed", "unresolved", "passed"]) == "PASSED"
    assert s.outcome(["not passed", "unresolved", "not passed"]) == "INCONCLUSIVE"
    assert s.outcome(["not passed"] * 3) == "NOT PASSED"


def test_reach_matches_policies():
    chain = small()
    a, b = s.policies(chain, 0.5)[0], s.policies(chain, 1.0, mates=10)[0]
    c = s.reach(a, 1.0, 10)
    assert np.allclose([p["effect"] for p in b], [p["effect"] for p in c])
    zero = s.policies(chain, 0.0)[0]
    assert all(p["effect"] == 0 for p in zero)
    assert np.allclose([p["effect"] for p in s.reach(zero, 1.0, 10)], [p["effect"] for p in b])


def test_upper_bound_within_tolerance_counts(monkeypatch):
    f = s.food_factor(CAL, "B", horizon=400)
    target = s.chain_for(CAL, "A", horizon=400).forward()[2]
    high = f * 0.995
    assert 0.98 * target < s.chain_for(CAL, "B", lam_factor=high, horizon=400).forward()[2] < target
    monkeypatch.setattr(s, "FOOD_MAX", high)
    assert s.food_factor(CAL, "B", horizon=400) == pytest.approx(high, rel=0.01)
