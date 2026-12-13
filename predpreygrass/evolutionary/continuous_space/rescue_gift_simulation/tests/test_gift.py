import json

import numpy as np
import pytest

from predpreygrass.evolutionary.continuous_space.rescue_gift_simulation import screen as s
from predpreygrass.evolutionary.continuous_space.rescue_gift_simulation import world as w


def total(st):
    return st["e"][: st["n"]].sum()


def alone(energies, at=None):
    st = w.new(1, len(energies))
    st["e"][: st["n"]] = energies
    st["x"][: st["n"]] = at if at is not None else 10.0
    st["y"][: st["n"]] = 10.0
    return st


def test_energy_is_conserved():
    """Eaten = wasted + costs + stored; births and gifts move energy, starving loses less than one step's cost each."""
    for giving in (False, True):
        st = w.new(3)
        e0 = total(st)
        o = w.run(st, 30_000, 2240, 4, w.Rule(4, 5, 10), giving)
        assert (o["gifts"] > 0) == giving
        born_dead = o["people"] + o["deaths"] - o["births"]  # predators that paid the step's cost, newborns did not
        short = e0 + o["eaten"] - o["wasted"] - born_dead * w.COST - total(st)
        assert -o["deaths"] * w.COST - 1e-6 <= short <= 1e-6


def test_gift_is_due_only_when_falling_below_and_a_giver_is_near():
    rule = w.Rule(4, 5, 17)
    near = alone([5.005, 20.0])
    near["tau"][:2] = 100
    assert w.run(near, 1, 2240, 1, rule, True, food=0.0)["gifts"] == 1
    assert near["e"][0] == pytest.approx(9.005 - w.COST)
    assert near["e"][1] == pytest.approx(16 - w.COST)
    for energies, at in (([4.9, 20.0], None), ([5.005, 16.9], None), ([5.005, 20.0], [10.0, 500.0])):
        st = alone(energies, at)
        st["tau"][:2] = 100
        assert w.run(st, 1, 2240, 1, rule, True, food=0.0)["gifts"] == 0


def test_birth_wait_and_cost():
    st = alone([20.0])
    o = w.run(st, 100, 2240, 1, food=0.0)
    assert o["births"] == 1 and st["n"] == 2
    st = alone([20.0])
    assert w.run(st, 100, 0, 1, food=0.0)["births"] == 2  # 20 -> 15 -> 10


def test_a_sampled_gift_is_left_to_the_caller():
    st = alone([5.005, 20.0])
    st["tau"][:2] = 100
    o = w.run(st, 50, 2240, 1, w.Rule(4, 5, 17), True, 1.0, food=0.0)
    assert o["event"] == (0, 1) and o["steps"] == 1 and o["gifts"] == 0
    w.finish(st, o["event"], w.Rule(4, 5, 17), True, True)
    assert st["e"][0] == pytest.approx(9.005 - w.COST) and st["e"][1] == pytest.approx(16 - w.COST)


def test_sampling_does_not_change_the_other_gifts_of_the_step():
    """One giver, two receivers: only the first can be helped, unless the first gift is withheld."""
    rule, start = w.Rule(4, 5, 17), alone([5.005, 5.005, 20.0])
    start["tau"][:3] = 100
    plain = w.copy(start)
    assert w.run(plain, 1, 2240, 1, rule, True, food=0.0)["gifts"] == 1
    o = w.run(start, 1, 2240, 1, rule, True, 1.0, food=0.0)
    made, withheld = w.copy(start), w.copy(start)
    w.finish(made, o["event"], rule, True, True)
    w.finish(withheld, o["event"], rule, False, True)
    assert np.array_equal(made["e"], plain["e"])
    assert withheld["e"][:3] == pytest.approx([5.005 - w.COST, 9.005 - w.COST, 16 - w.COST])


def test_copies_get_the_same_food_after_they_diverge():
    """Predators that differ from the start, same seed: with no predators able to eat, the food is identical."""
    a, b = alone([1.0]), alone([0.005, 3.0])
    for st in (a, b):
        st["x"][:2] = 800.0
        w.run(st, 40, 2240, 5)
    fa, fb = ({tuple(np.round(q, 9)) for q in zip(st["fx"][: st["nf"]], st["fy"][: st["nf"]], strict=True)} for st in (a, b))
    assert len(fa) > 3 and len(fa ^ fb) <= 2


def test_food_rate_and_energy():
    st = alone([5.0])
    st["n"] = 1
    got = [w.run(w.copy(st), 2000, 2240, s)["eaten"] for s in range(1)]
    n = []
    for s_ in range(200):
        q = alone([0.001])  # dies in the first step
        w.run(q, 1, 2240, s_, food=3.0)
        n.append(q["nf"])
    assert got[0] > 0 and np.mean(n) == pytest.approx(3.0, abs=0.4)


def test_births_are_counted_per_focal_and_mark():
    st = alone([20.0, 20.0, 20.0])
    b = w.run(st, 3000, 0, 1, focal=(0, 1), marks=(1, 2, 3000), food=0.0)["born"]
    assert b[0].tolist() == [1, 1, 3] and b[1].tolist() == [2, 2, 6] and b[2].tolist() == [2, 2, 6]


def test_gift_of_nothing_changes_nothing():
    """The two copies share their draws, so a gift of 0 gives exactly 0 difference."""
    r = s.one_gift(w.Rule(0.0, 5.0, 10.0), False, s.WAIT, np.random.default_rng(1), 3)
    assert r["events"] == 3 and np.all(np.array(r["diff"]) == 0)


def test_incomplete_arm_is_unresolved():
    r = results(0.5, 0.1, 0.05)
    for x in r:
        if x["kind"] == "rare":
            x["r"]["events"] = 10
    assert s.judge(r)["outcome"] == "INCONCLUSIVE"


def test_states():
    assert s.state([0.03, 0.021, 0.04], 0.02) == "YES"
    assert s.state([0.01, 0.0, 0.019], 0.02) == "NO"
    assert s.state([0.02, 0.01, 0.03], 0.02) == "UNRESOLVED"
    assert s.combine(["YES", "NO", "UNRESOLVED"]) == "NO"
    assert s.combine(["YES", "UNRESOLVED"]) == "UNRESOLVED"


def rows(b, c, o, n=100):
    noise = np.random.default_rng(0).normal(0, 1e-3, (s.POPS, 3))
    return [{"events": s.EVENTS, "diff": [((np.array([b, -c, o]) + e) * s.EVENTS).tolist()] * 2} for e in noise]


def pop(n):
    return [{"alive": 5, "steps": s.STEPS, **dict.fromkeys(w.STATS, 1.0), "people": (n + e) * s.STEPS}
            for e in np.random.default_rng(0).normal(0, 0.1, s.RUNS)]


def results(b, c, gain):
    out = [{"kind": "none", "i": 0, "b": j, "r": r} for j, r in enumerate(pop(50))]
    for i in range(len(s.RULES)):
        out += [{"kind": "all", "i": i, "b": j, "r": r} for j, r in enumerate(pop(50 * (1 + gain)))]
        for k in ("rare", "common"):
            out += [{"kind": k, "i": i, "b": j, "r": r} for j, r in enumerate(rows(b, c, -0.1))]
    out += [{"kind": "today", "i": 0, "b": j, "r": r} for j, r in enumerate(rows(0.5, 0.5, 0))]
    return out + [{"kind": "neutral", "i": 0, "b": 0, "r": [["lost", 10], ["fixed", 20]]}]


def test_verdicts():
    json.dumps(s.judge(results(0.5, 0.1, 0.05)))  # can be saved
    assert s.judge(results(0.5, 0.1, 0.05))["outcome"] == "PASSED"
    v = s.judge(results(0.5, 0.1, 0.0))
    assert v["outcome"] == "NOT PASSED" and v["rules"]["4_5_17"]["single_state"] == "YES"
    assert s.judge(results(0.3, 0.1, 0.05))["outcome"] == "NOT PASSED"
    assert s.judge(results(0.5, 0.001, 0.05))["outcome"] == "NOT PASSED"
