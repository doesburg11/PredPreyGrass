import numpy as np
import pytest

from predpreygrass.evolutionary.discrete_space.direct_reciprocity_two_foods import call as c
from predpreygrass.evolutionary.discrete_space.direct_reciprocity_two_foods import screen as s
from predpreygrass.evolutionary.discrete_space.direct_reciprocity_two_foods import world as w

P = w.Par(arrive=0.0, fruits=0, grasses=0, error=0.0, size=200, hear=15)


def pair(gene, apart=10, p=P, meat=(1.0, 8.0)):
    """Partners `apart` cells from each other, across the edge of the grid; 0 is short of meat, 1 has spare. Enough fruit for nobody to breed."""
    st = w.new(0, p, gene, n=2, q=0)
    st["pi"][:2, 2:4] = [[198, 50], [(198 + apart) % 200, 50]]
    st["pi"][:2, 8] = 1, 0
    st["pf"][:2, 0], st["pf"][:2, 1] = meat, 5.0
    return st


def steps(st, n, p=P):
    """One step per call: a world without prey ends a run after its first step."""
    return sum(w.run(st, 1, k, p)["out"][0] for k in range(n))


def apart(st):
    a, b = st["pi"][:2, 2:4]
    return max(w._near(a[0], b[0], 200), w._near(a[1], b[1], 200))


def test_helper_walks_over_and_gives_on_arrival():
    st = pair(w.ALWAYS, meat=(2.0, 8.0))
    o = w.run(st, 1, 1, P)["out"][0]
    assert o[1] == 1 and o[22] == 1 and o[2] == 0 and st["pi"][1, 10] == 1 and st["pi"][0, 9] == w.UNKNOWN
    o = steps(st, 12)
    assert o[1] == 0 and o[2] == o[23] == 1 and st["pi"][1, 10] == 0 and st["pi"][0, 9] == w.GAVE
    assert np.allclose(st["pf"][:2, 0], [2 + 2 - 13 * 0.045, 8 - 2 - 13 * 0.045])


def test_refusal_is_known_at_once_and_nobody_walks():
    st = pair(w.NEVER)
    o = w.run(st, 1, 1, P)["out"][0]
    assert o[1] == o[21] == 1 and o[22] == 0 and st["pi"][1, 10] == 0 and st["pi"][0, 9] == w.REFUSED


def test_no_call_beyond_hearing_or_when_switched_off():
    for p, d in ((P._replace(hear=8), 12), (P._replace(hear=0), 10)):
        st = pair(w.ALWAYS, d, p)
        assert w.run(st, 1, 1, p)["out"][0, 1] == 0


def test_helper_passes_by_food():
    st = pair(w.ALWAYS)
    w.run(st, 1, 1, P)
    x = int(st["pi"][1, 2])
    st["fruit"][(x + 2) % 200, 50] = 0  # behind it, in sight
    before = apart(st)
    w.run(st, 1, 3, P)
    assert apart(st) < before and st["fruit"][(x + 2) % 200, 50] == 0


def test_withdrawn_late_and_lost():
    st = pair(w.ALWAYS)
    w.run(st, 1, 1, P)
    st["pf"][0, 0] = 4
    assert w.run(st, 1, 2, P)["out"][0, 24] == 1 and st["pi"][1, 10] == 0 and st["pi"][0, 9] == w.UNKNOWN and st["pf"][1, 0] > 7.5
    late = P._replace(trip=2)
    st = pair(w.ALWAYS, 14, late)
    steps(st, 3, late)
    assert st["pi"][1, 10] == 0 and st["pi"][0, 9] == w.REFUSED
    st = pair(w.ALWAYS)
    w.run(st, 1, 1, P)
    st["pi"][0, 2] = 100
    w.run(st, 1, 1, P)
    assert st["pi"][1, 8] == -1 and st["pi"][1, 10] == 0


def test_child_of_a_helper_is_not_a_helper():
    st = pair(w.ALWAYS, meat=(1.0, 9.0))
    st["pf"][1, 1] = 9
    w.run(st, 1, 1, P)
    assert st["n"] == 3 and st["pi"][1, 10] == 1 and st["pi"][2, 10] == 0


def test_forced_call_is_granted_or_refused():
    for grant in (0, 1):
        st = pair(w.NEVER if grant else w.ALWAYS)
        w.run(st, 1, 1, P, force=(1, 0, grant))
        assert st["pi"][1, 10] == grant


def test_long_run_keeps_books():
    p = s.par(c.SETTING, "random", hear=15, short=6.0, spare=8.0)
    st = s.new(0, p, w.ALWAYS)
    o = w.run(st, 2000, 0, p)["out"][0]
    n = st["n"]
    under_way = (st["pi"][:n, 10] > 0).sum()
    assert o[22] > 0 and o[23] + o[24] + under_way <= o[22] and o[2] >= o[23]
    assert (st["pi"][:n, 8][st["pi"][:n, 10] > 0] >= 0).all() and (st["pf"][:n] > 0).all()


def rows(b=0.6, cost=0.1, returned=50, pairs=400, only=None):
    r = np.random.default_rng(0)
    out = []
    for m, f, a, k in c.tasks():
        good = only is None or m == only
        out.append({"limits": m, "place": f, "arm": a, "b": k, "r": {
            "pairs": pairs, "b": 400 * (b if good else 0.1) + r.normal(0, 5), "c": 400 * cost + r.normal(0, 5), "turns": 100, "returned": returned, "asked": 100.0, "deaths": 50.0,
            "kin": 1, "meat": 200, "unfinished": 0, "n": 200.0, "set_out": 50.0, "arrived": 40.0, "withdrawn": 5.0, "afar": 60.0}})
    return out


@pytest.mark.parametrize("k,ok", [({}, True), ({"b": 0.15}, False), ({"cost": 0.0}, False), ({"returned": 10}, False), ({"pairs": 399}, False), ({"b": 0.25}, True)])
def test_bars(k, ok):
    assert c.judge(rows(**k))["passed"] == ok


def test_one_set_of_limits_is_enough_but_needs_both_placements():
    v = c.judge(rows(only="surplus"))
    assert v["passed"] and v["limits_passed"] == {"today": False, "surplus": True}
    x = rows(only="surplus")
    for q in x:
        if q["place"] == "near" and q["arm"] == "always":
            q["r"]["returned"] = 5
    assert not c.judge(x)["passed"]
    with pytest.raises(ValueError):
        c.judge(x[1:])


def test_tasks_run_and_repeat(monkeypatch):
    for k, v in {"BURNIN": 600, "LOG_STEPS": 600, "LOG_TAIL": 100, "GIFTS": 2, "FOLLOW": 200}.items():
        monkeypatch.setattr(s, k, v)
    assert len(set(c.tasks())) == 800
    for t in (("today", "near", "never", 0), ("surplus", "random", "always", 0)):
        assert c.one(t) == c.one(t)


def test_calls_from_afar_are_counted_whether_or_not_they_are_answered():
    for gene in (w.ALWAYS, w.NEVER):
        assert w.run(pair(gene), 1, 1, P)["out"][0, 25] == 1
        assert w.run(pair(gene, 2), 1, 1, P)["out"][0, 25] == 0


def test_partner_dies_under_way_or_while_calling():
    for dies in (0, 1):
        st = pair(w.ALWAYS)
        w.run(st, 1, 1, P)
        st["pf"][dies, 1] = 0.01
        w.run(st, 1, 2, P)
        assert st["n"] == 1 and st["pi"][0, 0] == 1 - dies
        w.run(st, 1, 3, P)
        assert st["pi"][0, 8] == -1 and st["pi"][0, 9] == w.UNKNOWN and st["pi"][0, 10] == 0


def test_the_same_call_is_replayed_granted_and_refused():
    """A logged call from a living population: forced both ways with the same seed it is the same call; log direction: asked first, caller second."""
    p = s.par(c.SETTING, "random", hear=15, short=6.0, spare=8.0)
    st = s.new(5, p)
    w.run(st, 1500, 5, p)
    seed = 0
    while True:
        trial = w.copy(st)
        log = w.run(trial, 1, seed, p, log=1000)["log"]
        hit = [t for t in log if t[3] == 0]
        if len(hit):
            break
        st, seed = trial, seed + 1
    t = hit[0]
    ends = []
    for grant in (1, 0):
        k = w.copy(st)
        o = w.run(k, 1, seed, p, force=(t[1], t[2], grant), watch=(t[1], t[2]), log=1000)
        mine = [x for x in o["log"].tolist() if x[1:3] == [t[1], t[2]]]
        assert len(mine) == 1 and mine[0][0] == t[0] == st["now"] + 1 and mine[0][3] == grant and len(o["log"]) == len(log)
        ids = k["pi"][: k["n"], 0].tolist()
        giver, caller = ids.index(t[1]), ids.index(t[2])
        ends.append((k["pi"][giver, 10], k["pf"][caller, t[4]], k["pi"][giver, 8]))
        assert k["pi"][giver, 8] == t[2] and k["pf"][caller, t[4]] < 6 + 2
    assert ends[0][0] == t[4] + 1 or ends[0][1] == pytest.approx(ends[1][1] + 2)
    assert ends[1][0] == 0


def test_births_of_both_are_counted_for_the_right_one():
    for who, born in ((0, [0, 1]), (1, [1, 0])):
        st = pair(w.NEVER, meat=(8.0, 8.0))
        st["pf"][:2] = 5
        st["pf"][who] = 8
        assert w.run(st, 1, 1, P, watch=(1, 0))["born"].tolist() == born


def test_halfway_judgement_uses_only_the_worlds_that_ran():
    x = [q for q in rows(returned=10) if q["arm"] == "always"]
    assert not c.judge(x, ["always"])["passed"]
    assert c.judge([q for q in rows() if q["arm"] == "always"], ["always"])["passed"]
    assert [t[2] for t in c.tasks()][:400] == ["always"] * 400
