import json

import numpy as np
import pytest

from predpreygrass.evolutionary.continuous_space.rescue_gift_simulation import compete as c
from predpreygrass.evolutionary.continuous_space.rescue_gift_simulation import world as w


def scene(energies, labels):
    """Predators together, no food, no births soon; the first may be about to fall below 5."""
    st = w.new(1, len(energies))
    n = len(energies)
    st["e"][:n], st["x"][:n], st["y"][:n], st["tau"][:n], st["label"][:n] = energies, 10.0 + np.arange(n), 10.0, 100, labels
    return st


def step(st, family=False, shuffled=False, error=0.0, seed=1):
    return c.run(st, 1, seed, family, shuffled, error=error, food=0.0)


def test_same_world_as_world_py_when_all_give():
    a, b = w.new(5), w.new(5)
    o = w.run(a, 30_000, c.WAIT, 9, c.RULE, True)
    b["label"][:] = c.ALWAYS
    p = c.run(b, 30_000, 9, False, False, error=0.0)
    assert o["gifts"] == p["made"] > 0 and a["n"] == b["n"] and np.array_equal(a["e"][: a["n"]], b["e"][: b["n"]])


@pytest.mark.parametrize("giver,receiver,gets", [(0, 0, 1), (0, 4, 0), (1, 0, 0), (2, 4, 1), (2, 0, 1), (3, 4, 0), (0, 1, 1), (0, 5, 0)])
def test_who_gets_a_gift(giver, receiver, gets):
    st = scene([5.005, 20.0], [receiver, giver])
    assert step(st)["made"] == gets
    assert st["e"][0] == pytest.approx(5.005 - w.COST + 4 * gets) and st["e"][1] == pytest.approx(20 - w.COST - 4 * gets)


def test_standing():
    for giver, receiver, after in ((1, 0, 5), (5, 0, 5), (1, 4, 1), (4, 0, 0), (0, 4, 0), (4, 4, 4), (2, 4, 2), (6, 4, 6), (9, 0, 13)):
        st = scene([5.005, 20.0], [receiver, giver])
        step(st)
        assert st["label"][1] == after, (giver, receiver)
    st = scene([5.005, 20.0], [0, 0])  # a failed gift is seen as a refusal
    assert step(st, error=1.0)["made"] == 0 and st["label"][1] == 4


def test_half_giver_gives_half_the_time():
    got = sum(step(scene([5.005, 20.0], [0, 3]), seed=s)["made"] for s in range(1000))
    assert 440 < got < 560


def test_shuffled_standing_is_that_of_a_random_other():
    """The receiver is in bad standing, the two others are in good: always helped. And the reverse: never."""
    assert all(step(scene([5.005, 20.0, 9.0], [4, 0, 0]), shuffled=True, seed=s)["made"] for s in range(50))
    assert not any(step(scene([5.005, 20.0, 9.0], [0, 4, 4]), shuffled=True, seed=s)["made"] for s in range(50))


@pytest.mark.parametrize("family,label", [(False, 9), (True, 13)])
def test_newborn_inherits_type_and_mark_and_perhaps_standing(family, label):
    st = scene([20.0], [13])
    st["tau"][0] = 0
    step(st, family)
    assert st["n"] == 2 and st["label"][1] == label


def test_mutation_gives_the_other_types():
    seen = set()
    for s in range(200):
        st = scene([20.0], [c.HALF])
        st["tau"][0] = 0
        c.run(st, 1, s, False, False, mu=1.0, food=0.0)
        seen.add(int(st["label"][1]))
    assert seen == {0, 1, 2}


def test_watch_stops_when_the_mark_is_gone_or_everybody():
    st = scene([0.005, 9.0], [8, 0])
    assert c.run(st, 100, 1, False, False, watch=True, food=0.0)["steps"] == 1
    st = scene([0.005, 9.0], [0, 8])
    assert c.run(st, 100, 1, False, False, watch=True, food=0.0)["steps"] == 1


def fake(**fixed):
    f = {"neutral": 2, "none": 0, "half": 0, "always": 2, "neutral_shuffled": 2, "none_shuffled": 5, "half_shuffled": 3, "neutral_rare": 2,
         "giver_rare": 5, "from_giving": 0.1, "from_giving_shuffled": 0.7, "from_none": 0.1, "gain": 0.01} | fixed
    out = []
    for s in c.STANDING:
        for a in c.ARMS:
            for b in range(c.POPS):
                k = f[a[0]] + (b % 2 if f[a[0]] else 0)
                out.append({"standing": s, "arm": a[0], "b": b, "r": {"fixed": k, "lost": c.TRIALS - k, "asked": 1, "made": 1, "refused": 0}})
        for a in c.LONG:
            q = f[a[0]]
            out += [{"standing": s, "arm": a[0], "b": b, "r": {"alive": 5, "people": [[1 - q, q, 0, 0]] * c.CHUNKS}} for b in range(c.RUNS)]
        for g, v in (("all_give", 50 * (1 + f["gain"])), ("none_give", 50)):
            out += [{"standing": s, "arm": g, "b": b, "r": {"predators": v + 0.01 * (b % 3)}} for b in range(c.POPS)]
    return out


def test_judge():
    v = c.judge(fake())
    json.dumps(v)
    assert v["outcome"] == v["level1"] == "PASSED"
    for change in ({"none": 2}, {"half": 2}, {"none_shuffled": 2}, {"from_giving": 0.3}, {"from_giving_shuffled": 0.4}, {"gain": 0.0}):
        assert c.judge(fake(**change))["outcome"] == "NOT PASSED", change
    for change in ({"giver_rare": 2}, {"from_none": 0.5}):
        v = c.judge(fake(**change))
        assert v["outcome"] == "PASSED" and v["level1"] == "NOT PASSED"
    x = fake()
    for r in x:
        if r["arm"] == "none":
            r["r"]["lost"] -= 2
    assert c.judge(x)["outcome"] == "INVALID"
    with pytest.raises(ValueError):
        c.judge(fake()[:-1])


def test_giving_must_last_to_the_end():
    half = c.CHUNKS - c.CHUNKS // 2
    good, dip, end = np.full(half, 0.1), np.full(half, 0.1), np.full(half, 0.1)
    dip[2], end[-1] = 0.9, 0.9
    twice = dip.copy()
    twice[4] = 0.9
    assert [c.lasts(x[None, :]) for x in (good, dip, end, twice)] == [1, 1, 0, 0]
    dead = {"alive": 0, "people": [[1, 0, 0, 0]] * c.CHUNKS}
    assert (c.shares([dead]) == 1).all()


def test_undecided_trials_count_at_their_worst():
    rows = lambda k, lost: [{"fixed": k, "lost": lost}] * c.POPS  # noqa: E731
    a, b = c.rate(rows(0, 99), 0), c.rate(rows(1, 99), 1)
    d = c.versus(a, b)
    assert c.rate(rows(2, 97), 0)["valid"] and not c.rate(rows(2, 96), 0)["valid"]
    assert d["valid"] and d["difference"] == pytest.approx(-0.01) and d["high"] == pytest.approx(0) and d["low"] == pytest.approx(-0.01)


def test_tasks_run(monkeypatch):
    for k, v in {"BURNIN": 200, "GAP": 20, "TRIAL_STEPS": 50, "TRIALS": 2, "RUN_STEPS": 400, "GROUP_STEPS": 100}.items():
        monkeypatch.setattr(c, k, v)
    assert len(c.tasks()) == 2 * (9 * 100 + 3 * 40 + 2 * 100)
    for t in {(k, f, a): (k, f, a, 0) for k, f, a, _ in c.tasks()}.values():
        json.dumps(c.one(t))
