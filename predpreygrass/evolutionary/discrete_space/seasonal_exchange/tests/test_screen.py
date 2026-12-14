import numpy as np
import pytest

from predpreygrass.evolutionary.discrete_space.seasonal_exchange import screen as s


def rows(main=40.0, equal=10.0, steady=10.0, c=10.0, ret=50, pairs=400, worlds=s.WORLDS):
    b = {"main": main, "equal": equal, "steady": steady}
    out = []
    for step in s.STEPS[1:]:
        for kind, g, f, a, i in s.tasks(*step):
            if a in worlds:
                r = {"b": b[g] + i % 3, "c": c + i % 2, "pairs": pairs, "weight": 400.0, "returned": ret, "turns": 100, "asked": 100, "deaths": 10, "kin": 1, "n": 800, "caught": 1,
                     "picked": 1, "own": 300, "fruit": 200, "unfinished": 0, "lean_weight": 100.0, "lean_b": 20.0, "lean_c": 5.0}
                out.append({"kind": kind, "group": g, "place": f, "world": a, "b": i, "r": r})
    return out


def test_verdicts():
    v = s.judge_gifts(rows(), s.WORLDS)
    assert v["passed"] and v["main_better_than"] == {"equal": True, "steady": True} and len(v["cells"]) == 8
    assert v["cells"]["main/near/always"]["lean_B"] == pytest.approx(0.2)
    assert s.judge_gifts(rows(equal=40.0), s.WORLDS)["main_better_than"] == {"equal": False, "steady": True}
    assert s.judge_gifts(rows(steady=40.0), s.WORLDS)["main_better_than"] == {"equal": True, "steady": False}
    for k in ({"ret": 10}, {"c": -5.0}, {"pairs": 399}):
        assert not s.judge_gifts(rows(**k), s.WORLDS)["passed"]
    x = rows(worlds=("always",))
    assert s.judge_gifts(x, ["always"])["passed"]
    for y in x:
        if y["group"] == "equal":
            y["r"]["pairs"] = 399
    v = s.judge_gifts(x, ["always"])
    assert v["passed"] and v["main_better_than"] == {"equal": False, "steady": True}
    with pytest.raises(ValueError):
        s.judge_gifts(x[1:], ["always"])


def test_lasts():
    r = {"min": 60, "mean": 800, "own_spare": 0.2, "other_spare": 0.1}
    x = [{"kind": k, "group": g, "place": f, "world": a, "b": b, "r": dict(r)} for k, g, f, a, b in s.tasks(*s.STEPS[0])]
    assert s.judge_lasts(x)["passed"]
    x[3]["r"]["min"] = 49
    assert not s.judge_lasts(x)["passed"]


def test_groups_differ_in_one_thing():
    m, e, t = (s.par(g, "near")._asdict() for g in ("main", "equal", "steady"))
    assert {k for k in m if m[k] != e[k]} == {"gap"} and {k for k in m if m[k] != t[k]} == {"year", "swing"}
    assert m["rest"] == 100 and m["fruit_cap"] == 36 and m["ahead"] and m["year"] == 800


def test_tasks_and_seeds(monkeypatch):
    t = [x for a in s.STEPS for x in s.tasks(*a)]
    assert len(t) == len(set(t)) == 120 + 800 + 400
    seen = []
    for k in s.KINDS:
        monkeypatch.setattr(s, k, lambda a, b, c, r: seen.append(r.integers(2**60)))
    for x in t:
        s.one(x)
    assert len(set(seen)) == len(t)


def test_gifts_runs_and_repeats(monkeypatch):
    for k, v in (("BURNIN", 500), ("LOG_STEPS", 1500), ("GIFTS", 3), ("FOLLOW", 200)):
        monkeypatch.setattr(s, k, v)
    a, b = (s.gifts("main", "near", "always", np.random.default_rng(1)) for _ in range(2))
    assert a == b and a["pairs"] == 3 and a["asked"] > 0 and a["lean_weight"] <= a["fruit"] <= a["weight"] >= 3


def test_gifts_weigh_by_requests_in_their_step(monkeypatch):
    """Two steps, with 1 and 3 requests; the first gift is worth 1 birth, the second 0."""
    monkeypatch.setattr(s, "GIFTS", 2)
    logs, calls = [1, 3], []

    def run(st, steps, seed, p, force=None, watch=None, log=0, **k):
        o = {"out": np.ones((1, 28)), "log": np.zeros((0, 6), int), "steps": 1}
        if log == s.LOG_ROOM:
            o["log"] = np.array([[1, 0, 1, 1, 1, 0]])
        elif log:
            o["log"] = np.tile([1, 0, 1, 1, 1, 0], (logs[len(calls) // 2], 1))
        if force:
            calls.append(force[2])
            o["born"] = np.array([0.0, float(force[2] == 1 and len(calls) <= 2)])
        return o

    monkeypatch.setattr(s.w, "run", run)
    a = s.gifts("main", "near", "always", np.random.default_rng(0))
    assert a["pairs"] == 2 and a["weight"] == 4 and a["b"] == 1 and a["c"] == 0 and a["fruit"] == 4
