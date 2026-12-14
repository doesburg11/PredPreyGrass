import numpy as np
import pytest

from predpreygrass.evolutionary.discrete_space.specialist_exchange import screen as s


def rows(worlds=s.WORLDS, b=40.0, c=10.0, ret=50, pairs=400):
    out = []
    for a in worlds:
        for k in s.GAPS:
            for f in s.PLACES:
                for i in range(s.POPS):
                    x = b if k == "specialists" else 10.0
                    r = {"b": x + i % 3, "c": c + i % 2, "pairs": pairs, "returned": ret, "turns": 100, "asked": 100, "deaths": 10, "kin": 1, "n": 800,
                         "caught": 1, "picked": 1, "births": 1, "own": 300, "unfinished": 0}
                    out.append({"kind": "gifts", "skills": k, "place": f, "world": a, "b": i, "r": r})
    return out


def test_verdicts():
    v = s.judge_gifts(rows())
    assert v["passed"] and v["better_than_equal"]
    assert v["cells"]["specialists/near/always"]["B"] == pytest.approx(40.99 / 400)
    assert not s.judge_gifts(rows(ret=10))["passed"]  # not returned often enough
    assert not s.judge_gifts(rows(c=-5.0))["passed"]  # not costly
    assert not s.judge_gifts(rows(pairs=399))["passed"]
    assert s.judge_gifts(rows(("always",)), ("always",))["passed"]
    assert not s.judge_gifts(rows(b=10.0))["better_than_equal"]


def test_equal_arm_does_not_decide_the_pass_and_all_rows_are_needed():
    x = rows()
    for y in x:
        if y["skills"] == "equal":
            y["r"]["c"] = -5.0
    assert s.judge_gifts(x)["passed"]
    x = rows()
    assert s.judge_gifts(x)["better_than_equal"]
    for y in x:
        if y["skills"] == "equal":
            y["r"]["pairs"] = 399
    assert s.judge_gifts(x)["passed"] and not s.judge_gifts(x)["better_than_equal"]
    with pytest.raises(ValueError):
        s.judge_gifts(x[1:])


def test_lasts():
    r = {"min": 60, "mean": 800, "no_meat": 1, "no_fruit": 1, "own_spare": 0.2, "other_spare": 0.1}
    x = [{"kind": "lasts", "skills": k, "place": f, "world": "never", "b": b, "r": dict(r)} for k in s.GAPS for f in s.PLACES for b in range(s.LAST_RUNS)]
    assert s.judge_lasts(x)["passed"]
    x[3]["r"]["min"] = 49
    assert not s.judge_lasts(x)["passed"]


def test_tasks_and_seeds(monkeypatch):
    t = [x for k, a in (("lasts", "never"), ("gifts", "always"), ("gifts", "never")) for x in s.tasks(k, a)]
    assert len(t) == len(set(t)) == 80 + 800
    seen = []
    monkeypatch.setattr(s, "lasts", lambda a, b, c, r: seen.append(r.integers(2**60)))
    monkeypatch.setattr(s, "gifts", lambda a, b, c, r: seen.append(r.integers(2**60)))
    for x in t:
        s.one(x)
    assert len(set(seen)) == len(t)


def test_gifts_runs_and_repeats(monkeypatch):
    for k, v in (("BURNIN", 500), ("LOG_STEPS", 1500), ("GIFTS", 3), ("FOLLOW", 200)):
        monkeypatch.setattr(s, k, v)
    a, b = (s.gifts("specialists", "near", "always", np.random.default_rng(1)) for _ in range(2))
    assert a == b and a["pairs"] == 3 and a["asked"] > 0 and a["own"] <= 3
