import pytest

from predpreygrass.evolutionary.discrete_space.specialist_exchange import screen as s
from predpreygrass.evolutionary.discrete_space.specialist_exchange import wait as v
from predpreygrass.evolutionary.discrete_space.specialist_exchange import world as w


@pytest.mark.parametrize("rest", [0, 1, 7, 200])
def test_parent_waits_and_child_does_not(rest):
    p = w.Par(kinds=True, arrive=0.0, fruits=0, grasses=0, rest=rest)
    st = w.new(0, p, n=1, q=0)
    when = []
    for k in range(20):
        st["pf"][0] = 10.0  # the parent is always rich enough
        st["pf"][1 : st["n"]] = 3.0  # children live and never breed
        before = st["next_id"]
        w.run(st, 1, k, p)
        if st["next_id"] > before:
            when.append(k)
            assert st["pi"][0, 13] == st["now"] + rest and st["pi"][st["n"] - 1, 13] == 0
    assert when == list(range(0, 20, max(rest, 1)))


def test_child_can_breed_at_once():
    p = w.Par(kinds=True, arrive=0.0, fruits=0, grasses=0, rest=1000)
    st = w.new(0, p, n=1, q=0)
    for k in range(3):
        st["pf"][: st["n"]] = 10.0
        w.run(st, 1, k, p)
    assert st["n"] == 4  # each breeds exactly once


def rows(b=40.0, c=10.0, ret=50, pairs=400, none=10.0):
    out = []
    for kind, world, rests in v.STEPS[1:]:
        for _, rest, f, a, i in v.tasks(kind, world, rests):
            r = {"b": (b if rest == "wait" else none) + i % 3, "c": c + i % 2, "pairs": pairs, "returned": ret, "turns": 100, "asked": 100, "deaths": 10, "kin": 1,
                 "n": 800, "caught": 1, "picked": 1, "births": 1, "own": 300, "unfinished": 0}
            out.append({"kind": kind, "rest": rest, "place": f, "world": a, "b": i, "r": r})
    return out


def test_verdicts():
    o = v.judge_gifts(rows(), s.WORLDS)
    assert o["passed"] and o["better_than_none"] and len(o["cells"]) == 6
    assert not v.judge_gifts(rows(ret=10), s.WORLDS)["passed"]
    assert not v.judge_gifts(rows(c=-5.0), s.WORLDS)["passed"]
    assert not v.judge_gifts(rows(pairs=399), s.WORLDS)["passed"]
    assert not v.judge_gifts(rows(none=40.0), s.WORLDS)["better_than_none"]
    x = [y for y in rows() if y["world"] == "always"]
    assert v.judge_gifts(x, ["always"])["passed"]
    for y in x:
        if y["rest"] == "none":
            y["r"]["pairs"] = 399
    o = v.judge_gifts(x, ["always"])
    assert o["passed"] and not o["better_than_none"]  # the comparison does not decide the pass
    with pytest.raises(ValueError):
        v.judge_gifts(x[1:], ["always"])


def test_tasks_seeds_and_settings(monkeypatch):
    t = [x for a in v.STEPS for x in v.tasks(*a)]
    assert len(t) == len(set(t)) == 80 + 600 + 400
    seen = []
    for name in ("lasts", "gifts"):
        monkeypatch.setattr(s, name, lambda a, b, c, r, **k: seen.append((r.integers(2**60), k["rest"], k.get("follow"))))
    for x in t:
        v.one(x)
    assert len({a for a, *_ in seen}) == len(t)
    assert {k[1:] for k in seen} == {(200, None), (0, None), (200, 8000), (0, 8000)}
