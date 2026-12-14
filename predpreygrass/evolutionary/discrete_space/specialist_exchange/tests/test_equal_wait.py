import json

import pytest

from predpreygrass.evolutionary.discrete_space.specialist_exchange import equal_wait as e
from predpreygrass.evolutionary.discrete_space.specialist_exchange import screen as s


def rows(b, c=10.0, pairs=400, **k):
    r = {"c": c, "pairs": pairs, "returned": 50, "turns": 100, "asked": 100, "deaths": 10, "n": 800, "unfinished": 0}
    return [{"kind": "gifts", "place": f, "b": i, "r": {**r, "b": b + i % 3}, **k} for f in s.PLACES for i in range(e.POPS)]


def test_judge():
    assert e.judge(rows(10.0), rows(40.0))["specialists_better"]
    assert not e.judge(rows(40.0), rows(40.0))["specialists_better"]
    assert not e.judge(rows(40.0), rows(10.0))["specialists_better"]
    assert not e.judge(rows(10.0, pairs=399), rows(40.0))["specialists_better"]
    assert not e.judge(rows(10.0), rows(40.0, pairs=399))["specialists_better"]
    with pytest.raises(ValueError):
        e.judge(rows(10.0)[1:], rows(40.0))


def test_only_the_right_specialists_are_read(tmp_path):
    good = rows(40.0, rest="wait", world="always")
    other = rows(1.0, rest="none", world="always")[:200] + rows(2.0, rest="wait", world="never") + [{"kind": "lasts", "rest": "wait", "world": "never"}]
    p = tmp_path / "rows.jsonl"
    p.write_text("\n".join(json.dumps(x) for x in other + good[::-1]) + "\n")
    assert e.specialists(p) == good
    p.write_text("\n".join(json.dumps(x) for x in other + good[1:]) + "\n")
    with pytest.raises(ValueError):
        e.specialists(p)


def test_tasks_seeds_and_settings(monkeypatch):
    seen = []
    for name in s.KINDS:
        monkeypatch.setattr(s, name, lambda a, b, c, r, **k: seen.append((r.integers(2**60), a, c, k["rest"], k.get("follow"))))
    t = [x for k in s.KINDS for x in e.tasks(k)]
    for x in t:
        e.one(x)
    assert len(t) == 440 == len({a for a, *_ in seen})
    assert {k[1:] for k in seen} == {("equal", "never", 200, None), ("equal", "always", 200, 8000)}
