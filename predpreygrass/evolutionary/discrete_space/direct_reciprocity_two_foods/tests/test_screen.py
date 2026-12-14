import numpy as np
import pytest

from predpreygrass.evolutionary.discrete_space.direct_reciprocity_two_foods import screen as s
from predpreygrass.evolutionary.discrete_space.direct_reciprocity_two_foods import world as w

G = s.GRID[0]


def rows1(bad=None, meat=None):
    return [{"setting": list(g), "place": f, "arm": None, "b": b,
             "r": {"min": 10 if (g, f, b) == bad else 100, "mean": 200, "prey": 1, "no_meat": (meat or {}).get(g, 30), "no_fruit": 70, "swap": 0.3}}
            for g in s.GRID for f in s.PLACES for b in range(s.S1_RUNS)]


def test_stage1_picks_the_most_even_lasting_setting():
    g, h = s.GRID[3], s.GRID[5]
    assert s.judge1(rows1(meat={g: 60, h: 50}))["setting"] == list(g)
    assert s.judge1(rows1(bad=(g, "near", 0), meat={g: 60, h: 50}))["setting"] == list(h)
    assert not s.judge1(rows1(meat={g: 5 for g in s.GRID}))["passed"]
    with pytest.raises(ValueError):
        s.judge1(rows1()[1:])


def rows2(b=0.6, c=0.1, returned=50, pairs=400):
    r = np.random.default_rng(0)
    return [{"place": f, "arm": a, "b": k, "r": {"pairs": pairs, "b": 400 * b + r.normal(0, 5), "c": 400 * c + r.normal(0, 5), "turns": 100, "returned": returned,
             "asked": 100.0, "deaths": 50.0, "kin": 1, "meat": 200, "unfinished": 0, "n": 200.0}} for f in s.PLACES for a in ("never", "always") for k in range(s.S2_POPS)]


@pytest.mark.parametrize("k,ok", [({}, True), ({"b": 0.25}, False), ({"c": 0.0}, False), ({"returned": 10}, False), ({"pairs": 399}, False)])
def test_stage2_bars(k, ok):
    assert s.judge2(rows2(**k))["passed"] == ok


def test_returns():
    log = np.array([[1, 7, 8, 1, 0, 0], [2, 8, 7, 1, 0, 0], [3, 7, 8, 0, 0, 0]])
    assert s.returns(log, 10_000) == {"turns": 3, "returned": 2}


def rows3(**change):
    r = np.random.default_rng(0)
    ch = {"never": -0.05, "half": -0.04, "taker": -0.05, "hoarder": -0.03, "never_control": 0.05, "recip_rare": 0.04} | change
    share = {"from_giving": 0.8, "from_giving_control": 0.2, "from_never": 0.8, "from_never_control": 0.2, "from_giving_taste": 0.8} | change
    out = []
    for f in s.PLACES:
        for a in s.INVASIONS:
            out += [{"kind": "invade", "place": f, "arm": a[0], "b": b, "r": {"alive": 200, "change": ch.get(a[0], 0) + r.normal(0, 0.05)}} for b in range(s.INV_POPS)]
        for a in s.LONG:
            out += [{"kind": "evolve", "place": f, "arm": a[0], "b": b, "r": {"alive": 200, "asked": [100.0] * s.CHUNKS, "made": [100 * share[a[0]]] * s.CHUNKS,
                     "traits": [[0.5] * 5] * s.CHUNKS, "bias": [], "bias_pairs": []}} for b in range(s.RUNS)]
        for a, n in (("give", 210), ("never", 200)):
            out += [{"kind": "group", "place": f, "arm": a, "b": b, "r": {"alive": 200, "n": n + r.normal(0, 5), "life": 1}} for b in range(s.GROUP_POPS)]
    return out


def test_stage3_verdicts():
    v = s.judge3(rows3())
    assert v["passed"] and v["spread"]
    v = s.judge3(rows3(recip_rare=-0.02))
    assert v["passed"] and not v["spread"]
    for k in ({"half": 0.02}, {"never_control": -0.02}, {"from_giving": 0.5}, {"from_giving_control": 0.7}):
        assert not s.judge3(rows3(**k))["passed"]


def test_stage3_needs_populations_that_last():
    for kind, arm, allowed in (("invade", "taker", 4), ("group", "give", 1)):
        rows = rows3()
        dead = [x for x in rows if x["kind"] == kind and x["arm"] == arm and x["place"] == "near"]
        for x in dead[:allowed]:
            x["r"]["alive"] = 0
        assert s.judge3(rows)["passed"]
        dead[allowed]["r"]["alive"] = 0
        assert not s.judge3(rows)["passed"]


def test_lasting_needs_the_last_chunk_and_living_predators():
    x = {"alive": 5, "asked": [10] * s.CHUNKS, "made": [9] * s.CHUNKS}
    assert s.lasting([x]) == 1
    assert s.lasting([{**x, "made": [9] * (s.CHUNKS - 1) + [1]}]) == 0
    assert s.lasting([{**x, "alive": 0}]) == 0 and np.isnan(s.given({**x, "alive": 0}))


def test_tasks_run_and_repeat(monkeypatch):
    for k, v in {"S1_STEPS": 1000, "BURNIN": 600, "LOG_STEPS": 600, "LOG_TAIL": 100, "GIFTS": 2, "FOLLOW": 200, "INV_STEPS": 200, "RUN_STEPS": 400, "GROUP_STEPS": 200}.items():
        monkeypatch.setattr(s, k, v)
    for t in (("viable", G, "near", None, 0), ("gifts", G, "near", "never", 0), ("gifts", G, "random", "always", 0), ("invade", G, "near", "never", 0),
              ("evolve", G, "random", "from_giving_taste", 0), ("group", G, "near", "give", 0)):
        a = s.one(t)
        assert a == s.one(t)
    assert len(s.tasks(1)) == len(s.GRID) * 2 * s.S1_RUNS and len(set(s.tasks(3, G))) == len(s.tasks(3, G))


def test_the_grid_is_four_times_as_large_at_the_same_density():
    p = s.par(G, "near")
    st = s.new(0, p)
    old = w.Par(alert=G[0], arrive=G[1], fruits=G[2])
    first = w.new(0, old)
    assert s.AREA == 4 and st["grass"].shape == (200, 200) and p.arrive == 4 * old.arrive
    assert st["n"] == 4 * first["n"] and st["q"] == 4 * first["q"]
    for k in ("grass", "fruit"):
        assert (st[k] >= 0).sum() == 4 * (first[k] >= 0).sum()
    assert len(st["pi"]) == 4 * len(first["pi"]) and len(st["prey"]) == 4 * len(first["prey"])
    assert {k: v for k, v in p._asdict().items() if k not in ("arrive", "fruits", "grasses", "size")} == \
        {k: v for k, v in old._asdict().items() if k not in ("arrive", "fruits", "grasses", "size")}


def test_animals_use_and_cross_the_whole_larger_grid():
    p = s.par(G, "random")
    st = s.new(1, p)
    w.run(st, 300, 1, p)
    pos = st["pi"][: st["n"], 2:4]
    prey = st["prey"][: st["q"]]
    assert pos.min() >= 0 and prey.min() >= 0 and 150 < pos.max() < 200 and 150 < prey.max() < 200
    assert w._near(1, 198, 200) == 3 and w._step_to(1, 198, 200) == 0 and w._step_to(199, 2, 200) == 0
    assert w._near(1, 98, 100) == 3 and w._step_to(1, 98, 100) == 0


BIG = w.Par(arrive=0.0, fruits=0, grasses=0, error=0.0, size=200)


def test_gifts_and_births_cross_the_edge_of_the_larger_grid():
    st = w.new(0, BIG, w.ALWAYS, n=2, q=0)
    st["pi"][:2, 2:4] = [[199, 50], [0, 50]]
    st["pi"][:2, 8] = 1, 0
    st["pf"][:2] = [[1, 5], [8, 5]]
    assert w.run(st, 1, 1, BIG)["out"][0, 2] == 1
    seen = set()
    for seed in range(40):
        st = w.new(0, BIG, n=1, q=0)
        st["pi"][0, 2:4] = 199
        st["pf"][0] = 7
        w.run(st, 1, seed, BIG)
        a, b = st["pi"][:2, 2:4]
        assert st["n"] == 2 and max(w._near(a[0], b[0], 200), w._near(a[1], b[1], 200)) == 1
        seen.add(int(b[0]))
    assert 0 in seen and 199 in seen


def test_predators_and_prey_move_across_the_edge_of_the_larger_grid():
    st = w.new(0, BIG, n=1, q=0)
    st["pi"][0, 2:4] = 199, 50
    st["pf"][0] = 5
    st["fruit"][1, 50] = 0
    w.run(st, 1, 1, BIG)
    assert st["pi"][0, 2:4].tolist() == [0, 50]
    w.run(st, 1, 1, BIG)
    assert st["pi"][0, 2:4].tolist() == [1, 50] and st["fruit"][1, 50] > 0
    p = BIG._replace(alert=1.0)
    st = w.new(0, p, n=1, q=1)
    st["pi"][0, 2:4], st["pf"][0], st["prey"][0] = (198, 50), (11, 5), (199, 50)  # too full to hunt
    w.run(st, 1, 1, p)
    assert st["prey"][0, 0] == 0


def test_a_full_request_log_stops_the_screen(monkeypatch):
    for k, v in {"BURNIN": 600, "LOG_STEPS": 600, "GIFTS": 1, "LOG_ROOM": 3}.items():
        monkeypatch.setattr(s, k, v)
    with pytest.raises(RuntimeError, match="log full"):
        s.one(("gifts", G, "near", "always", 0))
