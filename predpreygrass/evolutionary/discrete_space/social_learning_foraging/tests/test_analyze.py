import numpy as np
import pytest
from predpreygrass.evolutionary.discrete_space.social_learning_foraging import analyze as A

N, SNAPS = 150, 3001


def track(food_at, kills, carn):
    """food_at(k) -> positions; carn: list of (id, row, col, searching), the same in every snapshot."""
    foods = [np.column_stack([x, np.ones(len(x))]) for x in map(food_at, range(SNAPS))]
    wall = np.zeros((N, N), bool)
    wall[[0, -1]] = wall[:, [0, -1]] = True
    c = np.array(carn, np.int64).reshape(-1, 4)
    return dict(wall=wall, kills=np.array(kills, np.int64).reshape(-1, 4), ages=np.array([[10, 100, 1]]),
                food=np.concatenate(foods), food_n=np.array([len(x) for x in foods]),
                carn=np.concatenate([c] * SNAPS), carn_n=np.array([len(c)] * SNAPS))


def spread(rng, n=900):
    return rng.integers(1, N - 1, (n, 2))


def test_window_sum_matches_slow_count():
    x = np.random.default_rng(0).integers(0, 3, (20, 30)).astype(float)
    got = A.window_sum(x)
    for r, c in ((0, 0), (10, 15), (19, 29), (3, 28)):
        assert got[r, c] == x[max(r - 6, 0):r + 7, max(c - 6, 0):c + 7].sum()


def test_ring_is_at_the_distance_and_open():
    o = np.ones((N, N), bool)
    o[75, 85] = False
    cells = A.ring(75, 75, 10, o)
    assert len(cells) == 39 and (np.abs(cells - 75).sum(1) == 10).all()


def test_even_food_makes_no_site_special():
    rng = np.random.default_rng(1)
    kills = [(s, i % 2, *rng.integers(20, 130, 2)) for i, s in enumerate(range(10, 2900, 5))]
    w = A.analyse(track(lambda k: spread(rng), kills, [(0, 60, 60, 1), (1, 90, 90, 1)]))
    assert w["news"] == pytest.approx(1, abs=0.06) and w["own"] == pytest.approx(1, abs=0.15)
    assert all(v == pytest.approx(1, abs=0.06) for v in w["decay"].values())


def patchy(life):
    """A patch of 60 extra food items that moves every `life` steps; kills happen in the patch of the moment."""
    rng = np.random.default_rng(2)
    spot = rng.integers(20, 130, (3000 // life + 2, 2))
    kills = [(s, 1, *spot[s // life]) for s in range(10, 2900, 10)]
    return A.analyse(track(lambda k: np.concatenate([spread(rng), spot[k // life] + rng.integers(-5, 6, (60, 2))]),
                           kills, [(0, 75, 75, 1), (2, 40, 110, 1), (3, 110, 40, 1), (4, 40, 40, 1)]))


def test_lasting_patch_is_worth_the_walk_and_a_brief_one_is_not():
    lasting, brief = patchy(1000), patchy(10)
    assert lasting["news"] > 3 and brief["news"] < 1.4
    assert lasting["decay"][5] > 3 and lasting["decay"][800] < lasting["decay"][50]
    assert brief["decay"][50] == pytest.approx(1, abs=0.35)


def test_searcher_uses_others_fresh_kills_only():
    rng = np.random.default_rng(3)
    w = A.analyse(track(lambda k: spread(rng), [(100, 0, 75, 95)], [(0, 75, 75, 1)]))
    assert w["trips_news"] == 0 and w["trips_own"] > 0  # its own kill is no news to it
    w = A.analyse(track(lambda k: spread(rng), [(100, 1, 75, 95)], [(0, 75, 75, 1)]))
    assert w["trips_news"] == 1 and w["trips_own"] == 0  # fresh at step 100, 50 steps old and gone at 150


def test_arrival_is_read_at_the_exact_step():
    """Asked at steps 50, 100, ... with a site 7 away: only food present at step 57, 107, ... may count."""
    kills = [(s, 1, 75, 82) for s in range(49, 2900, 50)]

    def worth(phase):
        food = lambda k: np.array([[75, 82]] * 50 if k % 50 == phase else [[20, 20]])
        return A.analyse(track(food, kills, [(0, 75, 75, 1)]))["news"]

    assert worth(7) > 1.5 and worth(8) is None and worth(6) is None  # else no food anywhere on the ring either


def worlds(news, edge, n=20):
    return [dict(news=news + x, edge=edge + x) for x in np.linspace(-0.01, 0.01, n)]


def test_verdicts():
    assert A.judge(worlds(1.5, 1.2))["verdict"] == "GO"
    assert A.judge(worlds(1.5, 1.05))["verdict"] == "FRESH, NOT SHOWN BETTER THAN OWN"
    assert A.judge(worlds(1.2, 1.5))["verdict"] == "STOP"
    assert A.judge(worlds(1.5, 1.2, 15))["verdict"] == "INVALID"
    no_edge = worlds(1.5, 1.2, 24)
    for w in no_edge[:9]:
        w["edge"] = None
    assert A.judge(no_edge)["verdict"] == "INVALID"
    zero = [dict(news=0.0, edge=1.2)] * 10 + worlds(1.5, 1.2, 10)
    assert A.judge(zero)["worlds_news"] == 20 and A.judge(zero)["verdict"] == "STOP"  # zero worth counts


def test_edge_compares_destinations_for_the_same_predator():
    # four times as much food at the other's site as at the own one
    food = np.array([[75, 100]] * 40 + [[75, 50]] * 10)
    kills = [x for s in range(10, 2900, 50) for x in ((s, 0, 75, 50), (s, 1, 75, 100))]
    w = A.analyse(track(lambda k: food, sorted(kills), [(0, 75, 75, 1)]))
    assert w["trips_both"] >= 20 and w["edge"] == pytest.approx(4)
    none = A.analyse(track(lambda k: food[:40], sorted(kills), [(0, 75, 75, 1)]))
    assert none["edge"] == A.MAX_EDGE


def test_lasted():
    assert A.lasted(dict(left=[3000, 1, 1]))
    assert not any(A.lasted(dict(left=x)) for x in ([2999, 1, 1], [3000, 0, 1], [3000, 1, 0]))
