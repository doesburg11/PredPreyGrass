import numpy as np
import pytest

from predpreygrass.evolutionary.discrete_space.seasonal_exchange import world as w
from predpreygrass.evolutionary.discrete_space.specialist_exchange import world as old


@pytest.mark.parametrize("k", [{}, {"kinds": True, "gap": 0.475, "rest": 200, "local": False}])
def test_without_seasons_it_is_the_old_world(k):
    a, b = old.new(3, old.Par(**k), old.RECIP), w.new(3, w.Par(**k), w.RECIP)
    x, y = old.run(a, 1500, 4, old.Par(**k), log=50_000), w.run(b, 1500, 4, w.Par(**k), log=50_000)
    assert a["n"] > 0 and np.array_equal(x["log"], y["log"]) and np.array_equal(x["out"], y["out"])
    assert all(np.array_equal(a[q], b[q]) for q in ("pi", "pf", "grass", "fruit", "prey"))


@pytest.mark.parametrize("opposite", [True, False])
def test_seasons_shift_growth_and_keep_the_yearly_mean(opposite):
    """No predators: ripening steps and arriving prey in the two halves of the year."""
    p = w.Par(year=800, swing=0.5, opposite=opposite, arrive=0.0, fruits=2000, grasses=0, prey_cost=0.0)
    st = w.new(0, p, n=1, q=1)
    st["fruit"][st["fruit"] >= 0] = 5_000
    had = []
    for k in range(4):
        before = st["fruit"][st["fruit"] > 0].mean()
        for _ in range(400):
            st["pf"][0] = 5.0
            w.run(st, 1, np.random.default_rng([k, st["now"]]).integers(2**31), p)
        had.append(before - st["fruit"][st["fruit"] > 0].mean())
    up, down = 400 * (1 + 0.5 * 2 / np.pi), 400 * (1 - 0.5 * 2 / np.pi)
    assert np.allclose(had, [up, down, up, down], rtol=0.02) and np.isclose(sum(had), 1600, rtol=0.01)
    q = p._replace(arrive=2.0, fruits=0)
    come = []
    for half in (0, 400):
        st = w.new(0, q, n=0, q=0)
        st["now"], k = half, 0
        for i in range(400):
            n = st["q"]
            w.run(st, 1, i + half, q)
            k += st["q"] - n
        come.append(k)
    assert (come[0] < come[1]) == opposite and abs(sum(come) - 1600) < 120


def test_grass_follows_the_meat_season():
    for half, sign in ((0, -1), (400, 1)):
        p = w.Par(year=800, swing=0.5, arrive=0.0, fruits=0, grasses=100, grass_cap=1e9)
        st = w.new(0, p, n=1, q=0)
        st["now"], st["grass"][st["grass"] >= 0] = half, 0.0
        for k in range(400):
            st["pf"][0] = 5.0
            w.run(st, 1, k, p)
        g = st["grass"][st["grass"] >= 0].mean() / p.grass_grow
        assert np.isclose(g, 400 * (1 + sign * 0.5 * 2 / np.pi), rtol=0.02)


@pytest.mark.parametrize("cap", [12.0, 36.0])
def test_fruit_store(cap):
    p = w.Par(arrive=0.0, fruits=0, grasses=0, fruit_cap=cap, cap=12.0)
    for have, picked in ((cap - 3, 1), (cap - 2, 0)):
        st = w.new(0, p, n=1, q=0)
        st["pf"][0] = 5.0, have
        st["fruit"][tuple(st["pi"][0, 2:4])] = 0
        assert w.run(st, 1, 0, p)["out"][0, 17] == picked


@pytest.mark.parametrize("meat, ahead, to_fruit", [(6.0, True, True), (4.0, True, False), (6.0, False, False)])
def test_gathering_ahead(meat, ahead, to_fruit):
    """Prey on one side, ripe fruit on the other, more fruit than meat in store."""
    p = w.Par(arrive=0.0, fruits=0, grasses=0, fruit_cap=36.0, ahead=ahead, alert=0.0, success=0.0)
    st = w.new(0, p, n=1, q=1)
    x, y = 50, 50
    st["pi"][0, 2:4], st["pf"][0] = (x, y), (meat, 20.0)
    st["prey"][0] = x + 3, y
    st["fruit"][x - 3, y] = 0
    # prey without grass wanders one step, still in sight or just out of it: use the direction of the predator only when prey is seen
    st["grass"][x + 3, y] = 1.0
    w.run(st, 1, 0, p)
    assert (st["pi"][0, 2] < x) == to_fruit
