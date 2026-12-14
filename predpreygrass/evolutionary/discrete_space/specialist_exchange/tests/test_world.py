import numpy as np
import pytest

from predpreygrass.evolutionary.discrete_space.direct_reciprocity_two_foods import world as old
from predpreygrass.evolutionary.discrete_space.specialist_exchange import world as w


@pytest.mark.parametrize("k", [{}, {"hear": 15, "local": False}, {"mu": 0.02, "shuffled": True}])
def test_without_kinds_it_is_the_old_world(k):
    a, b = old.new(3, old.Par(**k), old.RECIP), w.new(3, w.Par(**k), w.RECIP)
    x, y = old.run(a, 1500, 4, old.Par(**k), log=50_000), w.run(b, 1500, 4, w.Par(**k), log=50_000)
    assert a["n"] == b["n"] > 0 and np.array_equal(x["log"], y["log"]) and np.array_equal(x["out"], y["out"][:, :26])
    assert np.array_equal(a["pi"], b["pi"][:, :12]) and np.array_equal(a["pf"], b["pf"])


def test_gap_zero_kinds_alike_and_half_each():
    p = w.Par(kinds=True, gap=0.0)
    st = w.new(1, p)
    assert st["pi"][: st["n"], 12].sum() == 75
    w.run(st, 3000, 1, p)
    assert 0.35 < st["pi"][: st["n"], 12].mean() < 0.65


def test_partners_are_one_of_each():
    p = w.Par(kinds=True, gap=0.4)
    st = w.new(1, p)
    seen = 0
    for k in range(20):
        w.run(st, 50, k, p)
        pi = st["pi"][: st["n"]]
        kind = dict(zip(pi[:, 0].tolist(), pi[:, 12].tolist()))
        back = dict(zip(pi[:, 0].tolist(), pi[:, 8].tolist()))
        for i, j in back.items():
            if j in kind:  # a partner that died in this step is dropped in the next
                assert kind[i] != kind[j] and back[j] == i
                seen += 1
    assert seen > 100


@pytest.mark.parametrize("gap", [0.0, 0.4])
@pytest.mark.parametrize("kind", [0, 1])
def test_chances(gap, kind):
    """One predator on ripe fruit next to nothing else, and one on a cell with prey: share of attempts that succeed."""
    p = w.Par(kinds=True, gap=gap, arrive=0.0, fruits=0, grasses=0, alert=0.0)
    meat = fruit = 0
    for s in range(1500):
        st = w.new(s, p, n=1, q=1)
        st["pi"][0, 12] = kind
        st["pf"][0] = 3.0, 5.0
        st["prey"][0] = st["pi"][0, 2:4]
        meat += w.run(st, 1, s, p)["out"][0, 16]
        st = w.new(s, p, n=1, q=0)
        st["pi"][0, 12] = kind
        st["pf"][0] = 5.0, 3.0
        st["fruit"][tuple(st["pi"][0, 2:4])] = 0
        fruit += w.run(st, 1, s, p)["out"][0, 17]
        assert (st["fruit"][tuple(st["pi"][0, 2:4])] == 0) == (st["pf"][0, 1] < 4)  # a failed attempt leaves the fruit
    own = 0.5 + gap * (1 - 2 * kind)
    assert abs(meat / 1500 - own) < 0.05 and abs(fruit / 1500 - (1 - own)) < 0.05


def test_spare_counts():
    p = w.Par(kinds=True, arrive=0.0, fruits=0, grasses=0)
    st = w.new(0, p, n=2, q=0)
    st["pi"][:2, 12] = 0, 1
    st["pf"][:2] = (8, 2), (8, 2)  # meat spare: own food of the hunter, not of the gatherer
    o = w.run(st, 1, 0, p)["out"][0]
    assert o[26] == 1 and o[27] == 1 and o[13] == 2
