import numpy as np
import pytest

from predpreygrass.evolutionary.discrete_space.direct_reciprocity_two_foods import world as w

QUIET = w.Par(arrive=0.0, fruits=0, grasses=0, error=0.0)


def settled(gene=w.ALWAYS, steps=1500, seed=3, **k):
    p = w.Par(**k)
    st = w.new(seed, p, gene)
    w.run(st, steps, seed, p)
    return st, p


def pair(gene, meat=(1.0, 8.0), fruit=(5.0, 5.0), p=QUIET):
    """Two partners side by side, nothing to eat: predator 0 is short of meat, 1 has spare."""
    st = w.new(0, p, gene, n=2, q=0)
    st["pi"][:2, 2:4] = 50
    st["pi"][:2, 8] = 1, 0
    st["pf"][:2, 0], st["pf"][:2, 1] = meat, fruit
    return st


def test_consistent_after_a_long_run():
    st, _ = settled()
    n, q = st["n"], st["q"]
    pi, prey = st["pi"][:n], st["prey"][:q]
    assert n > 20 and (np.diff(pi[:, 0]) > 0).all()
    assert (st["pf"][:n] > 0).all() and (st["pf"][:n] <= 12).all()
    assert len({tuple(c) for c in prey}) == q  # one prey per cell
    where = {int(i): k for k, i in enumerate(pi[:, 0])}
    for k in range(n):
        j = where.get(int(pi[k, 8]))
        assert j is None or pi[j, 8] == pi[k, 0]  # partners are mutual


def test_same_seed_same_run_also_from_a_copy():
    st, p = settled(steps=300)
    a, b = w.copy(st), w.copy(st)
    w.run(a, 400, 9, p), w.run(b, 400, 9, p)
    assert all(np.array_equal(a[k], b[k]) for k in a)


def test_gift_moves_two_units_once_and_is_remembered():
    st = pair(w.ALWAYS)
    o = w.run(st, 1, 1, QUIET, log=10)
    assert np.allclose(st["pf"][:2, 0], [3 - 0.045, 6 - 0.045]) and np.allclose(st["pf"][:2, 1], 5 - 0.045)
    assert o["log"].tolist() == [[1, 1, 0, 1, 0, 0]]  # step, donor, receiver, given, meat, not related
    assert st["pi"][0, 9] == w.GAVE and st["pi"][1, 9] == w.UNKNOWN


@pytest.mark.parametrize("gene,meat,given", [(w.NEVER, (1, 8), 0), (w.ALWAYS, (1, 4.9), None), (w.ALWAYS, (3.5, 8), None),
                                             ((1, 1, 1, 9, 0), (1, 8), 0), (w.ALWAYS, (1, 8), 1)])
def test_who_asks_and_who_gives(gene, meat, given):
    o = w.run(pair(gene, meat), 1, 1, QUIET, log=10)
    assert [x[3] for x in o["log"]] == ([] if given is None else [given])


@pytest.mark.parametrize("last,given", [(w.UNKNOWN, 1), (w.GAVE, 1), (w.REFUSED, 0)])
def test_reciprocator_answers_the_last_act(last, given):
    st = pair(w.RECIP)
    st["pi"][1, 9] = last
    assert w.run(st, 1, 1, QUIET, log=10)["log"][0, 3] == given


def test_control_reads_another_pair():
    p = QUIET._replace(shuffled=True)
    given = []
    for s in range(20):
        st = w.new(0, p, w.RECIP, n=4, q=0)
        st["pi"][:4, 2:4] = [[50, 50], [50, 50], [10, 10], [10, 10]]
        st["pi"][:4, 8], st["pi"][:4, 9] = (1, 0, 3, 2), (w.REFUSED, w.GAVE, w.REFUSED, w.REFUSED)
        st["pf"][:4] = [[1, 5], [8, 5], [5, 5], [5, 5]]
        given += w.run(st, 1, s, p, log=10)["log"][:, 3].tolist()
    assert given == [0] * 20  # its own partner gave, but it sees the others' refusals


def test_failed_gifts():
    assert w.run(pair(w.ALWAYS), 1, 1, QUIET._replace(error=1.0), log=10)["log"][0, 3] == 0


def test_force_changes_only_that_request():
    p = w.Par()
    st, _ = settled(w.NEVER)
    for seed in range(200):
        a = w.copy(st)
        log = w.run(a, 1, seed, p, log=100)["log"]
        if len(log):
            break
    _, donor, asker, _, food, _ = log[0]
    same, gift = w.copy(st), w.copy(st)
    w.run(same, 1, seed, p, force=(donor, asker, 0)), w.run(gift, 1, seed, p, force=(donor, asker, 1))
    assert np.array_equal(a["pf"], same["pf"])
    ids = [gift["pi"][: gift["n"], 0].tolist().index(i) for i in (donor, asker)]
    d = gift["pf"] - same["pf"]
    assert np.allclose(d[ids, food], [-2, 2])
    d[ids, food] = 0
    assert not d.any()


@pytest.mark.parametrize("own", [w.UNKNOWN, w.GAVE, w.REFUSED])
def test_control_keeps_nothing_of_the_own_record(own):
    pi = np.full((6, 10), -1, np.int64)
    pi[:4, 8], pi[:4, 9] = (1, 0, 3, 2), (own, w.REFUSED, w.UNKNOWN, w.GAVE)
    pi[4, 9] = 7  # without a partner: never read
    seen = np.array([w._seen(pi, 5, 0, True) for _ in range(3000)])
    assert all(abs((seen == v).mean() - 1 / 3) < 0.05 for v in (w.REFUSED, w.UNKNOWN, w.GAVE))
    assert w._seen(pi, 5, 0, False) == own


def test_force_refusal_and_births_of_the_watched():
    for grant, born in ((1, 1), (0, 0)):  # the gift lifts the asker over the birth level once it has found more meat
        st = pair(w.ALWAYS, (2.9, 8.0), (7.0, 5.0))
        o = w.run(st, 1, 1, QUIET, force=(1, 0, grant), watch=(1, 0), log=5)
        assert o["log"][0, 3] == grant and st["pf"][0, 0] == pytest.approx(2.9 + 2 * grant - 0.045)
        st["pf"][0, 0] += 1.5
        o = w.run(st, 1, 1, QUIET, watch=(1, 0))
        assert o["born"].tolist() == [0, born]


def test_births_are_counted_for_the_right_predator_after_deaths():
    st = w.new(0, QUIET, n=3, q=0)
    st["pf"][:3] = [[0.01, 5], [5, 5], [7, 7]]
    o = w.run(st, 1, 1, QUIET, watch=(1, 2))
    assert o["born"].tolist() == [0, 1] and st["pi"][: st["n"], 0].tolist() == [1, 2, 3]


@pytest.mark.parametrize("store", [(0.04, 5.0), (5.0, 0.04)])
def test_either_empty_store_kills(store):
    st = w.new(0, QUIET, n=1, q=0)
    st["pf"][0] = store
    o = w.run(st, 1, 1, QUIET)
    assert st["n"] == 0 and o["out"][0, 5] == 1


@pytest.mark.parametrize("store,n", [((7, 7), 2), ((11, 5.9), 1), ((5.9, 11), 1)])
def test_birth_needs_both_foods(store, n):
    st = w.new(0, QUIET, w.RECIP, n=1, q=0)
    st["pf"][0] = store
    o = w.run(st, 1, 1, QUIET, watch=(0, -2))
    assert st["n"] == n and o["born"][0] == n - 1
    if n == 2:
        assert np.allclose(st["pf"][:2], [[7 - 0.045 - 2.5] * 2, [2.5] * 2]) and st["gene"][1].tolist() == list(w.RECIP)
        assert max(w._near(st["pi"][0, 2], st["pi"][1, 2], w.SIZE), w._near(st["pi"][0, 3], st["pi"][1, 3], w.SIZE)) == 1


def test_partners_form_stay_near_and_are_lost():
    st = w.new(0, QUIET, n=2, q=0)
    st["pi"][:2, 2:4] = [[10, 10], [12, 12]]
    st["pf"][:2] = 5
    far = 0
    for s in range(60):
        w.run(st, 1, s, QUIET)
        assert st["pi"][:2, 8].tolist() == [1, 0]
        far = max(far, w._near(st["pi"][0, 2], st["pi"][1, 2], w.SIZE), w._near(st["pi"][0, 3], st["pi"][1, 3], w.SIZE))
    assert far <= QUIET.reach + 2
    st["pi"][0, 2] = (st["pi"][1, 2] + 40) % w.SIZE
    w.run(st, 1, 99, QUIET)
    assert st["pi"][:2, 8].tolist() == [-1, -1]


def test_traits_mutate_only_when_asked():
    st, _ = settled(w.RECIP)
    assert (st["gene"][: st["n"]] == w.RECIP).all()
    st, _ = settled(w.RECIP, mu=0.2)
    g = st["gene"][: st["n"]]
    assert (g[:, :4].std(0) > 0).all() and (g[:, w.BIAS] == 0).all()
    assert (g[:, :3] >= 0).all() and (g[:, :3] <= 1).all() and (g[:, 3] >= 5).all() and (g[:, 3] <= 12).all()


def test_food_is_taken_and_prey_energy_goes_to_meat():
    p = QUIET._replace(success=1.0, alert=0.0)
    st = w.new(0, p, n=1, q=0)
    st["pi"][0, 2:4], st["pf"][0] = 50, (2, 4)
    st["prey"][0], st["pe"][0], st["q"] = (51, 50), 4.0, 1
    w.run(st, 1, 1, p)
    # the prey may step away by chance while searching for grass; follow until caught
    for s in range(50):
        if st["q"] == 0:
            break
        w.run(st, 1, s, p)
    assert st["q"] == 0 and st["pf"][0, 0] > 3
