"""The compiled world equals restrained_grazing_screen's World when both use the same random draws."""

import numpy as np
import pytest

from predpreygrass.evolutionary.continuous_space.restrained_grazing_map import fast
from predpreygrass.evolutionary.continuous_space.restrained_grazing_screen.world import Config, World


class Stream:
    """Stands in for both of World's generators; draws from the compiled code's stream."""

    def uniform(self, a, b, n=None):
        return a + (b - a) * fast.unif() if n is None else a + (b - a) * np.array([fast.unif() for _ in range(n)])

    def random(self, n):
        return np.array([fast.unif() for _ in range(n)])

    def normal(self, m, sd, n):
        return m + sd * np.array([fast.norm() for _ in range(n)])

    def gauss(self, m, sd):
        return m + sd * fast.norm()

    def choice(self, seq):
        return seq[int(fast.unif() * len(seq))]


CASES = {
    "mixed": ({"mu": 0.05}, 4000),
    "over": ({"n_restrained": 0, "n_over": 60}, 4000),  # die-backs and collapses
    "full_grid": ({"cluster_count": 4, "grass_count": 12, "n_over": 40}, 4000),  # collapse with every cell taken
    "even": ({"clustered": False, "mu": 0.05}, 3000),
    "random_placement": ({"random_placement": True, "mu": 0.05}, 3000),
    "far": ({"width": 1600.0, "height": 1600.0, "cluster_count": 12, "grass_count": 60}, 3000),
}


@pytest.mark.parametrize("case", list(CASES))
def test_equals_world(case):
    kw, steps = CASES[case]
    w = World(Config(**kw), 3)
    st = fast.pack(w)
    o = fast.run(st, steps, 17, mu=w.cfg.mu)
    fast.seed_stream(17)
    w.rng = w.grass.rng = Stream()
    for _ in range(steps):
        w.step()
        if not len(w.x):
            break
    ref = fast.pack(w)
    for a, b in zip(o["grass"], ref["grass"], strict=True):
        assert np.allclose(a, b, atol=1e-6)
    assert len(o["agents"][0]) == len(w.x)
    for a, b in zip(o["agents"], ref["agents"], strict=True):
        assert np.allclose(a, b, atol=1e-6)
    assert (o["births"], o["collapses"], o["diebacks"]) == (w.births, w.grass.total_collapses, w.grass.total_diebacks)
    assert o["births"] > 0 or case == "full_grid"  # 12 patches: too little grass to breed
    if case in ("over", "full_grid"):
        assert o["collapses"] > 0
    if case in ("over", "mixed"):
        assert o["diebacks"] > 0


def test_tracking_and_input_untouched():
    st = fast.new(Config(), 5)
    before = [np.copy(a) for a in (*st["grass"], *st["agents"])]
    o = fast.run(st, 60_000, 9, track=True)
    for a, b in zip(before, (*st["grass"], *st["agents"]), strict=True):
        assert np.array_equal(a, b)
    n0 = len(st["agents"][0])
    assert o["nb"].sum() == o["births"] == len(o["nb"]) - n0
    assert all(o["nb"][i] == (o["parent"] == i).sum() for i in range(n0))
    assert (o["died"][:n0] > 0).all() and (o["died"][(o["parent"] >= 0) & (o["parent"] < n0)] > 0).all()


def test_birth_distance():
    cfg = Config(n_restrained=1, n_over=0, speed=1e-9, turn_sd=0.0)
    st = fast.new(cfg, 1)
    st["agents"][3][0] = 10.0
    o = fast.run(st, 1, 2, birth_dist=100.0)
    d = [abs(a[0] - a[1]) for a in o["agents"][:2]]
    assert np.isclose(np.hypot(*[min(q, 800 - q) for q in d]), 100.0)


def test_clusters_equal_world_groups():
    w = World(Config(), 4)
    w.run(500)
    assert np.array_equal(fast.clusters(fast.pack(w), 48.0), w.groups(48.0))


def test_continuous_stop_level():
    st = fast.new(Config(), 6)
    o = fast.run(st, 20_000, 3, mu=0.5, sd=0.1, every=1000)
    z = o["agents"][5]
    assert z.min() >= 0 and z.max() <= 0.95 and len(np.unique(z)) > 5
    assert len(o["mean_stop"]) == 20 and np.isclose(o["mean_stop"][-1], z.mean())
    o = fast.run(st, 20_000, 3, mu=0.2)  # two types: the stop level follows the type
    assert np.array_equal(o["agents"][5], np.where(o["agents"][4] == 0, 0.6, 0.2))
