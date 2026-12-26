"""analysis/neighbour_relatedness.py: torus distances and the identity measure of relatedness on hand cases."""
import numpy as np

from predpreygrass.non_evolutionary.continuous_space.base_environment_continuous.analysis import neighbour_relatedness as NR


def test_torus_dist_wraps():
    xy = np.array([[5.0, 5.0], [795.0, 5.0], [400.0, 400.0]])
    d = NR.torus_dist(xy, 800, 800)
    assert np.isclose(d[0, 1], 10.0) and np.isclose(d[0, 2], np.hypot(395, 395))


def test_identity_measure_hand_case():
    # two lineages A, A, B, B; A's sit together, B's sit together, groups far apart: r = 1
    tags = np.array(["A", "A", "B", "B"])
    xy = np.array([[0.0, 0.0], [10.0, 0.0], [400.0, 400.0], [410.0, 400.0]])
    num, den, nf, nn = NR.step_stats(tags, NR.torus_dist(xy, 800, 800), 50.0)
    assert nf == 4 and nn == 4 and np.isclose(num / den, 1.0)
    # mixed pairs: each sits with the other lineage: r = (0 - 1/3) / (1 - 1/3) = -0.5
    xy2 = np.array([[0.0, 0.0], [400.0, 400.0], [10.0, 0.0], [410.0, 400.0]])
    num, den, *_ = NR.step_stats(tags, NR.torus_dist(xy2, 800, 800), 50.0)
    assert np.isclose(num / den, -0.5)


def test_isolated_not_counted():
    tags = np.array(["A", "B"])
    xy = np.array([[0.0, 0.0], [400.0, 400.0]])
    num, den, nf, nn = NR.step_stats(tags, NR.torus_dist(xy, 800, 800), 50.0)
    assert nf == 0 and den == 0.0


def test_random_placement_gives_zero():
    rng = np.random.default_rng(1)
    num = den = 0.0
    for _ in range(2000):
        tags = rng.integers(0, 4, 11)
        a, b, _, _ = NR.step_stats(tags, NR.torus_dist(rng.random((11, 2)) * 800, 800, 800), 200.0)
        num += a
        den += b
    assert abs(num / den) < 0.02


class _P:
    def __init__(self, i, x, y):
        self.id = f"predator_{i}"
        self.position = type("V", (), {"x": x, "y": y})()


class _FakeEnv:
    """Two founders far apart; at physics step 8 each gives birth to one child placed beside it; the run ends at 24."""
    width = height = 800
    action_repeat = 8

    def reset(self, seed=None):
        self.time_step = 0
        self.predators = [_P(0, 10, 10), _P(1, 400, 400)]
        self.active = [p.id for p in self.predators]
        return {p.id: None for p in self.predators}, {}

    def _reproduce(self, rewards, terminateds, truncateds, infos):
        born = []
        if self.time_step == 8:
            for k, par in enumerate(list(self.predators)):
                c = _P(2 + k, par.position.x + 20, par.position.y)
                self.predators.append(c)
                self.active.append(c.id)
                born.append((c.id, par.id))
        return born

    def step(self, actions):
        self.time_step += 8
        self._reproduce({}, {}, {}, {})
        done = self.time_step >= 24
        if done:
            self.active = []                     # as at an episode's end: nobody acts, all are still alive
        return ({p.id: None for p in self.predators}, {}, {"__all__": done}, {"__all__": False}, {})


def test_tagging_and_window(monkeypatch):
    monkeypatch.setattr(NR, "select_actions", lambda modules, acting, gen, explore: {})
    out = NR.episode(_FakeEnv(), None, 0, 2000)
    w = out["windows"][0]
    assert out["predator_births"] == 2 and w["founders"] == 2 and w["lineages_end"] == 2 and w["births"] == 2
    assert w["top_lineage_birth_share"] == 0.5
    # after the births each predator's only neighbour within 50 is its own parent or child: r = (1 - 1/3) / (1 - 1/3)
    r = out["R50"]
    assert r["focal"] > 0 and abs(r["num"] / r["den"] - 1.0) < 1e-9
    # measured after steps 8, 16 and 24 with 4 predators each, the last one included (no filtering by env.active)
    assert r["steps"] == 3 and r["focal"] == 12
