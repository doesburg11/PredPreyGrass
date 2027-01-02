import numpy as np
import pytest

from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution.checkpoint import save_checkpoint
from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution.config import PRESETS
from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution.world import ErlWorld
from predpreygrass.evolutionary.discrete_space.erl_evolving_skill_copying import evolve
from predpreygrass.evolutionary.discrete_space.erl_skill_copying.assay import places

FAST = (0.5, 0.2)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    cfg = {**PRESETS["step1"], "seed": 5, "grid_size": 50, "n_initial_agents": 200, "n_initial_carnivores": 20,
           "min_plants": 20, "min_trees": 10, "carnivore_spawn_interval": 0}
    w = ErlWorld(cfg, np.random.default_rng(5))
    for _ in range(3):
        w.step()
    path = tmp_path_factory.mktemp("w") / "world.pkl"
    save_checkpoint(w, path)
    return path


def go(world, arm, willing, speed=FAST, steps=150, seen=None, monkeypatch=None, mutate=True):
    n = places(world)
    rng = np.random.default_rng(1)
    nets = [evolve.founder_net(rng, 1.0) for _ in range(n)]
    cfg = None if mutate else {"carnivore_mutation_rate": 0.0}
    if seen is not None:
        init = evolve.load

        def spy(path, c):
            w = init(path, c)
            seen.append(w)
            return w
        monkeypatch.setattr(evolve, "load", spy)
    return evolve.run(world, nets, [willing] * n if np.isscalar(willing) else willing, arm, steps, 3, speed, 10, cfg)


def test_repeatable(world):
    assert go(world, "learned", 1) == go(world, "learned", 1)


def test_neutral_gene_changes_nothing(world):
    """In the neutral arm the same world unfolds whoever carries the gene."""
    a, b = go(world, "neutral", 0), go(world, "neutral", 1)
    assert [(r["predators"], r["prey"]) for r in a] == [(r["predators"], r["prey"]) for r in b]
    assert a[-1]["willing"] == 0 and b[-1]["willing"] == b[-1]["predators"]


def test_no_learning_no_errors_makes_copying_neutral(world):
    """Without learning and without copying errors a willing young equals an unwilling one."""
    a, b = (go(world, "learned", k, speed=(0.0, 0.0), mutate=False) for k in (0, 1))
    assert [(r["predators"], r["prey"]) for r in a] == [(r["predators"], r["prey"]) for r in b]


@pytest.mark.parametrize("willing", (0, 1))
def test_genes_never_take_up_learning(world, monkeypatch, willing):
    """With mutation off, every gene network is one of the founders'; only behaviour moves."""
    seen = []
    rows = go(world, "learned", willing, seen=seen, monkeypatch=monkeypatch, mutate=False)
    assert rows[-1]["generation"] > 0
    rng = np.random.default_rng(1)
    founders = {evolve.founder_net(rng, 1.0)[0].tobytes() for _ in range(places(world))}
    assert all(c.genome.action_weights.tobytes() in founders for c in seen[0].carnivores)
    assert any(not np.array_equal(c.live_weights, c.genome.action_weights) for c in seen[0].carnivores)


def test_young_start_from_the_right_network():
    """Unwilling, or any young in the neutral arm: its own genes. Willing: what the parent does now."""
    from types import SimpleNamespace as N
    net = lambda x: (np.full((evolve.OBS, 4), x), np.full(4, x))
    genome = N(action_weights=net(1.0)[0], action_bias=net(1.0)[1])
    for arm, kind, want in (("learned", 0, 1.0), ("learned", 1, 2.0), ("swapped", 1, 2.0), ("neutral", 1, 1.0)):
        p = N(genome=genome, live_weights=net(2.0)[0], live_bias=net(2.0)[1], ctype=kind)
        genes, now = evolve.young_networks(p, arm, np.random.default_rng(0), 0.0, 0.2)
        assert (genes[0] == 1.0).all() and (now[0] == want).all() and (now[1] == want).all()
        assert now[0] is not genes[0] and now[0] is not p.live_weights
        genes, now = evolve.young_networks(p, arm, np.random.default_rng(0), 0.5, 0.2)
        assert 0 < np.abs(now[0] - want).max() < 1.5 and (genome.action_weights == 1.0).all()
