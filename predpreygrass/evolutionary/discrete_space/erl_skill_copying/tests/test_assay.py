import numpy as np
import pytest

from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution.checkpoint import save_checkpoint
from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution.config import PRESETS
from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution.world import ErlWorld
from predpreygrass.evolutionary.discrete_space.erl_skill_copying import assay


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """A small young world with 20 predators and no predator immigration."""
    cfg = {**PRESETS["step1"], "seed": 5, "grid_size": 50, "n_initial_agents": 120, "n_initial_carnivores": 20,
           "min_plants": 20, "min_trees": 10, "carnivore_spawn_interval": 0}
    w = ErlWorld(cfg, np.random.default_rng(5))
    for _ in range(3):
        w.step()
    path = tmp_path_factory.mktemp("w") / "world.pkl"
    save_checkpoint(w, path)
    return path


def nets(n, skilled=False, seed=0):
    rng = np.random.default_rng(seed)
    return [assay.newborn_net(rng, skilled) for _ in range(n)]


def test_same_seed_same_result_and_inputs_untouched(world):
    n = assay.places(world)
    ns = nets(n)
    before = [w.copy() for w, _ in ns]
    a, b = (assay.run_cohort(world, ns, 40, 3, True, marks=(20,)) for _ in range(2))
    for k in ("food", "kills", "births", "died"):
        assert np.array_equal(a[k], b[k])
    assert all(np.array_equal(x, w) for x, (w, _) in zip(before, ns))


def test_learning_changes_networks_only_when_on(world):
    ns = nets(assay.places(world))
    off = assay.run_cohort(world, ns, 30, 3, False, marks=(30,))["nets"][30]
    on = assay.run_cohort(world, ns, 30, 3, True, marks=(30,))["nets"][30]
    assert any(x is not None for x in off) and any(x is not None for x in on)
    assert all(np.array_equal(x[0], n[0]) and np.array_equal(x[1], n[1]) for x, n in zip(off, ns) if x is not None)
    assert any(not np.array_equal(x[0], n[0]) for x, n in zip(on, ns) if x is not None)


def test_energy_books_balance_and_cohort_is_closed(world):
    """Food, births, death ages and network marks agree with each other; no young are added."""
    n = assay.places(world)
    r = assay.run_cohort(world, nets(n, True), 60, 4, False, marks=(60,))
    assert len(r["food"]) == n and (r["food"] >= 0).all() and r["food"].sum() > 0
    c = PRESETS["step1"]
    spare = c["initial_energy_carnivore"] + r["food"] - c["carnivore_reproduction_energy_cost"] * r["births"]
    assert (spare > -0.2).all()
    for j in range(n):
        assert (r["nets"][60][j] is None) == (r["died"][j] <= 60)


def test_skill_measure():
    chase, avoid = assay.skill((np.zeros((assay.OBS, 4)), np.zeros(4)))
    assert chase == avoid == 0
    chase, avoid = assay.skill(nets(1, True)[0])
    assert chase > 5 and avoid < -5


def test_swapped_rewards_same_size_other_order(world):
    """The control learns too, by about as much, but its first step equals the normal run (nothing to learn from yet)."""
    ns = nets(assay.places(world))

    def moved(swapped):
        r = assay.run_cohort(world, ns, 30, 3, True, marks=(1, 30), swapped=swapped)["nets"]
        assert all(np.array_equal(x[0], n[0]) for x, n in zip(r[1], ns) if x is not None)
        return np.mean([np.abs(x[0] - n[0]).sum() for x, n in zip(r[30], ns) if x is not None])

    a, b = moved(False), moved(True)
    assert b > 0 and 0.3 < a / b < 3


def test_swapped_reward_never_its_own():
    """Two predators with different rewards each get only the other's; the very first one learns nothing."""
    from types import SimpleNamespace as N
    goal = N(eval_weights=np.ones(1), eval_bias=0.0)
    got = []
    w = N(_erl_carnivore_action=lambda c: got.append((c.carnivore_id, round(5.0 - c.prev_eval, 6))), _observe_carnivore=lambda c: np.array([5.0]))
    assay.swap_rewards(w, np.random.default_rng(0))
    for step in range(50):
        for who, reward in ((1, 0.5), (2, -0.25)):
            w._erl_carnivore_action(N(carnivore_id=who, prev_obs=1, prev_eval=5.0 - reward, genome=goal))
    assert got[0] == (1, 0.0)
    assert all(r == (-0.25 if who == 1 else 0.5) for who, r in got[1:])
