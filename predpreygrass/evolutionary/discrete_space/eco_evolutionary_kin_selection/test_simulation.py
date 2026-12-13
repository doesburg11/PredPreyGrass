import numpy as np
from .simulation import KinEnvironment, PredPreyGrass, config_env, run


def test_ks00_equivalence():
    for seed in range(3):
        base, kin = PredPreyGrass(config_env), KinEnvironment(config_env)
        base.reset(seed=seed)
        kin.reset(seed=seed)
        rng = np.random.default_rng(seed)
        for _ in range(100):
            actions = {a: int(rng.integers(9)) for a in base.agents if a in base.agent_positions}
            x = base.step(actions)
            y = kin.step(actions)
            assert base.agent_positions == kin.agent_positions
            assert base.agent_energies == kin.agent_energies
            np.testing.assert_array_equal(base.grid_world_state, kin.grid_world_state)
            assert x[1:] == y[1:]
            assert x[0].keys() == y[0].keys()
            for a in x[0]:
                np.testing.assert_array_equal(x[0][a], y[0][a])
            if x[2]["__all__"]:
                break


def test_inheritance_and_spawn():
    for mode in ("local","random"):
        env = KinEnvironment(config_env, dispersal=mode)
        env.reset(seed=42)
        parent = next(iter(env.prey_positions))
        env.agent_energies[parent] = 9
        env.grid_world_state[2, *env.agent_positions[parent]] = 9
        env.step({a:4 for a in env.agent_positions})
        children = [a for a,p in env.birth_parents.items() if p == parent]
        assert children
        for child in children:
            assert env.records[child][1:] == env.records[parent][1:]


def test_reproducibility():
    assert run(7, 30) == run(7, 30)
