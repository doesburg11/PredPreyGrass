import time

import numpy as np
import pytest

from .simulation import (GENE_STREAM, POLICY_STREAM, KinEnvironment, PredPreyGrass, config_env, pair_identity, policy,
                         run, run_jobs)


def assert_same_world(base, kin):
    assert base.agents == kin.agents
    assert base.agent_positions == kin.agent_positions
    assert base.agent_energies == kin.agent_energies
    assert base.grass_energies == kin.grass_energies
    assert base.episode_births == kin.episode_births
    assert base.episode_deaths == kin.episode_deaths
    assert base.rng.bit_generator.state == kin.rng.bit_generator.state
    np.testing.assert_array_equal(base.grid_world_state, kin.grid_world_state)


def assert_equivalent(seed, steps, choose):
    base, kin = PredPreyGrass(config_env), KinEnvironment(config_env)
    obs, _ = base.reset(seed=seed)
    kin.reset(seed=seed)
    assert_same_world(base, kin)
    rng = np.random.default_rng([seed, POLICY_STREAM])
    for _ in range(steps):
        actions = {a: choose(base, a, obs[a], rng) for a in base.agents if a in base.agent_positions}
        x, y = base.step(actions), kin.step(actions)
        obs = x[0]
        assert_same_world(base, kin)
        assert x[1:] == y[1:]
        assert x[0].keys() == y[0].keys()
        for a in x[0]:
            np.testing.assert_array_equal(x[0][a], y[0][a])
        if not base.prey_positions:
            break
    return base


@pytest.mark.parametrize("seed", range(3))
def test_ks00_equivalence_random_actions(seed):
    assert_equivalent(seed, 100, lambda env, a, obs, rng: int(rng.integers(9)))


@pytest.mark.parametrize("seed", range(3))
def test_ks00_equivalence_heuristic(seed):
    """With the policy of the experiments, and on past the loss of the predators."""
    base = assert_equivalent(seed, 300, policy)
    assert base.episode_births["prey"] > 20
    assert not base.predator_positions


def make_parent(env, energy=9.0):
    parent = next(iter(env.prey_positions))
    env.agent_energies[parent] = energy
    env.grid_world_state[2, *env.agent_positions[parent]] = energy
    return parent


@pytest.mark.parametrize("mode", ["local", "random"])
@pytest.mark.parametrize("mutation", [0.0, 1.0])
def test_inheritance(mode, mutation):
    env = KinEnvironment(config_env, dispersal=mode, mutation=mutation)
    env.reset(seed=42)
    parent = make_parent(env)
    before = env.agent_energies[parent]
    env.step({a: 4 for a in env.agent_positions})
    children = [a for a, p in env.birth_parents.items() if p == parent]
    assert len(children) == 1
    _, lineage, allele = env.records[children[0]]
    assert lineage == env.records[parent][1]
    assert allele == (env.records[parent][2] if mutation == 0 else 1 - env.records[parent][2])
    assert env.lives[parent]["offspring"] == 1
    assert env.lives[children[0]]["birth"] == 1
    # the birth costs the parent the newborn's energy in both modes
    assert env.agent_energies[children[0]] == env.initial_energy_prey
    assert env.agent_energies[parent] == pytest.approx(before - 0.05 - env.initial_energy_prey, abs=2.0)


def test_birth_places():
    """Local births are next to the parent; random ones cover the grid. Predator births stay local in both."""
    distances = {"local": [], "random": []}
    for mode, found in distances.items():
        for seed in range(60):
            env = KinEnvironment(config_env, dispersal=mode)
            env.reset(seed=seed)
            occupied = set(env.agent_positions.values())
            for agent in ("prey_0", "predator_0"):
                x, y = env.agent_positions[agent]
                cx, cy = env._find_available_spawn_position(env.agent_positions[agent], occupied)
                assert (cx, cy) not in occupied
                if agent == "prey_0":
                    found.append(abs(x - cx) + abs(y - cy))
                else:
                    assert abs(x - cx) + abs(y - cy) == 1
    assert set(distances["local"]) == {1}
    # mean Manhattan distance between two random cells of a 25 x 25 grid is about 16.6
    assert 13 < np.mean(distances["random"]) < 20


def test_parent_found_when_two_animals_share_a_cell():
    env = KinEnvironment(config_env)
    env.reset(seed=1)
    x, y = env.agent_positions["prey_0"]
    shared = tuple([x, y])  # equal to, but not the same object as, prey_0's position
    env.agent_positions["prey_1"] = env.prey_positions["prey_1"] = shared
    env._find_available_spawn_position(shared, set(env.agent_positions.values()))
    assert list(env.birth_parents.values()) == ["prey_1"]


def test_selection_halves_the_loss_of_allele_1_only():
    cfg = dict(config_env, n_initial_active_predator=1, initial_num_grass=0)
    env = KinEnvironment(cfg, selection=True)
    env.reset(seed=3)
    env.step({a: 4 for a in env.agent_positions})
    for a, (_, _, allele) in env.records.items():
        assert env.agent_energies[a] == pytest.approx(3.0 - (0.025 if allele else 0.05))
        assert env.grid_world_state[2, *env.agent_positions[a]] == env.agent_energies[a]


def test_starvation_is_recorded():
    cfg = dict(config_env, initial_num_grass=0, energy_loss_per_step_predator=0.0, initial_energy_prey=0.2)
    env = KinEnvironment(cfg)
    env.reset(seed=3)
    for _ in range(5):
        env.step({a: 4 for a in env.agent_positions})
    assert not env.prey_positions
    assert {v["cause"] for v in env.lives.values()} == {"starved"}
    assert {v["death"] for v in env.lives.values()} <= {4, 5}


def put(env, agent, pos, energy):
    layer = 1 if agent.startswith("predator_") else 2
    positions = env.predator_positions if layer == 1 else env.prey_positions
    if env.grid_world_state[layer, *env.agent_positions[agent]] == env.agent_energies[agent]:
        env.grid_world_state[layer, *env.agent_positions[agent]] = 0
    env.agent_positions[agent] = positions[agent] = pos
    env.agent_energies[agent] = env.grid_world_state[layer, *pos] = energy


@pytest.mark.parametrize("predator_energy", [5.0, 0.155])
@pytest.mark.parametrize("prey_energy", [3.0, 0.04])
def test_catch_is_recorded_also_when_the_prey_was_out_of_energy(prey_energy, predator_energy):
    cfg = dict(config_env, n_initial_active_predator=1, n_initial_active_prey=2, initial_num_grass=0)
    env = KinEnvironment(cfg)
    env.reset(seed=3)
    put(env, "prey_1", (20, 20), 3.0)
    put(env, "prey_0", (5, 5), prey_energy)
    put(env, "predator_0", (4, 5), predator_energy)
    env.step({"predator_0": 7, "prey_0": 4, "prey_1": 4})
    assert "predator_0" in env.agents_just_ate
    assert env.lives["prey_0"] == dict(birth=0, death=1, cause="caught", offspring=0)
    assert env.lives["prey_1"]["death"] is None


def test_one_caught_and_one_starved_on_the_same_cell():
    cfg = dict(config_env, n_initial_active_predator=1, n_initial_active_prey=2, initial_num_grass=0)
    env = KinEnvironment(cfg)
    env.reset(seed=3)
    put(env, "prey_0", (5, 5), 0.04)
    put(env, "prey_1", (5, 6), 0.04)
    put(env, "predator_0", (4, 5), 5.0)
    env.step({"predator_0": 7, "prey_0": 4, "prey_1": 3})
    assert sorted(v["cause"] for v in env.lives.values()) == ["caught", "starved"]


def fail_first(job):
    marker, i = job
    if i == 0:
        raise ValueError("boom")
    time.sleep(0.05)
    (marker / str(i)).touch()


def test_failure_stops_the_queue(tmp_path):
    with pytest.raises(ValueError, match="boom"):
        run_jobs(fail_first, [(tmp_path, i) for i in range(60)], 2)
    assert len(list(tmp_path.iterdir())) <= 1  # only the job already running beside the failing one


def test_random_streams_differ_and_reset_is_clean():
    draws = [np.random.default_rng(s).random(4) for s in (7, [7, GENE_STREAM], [7, POLICY_STREAM])]
    assert not any(np.array_equal(a, b) for i, a in enumerate(draws) for b in draws[i + 1:])
    env = KinEnvironment(config_env)
    env.reset(seed=1)
    first = dict(env.records)
    make_parent(env)
    env.step({a: 4 for a in env.agent_positions})
    assert len(env.prey_positions) == 9
    env.reset(seed=1)
    assert env.records == first and len(env.prey_positions) == 8


def test_pair_identity_by_hand():
    # A A B near each other, B far away: local pairs AA, AB, AB; all pairs 6 of which AA and BB identical
    k, local, total = pair_identity(["A", "A", "B", "B"], [(0, 0), (0, 2), (2, 1), (9, 9)])
    assert (k, local, total) == (3, pytest.approx(1 / 3), pytest.approx(2 / 6))
    assert pair_identity(["A", "B"], [(0, 0), (3, 0)]) == (0, None, 0.0)
    assert pair_identity(["A"], [(0, 0)]) == (0, None, None)


def test_run_is_reproducible_and_consistent():
    out = run(7, 150)
    assert out == run(7, 150)
    end = out["episode_end"]
    assert out["end_reason"] == "predators extinct" and end < 150
    short = run(7, 150, continue_after_end=False)
    assert short["rows"] == out["rows"][: end + 1]  # going on does not change the original episode
    for t, row in enumerate(out["rows"]):
        assert row["step"] == t
        alive = [v for v in out["lives"] if v["birth"] <= t and (v["death"] is None or v["death"] > t)]
        assert len(alive) == row["prey"]
        assert sum(row["births_by_allele"]) == row["births"]
        assert 8 + row["births"] - sum(row["starved_by_allele"] + row["caught_by_allele"]) == row["prey"]
