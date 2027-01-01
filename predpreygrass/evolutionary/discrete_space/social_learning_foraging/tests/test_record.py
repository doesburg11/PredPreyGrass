import numpy as np
from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution.config import PRESETS
from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution.world import ErlWorld
from predpreygrass.evolutionary.discrete_space.social_learning_foraging.record import log_kills, snapshot


def world(seed=3):
    cfg = {**PRESETS["step1"], "grid_size": 40, "n_initial_agents": 120, "n_initial_carnivores": 25, "seed": seed}
    return ErlWorld(cfg, np.random.default_rng(seed))


def test_recording_does_not_change_the_run_and_kills_are_right():
    plain, seen, kills = world(), world(), []
    log_kills(seen, kills, 0)
    for _ in range(150):
        alive = {a.agent_id: (a.row, a.col) for a in seen.agents}
        before, n = {c.carnivore_id: c.kills for c in seen.carnivores}, len(kills)
        snapshot(seen, True)
        cells = []
        old = seen.on_agent_death
        seen.on_agent_death = lambda a, step: cells.append((a.row, a.col))
        plain.step()
        seen.step()
        seen.on_agent_death = old
        for _, cid, r, c in kills[n:]:
            assert (r, c) in cells
            killer = next((x for x in seen.carnivores if x.carnivore_id == cid), None)
            if killer is not None:  # it attacks a neighbouring cell and stays put
                assert abs(killer.row - r) + abs(killer.col - c) == 1
                assert killer.kills == before[cid] + sum(k[1] == cid for k in kills[n:])
    assert plain.rng.bit_generator.state == seen.rng.bit_generator.state
    assert plain.population_counts() == seen.population_counts()
    assert len(kills) == seen.carnivore_kills > 5


def test_food_leaves_out_sheltered_prey_and_weighs_carcasses():
    w = world()
    for _ in range(60):
        w.step()
    food, carn = snapshot(w, True)
    open_prey = sum(not a.in_tree for a in w.agents)
    rest = [c.energy / 6.0 for c in w.corpses.values() if c.kind == "agent"]
    assert len(food) == open_prey + len(rest) and abs(food[:, 2].sum() - open_prey - sum(rest)) < 0.01
    assert len(carn) == len(w.carnivores) and set(carn[:, 3]) <= {0, 1}
