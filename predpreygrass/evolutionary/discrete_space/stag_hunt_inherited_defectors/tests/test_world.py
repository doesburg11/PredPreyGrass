import numpy as np
import pytest

from predpreygrass.evolutionary.discrete_space.stag_hunt_inherited_defectors import run as runner
from predpreygrass.evolutionary.discrete_space.stag_hunt_inherited_defectors.world import (
    RecordingWorld,
    config_env,
    payoff,
    simulate,
    temptation,
)

KW = {"cost": 0.2, "fraction": 0.1}


def random_choice(observations, agents, policies):
    rng = np.random.default_rng(len(agents) + int(sum(o.sum() for o in observations.values())))
    return {a: [int(rng.integers(9)), 1] if "predator" in a else int(rng.integers(9)) for a in agents}


def test_payoff_rules():
    assert payoff(10, 4, [], 0, True, **KW) == 0  # too weak alone
    assert payoff(10, 4, [8], 0, True, **KW) == pytest.approx(4.8)
    assert payoff(10, 4, [11], 0, False, **KW) == pytest.approx(1.0)
    assert payoff(10, 4, [11], 1, False, **KW) == pytest.approx(0.5)
    assert payoff(10, 4, [], 2, False, **KW) == 0


def world_with(energies, joins, prey_energy, opportunists=()):
    env = RecordingWorld({**config_env, "n_initial_active_type_1_predator": len(energies)})
    env.reset(seed=3)
    prey = next(a for a in env.prey_positions if a.startswith("type_1"))
    x, y = 10, 10
    cells = [(9, 9), (9, 10), (9, 11), (11, 9), (11, 10)]
    env.agent_positions[prey] = env.prey_positions[prey] = (x, y)
    env.agent_energies[prey] = prey_energy
    preds = sorted(env.predator_positions)
    for p, e, j, c in zip(preds, energies, joins, cells):
        env.agent_positions[p] = env.predator_positions[p] = c
        env.agent_energies[p] = e
        env.predator_join_intent[p] = j
    env.agents_just_ate.clear()
    env.opportunists = {preds[i] for i in opportunists}
    for a in (prey, *preds):
        env._per_agent_step_deltas[a] = {"decay": 0.0, "move": 0.0, "eat": 0.0, "repro": 0.0}
    return env, prey, preds


@pytest.mark.parametrize("joins", [[True] * 3, [True, True, False], [True, False, False], [False] * 3])
def test_payoff_matches_the_environment(joins):
    energies = [9.0, 6.0, 5.0]
    env, prey, preds = world_with(energies, joins, 8.0)
    caught = env._handle_team_capture(prey)
    _, _, prey_energy, seen, joined, recorded = env.encounters[0]
    assert caught == recorded == any(joins)
    expected = temptation(prey_energy, seen, joined, **KW)
    for p, before, j in zip(preds, energies, joins):
        did, if_join, if_refuse = expected[p]
        assert did == j
        assert env.agent_energies[p] - before == pytest.approx(if_join if j else if_refuse)


def test_opportunist_rides_only_when_not_needed():
    env, prey, preds = world_with([9.0, 6.0], [True, True], 8.0, opportunists=[1])
    assert env._handle_team_capture(prey)
    assert env.agent_energies[preds[1]] == pytest.approx(6.8)
    env, prey, preds = world_with([5.0, 6.0], [True, True], 8.0, opportunists=[1])
    assert env._handle_team_capture(prey)
    assert env.encounters[0][4][preds[1]] is True
    env, prey, preds = world_with([9.0, 9.0], [True, True], 8.0, opportunists=[0, 1])
    assert env._handle_team_capture(prey)  # never both step back
    assert sum(env.encounters[0][4].values()) == 1


def test_arms_are_identical_until_the_mark():
    kw = {"steps": 40, "choose": random_choice}
    runs = [simulate(5, arm, None, mark_at=100, **kw) for arm in ("refuse", "opportunist", "label")]
    assert runs[0]["trace"] == runs[1]["trace"] == runs[2]["trace"]
    assert runs[0]["marked_founders"] == []
    marked = [simulate(5, arm, None, mark_at=5, **kw) for arm in ("refuse", "opportunist", "label")]
    assert marked[0]["founder_ids"] == marked[1]["founder_ids"] == marked[2]["founder_ids"] != []


def test_children_and_grandchildren_inherit_refusal():
    """Every predator is marked and breeds on a low energy threshold, so nobody may ever join."""
    easy = {"energy_treshold_creation_predator": 4.5, "initial_energy_predator": 2.0, "energy_loss_per_step_predator": -0.5}
    kw = {"steps": 25, "choose": random_choice, "mark_at": 0, "share": 1.0, "config": easy, "pool": 5000}
    r = simulate(5, "refuse", None, **kw)
    assert r["marked_born"] > 2 * len(r["founder_ids"])  # more than one generation
    assert r["marked_end"] == r["predators_end"] == len(r["founder_ids"]) + r["marked_born"]
    assert sum(r["catches"].values()) == 0
    assert sum(simulate(5, "label", None, **kw)["catches"].values()) > 0


def rows(ratio, n=80, label=2.0, share=(0.0, 0.1), pays=0.0, gain=-1.0, others=1.0, end=100):
    out = []
    for seed in range(n):
        for arm in runner.ARMS:
            b = label + seed % 2 if arm == "label" else ratio * (label + seed % 2)
            s = share[arm == "label"]
            out.append({"seed": seed, "arm": arm, "steps": 1000, "blocked": 0, "founder_ids": ["a", "b", "c"],
                        "marked_founders": [[b, 30, 0]] * 3, "other_founders": [[(1.0 if arm == "label" else others) * (label + seed % 2), 30, 0]] * 9,
                        "marked_end": s * end, "predators_end": end if arm != "label" else 100,
                        "temptation": {"joined_n": 100, "joined_pays": 100 * pays, "joined_gain": 100 * gain}})
    return out


def test_readings():
    assert runner.judge(rows(0.5), n_seeds=80)["reading"] == "no temptation found"
    assert runner.judge(rows(1.5), n_seeds=80)["reading"] == "cheating pays"
    assert runner.judge(rows(0.5, pays=0.5), n_seeds=80)["reading"] == "unclear"
    assert runner.judge(rows(0.5, gain=0.1), n_seeds=80)["reading"] == "unclear"
    assert runner.judge(rows(0.5, n=20), n_seeds=20)["reading"] == "invalid"
    missing = runner.judge(rows(0.5)[:-1], n_seeds=80)
    assert missing["reading"] == "invalid" and "selected_out" not in missing
    assert runner.judge(rows(0.5), n_seeds=80)["selected_out"]["refuse"]
    assert not runner.judge(rows(0.5, share=(0.1, 0.1)), n_seeds=80)["selected_out"]["refuse"]


def test_collapse_is_not_selection():
    """Fewer offspring than in the label world, but more than the others in their own world: cheating pays."""
    v = runner.judge(rows(0.5, others=0.2, end=0), n_seeds=80)
    assert v["reading"] == "cheating pays"
    assert not v["selected_out"]["refuse"]
    assert v["predators_extinct"]["refuse"] == 1 and v["share_difference"]["refuse"] is None


def test_unusable_seeds_do_not_count():
    data = rows(0.5)
    for seed in (80, 81):
        for arm in runner.ARMS:
            data.append({**data[0], "seed": seed, "arm": arm, "marked_founders": [], "founder_ids": [],
                         "temptation": {"joined_n": 10**6, "joined_pays": 10**6, "joined_gain": 10**6}})
    v = runner.judge(data, n_seeds=82)
    assert v["reading"] == "no temptation found" and v["usable_seeds"] == 80


def test_blocked_births_or_other_founders_invalidate():
    for key, value in (("blocked", 1), ("founder_ids", ["x"])):
        data = rows(0.5)
        data[0][key] = value
        assert runner.judge(data, n_seeds=80)["reading"] == "invalid"
