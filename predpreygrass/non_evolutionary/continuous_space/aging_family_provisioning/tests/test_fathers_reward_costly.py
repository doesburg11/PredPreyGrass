"""The hand-over reward where children cost more (RESULTS.md, section 21):
the settings, the arms and the check script."""

import numpy as np
import pytest

from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning import train_kin
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis import fathers_reward_costly_check as check
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.config.config_env import (
    TRAIN_FATHERS,
    TRAIN_FATHERS_COSTLY,
    TRAIN_FATHERS_COSTLY_REWARD,
    TRAIN_FATHERS_REWARD,
    config_env,
)
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.environment import PredPreyGrassContinuous
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.tests.test_fathers_reward import moves


def changed(a, b):
    return {k for k in set(a) | set(b) if a.get(k) != b.get(k)}


def test_the_arms_are_section_16s_with_the_cost_doubled():
    assert changed(TRAIN_FATHERS_COSTLY, TRAIN_FATHERS) == {"dependency_cost"}
    assert changed(TRAIN_FATHERS_COSTLY_REWARD, TRAIN_FATHERS_REWARD) == {"dependency_cost"}
    assert changed(TRAIN_FATHERS_COSTLY_REWARD, TRAIN_FATHERS_COSTLY) == {"predator_father_handover_reward"}
    assert TRAIN_FATHERS["dependency_cost"] == 0.005 and TRAIN_FATHERS_COSTLY["dependency_cost"] == 0.01
    assert train_kin.ARMS["costly_reward"] is TRAIN_FATHERS_COSTLY_REWARD
    assert train_kin.ARMS["costly_reference"] is TRAIN_FATHERS_COSTLY
    assert train_kin.ITERATIONS["costly_reward"] == train_kin.ITERATIONS["costly_reference"] == check.ITERATIONS == 1000
    for settings in (TRAIN_FATHERS_COSTLY, TRAIN_FATHERS_COSTLY_REWARD):
        env = PredPreyGrassContinuous(dict(config_env, **settings))
        env.reset(seed=0)
        assert env.dependency["cost"] == 0.01
    assert check.arm_settings("reward") is TRAIN_FATHERS_COSTLY_REWARD and check.arm_settings("reference") is TRAIN_FATHERS_COSTLY


def test_the_registered_seeds_and_bars():
    assert check.SEEDS[(1, "early")] == list(range(71000, 71100)) and check.RETURN_SEEDS[(1, "early")] == list(range(71100, 71150))
    assert check.SEEDS[(1, "final")] == list(range(72000, 72200)) and check.RETURN_SEEDS[(1, "final")] == list(range(72200, 72300))
    assert check.SEEDS[(2, "early")] == list(range(73000, 73100)) and check.RETURN_SEEDS[(2, "early")] == list(range(73100, 73150))
    assert check.SEEDS[(2, "final")] == list(range(74000, 74200)) and check.RETURN_SEEDS[(2, "final")] == list(range(74200, 74300))
    assert (check.KILL_APPROACH_BELOW, check.KILL_LIVING_BELOW, check.VIABLE, check.RESAMPLES) == (0.12, 50, 150, 10_000)
    assert check.ITERATION == {"early": "iter_000300", "final": "checkpoint"}


def row(seed, received, kids, outcome="coexist", all_kids=None):
    return {
        "seed": seed, "outcome": outcome, "energy_received": received, "energy_handed_over": received, "energy_eaten": 10.0,
        "children": {"cohort": {"independent": kids, "hungry": 1, "orphaned": 0, "unresolved": 0},
                     "all": {"independent": kids if all_kids is None else all_kids}},
        "predator_births": kids + 1, "predator_steps": 5, "prey_steps": 5, "physics_steps": 1,
    }


def arm(received, kids, speed, n=200, living=None, all_kids=None):
    living = n if living is None else living
    rows = [row(s, received + s % 3, kids + s % 2, "coexist" if s < living else "predators_extinct", all_kids) for s in range(n)]
    return rows, [moves(s, speed + 0.001 * (s % 3)) for s in range(min(n, 100))]


def run(stage, reward, reference):
    return check.verdict(stage, reward[0], reference[0], reward[1], reference[1], np.random.default_rng(0))


def test_the_early_check():
    # (a): no more food and no return.
    assert run("early", arm(100, 5, 0.05, n=100), arm(110, 5, 0.05, n=100))["verdict"]["kill"]
    assert not run("early", arm(120, 5, 0.05, n=100), arm(110, 5, 0.05, n=100))["verdict"]["kill"]
    assert not run("early", arm(100, 5, 0.15, n=100), arm(110, 5, 0.05, n=100))["verdict"]["kill"]
    # Equal food counts as not more.
    assert run("early", arm(110, 5, 0.05, n=100), arm(110, 5, 0.05, n=100))["verdict"]["a_not_more_food_arrives"]
    # (b): no living world in both arms, even with more food and a return.
    dead = run("early", arm(150, 5, 0.3, n=100, living=49), arm(110, 5, 0.05, n=100, living=49))
    assert dead["verdict"]["b_no_living_world_in_either_arm"] and dead["verdict"]["kill"]
    one_alive = run("early", arm(150, 5, 0.3, n=100, living=50), arm(110, 5, 0.05, n=100, living=10))
    assert not one_alive["verdict"]["kill"]
    # Undefined speed: (a) does not hold.
    near = arm(100, 5, 0.05, n=100)
    for moved in near[1]:
        moved["cells"] = {key: [0, 0.0, 0.0] for key in moved["cells"]}
    undefined = run("early", near, arm(110, 5, 0.05, n=100))
    assert undefined["movement"]["reward"]["father_toward_loaded"] is None and not undefined["verdict"]["kill"]


def test_the_end_tests():
    met = run("final", arm(160, 8, 0.3), arm(110, 5, 0.1))
    assert met["verdict"] == {"D0_reward_world_viable": True, "T1_more_food_arrives": True, "T2_more_children": True, "pair_met": True}
    assert met["loaded_fathers_head_for_her_more_than_in_the_reference"]
    small = run("final", arm(125, 8, 0.3), arm(110, 5, 0.1))  # above 0 but under 1.25 times
    assert small["energy_received_difference"]["above_zero"] and not small["verdict"]["T1_more_food_arrives"]
    assert not run("final", arm(160, 5, 0.3), arm(110, 5, 0.1))["verdict"]["T2_more_children"]
    assert not run("final", arm(160, 8, 0.3, living=149), arm(110, 5, 0.1))["verdict"]["D0_reward_world_viable"]
    assert run("final", arm(160, 8, 0.3, living=150), arm(110, 5, 0.1))["verdict"]["D0_reward_world_viable"]
    none_in_reference = run("final", arm(160, 8, 0.3), ([row(s, 0.0, 5 + s % 2) for s in range(200)], arm(0, 5, 0.1)[1]))
    assert none_in_reference["energy_received_ratio"] is None and none_in_reference["verdict"]["T1_more_food_arrives"]


def test_the_ratio_bar_is_exact():
    # Exactly 1.25 times on the totals passes; just below fails.
    reward = ([row(s, 125.0, 8) for s in range(200)], arm(0, 0, 0.3)[1])
    reference = ([row(s, 100.0, 5) for s in range(200)], arm(0, 0, 0.1)[1])
    assert run("final", reward, reference)["verdict"]["T1_more_food_arrives"]
    reward[0][0]["energy_received"] = 124.0
    assert not run("final", reward, reference)["verdict"]["T1_more_food_arrives"]


def test_the_tested_children_are_the_cohort_and_all_is_reported():
    # Cohort equal, all children higher: T2 fails, the reported measure shows the rise.
    result = run("final", arm(160, 5, 0.3, all_kids=9), arm(110, 5, 0.1, all_kids=5))
    assert not result["verdict"]["T2_more_children"]
    assert result["children_all_difference"]["difference"] > 3.5


def test_pairing_needs_the_same_seeds():
    reward, reference = arm(160, 8, 0.3), arm(110, 5, 0.1)
    reference[0].reverse()
    with pytest.raises(ValueError):
        run("final", reward, reference)


def test_the_early_boundaries():
    # Speed exactly 0.12 is not under the line; 50 of 100 lasting is not under 50.
    at_line = arm(100, 5, 0.12, n=100)
    for moved in at_line[1]:
        moved["cells"]["100_to_200|loaded"] = [10, 1.2, 0.0]
    assert not run("early", at_line, arm(110, 5, 0.05, n=100))["verdict"]["kill"]
    assert not run("early", arm(150, 5, 0.3, n=100, living=49), arm(110, 5, 0.05, n=100, living=50))["verdict"]["kill"]


def test_a_positive_difference_with_an_interval_through_zero_is_not_more_children():
    rng_rows = [row(s, 160.0, 8 if s % 2 else 0) for s in range(200)]  # mean 4, wide spread
    reference = ([row(s, 100.0, 5 if s % 4 == 0 else 3) for s in range(200)], arm(0, 0, 0.1)[1])
    rng_rows[0]["children"]["cohort"]["independent"] = 9
    result = run("final", (rng_rows, arm(0, 0, 0.3)[1]), reference)
    d = result["children_difference"]
    assert d["difference"] > 0 and d["ci95"][0] <= 0 and not result["verdict"]["T2_more_children"]


def test_the_bootstrap_is_paired():
    reward = [row(s, 0.0, 10 * (s % 7) + 2) for s in range(200)]
    reference = [row(s, 0.0, 10 * (s % 7)) for s in range(200)]
    d = check.difference(reward, reference, check.children, np.random.default_rng(0))
    assert d["difference"] == 2.0 and d["ci95"] == [2.0, 2.0]


def fake_run(tmp_path, name, arm_name, stage="final", ppo_change=None):
    """A checkpoint folder with the settings train.py saves beside it."""
    import json

    from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.config.config_ppo import config_ppo

    run_dir = tmp_path / name
    checkpoint = run_dir / "checkpoint" if stage == "final" else run_dir / "checkpoint" / "iter_000300"
    checkpoint.mkdir(parents=True)
    (run_dir / "source_code").mkdir()
    ppo = {**config_ppo, "iterations": 1000, "num_env_runners": 14, "init_checkpoint": None, "frozen_policies": [], **(ppo_change or {})}
    settings = {"config_env": dict(config_env, **check.arm_settings(arm_name)), "config_ppo": ppo}
    (run_dir / "source_code" / "settings.json").write_text(json.dumps(settings))
    return checkpoint


def write_pair(tmp_path, checkpoint, pair, stage, summary_change=None, return_checkpoint=None):
    import json

    summary = {"checkpoint": str(checkpoint), "settings": "base", "overrides": {},
               "per_episode": [{"seed": s} for s in check.SEEDS[(pair, stage)]], **(summary_change or {})}
    returned = {"checkpoint": str(return_checkpoint or checkpoint), "per_episode": [{"seed": s} for s in check.RETURN_SEEDS[(pair, stage)]]}
    a, b = tmp_path / "summary.json", tmp_path / "return.json"
    a.write_text(json.dumps(summary))
    b.write_text(json.dumps(returned))
    return a, b


def test_load_accepts_the_registered_run_and_refuses_others(tmp_path):
    good = fake_run(tmp_path, "good", "reward")
    rows, moves_ = check.load(*write_pair(tmp_path, good, 1, "final"), "reward", 1, "final")
    assert len(rows) == 200 and len(moves_) == 100
    with pytest.raises(ValueError):  # trained with the other arm's settings
        check.load(*write_pair(tmp_path, good, 1, "final"), "reference", 1, "final")
    with pytest.raises(ValueError):  # the early stage expects iteration 300
        check.load(*write_pair(tmp_path, good, 1, "final"), "reward", 1, "early")
    with pytest.raises(ValueError):  # pair 2's seeds
        check.load(*write_pair(tmp_path, good, 1, "final"), "reward", 2, "final")
    with pytest.raises(ValueError):  # played with overrides
        check.load(*write_pair(tmp_path, good, 1, "final", {"overrides": {"dependency_cost": 0.005}}), "reward", 1, "final")
    with pytest.raises(ValueError):  # seeds reordered
        check.load(*write_pair(tmp_path, good, 1, "final", {"per_episode": [{"seed": s} for s in reversed(check.SEEDS[(1, "final")])]}), "reward", 1, "final")
    other = fake_run(tmp_path, "other", "reward")
    with pytest.raises(ValueError):  # summary and movement of different checkpoints
        check.load(*write_pair(tmp_path, good, 1, "final", return_checkpoint=other), "reward", 1, "final")
    warm = fake_run(tmp_path, "warm", "reward", ppo_change={"init_checkpoint": "/somewhere"})
    with pytest.raises(ValueError):  # not trained from scratch
        check.load(*write_pair(tmp_path, warm, 1, "final"), "reward", 1, "final")
    early = fake_run(tmp_path, "early", "reference", stage="early")
    assert len(check.load(*write_pair(tmp_path, early, 1, "early"), "reference", 1, "early")[0]) == 100
