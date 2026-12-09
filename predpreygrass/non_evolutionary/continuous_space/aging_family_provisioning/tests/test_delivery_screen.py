"""The delivery screen (RESULTS.md, section 19): the arms and the check."""

import json

import numpy as np
import pytest

from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis import delivery_screen as ds
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.config.config_env import TRAIN_FATHERS, config_env
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.environment import DEFAULT_CONFIG, PredPreyGrassContinuous


def test_the_arms_are_the_registered_ones():
    assert ds.SEEDS == list(range(70000, 70200))
    assert ds.WORLDS == {"W1": {}, "W2": {"dependency_cost": 0.01}, "W3": {"dependency_carry_speed": 0.70}}
    assert ds.LEVELS == {
        "L0": {"predator_father_provisioning_void": True},
        "L1": {},
        "L2": {"predator_father_provisioning_range": None, "predator_father_provisioning_carry": False},
    }
    assert (ds.VIABLE, ds.FOOD_RATIO, ds.CHILD_RATIO, ds.RESAMPLES) == (150, 1.25, 1.10, 10_000)
    assert ds.QUANTILES == (1 / 120, 119 / 120)
    assert ds.CHECKPOINT.name == "checkpoint" and ds.CHECKPOINT.parent.name == "aging_continuous_2026-12-09_10-13-23_749675"


def test_the_trained_settings_are_those_of_the_reference_world():
    for key, value in ds.TRAINED.items():
        assert {**DEFAULT_CONFIG, **config_env, **TRAIN_FATHERS}[key] == value, key


def test_every_arm_builds():
    base = dict(config_env, **TRAIN_FATHERS)
    for world in ds.WORLDS:
        for level in ds.LEVELS:
            env = PredPreyGrassContinuous(dict(base, **ds.overrides(world, level)))
            env.reset(seed=0)
    l2 = PredPreyGrassContinuous(dict(base, **ds.overrides("W1", "L2")))
    assert l2.father_range is None and l2.father_carry is False
    assert PredPreyGrassContinuous(dict(base, **ds.overrides("W2", "L1"))).dependency["cost"] == 0.01


def test_the_play_command_passes_the_arm_as_set_values(monkeypatch):
    seen = {}
    monkeypatch.setattr(ds, "check_checkpoint", lambda: None)
    monkeypatch.setattr(ds.subprocess, "run", lambda command, check: seen.update(command=command, check=check))
    monkeypatch.setattr(ds, "path", lambda world, level: ds.Path("/nonexistent/x.json"))
    ds.play("W3", "L2", workers=4)
    command = seen["command"]
    assert seen["check"] is True
    sets = [command[i + 1] for i, part in enumerate(command) if part == "--set"]
    assert sets == ["dependency_carry_speed=0.7", "predator_father_provisioning_range=null", "predator_father_provisioning_carry=false"]
    assert command[command.index("--seed") + 1] == "70000" and command[command.index("--episodes") + 1] == "200"
    assert command[command.index("--settings") + 1] == "base"


def row(seed, kids=0, died=0, received=0.0, outcome="coexist", births=None):
    return {
        "seed": seed,
        "outcome": outcome,
        "physics_steps": 100,
        "predator_steps": 1000,
        "prey_steps": 5000,
        "predator_births": kids + died if births is None else births,
        "energy_eaten": 10.0,
        "energy_offered": received + 1.0,
        "energy_handed_over": received + 0.5,
        "energy_received": received,
        "children": {"cohort": {"independent": kids, "hungry": died, "orphaned": 0, "unresolved": 0}},
    }


def world(l0, l1, l2):
    return {"L0": l0, "L1": l1, "L2": l2}


def arm(kids, received, coexist=200, n=200, spread=True):
    rows = []
    for i in range(n):
        k = kids + ((i % 3) - 1 if spread else 0)
        rows.append(row(i, kids=max(k, 0), received=received, outcome="coexist" if i < coexist else "predators_extinct"))
    return rows


def test_a_world_passes_only_with_viability_more_food_and_more_children():
    rng = np.random.default_rng(0)
    good = ds.judge(world(arm(5, 0), arm(10, 100), arm(12, 130)), rng)
    assert good["tests"] == {"V_viable": True, "M_more_food": True, "C_more_children": True} and good["passes"]
    assert good["children_L2_minus_L1"]["quantiles"] == [1 / 120, 119 / 120]
    # Not viable: 149 of 200.
    assert not ds.judge(world(arm(5, 0), arm(10, 100), arm(12, 130, coexist=149)), rng)["tests"]["V_viable"]
    assert ds.judge(world(arm(5, 0), arm(10, 100), arm(12, 130, coexist=150)), rng)["tests"]["V_viable"]
    # Food up by less than a quarter.
    assert not ds.judge(world(arm(5, 0), arm(10, 100), arm(12, 124)), rng)["tests"]["M_more_food"]
    # Children up by less than 10%, although the interval is above 0.
    small = ds.judge(world(arm(5, 0), arm(10, 100, spread=False), arm(10.9, 130, spread=False)), rng)
    assert small["children_L2_minus_L1"]["interval"][0] > 0 and not small["tests"]["C_more_children"]
    # Children equal: not more.
    assert not ds.judge(world(arm(5, 0), arm(10, 100), arm(10, 130)), rng)["tests"]["C_more_children"]


def test_no_food_in_both_arms_is_not_more_food():
    rng = np.random.default_rng(0)
    assert not ds.judge(world(arm(5, 0), arm(10, 0), arm(12, 0)), rng)["tests"]["M_more_food"]
    assert ds.judge(world(arm(5, 0), arm(10, 0), arm(12, 1)), rng)["tests"]["M_more_food"]


def test_the_children_counted_are_the_cohort_and_extinction_episodes_count():
    rows = [row(0, kids=4, died=2), row(1, kids=0, died=0, outcome="predators_extinct")]
    rows[0]["children"]["all"] = {"independent": 99}
    d = ds.describe(rows)
    assert d["children_independent_per_episode"] == 2.0
    assert d["share_of_children_died_of_known_fates"] == pytest.approx(2 / 6)
    assert d["coexist"] == 1 and d["outcomes"] == {"coexist": 1, "predators_extinct": 1}
    assert d["handed_over_not_received_per_episode"] == 0.5 and d["discarded_without_recipient_per_episode"] == 0.5


def test_the_verdict_names_the_passing_worlds():
    passing = world(arm(5, 0), arm(10, 100), arm(12, 130))
    failing = world(arm(5, 0), arm(10, 100), arm(10, 130))
    report = ds.verdict({"W1": failing, "W2": passing, "W3": failing})
    assert report["passing_worlds"] == ["W2"] and report["passed"]
    assert not ds.verdict({"W1": failing, "W2": failing, "W3": failing})["passed"]


def test_load_refuses_other_settings_or_seeds(tmp_path, monkeypatch):
    monkeypatch.setattr(ds, "RESULTS", tmp_path)
    summary = {"checkpoint": str(ds.CHECKPOINT), "settings": "base", "overrides": ds.overrides("W2", "L0"), "per_episode": [{"seed": s} for s in ds.SEEDS]}
    ds.path("W2", "L0").write_text(json.dumps(summary))
    assert len(ds.load("W2", "L0")) == 200
    for change in ({"overrides": {}}, {"settings": "TRAIN_FATHERS"}, {"checkpoint": "/elsewhere"}, {"per_episode": [{"seed": s} for s in ds.SEEDS[:-1]]}):
        ds.path("W2", "L0").write_text(json.dumps(dict(summary, **change)))
        with pytest.raises(ValueError):
            ds.load("W2", "L0")


def test_the_ratio_bars_are_exact_at_the_boundary():
    rng = np.random.default_rng(0)
    # Exactly 10% more children (50 -> 55) and exactly 25% more food: both pass.
    exact = ds.judge(world(arm(5, 0), arm(50, 100, spread=False), arm(55, 125, spread=False)), rng)
    assert exact["tests"] == {"V_viable": True, "M_more_food": True, "C_more_children": True}
    # Just below either bar: fails.
    assert not ds.judge(world(arm(5, 0), arm(50, 100, spread=False), arm(55, 124.999, spread=False)), rng)["tests"]["M_more_food"]
    below = [row(i, kids=55 if i else 54, received=125) for i in range(200)]
    assert not ds.judge(world(arm(5, 0), arm(50, 100, spread=False), below), rng)["tests"]["C_more_children"]


def test_c_needs_the_lower_end_strictly_above_zero():
    rng = np.random.default_rng(0)
    # One seed with 30 more children and 199 with the same: the observed rise
    # passes 10%, but most resamples miss that seed, so the lower end is 0.
    l1 = [row(i, kids=1, received=100) for i in range(200)]
    l2 = [row(i, kids=31 if i == 0 else 1, received=130) for i in range(200)]
    result = ds.judge(world(arm(1, 0), l1, l2), rng)
    assert result["children_L2_minus_L1"]["interval"][0] == 0.0
    assert not result["tests"]["C_more_children"]


def test_the_bootstrap_pairs_episodes_by_seed():
    # Paired differences are constant (L2 = L1 + 2 on every seed) although the
    # arms vary a lot from seed to seed: a paired interval is exactly [2, 2].
    l1 = [row(i, kids=10 * (i % 7)) for i in range(200)]
    l2 = [row(i, kids=10 * (i % 7) + 2) for i in range(200)]
    d = ds.difference(l2, l1, ds.children, np.random.default_rng(0), ds.QUANTILES)
    assert d["difference"] == 2.0 and d["interval"] == [2.0, 2.0]


def test_check_checkpoint_accepts_the_reference_and_refuses_others(monkeypatch):
    from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning import checkpoints

    ds.check_checkpoint()  # the real checkpoint
    saved = checkpoints.checkpoint_env_config(ds.CHECKPOINT)
    for change in ({"dependency_cost": 0.01}, {"predator_father_provisioning_carry": False}, {"predator_father_handover_reward": 1.0}):
        monkeypatch.setattr(checkpoints, "checkpoint_env_config", lambda _, change=change: dict(saved, **change))
        with pytest.raises(ValueError):
            ds.check_checkpoint()
