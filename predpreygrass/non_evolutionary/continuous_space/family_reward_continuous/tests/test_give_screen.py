"""The give screen's rules and verdict (analysis/give_screen.py)."""

import numpy as np
import pytest

from predpreygrass.non_evolutionary.continuous_space.family_reward_continuous.analysis.give_screen import gain, gives, verdict
from predpreygrass.non_evolutionary.continuous_space.family_reward_continuous.environment import PredPreyGrassContinuous
from predpreygrass.non_evolutionary.continuous_space.family_reward_continuous.geometry import Vector


def world():
    env = PredPreyGrassContinuous({"predator_count": 9, "family_predator_count": 3, "give_predator": True})
    env.reset(seed=0)
    for index, animal in enumerate(env.predators):
        animal.position = Vector(60 + 80 * index, 100)
    return env


def test_rules():
    env = world()
    giver, member = env.predators[0:2]
    assert gives(env, giver, "always") and not gives(env, giver, "never")
    # Nobody in range: the rules that look at the receiver do not give.
    assert env.receiver_of(giver) is None
    assert not gives(env, giver, "hungrier") and not gives(env, giver, "rescue")
    giver.position, member.position = Vector(400, 300), Vector(400, 340)
    assert env.receiver_of(giver) is member
    giver.energy, member.energy = 8.0, 6.0
    assert gives(env, giver, "hungrier") and not gives(env, member, "hungrier")
    assert not gives(env, giver, "rescue")
    member.energy = 2.4
    assert gives(env, giver, "rescue")
    member.energy = 2.5
    assert not gives(env, giver, "rescue")
    giver.energy = member.energy = 6.0
    assert not gives(env, giver, "hungrier")
    with pytest.raises(ValueError):
        gives(env, giver, "sometimes")


def rows(births):
    return [{"predator_births": b} for b in births]


def test_gain_and_verdict():
    reference = rows([10] * 100)
    result = gain(reference, rows([12] * 100), np.random.default_rng(0))
    assert result["gain"] == pytest.approx(0.2) and result["low"] == pytest.approx(0.2) and result["high"] == pytest.approx(0.2)
    noisy = gain(rows([0, 20] * 50), rows([0, 23] * 50), np.random.default_rng(0))
    assert noisy["gain"] == pytest.approx(0.15) and noisy["low"] < 0 < noisy["high"]
    assert gain(rows([0] * 10), rows([1] * 10), np.random.default_rng(0)) == {"gain": None, "low": 0.0, "high": 0.0}
    # Registered: a resample without births in the reference counts as 0.
    mixed = gain(rows([0, 2]), rows([3, 3]), np.random.default_rng(0))
    assert mixed["gain"] == pytest.approx(2.0) and mixed["low"] == 0.0 and mixed["high"] == pytest.approx(2.0)

    def report(births, coexist):
        return {"never": {"coexist": 150, "episodes": 200}, "rule": {"coexist": coexist, "births": births}}

    met = {"gain": 0.12, "low": 0.01, "high": 0.2}
    assert verdict(report(met, 130), "rule") == {"H1_births": True, "H2_coexistence": True, "passed": True}
    assert verdict(report(met, 129), "rule")["H2_coexistence"] is False
    assert verdict(report({"gain": 0.09, "low": 0.01, "high": 0.2}, 150), "rule")["passed"] is False
    assert verdict(report({"gain": 0.12, "low": -0.01, "high": 0.2}, 150), "rule")["H1_births"] is False
    assert verdict(report({"gain": None, "low": 0.0, "high": 0.0}, 150), "rule")["H1_births"] is False
