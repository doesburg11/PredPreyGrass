"""The aging rules: age, deaths of old age, the fertile window, the
slowing top speed and satiation."""

import numpy as np
import pytest

from predpreygrass.non_evolutionary.continuous_space.aging_continuous.config.config_env import AGING, gompertz_base
from predpreygrass.non_evolutionary.continuous_space.aging_continuous.environment import PredPreyGrassContinuous
from predpreygrass.non_evolutionary.continuous_space.aging_continuous.geometry import Vector

STOP = 47  # an action with speed 0


def run(env, seed, decisions, action=None):
    """Random actions (or one fixed action) until the episode ends."""
    rng = np.random.default_rng(seed)
    env.reset(seed=seed)
    for _ in range(decisions):
        actions = {agent: int(rng.integers(48)) if action is None else action for agent in sorted(env.active)}
        obs, _, terms, truncs, infos = env.step(actions)
        for values in obs.values():
            assert np.all(np.abs(values) <= 1)
        if terms["__all__"] or truncs["__all__"]:
            break
    return infos


def test_off_by_default_ages_count_physics_steps():
    env = PredPreyGrassContinuous()
    env.reset(seed=3)
    assert all(a.age == 0 for a in env.predators + env.prey)
    env.step({agent: STOP for agent in env.active})
    founders = [a for a in env.predators + env.prey if int(a.id.split("_")[1]) < 8]
    assert founders and all(a.age == env.time_step for a in founders)
    assert all(a.max_speed == env.top_speed[a.species] for a in env.predators + env.prey)
    run(env, 3, 300)
    assert not any(cause == "died_of_age" for _, _, _, cause, _ in env.death_log)


def test_certain_death_of_old_age_ends_the_episode():
    env = PredPreyGrassContinuous({"aging_predator_mortality_base": 1.0})
    obs, _ = env.reset(seed=0)
    obs, _, terms, truncs, infos = env.step({agent: STOP for agent in obs})
    assert not env.predators and env.time_step == 1
    assert all(infos[f"predator_{i}"]["died_of_age"] and terms[f"predator_{i}"] for i in range(6))
    # Prey outlive the predators: the episode is over for them too.
    assert truncs["__all__"] or terms["__all__"]
    assert not env.active
    assert sorted(d[3] for d in env.death_log).count("died_of_age") == 6


class FixedDraw:
    """Stands in for the aging stream: every draw is the same number."""

    def __init__(self, value):
        self.value = value

    def random(self):
        return self.value


@pytest.mark.parametrize("age, dies", [(0, False), (990, False), (1010, True)])
def test_death_rate_doubles_with_age(age, dies):
    """Base 0.002 doubling every 1,000 steps: a draw of 0.004 kills from
    age 1,000 on, when the chance has doubled."""
    env = PredPreyGrassContinuous({"aging_predator_mortality_base": 0.002, "aging_predator_mortality_doubling": 1000.0})
    env.reset(seed=1)
    env.aging_rng = FixedDraw(0.004)
    env.action_repeat = 1
    for animal in env.predators:
        animal.age = age
    env.step({agent: STOP for agent in env.active})
    assert (not env.predators) is dies
    assert len(env.prey) >= 7  # prey have no deaths of old age here


def test_gompertz_base_puts_the_mode_at_the_modal_age():
    doubling, mode = 800.0, 7200.0
    base = gompertz_base(doubling, mode)
    ages = np.arange(0, 20000)
    hazard = np.minimum(1.0, base * 2.0 ** (ages / doubling))
    survival = np.concatenate(([1.0], np.cumprod(1 - hazard)[:-1]))
    assert abs(int(np.argmax(survival * hazard)) - mode) < 5


def fertility_env(**aging):
    config = {"predator_count": 1, "prey_count": 1}
    config.update({f"aging_predator_{key}": value for key, value in aging.items()})
    env = PredPreyGrassContinuous(config)
    env.reset(seed=0)
    predator, prey = env.predators[0], env.prey[0]
    predator.position, prey.position = Vector(100.0, 100.0), Vector(500.0, 500.0)
    return env, predator


def test_fertility_follows_the_window():
    env, predator = fertility_env(maturity_age=100, fertility_decline_start=300, fertility_end=500)
    for age, expected in ((0, 0.0), (99, 0.0), (100, 1.0), (300, 1.0), (400, 0.5), (499, 0.005), (500, 0.0), (9000, 0.0)):
        predator.age = age
        assert env._fertility(predator) == pytest.approx(expected)
    env, predator = fertility_env(fertility_end=500)  # a hard stop
    for age, expected in ((0, 1.0), (499, 1.0), (500, 0.0)):
        predator.age = age
        assert env._fertility(predator) == expected


@pytest.mark.parametrize("age, births", [(0, 0), (150, 1), (600, 0)])
def test_births_only_inside_the_window(age, births):
    env, predator = fertility_env(maturity_age=100, fertility_end=500)
    predator.age = age
    predator.energy = 20.0
    _, rewards, _, _, infos = env.step({agent: STOP for agent in env.active})
    assert len(env.predators) == 1 + births
    assert rewards["predator_0"] == 10.0 * births
    assert len(env.birth_log) == births
    if births:
        assert env.birth_log[0] == ("predator_0", "predator", age + 1, 0)


def test_failed_attempt_waits_and_costs_no_energy():
    """A failed attempt: no birth, no energy paid beyond living costs, and
    no new attempt until exactly fertility_retry_delay physics steps later."""
    env, predator = fertility_env(maturity_age=0, fertility_decline_start=0, fertility_end=2_000_000, fertility_retry_delay=40)
    predator.age = 1_000_000  # fertility 0.5
    predator.energy = 20.0
    env.action_repeat = 1
    env.aging_rng = FixedDraw(0.9)  # fails
    env.step({agent: STOP for agent in env.active})
    assert len(env.predators) == 1 and not env.birth_log
    assert predator.retry_at == 1 + 40
    assert predator.energy > 20.0 - 0.01
    env.aging_rng = FixedDraw(0.1)  # would succeed, if tried
    for _ in range(39):
        env.step({agent: STOP for agent in env.active})
        assert not env.birth_log
    env.step({agent: STOP for agent in env.active})
    assert env.time_step == 41 and len(env.birth_log) == 1
    assert env.birth_log[0][3] == 40


def test_nobody_dies_of_age_after_the_time_limit():
    env = PredPreyGrassContinuous(
        {"aging_predator_mortality_base": 1.0, "aging_prey_mortality_base": 1.0, "fix_episode_length": True, "max_time_steps": 1}
    )
    obs, _ = env.reset(seed=0)
    _, _, terms, truncs, infos = env.step({agent: STOP for agent in obs})
    assert truncs["__all__"] and not terms["__all__"]
    assert all(truncs[agent] and not terms[agent] for agent in obs)
    assert not env.death_log and not any("died_of_age" in info for info in infos.values())
    assert all(a.age == 1 for a in env.predators + env.prey)


def test_nobody_dies_of_age_after_the_last_predator_starved():
    env = PredPreyGrassContinuous({"predator_count": 1, "energy_predator_initial": 0.001, "aging_prey_mortality_base": 1.0})
    obs, _ = env.reset(seed=0)
    _, _, terms, truncs, infos = env.step({agent: STOP for agent in obs})
    assert terms["predator_0"] and infos["predator_0"]["starved"]
    assert len(env.prey) == 8 and all(truncs[a.id] and not terms[a.id] for a in env.prey)
    assert truncs["__all__"]
    # A starved animal's age counts the step it starved in.
    assert env.death_log == [("predator_0", "predator", 1, "starved", 0)]


def test_extreme_mortality_settings_mean_certain_death():
    env = PredPreyGrassContinuous({"aging_predator_mortality_base": 0.001, "aging_predator_mortality_doubling": 0.0001})
    obs, _ = env.reset(seed=0)
    env.step({agent: STOP for agent in obs})
    assert not env.predators
    # A tiny base rate at an age where 2 ** doublings alone would overflow.
    env = PredPreyGrassContinuous({"aging_predator_mortality_base": 1e-320, "aging_predator_mortality_doubling": 1.0})
    obs, _ = env.reset(seed=0)
    for animal in env.predators:
        animal.age = 1023
    env.action_repeat = 1
    env.step({agent: STOP for agent in obs})
    assert len(env.predators) == 6  # chance about 2 ** -39


def test_exposure_counts_physics_steps_per_stage():
    env, predator = fertility_env(maturity_age=4, fertility_end=6)
    predator.energy = 5.0
    env.step({agent: STOP for agent in env.active})  # 8 physics steps
    assert env.exposure["predator"] == {"immature": 3, "fertile": 2, "declining": 0, "post_fertile": 3}
    assert sum(env.exposure["prey"].values()) == 8


def test_kaplan_meier_with_censoring():
    from predpreygrass.non_evolutionary.continuous_space.aging_continuous.measure_lifespans import kaplan_meier

    marks = kaplan_meier(list(range(1, 10)) + [100], [True] * 9 + [False])
    assert marks["survival_50pct_age"] == 5 and marks["survival_10pct_age"] == 9
    marks = kaplan_meier(list(range(1, 25)), [True] * 24)
    assert marks["survival_50pct_age"] == 12 and marks["survival_25pct_age"] == 18
    # Early censoring: the three later deaths count for a third each.
    marks = kaplan_meier([1, 1, 5, 6, 7], [False, False, True, True, True])
    assert marks["survival_50pct_age"] == 6 and marks["survival_75pct_age"] == 5


def test_declining_fertility_lowers_the_birth_rate():
    """Half fertility with a long wait after a failure gives clearly fewer
    births than full fertility, from the same starting state."""
    births = {}
    for name, aging in (
        ("full", {}),
        ("half", {"fertility_decline_start": 0, "fertility_end": 2_000_000, "fertility_retry_delay": 60}),
    ):
        config = {"predator_count": 40, "prey_count": 1, "reproduction_max_predators": 100, "energy_predator_initial": 4.0}
        config.update({f"aging_predator_{key}": value for key, value in aging.items()})
        env = PredPreyGrassContinuous(config)
        env.reset(seed=5)
        for animal in env.predators:
            animal.age = 1_000_000  # fertility 0.5 in the "half" world
            animal.energy = 12.5
        env.prey[0].position = Vector(-1000.0, -1000.0)  # out of reach
        for _ in range(4):
            if env.active:
                env.step({agent: STOP for agent in env.active})
        births[name] = len(env.birth_log)
    assert births["full"] == 40  # everyone once
    assert 5 < births["half"] < 35


def test_top_speed_falls_between_the_two_ages():
    env = PredPreyGrassContinuous(
        {"aging_prey_speed_decline_start": 100, "aging_prey_speed_decline_end": 300, "aging_prey_speed_old_fraction": 0.5}
    )
    env.reset(seed=0)
    prey, predator = env.prey[0], env.predators[0]
    for age, expected in ((0, 6.0), (100, 6.0), (200, 4.5), (300, 3.0), (5000, 3.0)):
        prey.age = age
        env._set_speed(prey)
        assert prey.max_speed == pytest.approx(expected)
    predator.age = 5000
    env._set_speed(predator)
    assert predator.max_speed == 5


def test_old_animals_move_slower_and_observations_stay_in_range():
    env = PredPreyGrassContinuous(
        {
            "aging_prey_speed_decline_start": 0,
            "aging_prey_speed_decline_end": 40,
            "aging_prey_speed_old_fraction": 0.5,
            "predator_count": 1,
        }
    )
    env.reset(seed=2)
    env.predators[0].position = Vector(-1000.0, -1000.0)
    for _ in range(12):
        obs, *_ = env.step({agent: 0 for agent in env.active})  # full speed
        for values in obs.values():
            assert np.all(np.abs(values) <= 1)
    old = [a for a in env.prey if a.age >= 40]
    assert old and all(a.velocity.mag() <= 3.0 + 1e-9 for a in old)


def catch_env(satiation):
    env = PredPreyGrassContinuous({"predator_count": 1, "prey_count": 2, "energy_predator_satiation": satiation})
    env.reset(seed=0)
    predator, near, far = env.predators[0], env.prey[0], env.prey[1]
    predator.position, near.position, far.position = Vector(100.0, 100.0), Vector(110.0, 100.0), Vector(500.0, 500.0)
    for animal in (predator, near, far):
        animal.velocity = Vector(0.0, 0.0)
    return env, predator


@pytest.mark.parametrize("satiation, energy, caught", [(None, 23.9, True), (0.75, 17.9, True), (0.75, 18.0, False)])
def test_a_satiated_predator_does_not_catch(satiation, energy, caught):
    env, predator = catch_env(satiation)
    predator.energy = energy
    # One physics step: stop the decision from repeating the contact.
    env.action_repeat = 1
    env.threshold["predator"] = 100.0  # no births in this test
    env.step({agent: STOP for agent in env.active})
    assert ("prey_0" not in [a.id for a in env.prey]) is caught
    assert bool(env.meal_log) is caught
    if caught:
        assert env.meal_log[0][:3] == ("predator_0", 1, "fertile")
    assert [d[3] for d in env.death_log] == (["caught"] if caught else [])


def test_aging_world_is_reproducible():
    logs = []
    for _ in range(2):
        env = PredPreyGrassContinuous(AGING)
        run(env, 11, 400)
        logs.append((env.death_log, env.birth_log, env.meal_log, env.time_step))
    assert logs[0] == logs[1]
    assert logs[0][0] and logs[0][1]


def test_initial_ages_are_spread():
    env = PredPreyGrassContinuous(AGING)
    env.reset(seed=4)
    ages = [a.age for a in env.predators]
    assert len(set(ages)) > 1 and all(0 <= age <= 4000 for age in ages)
    assert all(0 <= a.age <= 300 for a in env.prey)


@pytest.mark.parametrize(
    "setting",
    [
        {"aging_predator_mortality_base": -0.1},
        {"aging_predator_mortality_base": 1.5},
        {"aging_prey_mortality_doubling": 0},
        {"aging_predator_fertility_decline_start": 100},
        {"aging_predator_maturity_age": 600, "aging_predator_fertility_end": 500},
        {"aging_predator_fertility_decline_start": 600, "aging_predator_fertility_end": 500},
        {"aging_predator_fertility_retry_delay": 0},
        {"aging_prey_speed_decline_start": 100},
        {"aging_prey_speed_decline_start": 300, "aging_prey_speed_decline_end": 300},
        {"aging_prey_speed_old_fraction": 0.0},
        {"aging_predator_initial_age_max": 1.5},
        {"energy_predator_satiation": 0.0},
        {"energy_predator_satiation": 1.2},
    ],
)
def test_invalid_aging_settings_are_rejected(setting):
    with pytest.raises(ValueError):
        PredPreyGrassContinuous(setting)
