"""Pair bonding, step 5 (RESULTS.md, section 22): the speed of staying, free
staying, their records, the paired statistic and the futility gate."""

import json

import numpy as np
import pytest

from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis import pair_bonding_gentle as gentle
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis import pair_bonding_screen as screen
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis import pair_bonding_stays as stays
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.config.config_env import SEXES
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.environment import PredPreyGrassContinuous
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.geometry import Vector
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.tests.test_pair_bonding import child, stop
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.tests.test_pair_bonding_stays import _data, _row
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.tests.test_pair_bonding_stays import world as stays_world


def _placed(distance=400.0, load=0.0, **extra):
    """f0 carries a child of m1, a staying provider, at the given distance;
    the others far away."""
    env = stays_world(**extra)
    f0, m1, f2, m3 = env.predators
    f0.position = Vector(300.0, 300.0)
    m1.position = Vector(300.0 + distance, 300.0)
    f2.position = Vector(800.0, 800.0)
    m3.position = Vector(800.0, 900.0)
    f0.dependents = [child(m1, age=5)]
    m1.load = load
    for animal in (f0, m1):
        animal.energy = 20.0
    return env, f0, m1


def test_off_by_default_and_validated():
    env = PredPreyGrassContinuous(dict(SEXES))
    assert env.stay_speed == 1.0 and env.stay_free is False
    for bad in (0, -0.5, 1.5, "half", True, float("nan")):
        with pytest.raises(ValueError, match="predator_male_stay_speed"):
            PredPreyGrassContinuous(dict(SEXES, **stays.EXTRA, predator_male_stay_speed=bad))
    for bad in (1, "yes", None):
        with pytest.raises(ValueError, match="predator_male_stay_free"):
            PredPreyGrassContinuous(dict(SEXES, **stays.EXTRA, predator_male_stay_free=bad))
    for extra in ({"predator_male_stay_speed": 0.5}, {"predator_male_stay_free": True}):
        with pytest.raises(ValueError, match="need predator_male_stay_range"):
            PredPreyGrassContinuous(dict(SEXES, **screen.EXTRA, **extra))
    for arm in gentle.ARMS.values():
        PredPreyGrassContinuous(dict(SEXES, **arm))


def _speed_after(steps, **extra):
    env, f0, m1 = _placed(**extra)
    stop(env, steps)
    return env, m1


def test_a_staying_male_heads_for_her_at_the_asked_fraction_of_his_top_speed():
    env, m1 = _speed_after(15)
    top = m1.max_speed
    assert m1.velocity.mag() == pytest.approx(top, rel=1e-6)
    env, m1 = _speed_after(15, predator_male_stay_speed=0.5)
    assert m1.velocity.mag() == pytest.approx(0.5 * top, rel=1e-6)
    assert m1.velocity.x < 0 and abs(m1.velocity.y) < 1e-9
    assert env.stay_cost_log[m1.id][0] == 15


def test_a_loaded_provider_is_not_in_a_staying_step_and_heads_home_at_top_speed():
    env, f0, m1 = _placed(load=5.0, predator_male_stay_speed=0.5, predator_male_stay_free=True)
    before = m1.energy
    stop(env, 15)
    assert m1.load > 0  # still too far to hand over
    assert m1.velocity.mag() == pytest.approx(m1.max_speed, rel=1e-6)
    assert m1.id not in env.stay_cost_log
    paid = env.resting_cost["predator"] * 15
    assert before - m1.energy > paid + 1e-6  # movement was charged


def test_free_staying_charges_the_resting_cost_only_and_only_in_staying_steps():
    paid, free = _placed(), _placed(predator_male_stay_free=True)
    for env, f0, m1 in (paid, free):
        stop(env)
    (env_p, f0_p, m1_p), (env_f, f0_f, m1_f) = paid, free
    resting = env_p.resting_cost["predator"]
    movement = env_p.speed_cost["predator"] * m1_p.velocity.mag()
    assert movement > 0
    assert 20.0 - m1_p.energy == pytest.approx(resting + movement)
    assert 20.0 - m1_f.energy == pytest.approx(resting)
    assert env_p.stay_cost_log[m1_p.id] == [1, pytest.approx(movement)]
    assert env_f.stay_cost_log[m1_f.id] == [1, 0.0]
    assert m1_f.position.x == pytest.approx(m1_p.position.x)  # the same move
    assert f0_f.energy == pytest.approx(f0_p.energy)  # nobody else changes
    # Within the range he is not in a staying step and pays for moving.
    env, f0, m1 = _placed(distance=50.0, predator_male_stay_free=True)
    m1.velocity = Vector(1.0, 0.0)
    stop(env)
    assert m1.id not in env.stay_cost_log
    assert 20.0 - m1.energy > resting + 1e-9


def test_arm_r_is_section_18s_rule():
    a, b = _placed(), _placed(predator_male_stay_speed=1.0, predator_male_stay_free=False)
    for env, _, _ in (a, b):
        stop(env, 10)
    assert [(p.position.x, p.position.y, p.energy) for p in a[0].predators] == [
        (p.position.x, p.position.y, p.energy) for p in b[0].predators
    ]
    assert gentle.ARMS["R"] == stays.EXTRA


def test_the_staying_cost_is_reset_with_the_episode():
    env, f0, m1 = _placed()
    stop(env)
    assert env.stay_cost_log
    env.reset(seed=0)
    assert env.stay_cost_log == {} and env.staying_now == set()


# --- The analysis -------------------------------------------------------


def _row_with_cost(seed=1):
    row = _row(seed)
    row["stay_cost"] = {"a": [4, 1.5]}
    return row


def test_check_rejects_staying_costs_of_males_that_do_not_stay():
    gentle.check(_row_with_cost())
    row = _row_with_cost()
    row["stay_cost"]["b"] = [1, 0.1]  # a leaving provider
    with pytest.raises(ValueError, match="staying-cost"):
        gentle.check(row)
    row = _row_with_cost()
    row["stay_cost"]["x"] = [1, 0.1]  # not a counted male
    with pytest.raises(ValueError, match="staying-cost"):
        gentle.check(row)


def test_the_bootstrap_draws_the_same_seeds_in_every_arm():
    data = _data(scale_sp=1.0)
    boot = gentle.paired_boot({"R": data, "H": data.copy(), "F": data.copy()})
    assert np.array_equal(boot["R"], boot["H"]) and np.array_equal(boot["R"], boot["F"])
    assert np.allclose(gentle.w(boot["F"], boot["R"]), 1.0)
    assert boot["R"].shape == (screen_resamples(), len(gentle.COLUMNS))


def screen_resamples():
    from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis.pair_bonding_mothers import RESAMPLES

    return RESAMPLES


def _tables(h=1.0, f=1.0, episodes=40):
    return {"R": _data(1.0, episodes), "H": _data(h, episodes), "F": _data(f, episodes)}


def _first_w(tables, arm):
    sums = {a: d[: gentle.FIRST].sum(axis=0) for a, d in tables.items()}
    return float(gentle.w(sums[arm], sums["R"]))


def test_the_futility_rule_stops_only_when_both_ratios_are_below_the_bar(monkeypatch):
    monkeypatch.setattr(gentle, "FIRST", 20)
    assert gentle.futility(_tables())["kill"] is True
    assert gentle.futility(_tables(h=1.5))["kill"] is False
    assert gentle.futility(_tables(f=1.5))["kill"] is False
    t = _tables()
    t["R"][:, gentle.COLUMNS.index(f"C_{stays.LP}")] = 0  # S in R cannot be computed
    out = gentle.futility(t)
    assert out["W_F"] is None and out["W_H"] is None and out["kill"] is True
    # Exactly at the bar goes on.
    t = _tables()
    monkeypatch.setattr(gentle, "FUTILITY_BAR", _first_w(t, "F"))
    assert gentle.futility(t)["kill"] is False


def test_the_verdicts_are_met_not_met_and_not_answered_as_registered():
    t = _tables(h=1.5, f=1.5)
    out = gentle.verdict(t, gentle.paired_boot(t))
    assert out["T0"] and out["T1"] == out["T2"] == out["T3"] == "met"
    t = _tables(h=1.0, f=1.5)
    out = gentle.verdict(t, gentle.paired_boot(t))
    assert out["T1"] == "met" and out["T2"] == "not met" and out["T3"] == "not met"
    t = _tables(h=1.5, f=1.5, episodes=10)  # 300 children per kind: too few
    out = gentle.verdict(t, gentle.paired_boot(t))
    assert not out["T0"] and out["T1"] == out["T2"] == out["T3"] == "not answered"
    t = _tables(h=1.5, f=1.5)
    t["R"][:, gentle.COLUMNS.index(f"C_{stays.LP}")] = 0
    t["R"][0, gentle.COLUMNS.index(f"C_{stays.LP}")] = 600  # T0 holds; S_R is 0 in some resamples
    out = gentle.verdict(t, gentle.paired_boot(t))
    assert out["T0"] and out["T1"] == "not answered" and out["T3"] == "met"


def test_the_bars_are_inclusive():
    assert gentle._test(1.20, [1.01, 1.4], gentle.MIN_W) == "met"
    assert gentle._test(1.1999, [1.01, 1.4], gentle.MIN_W) == "not met"
    assert gentle._test(1.5, [1.0, 1.9], gentle.MIN_W) == "not met"  # lower end must exceed 1
    assert gentle._test(1.10, [1.001, 1.2], gentle.MIN_S_H) == "met"
    assert gentle._test(None, [1.1, 1.2], gentle.MIN_W) == "not answered"
    assert gentle._test(1.5, None, gentle.MIN_W) == "not answered"


def test_main_gives_no_verdict_without_a_futility_check_that_lets_the_run_go_on(tmp_path, monkeypatch):
    monkeypatch.setattr(gentle, "RESULTS", tmp_path)
    assert gentle.main()["T1"] == "not answered"
    check = tmp_path / "pair_bonding_gentle_interim.json"
    check.write_text(json.dumps({"episodes": 500, "W_F": 1.0, "W_H": 1.0, "bar": 1.05, "kill": True}))
    out = gentle.main()
    assert out["T1"] == out["T2"] == out["T3"] == "stopped early; not evaluated"
    check.write_text(json.dumps({"episodes": 100, "W_F": 1.3, "W_H": 1.0, "bar": 1.05, "kill": False}))
    out = gentle.main()  # not made on the registered part
    assert out["T1"] == "not answered" and out["note"] == "invalid futility check"
    check.write_text(json.dumps({"episodes": 500, "W_F": 1.3, "W_H": 1.0, "bar": 1.05, "kill": False}))
    with pytest.raises(FileNotFoundError):
        gentle.main()  # goes on to the table, which does not exist here


def test_main_recomputes_the_futility_check_from_the_stored_table(tmp_path, monkeypatch):
    monkeypatch.setattr(gentle, "RESULTS", tmp_path)
    monkeypatch.setattr(gentle, "SEEDS", list(range(40)))
    monkeypatch.setattr(gentle, "FIRST", 20)
    t = _tables(h=1.5, f=1.0)
    table = {"seeds": list(range(40)), "columns": gentle.COLUMNS, "arms": {a: d.astype(int).tolist() for a, d in t.items()}}
    (tmp_path / "pair_bonding_gentle_table.json").write_text(json.dumps(table))
    stored = {a: np.array(table["arms"][a], dtype=float) for a in t}
    right = gentle.futility(stored)
    check = tmp_path / "pair_bonding_gentle_interim.json"
    check.write_text(json.dumps(dict(right, episodes=20, W_H=right["W_H"] + 0.1)))  # stale
    with pytest.raises(ValueError, match="futility"):
        gentle.main()
    check.write_text(json.dumps(dict(right, episodes=20)))
    out = gentle.main()
    assert out["T2"] in ("met", "not met") and out["interim"]["W_H"] == right["W_H"]
    table["seeds"] = list(range(1, 41))
    (tmp_path / "pair_bonding_gentle_table.json").write_text(json.dumps(table))
    with pytest.raises(ValueError, match="registered table"):
        gentle.main()
    table["seeds"] = list(range(40))
    del table["arms"]["F"]
    (tmp_path / "pair_bonding_gentle_table.json").write_text(json.dumps(table))
    with pytest.raises(ValueError, match="registered table"):
        gentle.main()
    # A table whose first part says stop gives no verdict, even with a go-ahead.
    t = _tables()
    table = {"seeds": list(range(40)), "columns": gentle.COLUMNS, "arms": {a: d.astype(int).tolist() for a, d in t.items()}}
    (tmp_path / "pair_bonding_gentle_table.json").write_text(json.dumps(table))
    stored = {a: np.array(table["arms"][a], dtype=float) for a in t}
    check.write_text(json.dumps(dict(gentle.futility(stored), episodes=20, kill=False)))
    with pytest.raises(ValueError, match="futility"):
        gentle.main()


def test_load_refuses_another_arms_settings_or_seeds(tmp_path, monkeypatch):
    from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.measure_lifespans import BE01

    monkeypatch.setattr(gentle, "RESULTS", tmp_path)
    monkeypatch.setattr(gentle, "SEEDS", [1, 2])
    monkeypatch.setattr(gentle, "FIRST", 1)
    summary = {
        "settings": "SEXES",
        "overrides": dict(SEXES, **gentle.ARMS["H"]),
        "checkpoint": str(BE01),
        "per_episode": [_row_with_cost(1)],
    }
    path = tmp_path / "pair_bonding_gentle_H_part1.json"
    path.write_text(json.dumps(summary))
    assert len(gentle.load("H", 1)) == 1
    (tmp_path / "pair_bonding_gentle_F_part1.json").write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="arm F"):
        gentle.load("F", 1)
    summary["per_episode"] = [_row_with_cost(2)]
    path.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="seeds"):
        gentle.load("H", 1)
    summary["per_episode"] = [_row_with_cost(1)]
    summary["checkpoint"] = "/elsewhere/other/checkpoint"
    path.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="BE-01"):
        gentle.load("H", 1)


def test_staying_summary():
    rows = [_row_with_cost(1), _row_with_cost(2)]
    out = gentle.staying(rows)[stays.SP]
    assert out["males"] == 2 and out["staying_steps_per_male"] == 4
    assert out["movement_energy_per_staying_step"] == pytest.approx(1.5 / 4)
    assert out["share_of_steps_with_a_child_farther_than_the_range"] == pytest.approx(0.4)
    assert gentle.staying(rows)[stays.SK]["staying_steps_per_male"] == 0


def test_a_loaded_staying_male_is_not_in_a_staying_step_without_the_delivery_steering():
    env, f0, m1 = _placed(load=5.0, predator_male_stay_speed=0.5, predator_male_stay_free=True, predator_father_provisioning_steer=False)
    stop(env, 15)
    assert m1.load > 0 and m1.id not in env.stay_cost_log
    assert m1.velocity.mag() == pytest.approx(m1.max_speed, rel=1e-6)  # still sent to her, at top speed


def test_staying_steps_are_counted_only_while_he_is_too_far_and_only_for_staying_males():
    env, f0, m1 = _placed(predator_male_stay_free=True)
    m3 = env.predators[3]
    m3.kind = "leaving_provider"
    f2 = env.predators[2]
    f2.dependents = [child(m3, age=5)]
    m3.position = Vector(800.0, 1000.0)  # 200 from f2: too far, but he does not stay
    stop(env)
    assert env.stay_cost_log[m1.id][0] == 1 and m3.id not in env.stay_cost_log
    m1.position = Vector(350.0, 300.0)  # now within the range
    m1.velocity = Vector(4.0, 0.0)
    before = m1.energy
    stop(env)
    assert env.stay_cost_log[m1.id][0] == 1  # not a staying step
    charged = env.resting_cost["predator"] + env.speed_cost["predator"] * m1.velocity.mag()
    assert m1.velocity.mag() > 0 and before - m1.energy == pytest.approx(charged)  # movement charged again
    m1.position = Vector(700.0, 300.0)  # too far again
    stop(env)
    assert env.stay_cost_log[m1.id] == [2, 0.0]
