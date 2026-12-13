import gzip
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from predpreygrass.evolutionary.discrete_space.stag_hunt_bystander_share import run as runner
from predpreygrass.evolutionary.discrete_space.stag_hunt_bystander_share.world import (
    ARMS,
    SHARES,
    ShareWorld,
    as_earlier_row,
    config_env,
    count_encounter,
    new_counters,
    prepare_copy,
    run_to_mark,
    simulate_seed,
)
from predpreygrass.evolutionary.discrete_space.stag_hunt_inherited_defectors import world as earlier

# Many predators, births and catches within a few steps.
EASY = {"energy_treshold_creation_predator": 4.5, "initial_energy_predator": 2.0, "energy_loss_per_step_predator": -0.5}
# A dense world in which random movers catch, ride and breed for some tens of steps (the prey then run out).
BUSY = {
    "n_initial_active_type_1_predator": 15, "n_initial_active_type_1_prey": 30, "n_initial_active_type_2_prey": 80,
    "grid_size": 20, "initial_num_grass": 180, "initial_energy_predator": 5.0, "energy_treshold_creation_predator": 7.0,
    "energy_loss_per_step_predator": 0.02, "energy_treshold_creation_prey": {"type_1_prey": 11.0, "type_2_prey": 1.7},
    "energy_loss_per_step_prey": {"type_1_prey": 0.02, "type_2_prey": 0.005},
}  # fmt: skip


def random_choice(observations, agents, policies):
    """Random moves; about one predator in four refuses. A fixed function of what is observed."""
    rng = np.random.default_rng(len(agents) + int(sum(o.sum() for o in observations.values())))
    return {a: [int(rng.integers(9)), int(rng.random() > 0.25)] if "predator" in a else int(rng.integers(9)) for a in agents}


def plain(row):
    return json.loads(json.dumps(row))


def world_with(energies, joins, prey_energy, share, cheaters=(), calculating=False):
    env = ShareWorld({**config_env, "n_initial_active_type_1_predator": len(energies)})
    env.reset(seed=3)
    env.team_capture_scavenger_fraction = share
    prey = next(a for a in env.prey_positions if a.startswith("type_1"))
    cells = [(9, 9), (9, 10), (9, 11), (11, 9), (11, 10)]
    env.agent_positions[prey] = env.prey_positions[prey] = (10, 10)
    env.agent_energies[prey] = prey_energy
    preds = sorted(env.predator_positions)
    for p, e, j, c in zip(preds, energies, joins, cells):
        env.agent_positions[p] = env.predator_positions[p] = c
        env.agent_energies[p] = e
        env.predator_join_intent[p] = j
    env.agents_just_ate.clear()
    env.opportunists = {preds[i] for i in cheaters}
    env.calculating = calculating
    for a in (prey, *preds):
        env._per_agent_step_deltas[a] = {"decay": 0.0, "move": 0.0, "eat": 0.0, "repro": 0.0}
    return env, prey, preds


@pytest.mark.parametrize("share", [0.3, 0.5, 0.9])
@pytest.mark.parametrize("joins", [[True] * 3, [True, True, False], [True, False, False], [False] * 3])
def test_payoff_matches_the_environment_at_every_share(share, joins):
    energies = [9.0, 6.0, 5.0]
    env, prey, preds = world_with(energies, joins, 8.0, share)
    caught = env._handle_team_capture(prey)
    _, _, prey_energy, seen, joined, recorded = env.encounters[0]
    assert caught == recorded == any(joins)
    expected = earlier.temptation(prey_energy, seen, joined, cost=0.2, fraction=share)
    for p, before, j in zip(preds, energies, joins):
        did, if_join, if_refuse = expected[p]
        assert did == j
        assert env.agent_energies[p] - before == pytest.approx(if_join if j else if_refuse)
    if joins == [True, True, False]:  # the refuser gets the whole share, the joiners split the rest
        assert env.agent_energies[preds[2]] - 5.0 == pytest.approx(8.0 * share)
        assert env.agent_energies[preds[0]] - 9.0 == pytest.approx(8.0 * (1 - share) / 2 - 0.2)


def test_calculator_steps_back_only_where_it_pays():
    def after(energies, share, cheaters, calculating=True):
        env, prey, preds = world_with(energies, [True] * len(energies), 8.0, share, cheaters, calculating)
        assert env._handle_team_capture(prey)
        return [env.agent_energies[p] - e for p, e in zip(preds, energies)], env.encounters[0][4], preds

    # Two joiners, each strong enough alone. Joining gives 8/2 - 0.2 = 3.8; refusing gives 8 x share.
    gains, joined, preds = after([9.0, 9.5], 0.3, [0])
    assert joined[preds[0]] and gains[0] == pytest.approx(3.8)  # 2.4 < 3.8: it joins
    gains, joined, preds = after([9.0, 9.5], 0.3, [0], calculating=False)
    assert not joined[preds[0]] and gains[0] == pytest.approx(2.4)  # the opportunist steps back and loses
    gains, joined, preds = after([9.0, 9.5], 0.5, [0])
    assert not joined[preds[0]] and gains[0] == pytest.approx(4.0)  # 4.0 > 3.8: it steps back
    assert gains[1] == pytest.approx(3.8)
    # Needed: the other joiner cannot catch the prey alone, so refusing gives nothing.
    gains, joined, preds = after([5.0, 6.0], 0.9, [0])
    assert joined[preds[0]] and gains[0] == pytest.approx(3.8)
    # Two calculators never both step back: the second is needed once the first has left.
    gains, joined, preds = after([9.0, 9.5], 0.9, [0, 1])
    assert sum(joined.values()) == 1 and not joined[preds[0]]
    assert gains[0] == pytest.approx(7.2) and gains[1] == pytest.approx(0.8 - 0.2)
    # Three joiners at share 0.3: joining gives 8/3 - 0.2 = 2.47, refusing 2.4, so nobody steps back.
    gains, joined, preds = after([9.0, 9.5, 9.7], 0.3, [0, 1, 2])
    assert all(joined.values())
    # At share 0.5 the weakest steps back (4.0 > 2.47); for the next, refusing would give 8 x 0.5 / 2 = 2.0 > 1.8.
    gains, joined, preds = after([9.0, 9.5, 9.7], 0.5, [0, 1, 2])
    assert [joined[p] for p in preds] == [False, False, True]
    assert gains == pytest.approx([2.0, 2.0, 3.8])
    # Equal energies: the first by name decides first.
    gains, joined, preds = after([9.0, 9.0], 0.9, [0, 1])
    assert [joined[p] for p in preds] == [False, True]


def test_calculator_refuses_a_catch_that_costs_more_than_it_yields_and_keeps_refusing_that_step():
    # A rabbit of 1.5 beside a learned refuser at share 0.9: the lone joiner would get 0.15 - 0.2 < 0.
    env, prey, preds = world_with([9.0, 9.5], [True, False], 1.5, 0.9, cheaters=[0], calculating=True)
    assert not env._handle_team_capture(prey)  # nobody joins, nothing is caught
    assert env.encounters[0][4] == {preds[0]: False, preds[1]: False}
    assert env.agent_energies[preds[0]] == 9.0 and env.predator_join_intent[preds[0]] is False
    # A labelled predator in the same place joins and loses 0.05.
    env, prey, preds = world_with([9.0, 9.5], [True, False], 1.5, 0.9)
    assert env._handle_team_capture(prey)
    assert env.agent_energies[preds[0]] - 9.0 == pytest.approx(-0.05)


def test_counters_of_one_catch():
    """Large prey of 8 at share 0.5: two joiners (one of them marked), one unmarked refuser."""
    env, prey, preds = world_with([9.0, 9.5, 5.0], [True, True, False], 8.0, 0.5)
    assert env._handle_team_capture(prey)
    counters = new_counters()
    count_encounter([counters], env.encounters[0], {preds[0]}, {"cost": 0.2, "fraction": 0.5, "margin": 0.0})
    # Each joiner received 8 x 0.5 / 2 = 2.0 and paid 0.2; the refuser received 4.0. Together: the whole prey.
    assert counters["intake"] == pytest.approx({
        "marked_join": 2.0, "marked_ride": 0.0, "marked_joins": 1, "marked_steps": 0,
        "other_join": 2.0, "other_ride": 4.0, "other_joins": 1, "other_steps": 0,
    })  # fmt: skip
    assert counters["catches"] == {"solo": 0, "joint": 1, "failed": 0, "with_riders": 1}
    t = counters["temptation"]  # the unmarked joiner and the unmarked refuser are counted, the marked joiner is not
    # The joiner was not needed (the other one is strong enough): refusing would have given 4.0 / 2 = 2.0 > 1.8.
    assert (t["n"], t["joined_n"], t["free_n"], t["joined_pays"], t["large_free_n"]) == (2, 1, 1, 1, 1)
    assert t["joined_gain"] == t["free_gain"] == t["large_free_gain"] == pytest.approx(0.2)
    # The refuser got 4.0; joining would have given 8 / 3 - 0.2. Counted in "n", not among the joiners.
    assert t["gain"] == pytest.approx(0.2 + 4.0 - (8 / 3 - 0.2))
    # The same catch of a rabbit is not counted under large prey.
    rabbit = (0, "type_2_prey_1", *env.encounters[0][2:])
    counters = new_counters()
    count_encounter([counters], rabbit, set(), {"cost": 0.2, "fraction": 0.5, "margin": 0.0})
    assert counters["temptation"]["joined_n"] == 2 and counters["temptation"]["large_joined_n"] == 0


def test_copies_at_the_trained_share_equal_runs_from_scratch():
    """A run continued on a copy of the world is the same run as the earlier module's, field by field."""
    kw = {"steps": 50, "mark_at": 10, "choose": random_choice, "config": BUSY, "pool": 5000}
    old_arms = ("refuse", "opportunist", "label")
    rows = simulate_seed(5, None, shares=(0.10,), arms=old_arms, **kw)
    assert [r["arm"] for r in rows] == list(old_arms)
    for row in rows:
        old = earlier.simulate(5, row["arm"], None, **kw)
        assert sum(old["catches"].values()) > 50 and old["catches"]["with_riders"] > 5 and old["steps"] > 20
        assert plain(as_earlier_row(row)) == plain(old)


def test_all_copies_start_from_the_same_world_and_mark_the_same_predators():
    kw = {"steps": 50, "mark_at": 10, "choose": random_choice, "config": BUSY, "pool": 5000}
    rows = simulate_seed(7, None, **kw)
    assert [(r["share"], r["arm"]) for r in rows] == [(f, a) for f in SHARES for a in ARMS]
    first = rows[0]
    assert first["founder_ids"] and len(first["other_founders"]) > 5 * len(first["founder_ids"])
    before = None
    for r in rows:
        assert r["founder_ids"] == first["founder_ids"] and len(r["other_founders"]) == len(first["other_founders"])
        counted = {k: r["temptation"][k] - r["after"]["temptation"][k] for k in ("n", "joined_n", "free_n", "large_joined_n")}
        before = before or counted
        assert counted == before and counted["joined_n"] > 20  # the same encounters before the mark in every copy
    assert len({json.dumps(r["trace"]) for r in rows}) > 5  # and different worlds after it
    for r in rows:  # energy received is counted before the joining cost, and every paid join is counted
        intake = r["after"]["intake"]
        joins = intake["marked_joins"] + intake["other_joins"]
        caught = r["after"]["catches"]["solo"] + r["after"]["catches"]["joint"]
        assert joins >= caught > 0 and intake["marked_join"] + intake["other_join"] > 0.2 * joins
    # The dial does something: with a larger share, refusers get more out of the same first catches.
    ride = {r["share"]: r["after"]["intake"]["other_ride"] for r in rows if r["arm"] == "label"}
    assert ride[0.9] > ride[0.1] > 0


def test_prepare_copy_sets_share_and_arm_and_leaves_the_original():
    state = run_to_mark(5, None, steps=30, mark_at=5, choose=random_choice, config=BUSY, pool=5000)
    env, _, marked = prepare_copy(state, 0.7, "calculator")
    assert env.team_capture_scavenger_fraction == 0.7 and env.calculating and env.opportunists is marked
    assert marked == set(state["founders"]) and env is not state["env"]
    assert state["env"].team_capture_scavenger_fraction == 0.1 and not state["env"].opportunists
    env, _, _ = prepare_copy(state, 0.5, "refuse")
    assert not env.opportunists and not env.calculating
    env, _, marked = prepare_copy(state, 0.5, "opportunist")
    assert env.opportunists is marked and not env.calculating
    with pytest.raises(ValueError):
        prepare_copy(state, 0.5, "other")
    with pytest.raises(ValueError):
        prepare_copy(state, 0.0, "label")


def test_children_and_grandchildren_inherit_the_mark():
    """Every predator is marked and breeds on a low threshold, so in the refuse arm nobody joins after the mark."""
    kw = {"steps": 25, "choose": random_choice, "mark_at": 3, "mark_share": 1.0, "config": EASY, "pool": 5000}
    rows = {r["arm"]: r for r in simulate_seed(5, None, shares=(0.5,), **kw)}
    r = rows["refuse"]
    assert r["marked_born"] > 2 * len(r["founder_ids"])  # more than one generation
    assert r["marked_end"] == r["predators_end"] == len(r["founder_ids"]) + r["marked_born"]
    assert sum(r["after"]["catches"].values()) == 0 and r["after"]["intake"]["other_steps"] == 0
    assert sum(rows["label"]["after"]["catches"].values()) > 0


def test_a_world_that_ends_before_the_mark_gives_one_unusable_row():
    rows = simulate_seed(5, None, steps=10, mark_at=20, choose=random_choice)
    assert rows == [{"seed": 5, "usable": False, "steps": 10, "blocked": 0}]


# ---------------------------------------------------------------- readings

REF = {"ratios": {"refuse": 0.01, "opportunist": 0.7, "calculator": 1.0},
       "ends": {"refuse": 0.0, "opportunist": 0.03, "calculator": 0.1}, "pays": 0.001, "free_gain": -1.0, "gain_all": -2.0}
PASSING = {"pays": 0.3, "free_gain": 0.5}
SPREAD = {**PASSING, "ratios": {"calculator": 1.3}, "ends": {"calculator": 0.2}}


def rows(spec=None, n=80, label=2.0, neutral=None, noisy_gain=()):
    """Made-up results. `spec` maps a share to changes of REF; `neutral` maps a share to labelled/unmarked births.

    At the shares in `noisy_gain` the gain where a joiner is not needed has the given mean but differs in sign
    between seeds, so its interval includes 0.
    """
    spec, neutral, out = spec or {}, neutral or {}, []
    for seed in range(n):
        base = label + seed % 2
        for share in SHARES:
            s = {**REF, **spec.get(share, {})}
            s["ratios"] = {**REF["ratios"], **spec.get(share, {}).get("ratios", {})}
            s["ends"] = {**REF["ends"], **spec.get(share, {}).get("ends", {})}
            free_gain = s["free_gain"] + (40 * (-1) ** seed if share in noisy_gain else 0)
            for arm in ARMS:
                births = base * (neutral.get(share, 1.0) if arm == "label" else s["ratios"][arm])
                out.append({
                    "seed": seed, "share": share, "arm": arm, "usable": True, "blocked": 0, "founder_ids": ["a", "b", "c"],
                    "marked_founders": [[births, 30, 0]] * 3, "other_founders": [[base, 30, 0]] * 9,
                    "marked_end": 100 * (0.1 if arm == "label" else s["ends"][arm]), "predators_end": 100,
                    "after": {
                        "total": 50, "join_steps": 40, "catches": {"solo": 5, "joint": 5, "failed": 1, "with_riders": 1},
                        "temptation": {"joined_n": 100, "joined_pays": 100 * s["pays"], "joined_gain": 100 * s["gain_all"],
                                       "free_n": 30, "free_gain": 30 * free_gain,
                                       "large_joined_n": 40, "large_joined_pays": 4, "large_joined_gain": -40.0,
                                       "large_free_n": 10, "large_free_gain": 5.0},
                        "intake": {"marked_join": 1.0, "marked_ride": 2.0, "marked_joins": 5, "marked_steps": 10,
                                   "other_join": 3.0, "other_ride": 1.0, "other_joins": 9, "other_steps": 90},
                    },
                })  # fmt: skip
    return out


def test_reading_when_no_share_passes():
    v = runner.judge(rows(), n_seeds=80)
    assert v["reading"] == "no share passes the temptation bar" and v["reference_reproduced"]
    assert v["lowest_passing_share"] is None and v["usable_seeds"] == 80 and v["unusable_shares"] == []
    assert set(v["bar"].values()) == {"below"}
    ref = v["shares"]["0.1"]
    assert ref["state"] == {"refuse": "selected out", "opportunist": "selected out", "calculator": "neither"}
    assert ref["refusing_pays"]["all_prey"]["not_needed_share"] == pytest.approx(0.3)
    assert ref["refusing_pays"]["all_prey"]["gain_not_needed"] == pytest.approx([-1.0, -1.0, -1.0])
    large = ref["refusing_pays"]["large_prey"]
    assert large["pays_share"] == pytest.approx(0.1) and large["gain_not_needed"][0] == pytest.approx(0.5)
    assert ref["intake_per_step"]["label"]["marked"] == pytest.approx({"as_joiner": 0.1, "as_refuser": 0.2, "joining_cost": 0.1})
    assert ref["intake_per_step"]["label"]["other"]["joining_cost"] == pytest.approx(0.02)
    assert ref["join_rate_after"]["label"] == pytest.approx(0.8)


def test_the_temptation_bar():
    def bar(change, **kw):
        v = runner.judge(rows({0.5: change}, **kw), n_seeds=80)
        return v["bar"]["0.5"], v["reading"]

    assert bar(PASSING)[0] == "passed"
    assert bar({"pays": 0.3, "free_gain": -0.1}) == ("below", "no share passes the temptation bar")
    assert bar({"pays": 0.05, "free_gain": 1.0}) == ("below", "no share passes the temptation bar")
    # Often enough, but the interval of the gain includes 0: neither passed nor below.
    assert bar(PASSING, noisy_gain=(0.5,)) == ("unclear", "unclear")
    v = runner.judge(rows({0.5: PASSING, 0.7: PASSING}, noisy_gain=(0.5,)), n_seeds=80)
    assert v["lowest_passing_share"] == 0.7 and v["bar"]["0.5"] == "unclear"


def test_reading_cheaters_not_kept_out_and_control_share():
    v = runner.judge(rows({0.5: PASSING, 0.7: SPREAD, 0.9: SPREAD}), n_seeds=80)
    assert v["reading"] == "refusing pays, cheaters not kept out"  # at 0.5 the calculator is neither
    assert v["lowest_passing_share"] == 0.5 and v["control_share"] == 0.7
    assert v["shares"]["0.7"]["state"]["calculator"] == "spreads"
    # More offspring, but no larger share at the end: not "spreads".
    half = {**PASSING, "ratios": {"calculator": 1.3}}
    assert runner.judge(rows({0.5: half}), n_seeds=80)["control_share"] is None


def test_reading_candidate():
    kept_out = {**PASSING, "ratios": {"calculator": 0.8}, "ends": {"calculator": 0.05}}
    v = runner.judge(rows({0.5: kept_out, 0.7: SPREAD}), n_seeds=80)
    assert v["reading"] == "candidate" and v["lowest_passing_share"] == 0.5 and v["control_share"] == 0.7


def test_share_difference_needs_enough_surviving_worlds():
    data = rows({0.5: SPREAD})
    assert runner.judge(data, n_seeds=80)["shares"]["0.5"]["state"]["calculator"] == "spreads"
    for r in data:
        if r["share"] == 0.5 and r["arm"] == "calculator" and r["seed"] >= 20:
            r["predators_end"] = r["marked_end"] = 0
    v = runner.judge(data, n_seeds=80)["shares"]["0.5"]
    assert v["share_difference"]["calculator"]["seeds"] == 20 and v["state"]["calculator"] == "neither"
    assert v["predators_extinct"]["calculator"] == pytest.approx(0.75)
    for pairs, state in ((30, "spreads"), (29, "neither")):  # the registered minimum, exactly
        data = rows({0.5: SPREAD})
        for r in data:
            if r["share"] == 0.5 and r["arm"] == "calculator" and r["seed"] >= pairs:
                r["predators_end"] = r["marked_end"] = 0
        assert runner.judge(data, n_seeds=80)["shares"]["0.5"]["state"]["calculator"] == state


def test_a_ratio_that_cannot_be_computed_makes_the_share_unusable():
    data = rows({0.5: SPREAD})
    for r in data:
        if r["share"] == 0.5 and r["arm"] == "label":
            r["marked_founders"] = [[0, 30, 0]] * 3  # no offspring to compare with
    v = runner.judge(data, n_seeds=80)
    assert v["unusable_shares"] == [0.5] and v["shares"]["0.5"]["offspring_ratio"]["calculator"] is None
    assert set(v["shares"]["0.5"]["state"].values()) == {"neither"}
    assert not runner.finite(None) and not runner.finite([1.0, float("nan"), 2.0]) and not runner.finite([1.0, 0.5, float("inf")])


def test_an_unusable_share_is_left_out():
    v = runner.judge(rows({0.5: SPREAD, 0.7: PASSING}, neutral={0.5: 1.5}), n_seeds=80)
    assert v["unusable_shares"] == [0.5] and v["lowest_passing_share"] == 0.7 and v["control_share"] is None
    assert "0.5" not in v["bar"]
    assert runner.judge(rows(neutral={0.1: 1.5}), n_seeds=80)["reading"] == "invalid"  # the reference must be usable


def test_reference_must_reproduce():
    for change in (
        {"pays": 0.05},  # refusing pays too often
        {"gain_all": 0.1},  # blind refusal gains
        {"ratios": {"opportunist": 1.0}, "ends": {"opportunist": 0.1}},  # opportunist not selected out
        {"ratios": {"opportunist": 0.9}},  # selected out, but far from the earlier 0.63 to 0.81
        {"ratios": {"refuse": 1.0}, "ends": {"refuse": 0.1}},
    ):
        v = runner.judge(rows({0.1: change, 0.5: SPREAD}), n_seeds=80)
        assert v["reading"] == "reference not reproduced" and not v["reference_reproduced"]
        assert "lowest_passing_share" not in v and "control_share" not in v


def test_missing_blocked_or_different_founders_invalidate():
    assert runner.judge(rows(n=20), n_seeds=20)["reading"] == "invalid"  # too few seeds
    assert runner.judge(rows()[:-1], n_seeds=80)["reading"] == "invalid"  # one run of a seed missing
    assert runner.judge(rows(), n_seeds=81)["reading"] == "invalid"  # a seed missing
    assert runner.judge(rows(), n_seeds=80, first_seed=1)["reading"] == "invalid"  # not the registered seeds
    assert runner.judge(rows(), n_seeds=80, first_seed=0)["reading"] == "no share passes the temptation bar"
    for key, value in (("blocked", 1), ("founder_ids", ["x"])):
        data = rows()
        data[5][key] = value
        assert runner.judge(data, n_seeds=80)["reading"] == "invalid"
    doubled = rows()
    doubled.append(dict(doubled[0]))
    assert runner.judge(doubled, n_seeds=80)["reading"] == "invalid"


def test_seeds_that_ended_before_the_mark_do_not_count():
    data = rows() + [{"seed": s, "usable": False, "steps": 120, "blocked": 0} for s in (80, 81)]
    v = runner.judge(data, n_seeds=82)
    assert v["reading"] == "no share passes the temptation bar" and v["usable_seeds"] == 80 and v["complete"]


def test_interim_check_looks_at_the_reference_share_only():
    assert runner.interim(rows({0.5: SPREAD, 0.9: SPREAD})) == []
    assert runner.interim(rows({0.1: {"ratios": {"opportunist": 1.2}}})) == []  # offspring ratios are not part of it
    assert len(runner.interim(rows({0.1: {"pays": 0.02}}))) == 1
    assert len(runner.interim(rows(n=20))) == 1
    assert len(runner.interim(rows()[:-1])) == 1
    for key, value in (("blocked", 1), ("founder_ids", ["x"])):
        data = rows()
        data[5][key] = value
        assert len(runner.interim(data)) == 1


# ---------------------------------------------------------------- the runner


def fake_job(data, calls=None):
    per_seed = {}
    for r in data:
        per_seed.setdefault(r["seed"], []).append(r)

    def job(seed):
        if calls is not None:
            calls.append(seed)
        return per_seed[seed]

    return job


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_execute_runs_every_seed_once_and_checks_at_the_interim(tmp_path):
    path, calls = tmp_path / "results.jsonl", []
    kw = {"workers": 2, "interim_at": 40, "pool": ThreadPoolExecutor}
    results, stop = runner.execute(path, range(80), fake_job(rows(), calls), **kw)
    assert stop == [] and sorted(calls) == list(range(80)) and len(results) == len(lines(path)) == 80 * 20
    note = json.loads((tmp_path / "interim.json").read_text())
    assert note["stop"] == [] and 40 <= note["seeds_finished"] <= 42
    assert runner.judge(results, n_seeds=80, first_seed=0)["reading"] == "no share passes the temptation bar"
    again, stop = runner.execute(path, range(80), fake_job([], calls), **kw)  # nothing left to do
    assert stop == [] and len(again) == 80 * 20 and len(calls) == 80


def test_execute_stops_at_a_failed_interim_check_and_stays_stopped(tmp_path):
    path, calls = tmp_path / "results.jsonl", []
    kw = {"workers": 1, "interim_at": 40, "pool": ThreadPoolExecutor}
    results, stop = runner.execute(path, range(80), fake_job(rows({0.1: {"pays": 0.02}}), calls), **kw)
    # Nothing is kept or written after the check (these made-up jobs are instant, so more of them may have started).
    assert len(stop) == 1 and len({r["seed"] for r in results}) == 40 and len(lines(path)) == 40 * 20
    before = len(calls)
    again, stop_again = runner.execute(path, range(80), fake_job(rows(), calls), **kw)  # a restart does not go on
    assert stop_again == stop and len(calls) == before


def test_a_restart_redoes_incomplete_seeds_and_makes_a_missed_interim_check(tmp_path):
    path, data = tmp_path / "results.jsonl", rows()
    whole = [r for r in data if r["seed"] < 50]
    partial = [r for r in data if r["seed"] == 50][:7]
    path.write_text("".join(json.dumps(r) + "\n" for r in whole + partial) + '{"seed": 51, "sha')
    assert len(runner.load_results(path)) == 50 * 20 == len(lines(path))  # the partial seed and the broken line are gone
    calls = []
    kw = {"workers": 2, "interim_at": 40, "pool": ThreadPoolExecutor}
    results, stop = runner.execute(path, range(80), fake_job(data, calls), **kw)
    assert stop == [] and sorted(calls) == list(range(50, 80)) and len(lines(path)) == 80 * 20
    assert json.loads((tmp_path / "interim.json").read_text()) == {"seeds_finished": 50, "stop": []}  # made before going on
    assert runner.judge(results, n_seeds=80, first_seed=0)["complete"]
    # The same restart with a reference that fails: nothing more is run.
    other = tmp_path / "other"
    other.mkdir()
    bad = rows({0.1: {"pays": 0.02}})
    (other / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in bad if r["seed"] < 50))
    calls = []
    _, stop = runner.execute(other / "results.jsonl", range(80), fake_job(bad, calls), **kw)
    assert len(stop) == 1 and calls == []


# ---------------------------------------------------------------- the trained model (local file, slow)

STORED = Path(earlier.__file__).parent / "data/results.jsonl.gz"


@pytest.mark.skipif(
    not (os.environ.get("BYSTANDER_SLOW") and earlier.CHECKPOINT.exists() and STORED.exists()),
    reason="set BYSTANDER_SLOW=1; needs the local checkpoint (about 4 minutes)",
)
def test_trained_model_at_the_trained_share_reproduces_the_stored_rows():
    """Share 0.10 only, old seeds, the three old arms: identical to the rows of the earlier check."""
    seeds = (10001, 10002, 10005)
    stored = {}
    with gzip.open(STORED, "rt") as f:
        for line in f:
            r = json.loads(line)
            if r["seed"] in seeds:
                stored[r["seed"], r["arm"]] = r
    policies = earlier.load_policies()
    old_arms = ("refuse", "opportunist", "label")
    usable = 0
    for seed in seeds:
        rows_ = simulate_seed(seed, policies, shares=(0.10,), arms=old_arms, steps=1000, mark_at=300, pool=20_000)
        if not rows_[0]["usable"]:
            assert all(not stored[seed, a]["founder_ids"] and stored[seed, a]["steps"] == rows_[0]["steps"] for a in old_arms)
            continue
        usable += 1
        for row in rows_:
            assert plain(as_earlier_row(row)) == stored[seed, row["arm"]]
    assert usable >= 1
