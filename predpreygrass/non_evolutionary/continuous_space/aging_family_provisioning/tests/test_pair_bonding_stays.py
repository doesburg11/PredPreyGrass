"""Pair bonding, step 4 (RESULTS.md, section 18): four kinds of male, the
staying override, the records, the statistic and the futility gate."""

import json

import numpy as np
import pytest

from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis import pair_bonding_screen as screen
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis import pair_bonding_stays as stays
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.config.config_env import SEXES
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.environment import STAY_KINDS, PredPreyGrassContinuous
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.geometry import Vector
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.tests.test_pair_bonding import child, stop
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.tests.test_pair_bonding import world as base_world


def world(predators=4, **extra):
    """test_pair_bonding's world with the nearest male as father and staying
    on; every male a staying provider."""
    env = base_world(predators, choice="nearest", predator_male_stay_range=100, **extra)
    for predator in env.predators:
        if predator.sex == "male":
            predator.kind = "staying_provider"
    return env


def test_off_by_default_and_validated():
    env = PredPreyGrassContinuous(dict(SEXES))
    assert env.stay_range is None
    with pytest.raises(ValueError, match="predator_male_stay_range"):
        PredPreyGrassContinuous(dict(SEXES, predator_male_stay_range=100))
    for bad in (0, -1, "far", True):
        with pytest.raises(ValueError, match="predator_male_stay_range"):
            PredPreyGrassContinuous(dict(SEXES, **screen.EXTRA, predator_male_stay_range=bad))


def test_the_four_founding_males_are_one_of_each_kind_in_a_random_order():
    orders = set()
    for seed in range(20):
        env = PredPreyGrassContinuous(dict(SEXES, **stays.EXTRA))
        env.reset(seed=seed)
        kinds = [p.kind for p in env.predators]
        assert sorted(kinds[1::2]) == sorted(STAY_KINDS) and kinds[0::2] == [None] * 4
        orders.add(tuple(kinds[1::2]))
        before = PredPreyGrassContinuous(dict(SEXES, **screen.EXTRA))
        before.reset(seed=seed)
        assert [(p.position.x, p.position.y, p.age, p.sex) for p in before.predators] == [
            (p.position.x, p.position.y, p.age, p.sex) for p in env.predators
        ]
    assert len(orders) > 5


def test_a_son_gets_one_of_the_four_kinds_and_carries_it():
    env = world()
    f0, m1 = env.predators[:2]
    records = []
    for _ in range(80):
        f0.energy = 13.0
        f0.dependents = []
        stop(env)
        records += f0.dependents
    sons = [r[6] for r in records if r[5] == "male"]
    assert set(sons) == set(STAY_KINDS)
    assert all(r[6] is None for r in records if r[5] == "female")
    f0.energy = 8.0
    f0.dependents = [child(m1, age=49, kind="staying_keeper")]
    stop(env)
    assert env.predators[-1].sex == "male" and env.predators[-1].kind == "staying_keeper"


def _placed(kind, distance, with_child=True):
    """f0 carries a child of m1 (of the given kind) at the given distance;
    the others far away."""
    env = world()
    f0, m1, f2, m3 = env.predators
    m1.kind = kind
    f0.position = Vector(300.0, 300.0)
    m1.position = Vector(300.0 + distance, 300.0)
    f2.position = Vector(800.0, 800.0)
    m3.position = Vector(800.0, 900.0)
    if with_child:
        f0.dependents = [child(m1, age=5)]
    return env, f0, m1


@pytest.mark.parametrize(
    "kind, distance, with_child, moves",
    [
        ("staying_provider", 150.0, True, True),
        ("staying_keeper", 150.0, True, True),
        ("staying_provider", 90.0, True, False),
        ("leaving_provider", 150.0, True, False),
        ("leaving_keeper", 150.0, True, False),
        ("staying_provider", 150.0, False, False),
    ],
)
def test_a_staying_male_too_far_from_the_carrier_of_his_child_heads_for_her(kind, distance, with_child, moves):
    env, f0, m1 = _placed(kind, distance, with_child)
    stop(env)
    assert (m1.position.x < 300.0 + distance - 1e-9) is moves
    assert abs(m1.position.y - 300.0) < 1e-9
    if with_child:
        assert env.stay_log[m1.id] == [1, int(distance > 100)]
    else:
        assert m1.id not in env.stay_log


def test_staying_ends_when_the_child_is_gone():
    env, f0, m1 = _placed("staying_provider", 150.0)
    stop(env)
    moved = m1.position.x
    assert moved < 450.0
    f0.dependents = []
    m1.velocity = Vector(0.0, 0.0)
    stop(env)
    assert m1.position.x == pytest.approx(moved)
    assert env.stay_log[m1.id] == [1, 1]


def test_a_staying_male_heads_for_the_carrier_of_his_youngest_child():
    env, f0, m1 = _placed("staying_provider", 50.0)
    f2 = env.predators[2]
    f2.position = Vector(350.0, 500.0)  # 200 from him
    f2.dependents = [child(m1, age=1, born_at=3)]  # younger than f0's
    stop(env)
    assert m1.position.y > 300.0 + 1e-9


def test_only_providers_give_and_hunt_when_satiated():
    for kind, gives in zip(STAY_KINDS, (True, True, False, False)):
        env, f0, m1 = _placed(kind, 50.0)
        assert (env._provider(m1) == "father") is gives


def test_the_father_is_the_nearest_male_and_the_conception_is_recorded():
    env, f0, m1 = _placed("staying_provider", 50.0)
    m3 = env.predators[3]
    m3.position = Vector(330.0, 300.0)  # nearer than m1
    f0.energy = 13.0
    f0.last_birth = None
    env.dependency["max"] = 5
    env.dependency["spacing"] = 0
    stop(env)
    row = env.conception_log[-1]
    assert row[2] == m3.id == row[5] and row[4] is False
    assert row[10] is None  # m3 has no dependent child yet
    assert row[11] == pytest.approx(30.0, abs=2.0)  # after the step's moves
    assert row[12] is None and f0.last_father == m3.id
    # Her next conception: m1 nearest now; the one before was m3's.
    m3.position = Vector(800.0, 300.0)
    f0.energy = 13.0
    stop(env)
    row = env.conception_log[-1]
    assert row[2] == m1.id and row[10] == f0.id  # she carries his youngest
    assert row[12] == m3.id and row[13] is True and row[14] is True and row[15] is True


def test_step_2s_settings_play_as_before():
    """Without staying, the founders' kinds and the first steps are those of
    step 2."""
    env = PredPreyGrassContinuous(dict(SEXES, **screen.EXTRA))
    env.reset(seed=4)
    assert sorted(p.kind for p in env.predators if p.sex == "male") == ["keeper", "keeper", "provider", "provider"]
    assert env.stay_log == {}


# --- The analysis -------------------------------------------------------


def _c(mother, step, father, kind, fate, before=None):
    return [mother, step, father, kind, False, father, "male", fate, None, False, None, None, 10.0, before, False, False, False]


def _row(seed=1):
    males = [
        ["a", stays.SP, 0, 100, True, None],
        ["b", stays.LP, 0, 100, True, 500],
        ["c", stays.SK, 0, 50, False, None],
        ["d", stays.LK, 0, 100, True, None],
    ]
    conceptions = [
        _c("f", 10, "a", stays.SP, "independent"),
        _c("f", 20, "a", stays.SP, "independent", "a"),
        _c("f", 30, "b", stays.LP, "hungry", "a"),
        _c("f", 40, "c", stays.SK, "independent", "b"),
        _c("g", 15, "b", stays.LP, "independent"),
        _c("g", 25, "b", stays.LP, "unresolved", "b"),
        _c("g", 35, "d", stays.LK, "independent", "b"),
    ]
    fates = {fate: sum(c[7] == fate for c in conceptions) for fate in ("independent", "hungry", "orphaned", "unresolved")}
    return {
        "seed": seed, "outcome": "coexist", "predator_births": len(conceptions), "children": {"all": fates},
        "males": males, "conceptions": conceptions, "male_energy": {m[0]: [1.0, 2.0, 1.5] for m in males},
        "stay": {"a": [10, 4]},
    }  # fmt: skip


def test_the_tally_counts_children_and_recurrence_by_the_earlier_father():
    row = _row()
    stays.check(row)
    out = dict(zip(stays.COLUMNS, stays.tally(row)))
    assert [out[f"C_{k}"] for k in stays.KINDS] == [2, 1, 1, 1]
    assert [out[f"M_{k}"] for k in stays.KINDS] == [1, 1, 1, 1]
    assert [out[f"L_{k}"] for k in stays.KINDS] == [2, 3, 0, 0]
    assert [out[f"R_{k}"] for k in stays.KINDS] == [1, 1, 0, 0]
    later = dict(zip(stays.COLUMNS, stays.tally(row, founders=False)))
    assert later["M_staying_keeper"] == 1 and later["M_staying_provider"] == 0 and later["L_leaving_provider"] == 0
    sums = stays.table([row]).sum(axis=0)
    assert float(stays.MEASURES["S"](sums)) == pytest.approx(2.0)
    assert float(stays.MEASURES["G"](sums)) == pytest.approx(2.0)
    assert float(stays.MEASURES["B"](sums)) == pytest.approx(1 / 2 - 1 / 3)
    assert np.isnan(stays.REPORTED["B_keepers"](sums))


@pytest.mark.parametrize(
    "spoil",
    [
        lambda r: r["conceptions"][0].__setitem__(3, stays.LP),  # wrong kind
        lambda r: r["conceptions"][0].__setitem__(5, "b"),  # not the nearest
        lambda r: r["conceptions"][1].__setitem__(13, "b"),  # wrong earlier father
        lambda r: r["conceptions"].append(list(r["conceptions"][0])),  # twice
        lambda r: r["children"]["all"].__setitem__("hungry", 2),  # fates
        lambda r: r["stay"].__setitem__("x", [1, 1]),  # not a counted male
        lambda r: r["males"][0].__setitem__(1, "provider"),  # step 2's kind
    ],
)
def test_check_rejects_records_that_do_not_fit(spoil):
    row = _row()
    spoil(row)
    with pytest.raises(ValueError):
        stays.check(row)


def _data(scale_sp=1.0, episodes=40, same_sp=0.6, same_lp=0.3):
    """Episodes with given children and recurrence per kind."""
    rows = []
    for _ in range(episodes):
        out = dict.fromkeys(stays.COLUMNS, 0)
        for kind in stays.KINDS:
            out[f"M_{kind}"] = 1
            out[f"E_{kind}"] = 100
            out[f"C_{kind}"] = 30
        out[f"C_{stays.SP}"] = int(30 * scale_sp)
        for kind, same in ((stays.SP, same_sp), (stays.LP, same_lp)):
            out[f"L_{kind}"] = 30
            out[f"R_{kind}"] = int(30 * same)
        rows.append([out[c] for c in stays.COLUMNS])
    data = np.array(rows, dtype=float)
    data += np.random.default_rng(1).integers(0, 3, data.shape) * (np.array([c[0] in "CR" for c in stays.COLUMNS]))
    return data


def test_the_verdict_passes_fails_and_is_not_answered_as_registered():
    data = _data(scale_sp=1.5)
    out = stays.verdict(data, stays.resampled_sums(data, resamples=500))
    assert out["T0"] and out["T1"] and out["T2"] and out["T3"] and out["verdict"] == "passed"
    data = _data(scale_sp=1.0)
    out = stays.verdict(data, stays.resampled_sums(data, resamples=500))
    assert out["T1"] and not out["T2"] and out["verdict"] == "not passed" and "reading" in out
    data = _data(scale_sp=1.5, episodes=10)  # too few events
    out = stays.verdict(data, stays.resampled_sums(data, resamples=200))
    assert not out["T0"] and out["verdict"] == "not answered"
    data = _data(scale_sp=1.5)
    data[:, stays.COLUMNS.index(f"C_{stays.SK}")] = 0  # G cannot be computed
    out = stays.verdict(data, stays.resampled_sums(data, resamples=200))
    assert out["T3"] is None and out["verdict"] == "not answered"


def test_main_gives_no_verdict_without_a_futility_check_that_lets_the_run_go_on(tmp_path, monkeypatch):
    monkeypatch.setattr(stays, "RESULTS", tmp_path)
    assert stays.main()["verdict"] == "not answered: no futility check"
    check = tmp_path / "pair_bonding_stays_interim.json"
    check.write_text(json.dumps({"episodes": 500, "B": 0.01, "bar": 0.05, "kill": True}))
    assert stays.main()["verdict"] == "stopped by the futility rule"
    check.write_text(json.dumps({"episodes": 100, "B": 0.2, "bar": 0.05, "kill": False}))
    assert stays.main()["verdict"] == "stopped by the futility rule"  # not made on the registered part
    check.write_text(json.dumps({"episodes": 500, "B": 0.2, "bar": 0.05, "kill": False}))
    with pytest.raises(FileNotFoundError):
        stays.main()  # goes on to the table, which does not exist here


def test_the_interim_kills_below_the_bar_and_when_b_cannot_be_computed(monkeypatch, tmp_path):
    monkeypatch.setattr(stays, "RESULTS", tmp_path)
    rows = [_row(seed) for seed in range(3)]
    monkeypatch.setattr(stays, "load", lambda name, seeds: rows)
    out = stays.interim()
    assert out["B"] == pytest.approx(1 / 2 - 1 / 3) and out["kill"] is False
    for row in rows:
        for c in row["conceptions"]:
            c[13] = None  # no later conceptions after any father
    monkeypatch.setattr(stays, "tally", lambda row, founders=None: [0] * len(stays.COLUMNS))
    assert stays.interim()["kill"] is True


def test_describe_runs_on_a_row():
    out = stays.describe([_row(1), _row(2)])
    sp = out["per_kind"][stays.SP]
    assert sp["males"] == 2 and sp["share_of_those_farther_than_the_range"] == pytest.approx(0.4)
    assert out["per_kind"][stays.LP]["died"] == 2
    assert out["recurrence_split"][stays.SP]["could_father_false"]["conceptions"] == 4


def test_main_recomputes_the_futility_check_from_the_stored_table(tmp_path, monkeypatch):
    """Without the raw summaries the stored table decides; its first part
    must give the interim's B, and that B must meet the bar."""
    monkeypatch.setattr(stays, "RESULTS", tmp_path)
    monkeypatch.setattr(stays, "SEEDS", list(range(20)))
    monkeypatch.setattr(stays, "PARTS", {"pair_bonding_stays_part1": list(range(5)), "pair_bonding_stays_part2": list(range(5, 20))})
    monkeypatch.setattr(stays, "resampled_sums", lambda data: stays.__dict__["np"].repeat(data.sum(axis=0)[None], 3, axis=0))
    data = _data(scale_sp=1.5, episodes=20)
    data[:5, stays.COLUMNS.index(f"R_{stays.SP}")] = 0  # B of the first part below 0
    table = {"seeds": list(range(20)), "columns": stays.COLUMNS, "rows": data.astype(int).tolist()}
    (tmp_path / "pair_bonding_stays_table.json").write_text(json.dumps(table))
    check = tmp_path / "pair_bonding_stays_interim.json"
    b = stays.value(stays.MEASURES["B"], data[:5].sum(axis=0))
    assert b < 0
    check.write_text(json.dumps({"episodes": 5, "B": 0.2, "bar": 0.05, "kill": False}))  # stale
    with pytest.raises(ValueError, match="futility"):
        stays.main()
    check.write_text(json.dumps({"episodes": 5, "B": b, "bar": 0.05, "kill": False}))  # below the bar
    with pytest.raises(ValueError, match="futility"):
        stays.main()
    data = _data(scale_sp=1.5, episodes=20)
    table["rows"] = data.astype(int).tolist()
    (tmp_path / "pair_bonding_stays_table.json").write_text(json.dumps(table))
    b = stays.value(stays.MEASURES["B"], data[:5].sum(axis=0))
    check.write_text(json.dumps({"episodes": 5, "B": b, "bar": 0.05, "kill": False}))
    assert stays.main()["T1"] is not None
    table["seeds"] = list(range(1, 21))  # not the registered seeds
    (tmp_path / "pair_bonding_stays_table.json").write_text(json.dumps(table))
    with pytest.raises(ValueError, match="registered table"):
        stays.main()


def test_at_exactly_the_range_a_staying_male_is_not_moved():
    env, f0, m1 = _placed("staying_provider", 100.0)
    stop(env)
    assert m1.position.x == pytest.approx(400.0) and env.stay_log[m1.id] == [1, 0]


def test_per_mother_children_per_conception():
    out = stays.describe([_row(1)])
    # Fathers of kind leaving_provider: mother f 1 hungry (0/1), mother g 1 independent + 1 unresolved (1/2).
    assert out["per_kind"][stays.LP]["per_mother_independent_per_conception"] == pytest.approx((0 + 0.5) / 2)
