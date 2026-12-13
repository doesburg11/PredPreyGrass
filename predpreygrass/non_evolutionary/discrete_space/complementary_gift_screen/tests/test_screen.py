"""The registered arithmetic: weights, bars, resamples, readings, verdict and the halfway rule, on made-up episodes."""
import json
import random
import sys

import numpy as np
import pytest

from predpreygrass.non_evolutionary.discrete_space.complementary_gift_screen import screen as s

CELL = "meat_out"


def trial(cell=CELL, benefit=0, cost=0, everyone=0, givers=3, drawn=3, giver_female=False, receiver_female=True):
    return {"cell": cell, "step": 150, "givers": givers, "drawn": drawn, "giver_female": giver_female,
            "receiver_female": receiver_female, "same_band": True, "parent_child": False, "giver_store": 6.0, "receiver_store": 0.5,
            "giver_births_gift": 1 - cost, "giver_births_none": 1, "receiver_births_gift": benefit, "receiver_births_none": 0,
            "all_births_gift": 5 + everyone, "all_births_none": 5, "giver_alive_gift": True, "giver_alive_none": True,
            "receiver_alive_gift": True, "receiver_alive_none": False}


def record(model, index, trials, giver_steps=10, predator_steps=100, world="shared", swap=4):
    cells = {c: 0 for c in s.CELLS}
    return {"world": world, "model": model, "index": index, "seed": index, "length": 1000, "births_total": 30, "trials": trials,
            "tally": {"predator_steps": predator_steps, "giver_steps": {**cells, CELL: giver_steps},
                      "giver_steps_wide": {**cells, CELL: 2 * giver_steps}, "receiver_steps": {**cells, CELL: 20},
                      "receiver_steps_with_giver": {**cells, CELL: 5},
                      "swap_steps": {**{kind: 0 for kind in s.engine.SWAPS}, "any": swap, "male_female": swap - 1, "mixed": swap - 1,
                                     "female_female": 1}},
            "deaths": {"fruit": {"n": 2, "meat_left": 6.0, "fruit_left": 0.0}, "meat": {"n": 1, "meat_left": 0.0, "fruit_left": 4.0},
                       "hunt": {"n": 1, "meat_left": 1.0, "fruit_left": 1.0}},
            "intake": {"meat": 40.0, "fruit": 80.0}}


def world(n=50, per_episode=12, benefit=0.4, cost=0.05, giver_steps=10, models=("s42", "s43"), seed=0):
    """Episodes in which a share `benefit` of the gifts gives the receiver one more birth and a share `cost` costs the
    giver one."""
    rng = random.Random(seed)
    out = []
    for model in models:
        for index in range(n):
            trials = [trial(benefit=int(rng.random() < benefit), cost=int(rng.random() < cost)) for _ in range(per_episode)]
            out.append(record(model, index, trials, giver_steps))
    return out


def by_model(records):
    return s.split(records, "shared")


def test_sums_and_weights_by_hand():
    trials = [trial(benefit=1, cost=0, everyone=2, givers=9, drawn=3), trial(benefit=0, cost=1, everyone=-1, givers=2, drawn=2),
              trial("fruit_out", benefit=1)]
    row = dict(zip(s.FIELDS, s.episode_sums(record("s42", 0, trials, giver_steps=7, predator_steps=140), CELL)))
    assert row == {"n": 2, "w": 4, "wB": 3, "wC": 1, "wA": 5, "B": 1, "C": 1, "A": 1, "giver_steps": 7, "predator_steps": 140}
    m = s.measures(list(row.values()))
    assert m["benefit"] == 0.75 and m["cost"] == 0.25 and m["all_births"] == 1.25
    assert m["benefit_plain"] == 0.5 and m["cost_plain"] == 0.5 and m["often"] == 0.05 and m["pairs"] == 2
    empty = s.measures(s.episode_sums(record("s42", 0, []), "fruit_out"))
    assert empty["pairs"] == 0 and np.isnan(empty["benefit"]) and not s.meets(empty)


@pytest.mark.parametrize("benefit, cost, often, ok", [
    (0.75, 0.25, 0.05, True), (0.74, 0.25, 0.05, False), (0.30, 0.009, 0.05, False), (0.75, 0.25, 0.049, False),
    (0.0, -0.01, 0.2, False), (0.05, 0.01, 0.2, True), (-0.1, -0.2, 0.2, False)])
def test_bars(benefit, cost, often, ok):
    assert s.meets({"pairs": 10, "benefit": benefit, "cost": cost, "often": often}) is ok


def test_each_model_alone_needs_a_cost_above_zero():
    assert s.meets_alone({"pairs": 5, "benefit": 0.3, "cost": 0.005, "often": 0.05})
    assert not s.meets_alone({"pairs": 5, "benefit": 0.3, "cost": 0.0, "often": 0.05})
    assert not s.meets_alone({"pairs": 5, "benefit": 0.01, "cost": 0.005, "often": 0.05})


def test_a_clear_gift_passes_and_too_few_pairs_is_inconclusive():
    records = world()
    cell = s.cell_result(by_model(records), CELL)
    assert cell["pairs"] == 1200 and cell["passes"] and cell["reading"] == "passes" and cell["resamples_meeting_bars"] >= 95
    assert cell["benefit"] == pytest.approx(0.4, abs=0.05) and cell["cost"] == pytest.approx(0.05, abs=0.02)
    assert cell["intervals"]["cost"][0] > 0 and cell["intervals"]["benefit_minus_3_cost"][0] > 0
    v = s.verdict(records)
    assert v["outcome"] == "PASSED" and v["cells"]["fruit_out"]["reading"] == "too seldom" and "unshared" not in v
    small = s.cell_result(by_model(world(n=40)), CELL)
    assert small["pairs"] == 960 and not small["passes"] and small["all_but_pairs"]
    played = {"s42": 400, "s43": 400}
    assert s.outcome({CELL: small}, played) == "INCONCLUSIVE"
    assert s.outcome({CELL: small, "x": cell}, played) == "PASSED"  # a passing cell comes first


def test_readings_of_cells_that_do_not_pass():
    seldom = s.cell_result(by_model(world(giver_steps=4)), CELL)
    assert not seldom["passes"] and seldom["reading"] == "too seldom"
    poor = s.cell_result(by_model(world(benefit=0.2, cost=0.2)), CELL)
    assert not poor["passes"] and poor["reading"] == "worth less than 3 times its cost"
    free = s.cell_result(by_model(world(benefit=0.3, cost=0.0)), CELL)
    assert not free["passes"] and free["reading"] == "no cost shown"
    noisy = s.cell_result(by_model(world(n=90, per_episode=1, benefit=0.25, cost=0.08)), CELL)
    assert not noisy["passes"] and noisy["reading"] in ("could not tell", "no cost shown")
    assert s.outcome({CELL: seldom, "b": poor, "c": free}, {"s42": 400, "s43": 400}) == "NOT PASSED"
    assert s.outcome({CELL: seldom}, {"s42": 400, "s43": 359}) == "INCONCLUSIVE"
    assert s.outcome({CELL: seldom}, {"s42": 400, "s43": 360}) == "NOT PASSED"


def test_one_model_without_a_cost_blocks_a_pass():
    good = world(models=("s42",), cost=0.10)
    free = [record("s43", i, [trial(benefit=int(i % 2 == 0), cost=0) for _ in range(12)]) for i in range(50)]
    cell = s.cell_result(by_model(good + free), CELL)
    assert cell["meets_bars"] and not cell["each_model"] and not cell["passes"]


def test_resamples_do_not_depend_on_the_order_on_file():
    records = world()
    shuffled = records[:]
    random.Random(1).shuffle(shuffled)
    a, b = s.cell_result(by_model(records), CELL), s.cell_result(by_model(shuffled), CELL)
    assert a == b
    assert s.halfway(records) == s.halfway(shuffled)


def test_resamples_are_drawn_within_each_model():
    one = np.array([[1.0] + [0.0] * (len(s.FIELDS) - 1)] * 4)
    two = np.array([[0.0, 1.0] + [0.0] * (len(s.FIELDS) - 2)] * 7)
    for total in s.resamples([one, two], 20, 0):
        assert total[0] == 4 and total[1] == 7
    assert [t.tolist() for t in s.resamples([one, two], 3, 5)] == [t.tolist() for t in s.resamples([one, two], 3, 5)]
    assert list(s.resamples([np.zeros((0, len(s.FIELDS)))], 2, 0))[0].tolist() == [0.0] * len(s.FIELDS)


def test_halfway_stops_only_when_every_cell_is_far_below():
    low = [record(m, i, [], giver_steps=3) for m in ("s42", "s43") for i in range(200)]
    check = s.halfway(low)
    assert check["stop"] and check[CELL]["often"] == pytest.approx(0.03) and check[CELL]["percentile_99"] < 0.04
    near = [record(m, i, [], giver_steps=3 + 2 * (i % 2)) for m in ("s42", "s43") for i in range(200)]
    assert not s.halfway(near)["stop"]  # 4% on average: not far enough below
    late = low + [record("s42", 200 + i, [], giver_steps=50) for i in range(50)]
    assert s.halfway(late)["stop"]  # episodes after the first 200 play no part
    assert s.verdict(low, stopped=True)["outcome"] == "NOT PASSED"


def test_reported_and_unshared():
    records = world(n=20) + [record("s42", i, [trial(benefit=1, cost=1, giver_female=True, receiver_female=False)], world="unshared")
                             for i in range(5)]
    v = s.verdict(records)
    assert v["episodes"] == {"shared": {"s42": 20, "s43": 20}, "unshared": {"s42": 5}}
    assert v["unshared"][CELL]["pairs"] == 5 and v["unshared"][CELL]["benefit"] == 1.0
    assert v["unshared"][CELL]["by_sex"]["female to male"]["pairs"] == 5
    r = v["reported"]["shared"][CELL]
    assert r["same_band"] == 1.0 and r["parent_child"] == 0.0 and r["often_reach_5"] == pytest.approx(0.2)
    assert r["receiver_alive_gift"] == 1.0 and r["receiver_alive_none"] == 0.0 and r["receiver_has_giver"] == 0.25
    assert r["by_sex"]["male to female"]["pairs"] == 480 and r["by_sex"]["female to male"]["pairs"] == 0
    left = v["reported"]["food_left_shared"]
    assert left["fruit"] == {"deaths": 80, "meat_left_each": 3.0, "fruit_left_each": 0.0, "share_of_food_taken": 0.05}
    assert left["meat"]["fruit_left_each"] == 4.0 and left["all"]["share_of_food_taken"] == pytest.approx(12 / 120)
    swap = v["reported"]["swap_shared"]
    assert set(swap) == {"pooled", "s42", "s43"} and swap["pooled"] == swap["s42"]
    assert swap["pooled"] == {"any": 0.04, "male_male": 0.0, "male_female": 0.03, "female_male": 0.0, "mixed": 0.03, "female_female": 0.01}
    assert v["reported"]["swap_unshared"]["s42"]["any"] == 0.04
    json.dumps(v)  # the verdict can be written to file


def test_swap_shares_add_up_over_episodes():
    records = [record("s42", 0, [], predator_steps=100, swap=10), record("s42", 1, [], predator_steps=300, swap=2),
               record("s43", 0, [], predator_steps=200, swap=6)]
    out = s.swaps(by_model(records))
    assert out["s42"]["any"] == 12 / 400 and out["s43"]["any"] == 6 / 200 and out["pooled"]["any"] == 18 / 600
    assert out["pooled"]["male_female"] == 15 / 600 and out["pooled"]["female_female"] == 3 / 600
    assert np.isnan(s.swaps({"s42": []})["pooled"]["any"])


def test_missing_measurements_cannot_be_read():
    nan = float("nan")
    spans = {"cost": [nan, nan], "benefit_minus_3_cost": [nan, nan]}
    assert s.reading({"often": 0.10, "pairs": 0}, spans) == "could not tell"
    assert s.reading({"often": nan, "pairs": 0}, spans) == "could not tell"
    assert s.reading({"often": 0.01, "pairs": 0}, spans) == "too seldom"
    assert s.reading({"often": 0.10, "pairs": 9}, {"cost": [-0.01, 0.02], "benefit_minus_3_cost": [-0.1, 0.1]}) == "no cost shown"
    assert s.reading({"often": 0.10, "pairs": 9}, {"cost": [0.0, 0.02], "benefit_minus_3_cost": [-0.1, 0.1]}) == "no cost shown"
    assert s.reading({"often": 0.10, "pairs": 9}, {"cost": [0.01, 0.02], "benefit_minus_3_cost": [-0.1, 0.1]}) == "could not tell"
    assert s.reading({"often": 0.10, "pairs": 9}, {"cost": [0.01, 0.02], "benefit_minus_3_cost": [-0.2, -0.1]}) \
        == "worth less than 3 times its cost"


STARTED = None  # a folder; the workers of the failing run note here which episodes they started


def _boom(task):
    (STARTED / str(task[2])).write_text("")
    raise RuntimeError(f"failed on {task}")


def _third_fails(task):
    (STARTED / str(task[2])).write_text("")
    if task[2] == 902:
        raise RuntimeError(f"failed on {task}")
    return record("s42", task[2], [])


def test_an_episode_on_file_twice_counts_once_and_a_failure_stops_the_run(tmp_path, monkeypatch):
    path = tmp_path / "episodes.jsonl"
    lines = [json.dumps(r) for r in world(n=40)]
    path.write_text("\n".join(lines + lines) + "\n")
    records = s.load(path)
    assert len(records) == 80
    assert s.cell_result(by_model(records), CELL)["pairs"] == 960  # not 1,920: would have passed on pairs
    todo = [("shared", "s42", 900 + i) for i in range(30)]
    for workers, play, at_most, written in ((2, _boom, 2, 0), (1, _third_fails, 3, 2)):
        started = tmp_path / f"started_{workers}"
        started.mkdir()
        monkeypatch.setattr(sys.modules[__name__], "STARTED", started)
        monkeypatch.setattr(s, "_play", play)
        before = len(s.load(path))
        with pytest.raises(RuntimeError):
            s.run(todo, set(), path, workers, "failing")
        assert 1 <= len(list(started.iterdir())) <= at_most  # of 30: nothing is started after the failure
        assert len(s.load(path)) == before + written


def test_manifest_names_code_settings_and_models(tmp_path, monkeypatch):
    checkpoint = tmp_path / "checkpoint"
    (checkpoint / "policy").mkdir(parents=True)
    (tmp_path / "run_config.json").write_text("{}")
    (checkpoint / "policy" / "state.pkl").write_bytes(b"weights")
    monkeypatch.setattr(s.engine, "world_paths", lambda run_name: (str(tmp_path / "run_config.json"), str(checkpoint)))
    first = s.manifest()
    assert set(first["files"]) == {"engine.py", "screen.py", "predpreygrass_rllib_env.py"}
    assert set(first["models"]) == {"shared s42", "shared s43", "unshared s42"}
    assert first["settings"]["gift"] == 2.0 and first["settings"]["worlds"]["shared"]["episodes"] == 400
    assert first == s.manifest() == json.loads(json.dumps(first))
    (checkpoint / "policy" / "state.pkl").write_bytes(b"other weights")
    second = s.manifest()
    assert second["models"] != first["models"] and second["files"] == first["files"]
    (tmp_path / "run_config.json").write_text('{"band_share_rate": 0.0}')
    assert s.manifest()["models"] != second["models"]
    monkeypatch.setattr(s.engine, "GIFT", 1.0)
    assert s.manifest()["settings"] != first["settings"]


def test_a_folder_of_other_or_unknown_make_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(s, "_fingerprint", lambda run_name: "models as trained")
    s.claim(tmp_path)  # an empty folder: taken, and marked
    assert json.loads((tmp_path / "manifest.json").read_text()) == s.manifest()
    (tmp_path / "episodes.jsonl").write_text(json.dumps(record("s42", 0, [])) + "\n")
    s.claim(tmp_path)  # continued with the same code, settings and models
    monkeypatch.setattr(s, "_fingerprint", lambda run_name: "models trained again")
    with pytest.raises(SystemExit, match="other code, settings or models"):
        s.claim(tmp_path)
    monkeypatch.setattr(s, "_fingerprint", lambda run_name: "models as trained")
    (tmp_path / "manifest.json").unlink()
    with pytest.raises(SystemExit, match="no record"):
        s.claim(tmp_path)  # episodes of unknown make
    assert not (tmp_path / "manifest.json").exists()


def test_tasks_and_file(tmp_path):
    first = s.tasks(0, s.HALFWAY)
    assert len(first) == 400 and first[:2] == [("shared", "s42", 0), ("shared", "s43", 0)]
    rest = s.tasks(s.HALFWAY, 400) + s.tasks(0, 100, ("unshared",))
    assert len(rest) == 500 and len(set(first) | set(rest)) == 900 and rest[-1] == ("unshared", "s42", 99)
    path = tmp_path / "episodes.jsonl"
    path.write_text(json.dumps(record("s42", 0, [])) + "\n" + '{"world": "shared", "mod')
    assert len(s.load(path)) == 1
    s.run([], set(), path, 1, "none")
    assert path.read_text().endswith("\n") and len(s.load(path)) == 1
