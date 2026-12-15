"""Judge of the ageing screen on made-up runs (PREREG_AGEING.md)."""
import pytest

from . import ageing_runs as a


def fork(b_mother, b_newborn, c40, store=0.8):
    g = {k: {"treated": 10, "loss per treated": c40 if k == "40-50" else 0.5} for k in ("20-30", "30-40", "40-50", "50+")}
    return {"gain per helped mother": b_mother, "mothers": 10, "helped": 5, "gain per newborn": b_newborn, "given": 10, "groups": g,
            "share of 40+ with energy above 2 gifts": store, "predators 40-50": 20, "predators 40+": 30, "predators": 500, "prey": 2800,
            "near 40-50 (newborns up to 35 steps)": (30, 12), "near 40-50 (mothers 20-30)": (40, 8),
            "energy by age": {"20-30": 8.0, "30-40": 8.0, "40-50": 9.0, "50+": 12.0}}


def rows(b_mother, b_newborn, c40, seeds=a.SEEDS, dead=()):
    out = []
    for k in a.POLICIES:
        for i in range(seeds):
            j = (a.POLICIES.index(k) * 7 + i) % 5 * 0.01  # a little spread between runs
            out.append({"policy": k, "i": i, "end": "extinct" if (k, i) in dead else "step limit", "forks": [fork(b_mother + j, b_newborn + j, c40)]})
    return out


def test_margin_is_b_minus_six_c():
    assert a.margin({"forks": [fork(1.0, 0.1, 0.1)]}, "mothers") == pytest.approx(1.0 - 6 * 0.1)


def test_met_when_mothers_gain_far_above_six_times_the_cost():
    v = a.judge(rows(1.0, 0.0, 0.05))
    assert v["S1 viable"]["verdict"] == v["S2 storage"]["verdict"] == v["S3 mothers"]["verdict"] == "met"
    assert v["S3b newborns"]["verdict"] == "not met"  # 0 - 0.3 < 0


def test_not_met_when_cost_too_high_and_storage_low():
    r = rows(0.5, 0.0, 0.1)
    for x in r:
        x["forks"][0]["share of 40+ with energy above 2 gifts"] = 0.3
    v = a.judge(r)
    assert v["S3 mothers"]["verdict"] == "not met" and v["S2 storage"]["verdict"] == "not met"


def test_dead_runs_count_against_viability_and_drop_out_of_the_tests():
    dead = {(43, 0), (44, 1), (45, 2)}
    v = a.judge(rows(1.0, 0.0, 0.05, dead=dead))
    assert v["S1 viable"]["runs complete"] == 17 and v["S1 viable"]["verdict"] == "not met"
    assert v["S3 mothers"]["verdict"] == "invalid"  # 17 runs left, 18 needed


def test_stopped_halfway_is_not_met_and_needs_the_first_batch_only():
    r = rows(-0.5, 0.0, 0.1, seeds=a.INTERIM)
    assert a.futile(r)
    v = a.judge(r, stopped=True)
    assert v["S3 mothers"]["verdict"] == v["S3b newborns"]["verdict"] == "not met"
    with pytest.raises(ValueError):
        a.judge(r)


def test_not_futile_when_mothers_margin_positive():
    assert not a.futile(rows(1.0, 0.0, 0.05, seeds=a.INTERIM))


def test_mother_gain_weighted_by_helped_mothers():
    """Codex's example: 3 and 4 eligible mothers, 1 and 2 helped, gains +2 and -1: 0 per helped mother."""
    f1, f2 = fork(2.0, 0, 0), fork(-1.0, 0, 0)
    f1.update(mothers=3, helped=1)
    f2.update(mothers=4, helped=2)
    assert a.gain({"forks": [f1, f2]}, "mothers") == pytest.approx(0.0)


def test_storage_weighted_by_all_predators_of_40_and_over():
    f1, f2 = fork(1, 0, 0, store=0.8), fork(1, 0, 0, store=0.0)
    f1.update({"predators 40-50": 90, "predators 40+": 100})
    f2.update({"predators 40-50": 10, "predators 40+": 100})
    assert a.mean_of({"forks": [f1, f2]}, "share of 40+ with energy above 2 gifts", "predators 40+") == pytest.approx(0.4)
