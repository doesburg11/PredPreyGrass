"""Judge of the ageing screen on made-up runs (PREREG_AGEING.md)."""
import pytest

from . import ageing_runs as a


def fork(b_mother, b_newborn, c40, store=0.8):
    g = {k: {"treated": 10, "loss per treated": c40 if k == "40-50" else 0.5} for k in ("20-30", "30-40", "40-50", "50+")}
    return {"gain per helped mother": b_mother, "mothers": 10, "helped": 5, "gain per newborn": b_newborn, "given": 10, "groups": g,
            "share of 40+ with energy above 2 gifts": store, "predators 40-50": 20, "predators 40+": 30, "predators": 500, "prey": 2800,
            "near 40-50 (newborns up to 35 steps)": (30, 12), "near 40-50 (mothers 20-30)": (40, 8),
            "energy by age": {"20-30": 8.0, "30-40": 8.0, "40-50": 9.0, "50+": 12.0}}


def rows(b_mother, b_newborn, c40, seeds=a.SCREENS["first"]["seeds"], dead=(), screen="first"):
    out = []
    for k in a.POLICIES:
        for i in range(seeds):
            j = (a.POLICIES.index(k) * 7 + i) % 5 * 0.01  # a little spread between runs
            out.append({"policy": k, "i": i, "seed": a.seed_of(k, i, screen), **({"screen": screen} if screen != "first" else {}), "end": "extinct" if (k, i) in dead else "step limit", "forks": [fork(b_mother + j, b_newborn + j, c40)]})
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
    r = rows(-0.5, 0.0, 0.1, seeds=a.interim("first"))
    assert a.futile(r)
    v = a.judge(r, stopped=True)
    assert v["S3 mothers"]["verdict"] == v["S3b newborns"]["verdict"] == "not met"
    with pytest.raises(ValueError):
        a.judge(r)


def test_not_futile_when_mothers_margin_positive():
    assert not a.futile(rows(1.0, 0.0, 0.05, seeds=a.interim("first")))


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


def test_old_screen_uses_the_50_plus_cost_and_storage():
    def make(screen):
        r = rows(1.0, 0.0, 0.5, seeds=8, screen=screen)  # 40-50 loss 0.5 would fail; set the 50+ loss low
        for x in r:
            x["forks"][0]["groups"]["50+"]["loss per treated"] = 0.05
            x["forks"][0].update({"share of 50+ with energy above 2 gifts": 0.9, "predators 50+": 15})
        return r

    v = a.judge(make("old"), screen="old")
    assert v["S3 mothers"]["verdict"] == "met" and v["S2 storage"]["verdict"] == "met" and "share of 50+ with more than two gifts" in v["S2 storage"]
    assert "S3b newborns" not in v
    assert a.judge(make("early"), screen="early")["S3 mothers"]["verdict"] == "not met"  # early screen charges the 40-50 loss (0.5)


def test_judge_refuses_runs_of_another_screen():
    with pytest.raises(ValueError):
        a.judge(rows(1.0, 0.0, 0.05, seeds=8, screen="old"), screen="early")


def test_describe_copes_with_untreated_groups():
    r = rows(1.0, 0.0, 0.05, seeds=8, screen="old")
    for x in r:
        for g in ("20-30", "30-40", "40-50"):
            x["forks"][0]["groups"][g]["treated"] = 0
        x["forks"][0]["given"] = 0
    d = a.describe(r, "50+")
    assert d["gain per helped newborn"] is None and d["loss per treated predator, by age"]["20-30"] is None


def test_screens_have_their_own_seeds_and_halfway():
    assert a.interim("first") == 2 and a.interim("old") == a.interim("early") == a.interim("isolated") == 4
    seeds = {a.seed_of(k, i, s) for s in a.SCREENS for k, i in a.jobs(s)}
    assert len(seeds) == sum(len(a.jobs(s)) for s in a.SCREENS) == 140


def test_first_screen_verdict_reproduces():
    import gzip
    import json
    from pathlib import Path

    d = Path(__file__).parent / "data" / "ageing"
    rows = [json.loads(x) for x in gzip.open(d / "runs.jsonl.gz", "rt")]
    assert a.judge(rows, stopped=True) == json.loads((d / "verdict.json").read_text())
