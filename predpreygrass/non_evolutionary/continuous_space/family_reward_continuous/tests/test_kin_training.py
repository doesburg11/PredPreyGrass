"""The kin index (measure_families.py) and the tests of RESULTS.md section 4
(analysis/kin_training.py)."""

import numpy as np
import pytest

from predpreygrass.non_evolutionary.continuous_space.family_reward_continuous import measure_families
from predpreygrass.non_evolutionary.continuous_space.family_reward_continuous.analysis import kin_training as kt
from predpreygrass.non_evolutionary.continuous_space.family_reward_continuous.environment import PredPreyGrassContinuous
from predpreygrass.non_evolutionary.continuous_space.family_reward_continuous.geometry import Vector

FAMILIES = {"predator_count": 9, "family_predator_count": 3}


def test_kin_terms_on_a_hand_placed_world():
    env = PredPreyGrassContinuous(FAMILIES)
    env.reset(seed=0)
    p0, p1, p3 = env.predators[0], env.predators[1], env.predators[3]  # families 0, 0, 1
    env.predators = [p0, p1, p3]
    p0.position, p1.position, p3.position = Vector(100, 100), Vector(100, 140), Vector(100, 300)
    # p0 and p1: one relative and one other, the relative nearest: 1 - 1/2.
    # p3 has no relative alive: not eligible.
    assert measure_families.kin_terms(env) == pytest.approx([0.5, 0.5])
    p3.position = Vector(100, 110)  # now the stranger is nearest to both
    assert measure_families.kin_terms(env) == pytest.approx([-0.5, -0.5])
    env.predators = [p0, p1]  # no non-relative alive: nobody is eligible
    assert measure_families.kin_terms(env) == []


def test_kin_terms_use_true_families_with_fake_labels():
    env = PredPreyGrassContinuous(dict(FAMILIES, family_fake_labels=True))
    env.reset(seed=0)
    p0, p1, p3 = env.predators[0], env.predators[1], env.predators[3]
    env.predators = [p0, p1, p3]
    p0.position, p1.position, p3.position = Vector(100, 100), Vector(100, 140), Vector(100, 300)
    assert measure_families.kin_terms(env) == pytest.approx([0.5, 0.5])


def test_thirds():
    assert [measure_families.third_of(t) for t in (100, 2666, 2667, 5333, 5334, 8000)] == [0, 0, 1, 1, 2, 2]


def test_a_random_play_is_the_same_with_fake_labels():
    """Random actions do not read the kin inputs: as in step 0, the two
    plays must be the same episode, with eligible samples to compare."""
    settings = dict(FAMILIES, family_observe_kin=True)
    true = measure_families.play((None, settings, 3))
    fake = measure_families.play((None, dict(settings, family_fake_labels=True), 3))
    assert true == fake
    assert len(true["kin_count_by_third"]) == 3 and sum(true["kin_count_by_third"]) == true["kin_count"]


def episode(seed, kin_sum, kin_count, outcome="coexist", births=10):
    return {"seed": seed, "kin_sum": kin_sum, "kin_count": kin_count, "outcome": outcome, "predator_births": births}


def plays(n, control_effect, shared_effect, count=10, noise=0.0, seed=0):
    """Four plays whose kin indexes give the effects: fake plays at index 0.2.
    On the registered seeds: 4000 on for 200 episodes, 3000 on for 100."""
    rng = np.random.default_rng(seed)
    first = {200: 4000, 100: 3000}.get(n, 0)

    def play(index):
        return [episode(s, (index + noise * rng.standard_normal()) * count, count) for s in range(first, first + n)]

    return play(0.2 + control_effect), play(0.2), play(0.2 + shared_effect), play(0.2)


def test_difference_and_its_interval():
    result = kt.difference(*plays(50, 0.01, 0.06), np.random.default_rng(0))
    assert result["control_effect"] == pytest.approx(0.01) and result["shared_effect"] == pytest.approx(0.06)
    assert result["difference"] == pytest.approx(0.05)
    assert result["low"] == pytest.approx(0.05) and result["high"] == pytest.approx(0.05)
    noisy = kt.difference(*plays(50, 0.0, 0.05, noise=0.3), np.random.default_rng(0))
    assert noisy["low"] < noisy["difference"] < noisy["high"]


def test_pairing_by_seed_cancels_shared_noise():
    """The same noisy episodes in a run's true and fake plays: its effect is
    0 in every resample."""
    noisy = [episode(s, float(s % 7), 10) for s in range(40)]
    result = kt.difference(noisy, noisy, noisy, noisy, np.random.default_rng(0))
    assert result["difference"] == 0.0 and result["low"] == 0.0 and result["high"] == 0.0


def test_plays_of_a_run_must_share_seeds():
    ct, cf, st, sf = plays(10, 0.0, 0.0)
    with pytest.raises(ValueError):
        kt.difference(ct, cf[1:] + cf[:1], st, sf, np.random.default_rng(0))


def test_no_eligible_samples():
    ct, cf, st, sf = plays(10, 0.0, 0.05)
    empty = [episode(s, 0.0, 0) for s in range(10)]
    result = kt.difference(ct, cf, st, empty, np.random.default_rng(0))
    assert result["difference"] is None and result["low"] == 0.0 and result["high"] == 0.0


def test_final_tests():
    ct, cf, st, sf = plays(200, 0.0, 0.05, count=10)
    report = kt.final(ct, cf, st, sf)
    assert report["T1"] and report["T2"] and report["met"] and report["sign"] == 1
    # Below the threshold.
    assert not kt.final(*plays(200, 0.0, 0.02))["T1"]
    # Negative differences count as well.
    negative = kt.final(*plays(200, 0.05, 0.0))
    assert negative["T1"] and negative["sign"] == -1
    # Too few eligible samples (4 per episode: 800 < 1,000).
    assert not kt.final(*plays(200, 0.0, 0.05, count=4))["T1"]
    # T2: the shared run's world fails.
    st_dead = [dict(e, outcome="prey_extinct") if e["seed"] < 4030 else e for e in st]
    assert not kt.final(ct, cf, st_dead, sf)["T2"]
    assert kt.final(ct, cf, [dict(e, outcome="prey_extinct") if e["seed"] < 4020 else e for e in st], sf)["T2"]
    # T2: the absolute floor holds for the control too.
    low = [dict(e, outcome="prey_extinct") if e["seed"] < 4101 else e for e in ct]
    assert not kt.final(low, cf, [dict(e, outcome="prey_extinct") if e["seed"] < 4101 else e for e in st], sf)["T2"]
    with pytest.raises(ValueError):
        kt.final(*plays(100, 0.0, 0.05))


def test_secondary_births():
    ct, cf, st, sf = plays(200, 0.0, 0.05)
    assert not kt.final(ct, cf, st, sf)["secondary"]
    more = [dict(e, predator_births=12) for e in st]
    assert kt.final(ct, cf, more, sf)["secondary"]
    none = [dict(e, predator_births=0) for e in ct]
    assert kt.final(none, cf, more, sf)["births"]["gain"] is None


def test_halfway():
    assert kt.halfway(*plays(100, 0.0, 0.02))["decision"] == "continue"
    assert kt.halfway(*plays(100, 0.0, 0.01))["decision"] == "stop"
    ct, cf, st, sf = plays(100, 0.0, 0.05)
    dead = [dict(e, outcome="prey_extinct") if e["seed"] < 3051 else e for e in ct]
    assert kt.halfway(dead, cf, st, sf)["decision"] == "stop"


def test_verdict():
    met = {"met": True, "sign": 1, "secondary": False, "checkpoints": {"control": "c1", "shared": "s1"}}
    met_2 = dict(met, checkpoints={"control": "c2", "shared": "s2"})
    assert kt.verdict([met, met_2])["met"]
    assert not kt.verdict([met])["met"]  # pair 2 not run
    assert not kt.verdict([met, dict(met_2, sign=-1)])["met"]
    assert not kt.verdict([met, dict(met_2, met=False)])["met"]
    with pytest.raises(ValueError):  # one pair counted twice
        kt.verdict([met, met])
    with pytest.raises(ValueError):  # a run reused in the second pair
        kt.verdict([met, dict(met_2, checkpoints={"control": "c2", "shared": "s1"})])


def test_registered_seeds_are_enforced():
    ct, cf, st, sf = plays(200, 0.0, 0.05)
    repeated = [dict(e, seed=4000) for e in ct]
    with pytest.raises(ValueError):
        kt.final(repeated, repeated, st, sf)
    shifted = [dict(e, seed=e["seed"] + 1) for e in ct]
    with pytest.raises(ValueError):
        kt.final(shifted, shifted, st, sf)
    with pytest.raises(ValueError):  # final seeds at the halfway check
        kt.halfway(*(p[:100] for p in (ct, cf, st, sf)))
    with pytest.raises(ValueError):
        kt.step0(ct[:1], cf[:1])


def test_step0():
    ct, cf, _, _ = plays(200, 0.0, 0.0)
    assert kt.step0(ct, cf)["passed"]
    ct2, cf2, _, _ = plays(200, 0.01, 0.0)
    assert not kt.step0(ct2, cf2)["passed"]


def play_file(checkpoint, fake, **settings):
    if fake:
        settings["family_fake_labels"] = True
    return {"checkpoint": checkpoint, "settings": settings, "per_episode": []}


def test_play_files_must_belong_together():
    good = [play_file("c", False), play_file("c", True), play_file("s", False), play_file("s", True)]
    assert kt.check_play_files(*good) == {"control": "c", "shared": "s"}
    bad = [
        [play_file("c", False), play_file("x", True), play_file("s", False), play_file("s", True)],
        [play_file("c", False), play_file("c", False), play_file("s", False), play_file("s", True)],
        [play_file("c", True), play_file("c", True), play_file("s", False), play_file("s", True)],
        [play_file("c", False), play_file("c", True), play_file("c", False), play_file("c", True)],
        [play_file("c", False, seed=1), play_file("c", True), play_file("s", False), play_file("s", True)],
    ]
    for files in bad:
        with pytest.raises(ValueError):
            kt.check_play_files(*files)


def reference_difference(ct, cf, st, sf, rng, resamples):
    """The registered bootstrap written as a plain loop: the control run's
    draws, then the shared run's, per resample one ratio of sums per play."""

    def index(episodes, draws):
        count = sum(episodes[i]["kin_count"] for i in draws)
        return sum(episodes[i]["kin_sum"] for i in draws) / count if count else None

    control_draws = rng.integers(0, len(ct), size=(resamples, len(ct)))
    shared_draws = rng.integers(0, len(st), size=(resamples, len(st)))
    diffs = []
    for cd, sd in zip(control_draws, shared_draws):
        values = [index(ct, cd), index(cf, cd), index(st, sd), index(sf, sd)]
        diffs.append(0.0 if None in values else (values[2] - values[3]) - (values[0] - values[1]))
    return np.percentile(diffs, [2.5, 97.5])


def test_bootstrap_matches_the_reference():
    """Unequal counts per episode (pooled ratio, not mean of ratios), runs of
    different lengths, and draws in which a play has no eligible sample."""
    ct = [episode(0, 3.0, 4), episode(1, 0.0, 0), episode(2, 1.0, 10)]
    cf = [episode(0, 1.0, 2), episode(1, 0.0, 0), episode(2, 2.0, 5)]
    st = [episode(0, 0.0, 0), episode(1, 5.0, 6)]
    sf = [episode(0, 1.0, 1), episode(1, 1.0, 3)]
    result = kt.difference(ct, cf, st, sf, np.random.default_rng(0), resamples=2000)
    assert result["indexes"]["control_true"] == pytest.approx(4 / 14)  # not (3/4 + 1/10) / 2
    low, high = reference_difference(ct, cf, st, sf, np.random.default_rng(0), 2000)
    assert result["low"] == pytest.approx(low) and result["high"] == pytest.approx(high)


def dead_until(play, seed):
    return [dict(e, outcome="prey_extinct") if e["seed"] < seed else e for e in play]


def test_threshold_boundaries():
    # T1: 0.03 in absolute value (just above and below, as floats).
    assert kt.final(*plays(200, 0.0, 0.0301))["T1"] and not kt.final(*plays(200, 0.0, 0.0299))["T1"]
    # T1: 1,000 eligible samples per play is enough (5 per episode), 800 not.
    assert kt.final(*plays(200, 0.0, 0.05, count=5))["T1"]
    # T2: exactly 100 of 200 episodes in both runs passes, 99 does not.
    ct, cf, st, sf = plays(200, 0.0, 0.05)
    assert kt.final(dead_until(ct, 4100), cf, dead_until(st, 4100), sf)["T2"]
    assert not kt.final(dead_until(ct, 4100), cf, dead_until(st, 4101), sf)["T2"]
    # Halfway: 0.015 in absolute value, and 50 of 100 episodes per run.
    assert kt.halfway(*plays(100, 0.0, 0.0151))["decision"] == "continue"
    assert kt.halfway(*plays(100, 0.0, 0.0149))["decision"] == "stop"
    ct, cf, st, sf = plays(100, 0.0, 0.05)
    assert kt.halfway(dead_until(ct, 3050), cf, dead_until(st, 3050), sf)["decision"] == "continue"
    assert kt.halfway(ct, cf, dead_until(st, 3051), sf)["decision"] == "stop"
