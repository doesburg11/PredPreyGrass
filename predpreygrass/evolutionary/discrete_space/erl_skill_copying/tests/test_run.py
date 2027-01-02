import numpy as np

from predpreygrass.evolutionary.discrete_space.erl_skill_copying import run


def fake(learned_fast, learned_own, n=24, swapped=1.0):
    res, rng = {}, np.random.default_rng(0)
    for w in range(n):
        base = 5 * np.exp(rng.normal(0, 0.1))
        for s, f in (("fast", learned_fast), ("own", learned_own)):
            for a, x in (("learned", f), ("birth", 1.0), ("swapped", swapped)):
                food = base * x * np.exp(rng.normal(0, 0.05))
                res[w, s, a] = {t: {"food": food, "kills": food / 5} for t in ("after_1", "after_10")}
            res[w, s, "learned"]["after_0"] = {"food": base * np.exp(rng.normal(0, 0.05))}
    return res, list(range(n))


def test_verdicts():
    assert run.judge(*fake(2, 1.3))["verdict"] == "GO, ALSO AT THE WORLD'S OWN LEARNING SPEED"
    assert run.judge(*fake(2, 1.0))["verdict"] == "GO, ONLY WITH FASTER LEARNING"
    assert run.judge(*fake(1.1, 1.3))["verdict"] == "STOP"  # below the bar
    assert run.judge(*fake(2, 1.3, swapped=2))["verdict"] == "STOP"  # swapped rewards do as well
    assert run.judge(*fake(2, 1.3, n=19))["verdict"] == "INVALID"
    assert run.judge(*fake(2, 1.3), ("fast",))["verdict"] == "GO ON WITH THE OWN SPEED"
    assert run.judge(*fake(1.1, 1.3), ("fast",))["verdict"] == "STOP"


def test_compare_needs_size_and_consistency():
    one = np.ones(24)
    assert run.compare(one * 1.3, one, 1.25)["met"]
    assert not run.compare(one * 1.2, one, 1.25)["met"]
    few = one.copy()
    few[:3] = 20.0  # a few worlds carry the mean
    assert run.compare(few, one, 1.25)["ratio"] > 1.25 and not run.compare(few, one, 1.25)["met"]
    assert not run.compare(one, one, 1.0)["met"]


def test_zero_food_does_not_break_the_ratio():
    a, b = np.ones(24), np.ones(24)
    a[0] = b[1] = b[2] = a[2] = 0
    r = run.compare(a, b, 1.0)
    assert np.isfinite(r["ratio"]) and np.isfinite(r["p"])
