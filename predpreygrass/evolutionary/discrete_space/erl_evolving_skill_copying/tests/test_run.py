import numpy as np

from predpreygrass.evolutionary.discrete_space.erl_evolving_skill_copying import run


def rows(share, alive=True):
    r = [{"step": 0, "predators": 100, "willing": 10, "prey": 9}, {"step": 250, "predators": 100, "willing": round(100 * share), "prey": 9}]
    return r if alive else r + [{"step": 300, "predators": 0, "willing": 0, "prey": 9}]


def fake(fast, own, swapped=0.02, n=25, dead=0, dead_arm="neutral"):
    rng, res = np.random.default_rng(0), {}
    for w in range(n):
        for s, x in (("fast", fast), ("own", own)):
            for r in range(run.REPEATS[s]):
                for a, m in (("learned", x), ("neutral", 0.08), ("swapped", swapped)):
                    res[w, s, r, a] = rows(np.clip(m + rng.normal(0, 0.03), 0, 1), not (a == dead_arm and w < dead))
    return res, list(range(n)), ("fast", "own")


def test_verdicts():
    assert run.judge(*fake(0.9, 0.4))["verdict"] == "PASSED AT BOTH LEARNING SPEEDS"
    assert run.judge(*fake(0.9, 0.12))["verdict"] == "PASSED WITH FAST LEARNING ONLY"
    assert run.judge(*fake(0.3, 0.4))["verdict"] == "NOT MET WITH FAST LEARNING, OWN SPEED NOT TESTED"
    assert run.judge(*fake(0.9, 0.4, swapped=0.6))["verdict"] == "NOT MET WITH FAST LEARNING, OWN SPEED NOT TESTED"
    assert run.judge(*fake(0.9, 0.4, n=19))["verdict"] == "INVALID"
    assert run.judge(*fake(0.9, 0.4, dead=6))["verdict"] == "INVALID"
    assert run.judge(*fake(0.9, 0.4, dead=5))["verdict"] == "PASSED AT BOTH LEARNING SPEEDS"
    assert run.judge(*fake(0.9, 0.4, dead=6, dead_arm="learned"))["verdict"] == "NOT MET WITH FAST LEARNING, OWN SPEED NOT TESTED"
    res, w, _ = fake(0.9, 0.4)
    assert run.judge(res, w, ("fast",))["verdict"] == "GO ON WITH THE OWN SPEED"


def test_dead_population_is_not_counted_as_zero():
    assert run.final_share(rows(0.4, alive=False)) == 0.4
    assert run.collapsed(rows(0.4, alive=False)) and not run.collapsed(rows(0.4))
    assert run.collapsed([{"predators": 5, "prey": 0}])


def test_few_lucky_worlds_are_not_enough():
    a = np.zeros(25)
    a[:5] = 1.0
    c = run.compare(a, np.full(25, 0.01), 0.15)
    assert c["difference"] > 0.15 and not c["met"]
