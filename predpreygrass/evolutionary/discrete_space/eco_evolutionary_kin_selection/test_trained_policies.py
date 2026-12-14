import os
from pathlib import Path

import numpy as np
import pytest

from .simulation import KinEnvironment, PredPreyGrass, config_env, run
from .test_simulation import assert_same_world
from .trained_policies import POLICIES, SEEDS, STEPS, analyse, hopeless, load, sampled_actions

RUNS = Path(os.environ.get("PPG_BASE_RUNS", Path(PredPreyGrass.__module__.replace(".", "/")).parent / "runs"))
needs_checkpoints = pytest.mark.skipif(not RUNS.is_dir(), reason="set PPG_BASE_RUNS to base_environment_discrete/runs")


def test_sampling_follows_the_probabilities_and_keeps_the_order():
    logits = np.log(np.array([0.7, 0.2, 0.1]))
    choose = sampled_actions({"predator": lambda b: np.tile(logits, (len(b), 1)), "prey": lambda b: b})
    agents = ["predator_0", "prey_0", "predator_1"]
    obs = {"predator_0": np.zeros(1), "predator_1": np.zeros(1), "prey_0": np.array([0.0, 0.0, 99.0])}
    rng = np.random.default_rng(0)
    draws = [choose(None, obs, agents, rng) for _ in range(4000)]
    assert all(list(d) == agents and d["prey_0"] == 2 for d in draws)
    share = np.bincount([d[a] for d in draws for a in ("predator_0", "predator_1")], minlength=3) / 8000
    np.testing.assert_allclose(share, [0.7, 0.2, 0.1], atol=0.02)


def fake_runs(survivors, steps=STEPS):
    """One run record per policy and seed, with made-up length and end; only the verdict is tested with it."""
    record = run(7, 5, continue_after_end=False)
    rows = [dict(record["rows"][-1], step=t) for t in range(steps + 1)]
    good = dict(record, rows=rows, end_reason="step limit")
    bad = dict(good, end_reason="predators extinct")
    return [dict(good if i < n else bad, training_seed=k, seed=i) for k, n in zip(POLICIES, survivors) for i in SEEDS]


def test_verdict_and_interim_rule():
    assert analyse(fake_runs([16, 16, 16, 16, 0]), STEPS)["verdict"] == "met"
    assert analyse(fake_runs([20, 20, 20, 15, 15]), STEPS)["verdict"] == "not met"
    assert not hopeless(fake_runs([16, 16, 16, 16, 0]))
    assert hopeless(fake_runs([20, 20, 20, 15, 15]))


def test_only_the_registered_design_gets_a_verdict():
    other = "not the registered design"
    runs = fake_runs([20] * 5)
    assert analyse(runs, STEPS)["verdict"] == "met"
    assert analyse(runs[:-1], STEPS)["verdict"] == other
    assert analyse(runs[:-1] + [runs[0]], STEPS)["verdict"] == other
    assert analyse([dict(r, seed=r["seed"] + 1) for r in runs], STEPS)["verdict"] == other
    assert analyse(fake_runs([20] * 5, steps=100), 100)["verdict"] == other


@needs_checkpoints
def test_world_is_the_original_one_with_trained_policies():
    """KS-00 again, now for a full episode in which the predators live."""
    base, kin = PredPreyGrass(config_env), KinEnvironment(config_env)
    obs, _ = base.reset(seed=1000)
    kin.reset(seed=1000)
    rng, choose = np.random.default_rng(5), sampled_actions(load(RUNS, 43))
    for _ in range(400):
        actions = choose(base, obs, [a for a in base.agents if a in base.agent_positions], rng)
        obs, *rest = base.step(actions)
        kin_obs, *kin_rest = kin.step(actions)
        assert rest == kin_rest and obs.keys() == kin_obs.keys()
        assert_same_world(base, kin)
    assert base.episode_deaths["prey"] > 50 and base.predator_positions
    assert sum(v["cause"] == "caught" for v in kin.lives.values()) > 0
