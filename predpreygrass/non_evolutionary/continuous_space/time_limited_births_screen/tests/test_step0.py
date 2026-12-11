import json

import numpy as np
import pytest
import torch

from predpreygrass.non_evolutionary.continuous_space.base_environment_continuous.checkpoints import (
    checkpoint_env_config,
    load_modules,
)
from predpreygrass.non_evolutionary.continuous_space.base_environment_continuous.environment import (
    PredPreyGrassContinuous,
)
from predpreygrass.non_evolutionary.continuous_space.base_environment_continuous.tournament import sample_actions
from predpreygrass.non_evolutionary.continuous_space.time_limited_births_screen import screen, step0

pytestmark = pytest.mark.skipif(not step0.BE01.is_dir(), reason="BE-01 checkpoint not present")
SEED = 12345


def play_plain(seed):
    torch.set_num_threads(1)
    env = PredPreyGrassContinuous(checkpoint_env_config(step0.BE01))
    modules = load_modules(step0.BE01)
    generator = torch.Generator().manual_seed(seed)
    obs, _ = env.reset(seed=seed)
    while True:
        actions = sample_actions(modules, {a: obs[a] for a in sorted(obs)}, generator)
        obs, _, terms, truncs, _ = env.step(actions)
        if terms["__all__"] or truncs["__all__"]:
            break
    return env


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    out = tmp_path_factory.mktemp("s0")
    info = step0.play(SEED, out_dir=out)
    with np.load(out / f"episode_{SEED}.npz") as d:
        rows = {k: d[k] for k in d.files}
    return info, rows


def test_recorder_does_not_change_the_episode(recorded):
    info, rows = recorded
    env = play_plain(SEED)
    assert info["physics_steps"] == env.time_step
    assert int(rows["birth"].sum()) == env.births["predator"]
    assert len(rows["born"]) == env.births["predator"]


def test_rows_follow_the_energy_order(recorded):
    """e_before + capped catch - cost (- 5 at a birth) = next e_before."""
    _, rows = recorded
    order = np.lexsort((rows["t"], rows["pid"]))
    t, pid = rows["t"][order], rows["pid"][order]
    e, off, cost = rows["e_before"][order], rows["offered"][order], rows["cost"][order]
    birth, starved = rows["birth"][order], rows["starved"][order]
    nxt = (pid[1:] == pid[:-1]) & (t[1:] == t[:-1] + 1)
    expected = np.minimum(e[:-1] + off[:-1], 24.0) - cost[:-1] - 5.0 * birth[:-1]
    np.testing.assert_allclose(e[1:][nxt], expected[nxt], atol=1e-9)
    # a starved predator has no later row
    dead = np.flatnonzero(starved[:-1].astype(bool))
    assert not np.any(nxt[dead])


def test_newborns_start_at_five(recorded):
    _, rows = recorded
    for pid, born_t in rows["born"]:
        first = (rows["pid"] == pid) & (rows["t"] == born_t + 1)
        if first.any():
            assert rows["e_before"][first][0] == pytest.approx(5.0)


def synthetic_episode(physics_steps, born, rows):
    names = step0.FIELDS
    data = {n: np.array([r[i] for r in rows]) for i, n in enumerate(names)}
    data["born"] = np.array(born, dtype=np.int32).reshape(-1, 2)
    data["info"] = {"physics_steps": physics_steps, "outcome": "time_limit"}
    return data


def test_birth_intervals_and_references():
    # predator 3 born at step 0, gives birth at steps 2 and 7; predator 4
    # born at step 6 (episode too short to follow it for 5 steps).
    rows = []
    for t in range(1, 10):
        rows.append((t, 3, 5.0, 0.0, 0, 0.01, 0, int(t in (2, 7)), 0))
    for t in range(7, 10):
        rows.append((t, 4, 5.0, 0.0, 0, 0.01, 0, 0, 0))
    ep = synthetic_episode(10, [(3, 0), (4, 6)], rows)
    assert screen.birth_intervals(ep) == [5]
    ref = screen.newborn_references([ep], horizon=5)
    assert ref["followed"] == 1 and ref["excluded"] == 1
    assert ref["births_per_newborn"] == 1  # birth at step 2 only within steps 1-5
    assert ref["starved_share"] == 0
