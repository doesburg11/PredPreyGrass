"""kin_tracking: the record changes nothing (same episodes as the parent
world) and the family links are right."""

import numpy as np
import pytest

from predpreygrass.evolutionary.continuous_space.eco_evolutionary_deer_stag_hunt.environment import EvolvingDeerStagHunt
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.kin_tracking import KinTrackingDeerStagHunt

# A small, busy world: hunters breed and catch often within a few hundred steps.
BUSY = {
    "width": 400,
    "height": 400,
    "predator_view_distance": 150,
    "deer_view_distance": 150,
    "max_time_steps": 1600,
    "predator_count": 8,
    "deer_count": 30,
    "reproduction_predator_threshold": 6.0,
    "deer_catch_rule": "touch",
}


def state(env):
    return [
        (
            a.id,
            a.position.x,
            a.position.y,
            a.velocity.x,
            a.velocity.y,
            a.energy,
            a.catch_ready_at,
            tuple(a.genome) if a.genome is not None else None,
        )
        for s in ("predator", "deer")
        for a in env.animals[s]
    ]


def play(env, seed, rng, episodes=1, hook=None):
    trace = []
    for e in range(episodes):
        obs, _ = env.reset(seed=seed + e)
        while True:
            actions = {a: int(rng.integers(48)) for a in sorted(env.active)}
            obs, rewards, terms, truncs, infos = env.step(actions)
            trace.append(
                (
                    state(env),
                    sorted(rewards.items()),
                    sorted(terms.items()),
                    sorted(truncs.items()),
                    sorted((a, o.tobytes()) for a, o in obs.items()),
                )
            )
            if hook:
                hook(env, infos)
            if terms["__all__"] or truncs["__all__"]:
                break
    return trace


def test_episodes_equal_the_parent_worlds():
    a = play(EvolvingDeerStagHunt(BUSY), 3, np.random.default_rng(0), episodes=3)
    b = play(KinTrackingDeerStagHunt(BUSY), 3, np.random.default_rng(0), episodes=3)
    assert len(a) == len(b) and a == b


def test_parents_and_births_are_recorded():
    env = KinTrackingDeerStagHunt(BUSY)
    seen = []

    def hook(env, infos):
        for agent, info in infos.items():
            if info.get("born") and agent.startswith("predator"):
                seen.append((env.uid[agent], env.uid[info["parent"]]))

    play(env, 1, np.random.default_rng(1), hook=hook)
    assert seen, "the busy world should have predator births"
    for child, parent in seen:
        assert env.parent[child] == [parent, 1]
        assert env.born_at[child] > 0
    founders = [u for u, (p, n) in env.parent.items() if n == 0]
    assert len(founders) == BUSY["predator_count"]


def test_founders_link_to_last_episodes_survivors():
    env = KinTrackingDeerStagHunt(BUSY)
    rng = np.random.default_rng(2)
    play(env, 5, rng)
    survivors = {env.uid[p.id] for p in env.predators}
    if not survivors:
        pytest.skip("predators died out in this episode")
    genomes = {env.uid[p.id]: tuple(p.genome) for p in env.predators}
    env.reset(seed=6)
    for p in env.predators:
        parent, births = env.parent[env.uid[p.id]]
        assert births == 0 and parent in survivors
        assert genomes[parent] == tuple(p.genome)


def test_outside_pool_starts_new_lineages():
    env = KinTrackingDeerStagHunt(BUSY)
    env.set_founder_pool(np.zeros((3, 4)))
    env.reset(seed=0)
    assert all(env.parent[env.uid[p.id]] == [None, 0] for p in env.predators)


def test_uids_are_unique_over_episodes():
    env = KinTrackingDeerStagHunt(BUSY)
    play(env, 0, np.random.default_rng(3), episodes=2)
    first = set(env.parent)
    env.reset(seed=9)
    assert not first & set(env.parent)


def test_snapshots_and_catches():
    env = KinTrackingDeerStagHunt(dict(BUSY, kin_sample_every=40))
    play(env, 4, np.random.default_rng(4))
    record = env.kin_record()
    steps = [s for s, _ in record["samples"]]
    assert steps[0] == 0 and all(s % 40 == 0 for s in steps)
    assert record["catches"], "the busy world should have catches"
    for step, kind, catcher, recipient, distance, co, energy, share, gain, recipient_energy in record["catches"]:
        assert kind in ("fawn", "middle", "adult")
        assert recipient is None or (recipient != catcher and 0 <= distance <= 128.0)
        assert 0 < energy <= 24.0 and share > 0 and 0 <= gain <= share + 1e-12
        assert energy + gain <= 24.0 + 1e-9
        assert (recipient_energy is None) == (recipient is None)


def test_bad_kin_settings():
    with pytest.raises(ValueError):
        KinTrackingDeerStagHunt({"kin_sample_every": 0})
    with pytest.raises(ValueError):
        KinTrackingDeerStagHunt({"kin_help_radius": -1})


def test_evaluate_play_runs_unchanged():
    """Checkpoint mode plays with the stag hunt's evaluate.play: same episode
    with either environment, and a kin record afterwards."""
    torch = pytest.importorskip("torch")
    from predpreygrass.evolutionary.continuous_space.eco_evolutionary_deer_stag_hunt.evaluate import play

    class Random:
        def logits(self, obs):
            return torch.zeros((len(obs), 48))

    actors = {"predator": Random(), "deer": Random()}
    pool = (np.zeros((4, 4)), np.zeros(4, dtype=int))
    a = play(EvolvingDeerStagHunt(BUSY), actors, 7, pool)
    env = KinTrackingDeerStagHunt(BUSY)
    b = play(env, actors, 7, pool)
    assert a == b
    record = env.kin_record()
    assert record["physics_steps"] == b["physics_steps"] and record["samples"]
