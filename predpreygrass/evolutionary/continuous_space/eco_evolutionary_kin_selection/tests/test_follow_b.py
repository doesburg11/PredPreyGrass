"""follow_b: the helping gene, the family pool, the act and the gate."""

import numpy as np
import pytest

from predpreygrass.evolutionary.continuous_space.eco_evolutionary_deer_stag_hunt import genes
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_deer_stag_hunt.config.config_env import config_env
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection import follow_b
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.follow_b import HelpingDeerStagHunt
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.kin_tracking import KinTrackingDeerStagHunt
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.run_rung0 import SCREEN_OVERRIDES, screen_actions

CONFIG = dict(config_env, **SCREEN_OVERRIDES)


def _state(env):
    return [(a.id, round(a.position.x, 9), round(a.position.y, 9), round(a.energy, 9)) for a in env.living()]


def test_neutral_arm_is_the_kin_tracking_world():
    a = KinTrackingDeerStagHunt(dict(CONFIG))
    b = HelpingDeerStagHunt(dict(CONFIG), arm="neutral")
    layout = genes.layout(a)
    ra, rb = np.random.default_rng(1), np.random.default_rng(1)
    oa, _ = a.reset(seed=5)
    ob, _ = b.reset(seed=5)
    for _ in range(400):
        oa, _, ta, tra, _ = a.step(screen_actions(a, oa, ra, layout))
        ob, _, tb, trb, _ = b.step(screen_actions(b, ob, rb, layout))
        assert _state(a) == _state(b)
        if ta["__all__"] or tra["__all__"]:
            assert tb["__all__"] or trb["__all__"]
            break
    assert b.help_stats["catcher_events"] > 0, "the check needs catches"
    assert b.help_stats["helped"] == 0


def test_family_distance():
    env = HelpingDeerStagHunt(dict(CONFIG), arm="family")
    env.life_parent.update({1000: [None, 0], 1001: [1000, 1], 1002: [1000, 1], 1003: [1001, 1], 1004: [1003, 0]})
    env.life_parent.update({1005: [1004, 1], 1006: [1005, 1], 1007: [1006, 1]})
    env._ancestry.clear()
    assert env.family_distance(1001, 1002) == 2  # siblings
    assert env.family_distance(1003, 1000) == 2  # grandchild
    assert env.family_distance(1004, 1003) == 0  # a founder copy link counts 0 births
    assert env.family_distance(1004, 1002) == 3
    assert env.family_distance(1007, 1001) == 4  # 3 births, a 0-birth founder link, 1 birth
    assert env.family_distance(1007, 1000) is None  # 5 births up: beyond FAMILY_D
    assert env.family_distance(1001, 2000) is None


def _two(arm, related=True, h=1.0):
    env = HelpingDeerStagHunt(dict(CONFIG), arm=arm)
    env.reset(seed=2)
    p, q = env.predators[0], env.predators[1]
    up, uq = env.uid[p.id], env.uid[q.id]
    env.life_parent[uq] = [up if related else None, 1 if related else 0]
    env._ancestry.clear()
    env.h[up] = h
    p.energy, q.energy = 10.0, 5.0
    return env, p, q


@pytest.mark.parametrize("arm, related, helped", [("family", True, True), ("family", False, False), ("global", False, True)])
def test_help(arm, related, helped):
    env, p, q = _two(arm, related)
    living = [p, q]
    env._help(p, living)
    if helped:
        assert p.energy == pytest.approx(10.0 - follow_b.C) and q.energy == pytest.approx(5.0 + follow_b.K * follow_b.C)
        assert env.help_stats["helped"] == 1 and env.help_stats["r_count"] == 1
    else:
        assert (p.energy, q.energy) == (10.0, 5.0) and env.help_stats["no_recipient"] == 1


def test_no_help_when_h_zero_or_poor():
    env, p, q = _two("global", h=0.0)
    env._help(p, [p, q])
    assert env.help_stats["intended"] == 0 and p.energy == 10.0
    env, p, q = _two("global")
    p.energy = 0.2
    env._help(p, [p, q])
    assert env.help_stats["unable"] == 1 and q.energy == 5.0


def test_h_inherited_across_episodes():
    env = HelpingDeerStagHunt(dict(CONFIG), arm="global")
    layout = genes.layout(env)
    rng = np.random.default_rng(0)
    for seed in range(2):
        obs, _ = env.reset(seed=seed)
        for _ in range(1500):
            obs, _, terms, truncs, _ = env.step(screen_actions(env, obs, rng, layout))
            if terms["__all__"] or truncs["__all__"]:
                break
    born = [u for u, (p, b) in env.life_parent.items() if b == 1]
    founders = [u for u, (p, b) in env.life_parent.items() if b == 0 and p is not None]
    assert born, "the screen world should have births"
    assert all(0.0 <= env.h[u] <= 1.0 for u in env.h)
    assert any(env.h[u] != env.h[env.life_parent[u][0]] for u in born)  # mutated
    assert all(env.h[u] == env.h[env.life_parent[u][0]] for u in founders)  # copied


def test_gate():
    def late(f, g, n):
        return {"family": f, "global": g, "neutral": n}

    good = {f"c{i}": late(0.7, 0.3, 0.5) for i in range(6)}
    assert follow_b.gate(good)["verdict"] == "kin selection supported"
    bad = {f"c{i}": late(0.4 if i < 3 else 0.7, 0.3, 0.5) for i in range(6)}
    assert follow_b.gate(bad)["verdict"] == "not supported"
    mid = {f"c{i}": late(0.7 if i < 4 else 0.45, 0.3, 0.5) for i in range(6)}
    assert follow_b.gate(mid)["verdict"] == "inconclusive"
    small = {f"c{i}": late(0.52, 0.48, 0.5) for i in range(6)}
    assert follow_b.gate(small)["verdict"] == "inconclusive"


def test_h_late():
    rows = [{"episode": e, "mean_h": (0.9 if e >= 151 else 0.1)} for e in range(1, 201)]
    rows[160]["mean_h"] = None
    assert follow_b.h_late(rows) == pytest.approx(0.9)
