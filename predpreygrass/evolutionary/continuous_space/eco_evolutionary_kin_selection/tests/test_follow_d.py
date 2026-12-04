"""follow_d: the parent-and-child pool, k, and the neutral arm equal to B's."""

import json

import numpy as np
import pytest

from predpreygrass.evolutionary.continuous_space.eco_evolutionary_deer_stag_hunt import genes
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_deer_stag_hunt.config.config_env import config_env
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection import follow_b, follow_d
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.follow_b import HelpingDeerStagHunt
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.follow_d import ParentChildHelpingDeerStagHunt
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.run_rung0 import SCREEN_OVERRIDES, screen_actions

CONFIG = dict(config_env, **SCREEN_OVERRIDES)


def _state(env):
    return [(a.id, round(a.position.x, 9), round(a.position.y, 9), round(a.energy, 9)) for a in env.living()]


def test_constants():
    assert follow_d.FAMILY_D == 1 and follow_d.K == pytest.approx(2.27)
    assert follow_b.FAMILY_D == 4 and follow_b.K == pytest.approx(1.75)  # B untouched


def test_neutral_arm_equals_follow_b_neutral():
    a = HelpingDeerStagHunt(dict(CONFIG), arm="neutral")
    b = ParentChildHelpingDeerStagHunt(dict(CONFIG), arm="neutral")
    layout = genes.layout(a)
    ra, rb = np.random.default_rng(1), np.random.default_rng(1)
    oa, _ = a.reset(seed=5)
    ob, _ = b.reset(seed=5)
    for _ in range(400):
        oa, _, ta, tra, _ = a.step(screen_actions(a, oa, ra, layout))
        ob, _, tb, trb, _ = b.step(screen_actions(b, ob, rb, layout))
        assert _state(a) == _state(b)
        if ta["__all__"] or tra["__all__"]:
            break
    assert b.help_stats["catcher_events"] > 0, "the check needs catches"
    assert a.h == b.h and a.help_stats == b.help_stats


def _two(arm, link):
    env = ParentChildHelpingDeerStagHunt(dict(CONFIG), arm=arm)
    env.reset(seed=2)
    p, q = env.predators[0], env.predators[1]
    up, uq = env.uid[p.id], env.uid[q.id]
    if link == "grandchild":
        env.life_parent[9999] = [up, 1]
        env.life_parent[uq] = [9999, 1]
    elif link == "child":
        env.life_parent[uq] = [up, 1]
    elif link == "copy":
        env.life_parent[uq] = [up, 0]
    else:
        env.life_parent[uq] = [None, 0]
    env._ancestry.clear()
    env.h[up] = 1.0
    p.energy, q.energy = 10.0, 5.0
    return env, p, q


@pytest.mark.parametrize(
    "arm, link, helped",
    [
        ("family", "child", True),
        ("family", "copy", True),  # d = 0
        ("family", "grandchild", False),  # d = 2: family in B, not in D
        ("family", None, False),
        ("global", None, True),
    ],
)
def test_pool_and_k(arm, link, helped):
    env, p, q = _two(arm, link)
    env._help(p, [p, q])
    if helped:
        assert p.energy == pytest.approx(10.0 - follow_b.C)
        assert q.energy == pytest.approx(5.0 + follow_d.K * follow_b.C)
        assert env.help_stats["helped"] == 1
    else:
        assert (p.energy, q.energy) == (10.0, 5.0) and env.help_stats["no_recipient"] == 1


def test_neutral_match(tmp_path):
    d, b = tmp_path / "d", tmp_path / "b"
    d.mkdir(), b.mkdir()
    rows = [{"episode": 1, "mean_h": 0.5}]
    for name, other in (("neutral_main3_L1", rows), ("neutral_main3_L2", [{"episode": 1, "mean_h": 0.6}])):
        (d / f"{name}.json").write_text(json.dumps({"rows": rows}))
        (b / f"{name}.json").write_text(json.dumps({"rows": other}))
    (d / "neutral_main3_L3.json").write_text(json.dumps({"rows": rows}))
    assert follow_d.neutral_match(d, b) == {"neutral_main3_L1": True, "neutral_main3_L2": False, "neutral_main3_L3": None}
