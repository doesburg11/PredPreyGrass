"""follow_e: seed 0 is D, seeds change h only, relations, the gate and the report."""

import json

import numpy as np
import pytest

from predpreygrass.evolutionary.continuous_space.eco_evolutionary_deer_stag_hunt import genes
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_deer_stag_hunt.config.config_env import config_env
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection import follow_e
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.follow_d import ParentChildHelpingDeerStagHunt
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.follow_e import LoggingParentChildHelping
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.run_rung0 import SCREEN_OVERRIDES, screen_actions

CONFIG = dict(config_env, **SCREEN_OVERRIDES)


def _state(env):
    return [(a.id, round(a.position.x, 9), round(a.position.y, 9), round(a.energy, 9)) for a in env.living()]


def _play_pair(a, b, steps=400):
    layout = genes.layout(a)
    ra, rb = np.random.default_rng(1), np.random.default_rng(1)
    oa, _ = a.reset(seed=5)
    ob, _ = b.reset(seed=5)
    for _ in range(steps):
        oa, _, ta, tra, _ = a.step(screen_actions(a, oa, ra, layout))
        ob, _, tb, trb, _ = b.step(screen_actions(b, ob, rb, layout))
        yield
        if ta["__all__"] or tra["__all__"]:
            break


@pytest.mark.parametrize("arm", ["family", "global", "neutral"])
def test_seed_zero_is_follow_d(arm):
    a = ParentChildHelpingDeerStagHunt(dict(CONFIG), arm=arm, help_seed=0)
    b = LoggingParentChildHelping(dict(CONFIG), arm=arm, help_seed=0)
    for _ in _play_pair(a, b):
        assert _state(a) == _state(b)
    assert b.help_stats["catcher_events"] > 0, "the check needs catches"
    assert a.h == b.h and a.help_stats == b.help_stats
    assert b.log["pool_events"] == b.help_stats["catcher_events"]
    assert sum(v["n"] for v in b.log["relations"].values()) == b.help_stats["helped"]
    if arm == "family":
        assert b.log["relations"]["other"]["n"] == 0


def test_seeds_change_h_not_the_neutral_episodes():
    a = LoggingParentChildHelping(dict(CONFIG), arm="neutral", help_seed=1)
    b = LoggingParentChildHelping(dict(CONFIG), arm="neutral", help_seed=2)
    layout = genes.layout(a)
    ra, rb = np.random.default_rng(0), np.random.default_rng(0)
    for seed in range(2):  # as test_follow_b.test_h_inherited_across_episodes
        oa, _ = a.reset(seed=seed)
        ob, _ = b.reset(seed=seed)
        for _ in range(1500):
            oa, _, ta, tra, _ = a.step(screen_actions(a, oa, ra, layout))
            ob, _, tb, trb, _ = b.step(screen_actions(b, ob, rb, layout))
            assert _state(a) == _state(b)
            if ta["__all__"] or tra["__all__"]:
                break
    born = [u for u, (p, n) in a.life_parent.items() if n == 1]
    assert born, "needs births"
    assert any(a.h[u] != b.h[u] for u in born)


def test_relation():
    env = LoggingParentChildHelping(dict(CONFIG), arm="family")
    env.life_parent.update({1000: [None, 0], 1001: [1000, 1], 1002: [1000, 0], 1003: [1002, 0], 1004: [1001, 1]})
    env._ancestry.clear()
    assert env.relation(1001, 1000) == "parent"
    assert env.relation(1000, 1001) == "child"
    assert env.relation(1002, 1003) == "copy"  # both copies of the same line
    assert env.relation(1001, 1002) == "parent"  # a co-copy of the parent
    assert env.relation(1004, 1000) == "other"  # grandparent: d = 2
    assert env.relation(1001, 9999) == "other"


def _means(f, g, n):
    return {f"c{i}": {"family": f[i], "global": g[i], "neutral": n[i]} for i in range(6)}


def test_replicate_means():
    late = {"c": {"family": [0.6, 0.8, None, 0.7], "global": [0.1, None, None, 0.2]}}
    m = follow_e.replicate_means(late)
    assert m["c"]["family"] == pytest.approx(0.7) and m["c"]["global"] is None


def test_gate():
    assert follow_e.gate(_means([0.8] * 6, [0.1] * 6, [0.5] * 6))["verdict"] == "kin selection supported"
    assert follow_e.gate(_means([0.4] * 3 + [0.8] * 3, [0.1] * 6, [0.5] * 6))["verdict"] == "not supported"
    assert follow_e.gate(_means([0.8] * 4 + [0.4] * 2, [0.1] * 6, [0.5] * 6))["verdict"] == "inconclusive"
    assert follow_e.gate(_means([0.55] * 6, [0.1] * 6, [0.5] * 6))["verdict"] == "inconclusive"  # family - neutral < 0.1
    missing = _means([0.8] * 6, [0.1] * 6, [0.5] * 6)
    missing["c5"]["family"] = None
    g = follow_e.gate(missing)
    assert g["verdict"] == "inconclusive" and not g["all_six_complete"]


def _rows(h):
    log = follow_e.LoggingParentChildHelping._new_log()
    log["pool_events"], log["pool_size_sum"] = 10, 15
    log["relations"]["parent"].update(n=2, r_sum=1.0, r_count=2)
    return [{"episode": e, "mean_h": h, "helped": 2, "catcher_events": 10, "max_generation": 5, "log": log} for e in range(1, 201)]


def test_report(tmp_path):
    for i in range(1, 7):
        for s in (1, 2, 3, 4):
            for arm, h in (("family", 0.8), ("global", 0.1), ("neutral", 0.5)):
                (tmp_path / f"{arm}_main3_L{i}_s{s}.json").write_text(json.dumps({"rows": _rows(h)}))
    summary = follow_e.report(tmp_path)
    assert summary["runs"] == 72 and summary["gate"]["verdict"] == "kin selection supported"
    assert summary["diagnostics"]["family"]["relation_share"]["parent"] == 1.0
    assert summary["diagnostics"]["family"]["mean_family_pool"] == pytest.approx(1.5)
