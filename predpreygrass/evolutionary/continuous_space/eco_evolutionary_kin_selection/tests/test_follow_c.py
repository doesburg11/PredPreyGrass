"""follow_c: the screen world, the labels, the checks and the choice."""

import math

import numpy as np
import pytest

from predpreygrass.evolutionary.continuous_space.eco_evolutionary_deer_stag_hunt import genes
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_deer_stag_hunt.config.config_env import config_env
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection import follow_c
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.follow_c import LABELS, ScreeningDeerStagHunt
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.kin_tracking import KinTrackingDeerStagHunt
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.run_rung0 import SCREEN_OVERRIDES, screen_actions

CONFIG = dict(config_env, **SCREEN_OVERRIDES)


def _state(env):
    return [(a.id, round(a.position.x, 9), round(a.position.y, 9), round(a.energy, 9)) for a in env.living()]


def test_screen_world_is_the_kin_tracking_world():
    a = KinTrackingDeerStagHunt(dict(CONFIG))
    b = ScreeningDeerStagHunt(dict(CONFIG))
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
    row = b.episode_row()
    assert set(row["labels"]) == set(LABELS)
    # nested lifetime labels: a broader label finds family at least as often
    counts = [row["labels"][label]["events_with"] for label in ("d_le_1", "d_le_2", "d_le_3", "d_le_4")]
    assert counts == sorted(counts)


def test_episode_distance_stops_at_founder_links():
    env = ScreeningDeerStagHunt(dict(CONFIG))
    env.life_parent.update({1000: [None, 0], 1001: [1000, 1], 1002: [1000, 1], 1003: [1001, 1], 1004: [1003, 0], 1005: [1004, 1]})
    assert env.episode_distance(1001, 1002) == 2
    assert env.episode_distance(1003, 1000) == 2
    assert env.episode_distance(1004, 1003) is None  # founder copy: a new episode family
    assert env.family_distance(1004, 1003) == 0
    assert env.episode_distance(1005, 1004) == 1
    assert env.episode_distance(1005, 1003) is None
    assert env.family_distance(1005, 1003) == 1


def _env_with(link):
    env = ScreeningDeerStagHunt(dict(CONFIG))
    env.reset(seed=2)
    p, q = env.predators[0], env.predators[1]
    up, uq = env.uid[p.id], env.uid[q.id]
    env.life_parent[uq] = [up, link] if link is not None else [None, 0]
    env._ancestry.clear()
    env._episode_ancestry.clear()
    return env, p, q


@pytest.mark.parametrize(
    "link, expected",
    [
        (1, set(LABELS)),  # a child: every label
        (0, {"d_le_1", "d_le_2", "d_le_3", "d_le_4"}),  # a founder copy: lifetime labels only
        (None, set()),  # unrelated
    ],
)
def test_members(link, expected):
    env, p, q = _env_with(link)
    family = env.members(p, [p, q])
    assert {label for label, group in family.items() if q in group} == expected


def test_help_records_r():
    env, p, q = _env_with(1)
    env._help(p, [p, q])
    s = env.screen_stats["d_le_1"]
    assert s["events_with"] == 1 and s["members"] == 1 and s["member_share_sum"] == 1.0
    assert s["r_count"] == 1 and math.isfinite(s["r_sum"])
    assert env.help_stats["catcher_events"] == 1 and env.help_stats["helped"] == 0


def _rows(r, share=0.5, events=100, gain=1.0):
    rows = []
    for e in range(1, 201):
        labels = {
            label: {
                "events_with": int(share * events),
                "r_sum": r[label] * 10,
                "r_count": 10,
                "members": 20,
                "member_share_sum": 5.0,
            }
            for label in LABELS
        }
        row = {"episode": e, "catcher_events": events, "labels": labels}
        if e >= 151:
            row["gains"] = [gain] * 5
        rows.append(row)
    return rows


def test_label_result_and_choice():
    r = {"d_le_1": 0.9, "d_le_2": 0.7, "d_le_3": 0.3, "d_le_4": 0.2, "episode_d_le_4": 0.7}
    runs = {"a": _rows(r), "b": _rows(r)}
    results = {label: follow_c.label_result(runs, label, resamples=50) for label in LABELS}
    assert results["d_le_1"]["r"] == pytest.approx(0.9)
    assert results["d_le_1"]["k_run"] == pytest.approx(1.25 / 0.9)
    assert results["d_le_1"]["pass"] and results["d_le_2"]["pass"]
    assert not results["d_le_4"]["checks"]["F1_transfer_not_food"]  # 1.25 / 0.2 > 5
    assert follow_c.choose(results) == "d_le_1"
    # a tie in k_run goes to the broader label
    tied = {"d_le_1": 0.7, "d_le_2": 0.7, "d_le_3": 0.3, "d_le_4": 0.2, "episode_d_le_4": 0.1}
    results = {label: follow_c.label_result({"a": _rows(tied)}, label, resamples=50) for label in LABELS}
    assert follow_c.choose(results) == "d_le_2"
    # too few events with family: F0 fails everywhere, stop
    results = {label: follow_c.label_result({"a": _rows(r, share=0.1)}, label, resamples=50) for label in LABELS}
    assert follow_c.choose(results) is None
    # F2: a small median gain cannot carry the energy created
    results = {label: follow_c.label_result({"a": _rows(r, gain=0.1)}, label, resamples=50) for label in LABELS}
    assert not results["d_le_2"]["checks"]["F2_ecology_kept"]


def test_report(tmp_path):
    import json

    r = {"d_le_1": 0.9, "d_le_2": 0.7, "d_le_3": 0.3, "d_le_4": 0.2, "episode_d_le_4": 0.7}
    (tmp_path / "main3_L1.json").write_text(json.dumps({"checkpoint": "x", "rows": _rows(r)}))
    summary = follow_c.report(tmp_path, resamples=50)
    assert summary["chosen"] == "d_le_1" and summary["verdict"].startswith("go to follow-up D with d_le_1")
    assert (tmp_path / "output.txt").exists()
