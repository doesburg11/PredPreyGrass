"""follow_f: reproduces E, the trace, the binned effects and the report."""

import json

import numpy as np
import pytest

from predpreygrass.evolutionary.continuous_space.eco_evolutionary_deer_stag_hunt import genes
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_deer_stag_hunt.config.config_env import config_env
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection import follow_f
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.follow_e import LoggingParentChildHelping
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.follow_f import TracingParentChildHelping
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.run_rung0 import SCREEN_OVERRIDES, screen_actions

CONFIG = dict(config_env, **SCREEN_OVERRIDES)


def _state(env):
    return [(a.id, round(a.position.x, 9), round(a.position.y, 9), round(a.energy, 9)) for a in env.living()]


def test_reproduces_follow_e_and_traces():
    a = LoggingParentChildHelping(dict(CONFIG), arm="family", help_seed=1)
    b = TracingParentChildHelping(dict(CONFIG), arm="family", help_seed=1)
    layout = genes.layout(a)
    ra, rb = np.random.default_rng(0), np.random.default_rng(0)
    for seed in range(2):
        oa, _ = a.reset(seed=seed)
        ob, _ = b.reset(seed=seed)
        for _ in range(1500):
            oa, _, ta, tra, _ = a.step(screen_actions(a, oa, ra, layout))
            ob, _, tb, trb, _ = b.step(screen_actions(b, ob, rb, layout))
            assert _state(a) == _state(b)
            if ta["__all__"] or tra["__all__"]:
                break
        assert a.h == b.h and a.help_stats == b.help_stats and a.log == b.log
        assert a.episode_row() == b.episode_row()
        rows = b.trace()
        treated = [r for r in rows if r[0]]
        assert len(treated) == b.help_stats["helped"]  # every help has a family pool
        assert all(r[5] is not None or r[6] is None for r in treated)
        assert all(r[9] >= 0 for r in rows)
    assert b.events, "the check needs catcher events with family"


def test_births_between_and_trace():
    env = TracingParentChildHelping(dict(CONFIG), arm="family")
    env.births_by = {7: [100, 900, 1200], 8: [50, 400]}
    assert env.births_between(7, 0, 1000) == 2
    assert env.births_between(7, 100, 1100) == 1  # (start, end]
    env.time_step = 1500
    env.events = [
        [0, 7, True, 0.5, [8], [8], {"r_h": 0.6, "r_neutral": 0.3, "near": True, "blocked": False}],
        [800, 7, False, 0.4, [8], [], None],
    ]
    rows = env.trace()
    assert rows[0] == [1, 0.5, 2, 2, 2, 0.6, 0.3, 1, 0, 1000]
    assert rows[1] == [0, 0.4, 2, 0, 0, None, None, None, None, 700]


def _units(d_catcher=-0.2, d_family=1.0, d_sib=0.5, r_n=0.5, r_h=0.6, units=40):
    rng = np.random.default_rng(3)
    out = []
    for _ in range(units):
        events = []
        for _ in range(50):
            h = float(rng.uniform())
            treated = int(rng.uniform() < h)
            bc = 1.0 + (d_catcher if treated else 0.0)
            bf = 1.0 + (d_family if treated else 0.0)
            bs = 0.5 + (d_sib if treated else 0.0)
            if treated:
                events.append([1, h, bc, bf, bs, r_h, r_n, 1, 0, 1000])
            else:
                events.append([0, h, bc, bf, bs, None, None, None, None, 1000])
        out.append(events)
    return out


def test_screen_effects_and_checks():
    res = follow_f.screen(_units(), resamples=200)
    pt = res["point"]
    assert pt["D_catcher"] == pytest.approx(-0.2) and pt["D_family"] == pytest.approx(1.0)
    assert pt["D_siblings"] == pytest.approx(0.5) and pt["balance"] == pytest.approx(0.3)
    assert res["checks"] == {"1_gene_level_r": True, "2_3_birth_balance": True, "3_siblings_main_channel": True}
    res = follow_f.screen(_units(d_catcher=-0.6, d_family=0.5, d_sib=0.1, r_h=0.3), resamples=200)
    assert res["checks"] == {"1_gene_level_r": False, "2_3_birth_balance": False, "3_siblings_main_channel": False}


def test_report_and_e_match(tmp_path):
    f_dir, e_dir = tmp_path / "f", tmp_path / "e"
    f_dir.mkdir(), e_dir.mkdir()
    rows = [{"episode": 1, "mean_h": 0.5}]
    traces = {str(k): ev for k, ev in zip(range(151, 201), _units(units=50))}
    for name, e_rows in (("family_main3_L1_s1", rows), ("family_main3_L2_s1", [{"episode": 1, "mean_h": 0.9}])):
        (f_dir / f"{name}.json").write_text(json.dumps({"rows": rows, "traces": traces}))
        (e_dir / f"{name}.json").write_text(json.dumps({"rows": e_rows}))
    assert follow_f.e_match(f_dir, e_dir) == {"family_main3_L1_s1": True, "family_main3_L2_s1": False}
    summary = follow_f.report(f_dir, e_dir, resamples=100)
    assert summary["runs_used"] == ["family_main3_L1_s1"]  # the mismatched run is void
    assert summary["result"]["checks"]["2_3_birth_balance"]
    assert (f_dir / "output.txt").exists()
