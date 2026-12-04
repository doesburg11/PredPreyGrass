"""follow_g: the birth debt, its accounting, and the two gates."""

import json

import numpy as np
import pytest

from predpreygrass.evolutionary.continuous_space.eco_evolutionary_deer_stag_hunt import genes
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_deer_stag_hunt.config.config_env import config_env
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection import follow_b, follow_d, follow_g
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.follow_g import DebtHelping
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.run_rung0 import SCREEN_OVERRIDES, screen_actions

CONFIG = dict(config_env, **SCREEN_OVERRIDES)


def _two(arm="family"):
    env = DebtHelping(dict(CONFIG), arm=arm)
    env.reset(seed=2)
    p, q = env.predators[0], env.predators[1]
    up, uq = env.uid[p.id], env.uid[q.id]
    env.life_parent[uq] = [up, 1]
    env._ancestry.clear()
    env.h[up] = 1.0
    p.energy, q.energy = 10.0, 5.0
    return env, p, q


def test_help_creates_debt_not_an_energy_loss():
    env, p, q = _two()
    env._help(p, [p, q])
    assert p.energy == 10.0  # unchanged
    assert q.energy == pytest.approx(5.0 + follow_d.K * follow_b.C)
    assert env.debt[env.uid[p.id]] == pytest.approx(follow_b.C)
    assert env.debt_stats["debt_incurred"] == pytest.approx(follow_b.C)


def test_debt_paid_at_the_threshold_before_birth():
    env, p, q = _two()
    uid = env.uid[p.id]
    t = env.threshold["predator"]
    env.debt[uid] = 1.0
    p.energy = t + 0.4  # pays 1.0, drops below the threshold: no birth now
    env._reproduce({}, {})
    assert env.debt[uid] == 0.0 and p.energy == pytest.approx(t - 0.6)
    assert env.debt_stats["debt_paid"] == pytest.approx(1.0) and env.debt_stats["births"] == 0
    env.debt[uid] = 0.5
    p.energy = t - 0.1  # below the threshold: nothing paid
    env._reproduce({}, {})
    assert env.debt[uid] == 0.5
    p.energy = t + 2.0  # pays 0.5 and still gives birth
    env._reproduce({}, {})
    assert env.debt[uid] == 0.0 and env.debt_stats["births"] >= 1


def test_episode_accounting_and_reset():
    env = DebtHelping(dict(CONFIG), arm="global", help_seed=1)
    layout = genes.layout(env)
    rng = np.random.default_rng(0)
    obs, _ = env.reset(seed=0)
    for _ in range(1500):
        obs, _, terms, truncs, _ = env.step(screen_actions(env, obs, rng, layout))
        if terms["__all__"] or truncs["__all__"]:
            break
    d = env.episode_row()["debt"]
    assert env.help_stats["helped"] > 0, "the check needs helps"
    assert d["debt_incurred"] == pytest.approx(env.help_stats["helped"] * follow_b.C)
    assert d["debt_paid"] <= d["debt_incurred"] + 1e-9
    assert d["debt_paid"] + d["debt_outstanding_living"] + d["debt_lost_dead"] == pytest.approx(d["debt_incurred"])
    env.reset(seed=1)
    assert env.debt == {} and env.debt_stats["debt_incurred"] == 0.0


def test_neutral_arm_refused():
    with pytest.raises(ValueError):
        DebtHelping(dict(CONFIG), arm="neutral")


def test_gate_a():
    e = {f"c{i}": 0.7 for i in range(6)}
    assert follow_g.gate_a({f"c{i}": 0.4 for i in range(6)}, e)["verdict"].startswith("yes")
    assert follow_g.gate_a({f"c{i}": 0.7 if i < 3 else 0.4 for i in range(6)}, e)["verdict"].startswith("no")
    assert follow_g.gate_a({f"c{i}": 0.65 for i in range(6)}, e)["verdict"] == "inconclusive"  # drop < 0.1
    assert follow_g.gate_a({f"c{i}": 0.4 if i < 5 else None for i in range(6)}, e)["verdict"] == "inconclusive"


def test_report(tmp_path):
    g, e = tmp_path / "g", tmp_path / "e"
    g.mkdir(), e.mkdir()

    def rows(h, debt=False):
        out = []
        for ep in range(1, 201):
            r = {"episode": ep, "mean_h": h, "helped": 1, "catcher_events": 2}
            if debt:
                r["debt"] = {
                    "debt_incurred": 0.5,
                    "debt_paid": 0.5,
                    "payments": 1,
                    "births": 1,
                    "debt_lost_dead": 0.0,
                    "debt_outstanding_living": 0.0,
                }
            out.append(r)
        return out

    for i in range(1, 7):
        for s in (1, 2, 3, 4):
            (g / f"family_main3_L{i}_s{s}.json").write_text(json.dumps({"rows": rows(0.75, True)}))
            (g / f"global_main3_L{i}_s{s}.json").write_text(json.dumps({"rows": rows(0.05, True)}))
            for arm, h in (("family", 0.75), ("global", 0.05), ("neutral", 0.5)):
                (e / f"{arm}_main3_L{i}_s{s}.json").write_text(json.dumps({"rows": rows(h)}))
    summary = follow_g.report(g, e)
    assert summary["gate_a"]["verdict"].startswith("no")
    assert summary["gate_b"]["verdict"] == "kin selection supported"
    assert summary["debt"]["family"]["debt_paid_per_birth"] == pytest.approx(0.5)
