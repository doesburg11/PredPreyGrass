import numpy as np
import pytest

from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution.world import Carnivore
from predpreygrass.evolutionary.discrete_space.eco_evolutionary_ir_sharing.world import IrWorld
from predpreygrass.evolutionary.discrete_space.eco_evolutionary_kin_recognition.run_rung4 import make_cfg, verdict
from predpreygrass.evolutionary.discrete_space.eco_evolutionary_kin_recognition.world import ARMS, KinTagWorld

SWITCH = 150


def _cfg(arm, seed=3, **kw):
    return {**make_cfg(arm, seed), "ir_invade_step": SWITCH, "kt_switch_step": SWITCH, "kt_log": (SWITCH, 10**9), **kw}


def _state(w):
    return (
        [(a.agent_id, a.row, a.col, round(a.energy, 12)) for a in w.agents],
        [(c.carnivore_id, c.row, c.col, round(c.energy, 12), c.g) for c in w.carnivores],
        w.rng.random(),
        w.ir_rng.random(),
    )


def test_before_switch_equals_irworld():
    """Tags use their own generator: until the switch the world is IrWorld's, draw for draw."""
    cfg = _cfg("kin_tag", kt_switch_step=10**9, ir_invade_step=None)
    a = IrWorld({k: v for k, v in cfg.items() if not k.startswith("kt_")}, np.random.default_rng(3))
    b = KinTagWorld(cfg, np.random.default_rng(3))
    for _ in range(SWITCH):
        a.step()
        b.step()
    assert _state(a) == _state(b)


def test_arms_identical_until_switch():
    worlds = [KinTagWorld(_cfg(arm), np.random.default_rng(3)) for arm in ARMS]
    for _ in range(SWITCH):
        for w in worlds:
            w.step()
    states = [_state(w) for w in worlds]
    assert all(s == states[0] for s in states)
    assert all(w.kt_switched for w in worlds)
    assert all(not w.kt_pairs for w in worlds)


def test_tags_inherited_and_split():
    w = KinTagWorld(_cfg("kin_tag", kt_split=0.0), np.random.default_rng(3))
    parent = next(c for c in w.carnivores if c.alive)
    child = Carnivore(carnivore_id=99_999, row=0, col=0, energy=1.0, health=1.0)
    w._ir_child_genes(child, parent)
    assert child.label == parent.label and child.beard == parent.beard and child.ir_parent == parent.carnivore_id
    w.cfg["kt_split"] = 1.0
    w._ir_child_genes(child, parent)
    assert child.label != parent.label and child.label == w.kt_next_label - 1
    founders = [c for c in w.carnivores]
    assert len({c.label for c in founders}) == len(founders)
    assert all(c.beard == (c.g >= 0.5) for c in founders)


def test_converted_defectors_keep_tags():
    w = KinTagWorld(_cfg("falsebeard", ir_invade_frac=1.0), np.random.default_rng(3))
    before = {}
    while w.current_step < SWITCH:
        before = {c.carnivore_id: (c.label, c.beard) for c in w.carnivores if c.alive}
        w.step()
    living = [c for c in w.carnivores if c.alive and c.carnivore_id in before]
    assert living and all(c.g == 0.0 for c in living)
    assert all((c.label, c.beard) == before[c.carnivore_id] for c in living)


def _scene(arm):
    """Donor at (5, 5) with a neighbour, plus far carnivores; returns world and named carnivores."""
    w = KinTagWorld(_cfg(arm, ir_e=0.0), np.random.default_rng(3))
    for c in w.carnivores:
        w.occupant.pop((c.row, c.col), None)
    w.carnivores = []
    w.kt_switched = True

    def mk(i, r, col, g, label, beard):
        c = Carnivore(carnivore_id=1000 + i, row=r, col=col, energy=10.0, health=15.0)
        c.g, c.b, c.views, c.label, c.beard = g, 0.0, {}, label, beard
        w.carnivores.append(c)
        w.occupant[(r, col)] = c
        return c

    return w, {
        "donor": mk(0, 5, 5, 1.0, 7, True),
        "near": mk(1, 5, 6, 0.0, 8, False),
        "kin": mk(2, 50, 50, 0.0, 7, False),
        "beard": mk(3, 60, 60, 0.0, 9, True),
        "helper": mk(4, 70, 70, 1.0, 9, False),
    }


@pytest.mark.parametrize(
    "arm, expected",
    [
        ("local", {"near"}),
        ("global", {"near", "kin", "beard", "helper"}),
        ("kin_tag", {"kin"}),
        ("falsebeard", {"beard"}),
        ("green_beard", {"helper"}),
    ],
)
def test_recipient_pools(arm, expected):
    w, cs = _scene(arm)
    names = {id(c): n for n, c in cs.items()}
    pool = w._pool(cs["donor"], w._ir_near(cs["donor"]))
    assert {names[id(c)] for c in pool} == expected


def test_help_moves_energy_and_logs():
    w, cs = _scene("kin_tag")
    w.current_step = SWITCH
    w._ir_share(cs["donor"])
    assert cs["donor"].energy == pytest.approx(9.0) and cs["kin"].energy == pytest.approx(13.0)
    assert w.kt_stats == {"encounters": 1, "no_match": 0, "intended": 1, "helped": 1, "carnivore_steps": 0}
    assert w.kt_pairs == [(SWITCH, 1.0, 0.0, 0)]


def test_no_match_no_cost():
    w, cs = _scene("kin_tag")
    cs["kin"].label = 99
    w._ir_share(cs["donor"])
    assert cs["donor"].energy == 10.0 and w.kt_stats["no_match"] == 1 and w.kt_stats["helped"] == 0


def test_no_neighbour_no_encounter():
    w, cs = _scene("global")
    w.occupant.pop((5, 6))
    cs["near"].row, cs["near"].col = 90, 90
    w.occupant[(90, 90)] = cs["near"]
    w._ir_share(cs["donor"])
    assert w.kt_stats["encounters"] == 0 and cs["donor"].energy == 10.0


def _run(arm, end):
    return {"arm": arm, "end": "budget", "series": [(40_000, 10, end)]}


def test_verdict():
    base = [_run("local", 0.0)] * 4 + [_run("global", 1.0)] * 4 + [_run("green_beard", 0.0)] * 4
    assert verdict(base + [_run("kin_tag", 0.0)] * 4 + [_run("falsebeard", 0.9)] * 4)["verdict"] == "kin recognition supported"
    assert verdict(base + [_run("kin_tag", 1.0)] * 4 + [_run("falsebeard", 0.9)] * 4)["verdict"] == "descent not enough"
    mixed = [_run("kin_tag", 0.0)] * 2 + [_run("kin_tag", 1.0)] * 2
    assert verdict(base + mixed + [_run("falsebeard", 0.9)] * 4)["verdict"] == "inconclusive"
    bad = [_run("local", 1.0)] * 4 + [_run("global", 1.0)] * 4
    assert verdict(bad + [_run("kin_tag", 0.0)] * 4)["verdict"].startswith("not interpreted")
