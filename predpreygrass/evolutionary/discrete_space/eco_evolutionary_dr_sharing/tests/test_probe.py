import numpy as np

from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution.config import PRESETS
from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution.world import ErlWorld
from predpreygrass.evolutionary.discrete_space.eco_evolutionary_dr_sharing import screen as S
from predpreygrass.evolutionary.discrete_space.eco_evolutionary_dr_sharing.world import DrProbeWorld


def _state(w):
    return (w.population_counts(), sorted((c.carnivore_id, c.row, c.col, round(c.energy, 9)) for c in w.carnivores if c.alive),
            w.rng.random())


def _run(cls, cfg, steps):
    w = cls(cfg, np.random.default_rng(cfg["seed"]))
    for _ in range(steps):
        w.step()
    return w


def test_off_equals_erlworld():
    cfg = {**PRESETS["step1"], "strategy": "ERL", "seed": 9001}
    assert _state(_run(DrProbeWorld, cfg, 400)) == _state(_run(ErlWorld, cfg, 400))


def test_gift_none_local_keeps_the_world_stream():
    """With no gifts and local births the probe only logs: the world is ErlWorld's."""
    cfg = {**PRESETS["step1"], "strategy": "ERL", "seed": 9002}
    probe = _run(DrProbeWorld, S.make_cfg("partner", "none", "local", 9002), 600)
    assert _state(probe) == _state(_run(ErlWorld, cfg, 600))
    assert probe.dr_stats["gifts"] == 0


def test_measure_return_informed_kin():
    turns = [(20_000, 1, 2, 0, False),      # returned by the turn at 20_010
             (20_005, 3, 4, 1, False),      # never returned
             (20_010, 2, 1, 0, True),       # returned by the turn at 26_000 (after the scoring window: still counts)
             (26_000, 1, 2, 2, True),       # outside the scoring window
             (19_000, 4, 3, 0, False)]      # before the window; earlier than 3 -> 4, so no return for it
    turns.sort()
    m = S.measure(turns)
    assert m["scored"] == 3 and m["late"] == 4
    assert abs(m["w"] - 2 / 3) < 1e-12
    assert abs(m["informed"] - 0.5) < 1e-12 and abs(m["kin"] - 0.5) < 1e-12 and abs(m["kin_parent"] - 0.25) < 1e-12


def test_turn_rules_and_gift():
    w = _run(DrProbeWorld, S.make_cfg("partner", "all", "global", 9003), 5)
    cs = [c for c in w.carnivores if c.alive][:3]
    assert len(cs) == 3
    a, b, c = cs
    for x in cs:
        w.occupant.pop((x.row, x.col), None)
    for x, (r, col) in zip(cs, ((40, 40), (40, 41), (41, 40))):
        assert (r, col) not in w.occupant
        x.row, x.col = r, col
        w.occupant[(r, col)] = x
    a.energy, b.energy, c.energy = 10.0, 19.5, 10.0
    a.dr_seen, a.dr_from = {c.carnivore_id: 3}, set()
    n0 = len(w.dr_turns)
    w._dr_turn(a)                                   # partner rule: c, the only one a has exchanged with
    assert w.dr_turns[-1][1:3] == (a.carnivore_id, c.carnivore_id) and w.dr_turns[-1][4] is False
    assert a.energy == 9.5 and c.energy == 11.5
    assert a.carnivore_id in c.dr_from and c.dr_seen[a.carnivore_id] == w.current_step
    w._dr_turn(c)                                   # c knows only a; informed, because a gave to c
    assert w.dr_turns[-1][1:3] == (c.carnivore_id, a.carnivore_id) and w.dr_turns[-1][4] is True
    a.dr_seen = {b.carnivore_id: 9, c.carnivore_id: 3}
    w._dr_turn(a)                                   # most recent partner is b; the gift is capped at 20
    assert w.dr_turns[-1][2] == b.carnivore_id and b.energy == 20.0
    a.energy = 0.4
    w._dr_turn(a)
    assert w.dr_stats["unable"] == 1 and a.energy == 0.4
    assert len(w.dr_turns) == n0 + 4


def test_kin_codes_and_global_births():
    w = _run(DrProbeWorld, S.make_cfg("random", "all", "global", 9004), 5)
    p = next(c for c in w.carnivores if c.alive)
    p.energy = 19.9
    n = len(w.carnivores)
    w._handle_carnivore_reproduction()
    kids = w.carnivores[n:]
    assert kids and all(k.dr_parent is not None for k in kids)
    k = next(k for k in kids if k.dr_parent == p.carnivore_id)
    assert w.occupant[(k.row, k.col)] is k and (k.row, k.col) not in w.corpses
