import numpy as np
import pytest

from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution.config import PRESETS
from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution.world import Carnivore, ErlWorld
from predpreygrass.evolutionary.discrete_space.eco_evolutionary_ir_sharing.world import IrWorld, gene_class

SMALL = {**PRESETS["step1"], "strategy": "ERL", "seed": 3}


def _state(w):
    return ([(a.agent_id, a.row, a.col, round(a.energy, 12)) for a in w.agents],
            [(c.carnivore_id, c.row, c.col, round(c.energy, 12)) for c in w.carnivores], w.rng.random())


def test_off_equals_erlworld():
    a = ErlWorld(dict(SMALL), np.random.default_rng(3))
    b = IrWorld(dict(SMALL), np.random.default_rng(3))
    for _ in range(300):
        a.step(); b.step()
    assert _state(a) == _state(b)


def test_on_world_stream_untouched_at_start():
    """Founder genes use the separate generator: initial layouts equal."""
    a = ErlWorld(dict(SMALL), np.random.default_rng(3))
    b = IrWorld({**SMALL, "ir_sharing": True}, np.random.default_rng(3))
    assert _state(a) == _state(b)
    assert all(hasattr(c, "g") for c in b.carnivores)


def test_gene_class():
    assert gene_class(1, 0) == 0 and gene_class(1, 1) == 1 and gene_class(0, 0) == 2 and gene_class(0.6, 0.4) == 3


def _two(arm="test", **kw):
    w = IrWorld({**SMALL, "ir_sharing": True, "ir_arm": arm, "ir_o": 1.0, "ir_a": 0.0, "ir_e": 0.0, **kw},
                np.random.default_rng(3))
    for c in w.carnivores:
        w.occupant.pop((c.row, c.col), None)
    w.carnivores = []
    mk = lambda i, r, col, g, b: Carnivore(carnivore_id=1000 + i, row=r, col=col, energy=10.0, health=15.0)
    d, r_ = mk(0, 5, 5, 1, 0), mk(1, 5, 6, 1, 0)
    for c, (g, b) in ((d, (1.0, 0.0)), (r_, (1.0, 0.0))):
        c.g, c.b, c.views = g, b, {}
        w.carnivores.append(c)
        w.occupant[(c.row, c.col)] = c
    return w, d, r_


def test_help_good_recipient():
    w, d, r = _two(ir_q=1.0)
    w._ir_share(d)
    assert d.energy == pytest.approx(9.5) and r.energy == pytest.approx(11.5)
    assert r.views[d.carnivore_id] == 1


def test_refuse_bad_recipient_justified_and_unjustified():
    w, d, r = _two(ir_q=1.0)
    d.views[r.carnivore_id] = 0
    w._ir_share(d)
    assert d.energy == 10.0 and r.energy == 10.0
    assert r.views[d.carnivore_id] == 0          # recipient sees itself as good: unjustified refusal
    w, d, r = _two(ir_q=1.0)
    d.views[r.carnivore_id] = 0
    r.views[r.carnivore_id] = 0                  # observer (here the recipient) sees recipient as bad: justified
    w._ir_share(d)
    assert r.views[d.carnivore_id] == 1


def test_unable_and_cap():
    w, d, r = _two(ir_q=1.0)
    d.energy = 0.4
    w._ir_share(d)
    assert d.energy == 0.4 and w.ir_stats["unable"] == 1
    w, d, r = _two(ir_q=1.0)
    r.energy = 19.0
    w._ir_share(d)
    assert r.energy == w.cfg["max_energy_carnivore"]


def test_no_neighbour_no_draw():
    w, d, r = _two()
    w.occupant.pop((r.row, r.col)); r.row, r.col = 50, 50; w.occupant[(50, 50)] = r
    s = w.ir_rng.bit_generator.state
    w._ir_share(d)
    assert w.ir_rng.bit_generator.state == s and w.ir_stats["encounters"] == 0


def test_inheritance_mutation_bounds():
    w, d, r = _two(ir_mu=1.0, ir_sigma=5.0)
    child = Carnivore(carnivore_id=5, row=0, col=0, energy=1.0, health=1.0)
    for _ in range(50):
        w._ir_child_genes(child, d)
        assert 0.0 <= child.g <= 1.0 and 0.0 <= child.b <= 1.0
    w2, d2, _ = _two(ir_mu=0.0)
    w2._ir_child_genes(child, d2)
    assert (child.g, child.b) == (d2.g, d2.b) and child.views == {}


def test_on_runs_and_offspring_have_genes():
    w = IrWorld({**SMALL, "ir_sharing": True}, np.random.default_rng(3))
    for _ in range(1500):
        w.step()
    assert all(hasattr(c, "g") and hasattr(c, "views") for c in w.carnivores)
    assert w.ir_stats["bites"] > 0


def _corpse_world(energy):
    from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution.world import Corpse, _DIRS
    w, d, r = _two(ir_q=1.0)
    d.energy = energy
    for i, (dr, dc) in enumerate(_DIRS):
        t = (d.row + dr, d.col + dc)
        if t not in w.occupant and w.terrain[t] == 0:
            w.corpses[t] = Corpse(kind="agent", energy=4.0)
            return w, d, r, i
    raise AssertionError


def test_bite_at_max_energy_shares():
    w, d, r, i = _corpse_world(w_max := 20.0)
    w._resolve_carnivore_action(d, i)
    assert w.ir_stats["bites"] == 1 and w.ir_stats["encounters"] == 1 and w.ir_stats["helped"] == 1


def test_move_is_not_bite():
    w, d, r, i = _corpse_world(10.0)
    w.corpses.clear()
    w._resolve_carnivore_action(d, i)
    assert w.ir_stats["bites"] == 0


def test_shuffled_consults_third_party():
    w, d, r = _two(arm="shuffled", ir_q=1.0)
    z = Carnivore(carnivore_id=2000, row=60, col=60, energy=10.0, health=15.0)
    z.g, z.b, z.views = 0.0, 0.0, {}
    w.carnivores.append(z); w.occupant[(60, 60)] = z
    d.views[r.carnivore_id] = 0      # test arm would refuse; shuffled consults z (good) and helps
    w._ir_share(d)
    assert w.ir_stats["helped"] == 1
    w, d, r = _two(arm="shuffled", ir_q=1.0)
    z = Carnivore(carnivore_id=2000, row=60, col=60, energy=10.0, health=15.0)
    z.g, z.b, z.views = 0.0, 0.0, {}
    w.carnivores.append(z); w.occupant[(60, 60)] = z
    d.views[z.carnivore_id] = 0      # good recipient, bad third party: refuses
    w._ir_share(d)
    assert w.ir_stats["helped"] == 0


def test_third_party_observer_private_standing():
    w, d, r = _two(ir_q=1.0)
    o = Carnivore(carnivore_id=3000, row=6, col=5, energy=10.0, health=15.0)
    o.g, o.b, o.views = 1.0, 0.0, {r.carnivore_id: 0}      # o privately sees r as bad
    w.carnivores.append(o); w.occupant[(6, 5)] = o
    d.views[r.carnivore_id] = 0
    near = w._ir_near(d)
    real = w.ir_rng.integers
    w.ir_rng = type("R", (), {"integers": lambda self, a, b: near.index(r), "random": lambda self: 0.0})()
    w._ir_share(d)                     # random() = 0: consult, intend if pr > 0 (b = 0: no), observe, no flip
    assert d.energy == 10.0
    assert o.views[d.carnivore_id] == 1   # o: recipient bad -> refusal justified -> good
    assert r.views[d.carnivore_id] == 0   # r: sees itself as good -> unjustified -> bad


def test_births_inherit_genes_and_no_offspring_count():
    w = IrWorld({**SMALL, "ir_sharing": True, "ir_mu": 0.0}, np.random.default_rng(3))
    for c in w.carnivores:
        c.energy = 1.0
    p = w.carnivores[0]
    p.energy, p.g, p.b = 19.5, 0.3, 0.7
    n0 = len(w.carnivores)
    w._handle_carnivore_reproduction()
    kids = w.carnivores[n0:]
    assert len(kids) == 1 and (kids[0].g, kids[0].b) == (0.3, 0.7) and kids[0].views == {}
    assert p.offspring_count == 0 and w.carnivore_births == 1


def test_invasion_converts_fraction():
    w = IrWorld({**SMALL, "ir_sharing": True, "ir_invade_step": 50, "ir_invade_frac": 1.0}, np.random.default_rng(3))
    for _ in range(50):
        w.step()
    assert w.ir_invaded == len([c for c in w.carnivores if c.alive]) > 0
    assert all((c.g, c.b) == (0.0, 0.0) for c in w.carnivores if c.alive)


def _far(w, c, r, col):
    w.occupant.pop((c.row, c.col)); c.row, c.col = r, col; w.occupant[(r, col)] = c


def test_global_far_recipient_helped_observes_once_local_observer_updates():
    w, d, r = _two(ir_q=1.0, ir_global=True)
    near = Carnivore(carnivore_id=2000, row=5, col=4, energy=10.0, health=15.0)
    near.g, near.b, near.views = 1.0, 0.0, {}
    w.carnivores.append(near); w.occupant[(5, 4)] = near
    _far(w, r, 40, 40)
    dead = Carnivore(carnivore_id=2001, row=41, col=41, energy=10.0, health=15.0)
    dead.g, dead.b, dead.views, dead.alive = 1.0, 0.0, {}, False
    w.carnivores.append(dead)
    seen = {"r": 0, "near": 0, "dead": 0}
    for _ in range(400):
        r.energy = near.energy = d.energy = 10.0
        r.views, near.views = {}, {}
        w._ir_share(d)
        got = [k for k, c in (("r", r), ("near", near), ("dead", dead)) if c.energy > 10.0]
        assert len(got) == 1 and got[0] != "dead"
        seen[got[0]] += 1
        assert near.views[d.carnivore_id] == 1          # local observer updates even when the recipient is far
        if got[0] == "r":
            assert r.views[d.carnivore_id] == 1
    assert 150 < seen["r"] < 250 and seen["dead"] == 0


def test_global_isolated_donor_no_encounter():
    w, d, r = _two(ir_q=1.0, ir_global=True)
    _far(w, r, 40, 40)
    s = w.ir_rng.bit_generator.state
    w._ir_share(d)
    assert w.ir_rng.bit_generator.state == s and d.energy == 10.0 and r.energy == 10.0


def test_logging_changes_nothing():
    cfg = {**SMALL, "ir_sharing": True}
    a = IrWorld(dict(cfg), np.random.default_rng(3))
    b = IrWorld({**cfg, "ir_log": (0, 10**9)}, np.random.default_rng(3))
    for _ in range(800):
        a.step(); b.step()
    assert _state(a) == _state(b) and a.ir_rng.random() == b.ir_rng.random()
    assert len(b.ir_pairs) == a.ir_stats["encounters"] > 0 and a.ir_pairs == []
    assert all(k in (0, 1, 2) for *_, k in b.ir_pairs)
