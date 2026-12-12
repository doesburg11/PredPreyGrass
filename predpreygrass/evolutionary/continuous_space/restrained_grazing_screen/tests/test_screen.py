"""Restrained grazing screen: the gatherer world keeps PredPreyGrass's grass and energy rules (PREREG.md)."""
import math
import subprocess
from pathlib import Path

import numpy as np

from predpreygrass.evolutionary.continuous_space.restrained_grazing_screen import screen as sc
from predpreygrass.evolutionary.continuous_space.restrained_grazing_screen.geometry import Vector
from predpreygrass.evolutionary.continuous_space.restrained_grazing_screen.grass import Grass
from predpreygrass.evolutionary.continuous_space.restrained_grazing_screen.world import OVER, RESTRAINED, Config, World

HERE = Path(__file__).resolve().parents[1]
SRC = HERE.parents[2] / "non_evolutionary" / "continuous_space" / "deer_stag_hunt" / "grass.py"


def test_grass_is_a_frozen_copy():
    ours = (HERE / "grass.py").read_text().splitlines()
    src = SRC.read_text().splitlines()
    # our copy adds a two-line header to the docstring and changes only the geometry import
    assert ours[0].startswith('"""Frozen copy') and ours[2] == src[0][3:]
    assert ours[3:] == [line.replace("non_evolutionary.continuous_space.deer_stag_hunt",
                                     "evolutionary.continuous_space.restrained_grazing_screen") for line in src[1:]]


class _Prey:
    def __init__(self, i, x, y):
        self.id, self.alive, self.position = i, True, Vector(x, y)


def _state(g):
    return [(p.position.x, p.position.y, p.biomass, p.regrow, p.ready_at) for p in g.patches]


def test_grazing_matches_grass_advance_when_stops_equal_stubble():
    # all gatherers stop at the stubble: our per-gatherer grazing must equal Grass.advance exactly
    w = World(Config(n_restrained=0, n_over=30), 3)
    ref = Grass(800, 800, regrowth="grazed", stubble=0.2)
    ref.reset(3)
    rng = np.random.default_rng(0)
    # put gatherers on patches so they bite; keep them still
    for i in range(30):
        p = w.grass.patches[i * 3]
        w.x[i], w.y[i] = p.position.x + rng.uniform(-5, 5), p.position.y + rng.uniform(-5, 5)
    prey = [_Prey(i, w.x[i], w.y[i]) for i in range(30)]
    for _ in range(600):
        eaten = w._advance_grass(w.stops())
        ref_eaten = ref.advance(prey)
        assert np.allclose(eaten, [ref_eaten.get(i, 0.0) for i in range(30)])
        assert _state(w.grass) == _state(ref)


def test_restrained_never_bites_below_its_stop():
    w = World(Config(n_restrained=30, n_over=0), 4)
    for i in range(30):
        p = w.grass.patches[i]
        w.x[i], w.y[i] = p.position.x, p.position.y
    for _ in range(300):
        before = [p.biomass for p in w.grass.patches]
        w._advance_grass(w.stops())
        for b0, p in zip(before, w.grass.patches):
            if p.biomass < b0 - 1e-12:  # bitten this step
                assert p.biomass >= 0.6 - 1e-12


def test_energy_birth_and_ids():
    c = Config(n_restrained=1, n_over=0, grass_count=0, clustered=False)
    w = World(c, 1)
    w.energy[:] = 6.99
    w.step()  # searching: moves at full speed, pays both costs, no food
    e = 6.99 - c.resting_cost - c.speed_cost * c.speed
    assert math.isclose(w.energy[0], e)
    w.energy[0] = c.threshold + 0.5
    x0, y0 = w.x[0], w.y[0]
    w.step()
    assert len(w.x) == 2 and w.typ[1] == RESTRAINED and w.energy[1] == c.e_init
    assert math.isclose(w.energy[0], c.threshold + 0.5 - c.birth_cost - c.resting_cost - c.speed_cost * c.speed)
    d = math.hypot((w.x[1] - w.x[0] + 400) % 800 - 400, (w.y[1] - w.y[0] + 400) % 800 - 400)
    assert math.isclose(d, 2 * c.radius, rel_tol=1e-9)
    assert w.own_births == {0: 1} and list(w.ids) == [0, 1]
    w.energy[1] = 0.0001
    w.step()
    assert 1 in w.died_at and list(w.ids) == [0]
    assert (x0, y0) != (w.x[0], w.y[0])


def test_mutation_flips_child_type():
    c = Config(n_restrained=5, n_over=0, grass_count=0, clustered=False, mu=1.0)
    w = World(c, 2)
    w.energy[:] = c.threshold + 1
    w.step()
    assert np.all(w.typ[5:] == OVER)


def test_neutral_label_switch_changes_nothing():
    stops = (0.6, 0.6)
    w0 = World(sc.cfg(True, stops, 30, 0), 9)
    w0.run(500)
    a, b = w0.clone(), w0.clone()
    a.reseed(11)
    b.reseed(11)
    a.typ[3] = 1 - a.typ[3]
    a.run(800)
    b.run(800)
    assert np.array_equal(a.x, b.x) and np.array_equal(a.energy, b.energy) and a.own_births == b.own_births


def test_run_until_dead_reports_births_and_censoring():
    w = World(Config(n_restrained=10, n_over=0), 5)
    w.run(300)
    ident = int(w.ids[0])
    births, censored = w.run_until_dead(ident, 50)
    assert censored == (ident not in w.died_at) and births == w.own_births.get(ident, 0)


def _trial(arm, fixed_per_b, n=40, nb=25, resident=100):
    return [{"kind": "trial", "arm": arm, "burnin": b, "burnin_alive": True, "resident_n": resident,
             "trials": [{"outcome": "fixed" if k < f else "lost", "steps": 10, "reached_half": k < f}
                        for k in range(n)]} for b, f in enumerate(fixed_per_b(nb))]


def _maint(arm, start, d, n=20, pop=100):
    return [{"kind": "maint", "arm": arm, "start": start, "seed": s, "extinct": False, "d_long": d, "d_end": d,
             "pop_long": pop, "R_end": int(pop * (1 - d)), "U_end": int(pop * d), "births_per_step": 0.05}
            for s in range(n)]


def _life(arm, diff, nb=25, n=40, cens=False, group=0.5):
    return [{"kind": "life", "arm": arm, "burnin": b, "burnin_alive": True,
             "trials": [{"switched": 2 + diff + 0.5 * ((b + k) % 3 - 1), "unswitched": 2.0, "censored": cens,
                         "n_mates": 2, "mates_mean": 2 + diff - group + 0.3 * ((b + k) % 2), "mates_censored": 0}
                        for k in range(n)]} for b in range(nb)]


def _results(dp=0, dw=10, life_diff=0.5, neutral_life=0.0, wd=0.9, group=0.5):
    r = []
    r += _trial("D_P", lambda nb: [dp] * nb)
    r += _trial("D_N", lambda nb: [1 if b % 3 == 0 else 0 for b in range(nb)])  # rho ~ 0.009
    r += _trial("D_W", lambda nb: [dw] * nb)
    r += _trial("D_NW", lambda nb: [1 if b % 3 == 0 else 0 for b in range(nb)])
    r += _trial("R_P", lambda nb: [20] * nb, resident=20)
    r += _trial("R_N", lambda nb: [2] * nb, resident=20)
    r += _maint("M_P", "common", 0.02) + _maint("M_P", "rare", 0.02) + _maint("M_W", "common", wd)
    r += _maint("M_N", "common", 0.5)
    r += _life("L_D_P", life_diff, group=group) + _life("L_D_W", 3.0) + _life("L_R_P", -1.0)
    r += [{**x, "trials": [{**t, "switched": t["unswitched"] + neutral_life} for t in x["trials"]]}
          for x in _life("L_D_N", 0.0)]
    return r


def test_judge_levels_and_dilemma():
    v = sc.judge(_results())["verdict"]
    assert v["level2"] == "MET" and v["level1"] == "MET" and v["dilemma"] == "DILEMMA" and v["screen_passed"]
    v = sc.judge(_results(life_diff=-0.5))["verdict"]
    assert v["dilemma"] == "NO_LASTING_COST" and not v["screen_passed"]
    v = sc.judge(_results(life_diff=0.0))["verdict"]
    assert v["dilemma"] == "UNRESOLVED"
    v = sc.judge(_results(wd=0.5))["verdict"]  # control does not take over
    assert v["level2"] == "NOT MET" and v["level1"] == "NOT MET"
    v = sc.judge(_results(dp=1))["verdict"]  # over-grazers fix as often as neutral
    assert v["level2"] == "NOT MET"
    assert sc.judge(_results(neutral_life=1.0))["verdict"]["dilemma"] == "INVALID"
    # a private payoff without a within-group edge is not a dilemma
    assert sc.judge(_results(group=-0.5))["verdict"]["dilemma"] == "UNRESOLVED"


def test_judge_extinction_after_introduction_invalidates():
    r = _results()
    for row in r:
        if row["kind"] == "trial" and row["arm"] == "D_P":
            for t in row["trials"]:
                t["outcome"] = "extinct"
    v = sc.judge(r)
    assert not v["validity"]["V1"]["D_P"] and v["verdict"]["level2"] == "INVALID" and not v["verdict"]["screen_passed"]


def test_judge_neutral_pairs_must_each_be_equal():
    r = _results()
    for row in r:
        if row["kind"] == "life" and row["arm"] == "L_D_N":
            for k, t in enumerate(row["trials"]):
                t["switched"] = t["unswitched"] + (1 if k % 2 else -1)  # mean 0, pairs differ
    v = sc.judge(r)
    assert not v["validity"]["V5_neutral_every_pair_equal"] and v["verdict"]["dilemma"] == "INVALID"


def test_budget_kill_does_not_wait_for_a_task(tmp_path):
    import time

    import pytest
    t0 = time.time()
    with pytest.raises(SystemExit):
        sc.run(tmp_path / "k", workers=1, budget_h=1e-6)
    assert time.time() - t0 < 30 and (tmp_path / "k" / "KILLED.txt").exists()


def test_smoke_runs(tmp_path):
    r = subprocess.run([str(HERE.parents[3] / ".conda" / "bin" / "python"), "-m",
                        "predpreygrass.evolutionary.continuous_space.restrained_grazing_screen.screen", "--smoke",
                        "--out", str(tmp_path / "s")], capture_output=True, text=True, cwd=HERE.parents[3],
                       timeout=600)
    assert r.returncode == 0, r.stderr
