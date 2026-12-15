"""Tests for the keyed world and the removal experiments of KS-03 (competition.py)."""
import copy
import os

import numpy as np
import pytest

from . import competition as c
from . import fast_world as f

RUNS = os.environ.get("PPG_BASE_RUNS")


def keyed_actions(w):
    """A policy that ignores what it sees: each animal's own noise picks the move."""
    act = np.zeros(w.n, np.int64)
    act[:] = f.keyed_noise(w.a[f.KEY, : w.n], w.t + 1, 9).argmax(1)
    return act


def state(w):
    a = w.a[:, : w.n]
    return {int(k): (int(a[2, i]), int(a[3, i]), float(w.e[i]), int(a[f.KIDS, i])) for i, k in enumerate(a[f.KEY])}


def test_keyed_world_repeats_and_copies_stay_equal():
    w1, w2 = f.FastWorld(3, scale=2, order="keyed"), f.FastWorld(3, scale=2, order="keyed")
    for _ in range(30):
        w1.step(keyed_actions(w1))
        w2.step(keyed_actions(w2))
    assert state(w1) == state(w2)
    w3 = copy.deepcopy(w1)
    for _ in range(30):
        w1.step(keyed_actions(w1))
        w3.step(keyed_actions(w3))
    assert state(w1) == state(w3) and np.array_equal(w1.eaten, w3.eaten)


def test_keys_unique_and_children_keyed_by_mother():
    w = f.FastWorld(4, scale=2, order="keyed")
    for _ in range(150):
        w.step(keyed_actions(w))
    keys = w.a[f.KEY, : w.n]
    assert len(set(keys.tolist())) == w.n and (keys >= 0).all()
    assert w.a[f.KIDS, : w.n].sum() > 0


def test_removal_acts_locally_at_first():
    """With moves that ignore what is seen, a removed predator changes nothing far away in the first steps."""
    w = f.FastWorld(5, scale=4, order="keyed")
    for _ in range(20):
        w.step(keyed_actions(w))
    sim = type("S", (), {})()
    sim.w = copy.deepcopy(w)
    i = int(np.flatnonzero(w.a[0, : w.n] == f.PRED)[0])
    x0, y0, num = w.a[2, i], w.a[3, i], w.a[1, i]
    c.Sim.remove(sim, [num])
    for _ in range(3):
        w.step(keyed_actions(w))
        sim.w.step(keyed_actions(sim.w))
    A, B = state(w), state(sim.w)
    differ = [k for k in set(A) | set(B) if A.get(k) != B.get(k)]
    far = [k for k in differ if max(abs((A.get(k) or B.get(k))[0] - x0), abs((A.get(k) or B.get(k))[1] - y0)) > 8]
    assert differ and not far


def test_remove_keeps_books():
    w = f.FastWorld(6, scale=2, order="keyed")
    sim = type("S", (), {})()
    sim.w = w
    nums = w.get("num")[:3]
    n0 = w.counts()
    c.Sim.remove(sim, nums)
    assert w.counts() == (n0[0] - 3, n0[1])
    assert not np.isin(w.get("num"), nums).any()
    assert w.occ.sum() == w.n and (w.g[f.PRED] > 0).sum() == w.counts()[0]


def test_ancestor_walks_back_to_the_depth():
    sim = type("S", (), {})()
    sim.tree = {0: (-1, 0), 1: (0, 100), 2: (1, 300), 3: (2, 600)}
    assert c.Sim.ancestor(sim, 3, 600) == 3
    assert c.Sim.ancestor(sim, 3, 599) == 2
    assert c.Sim.ancestor(sim, 3, 250) == 1
    assert c.Sim.ancestor(sim, 3, 50) == 0


def test_spaced_keeps_distance():
    r = np.random.default_rng(0)
    x, y = r.integers(0, 200, 1000), r.integers(0, 200, 1000)
    idx = c.spaced(x, y, 45, r)
    assert len(idx) > 5
    for a in idx:
        for b in idx:
            assert a == b or max(abs(x[a] - x[b]), abs(y[a] - y[b])) > 45


@pytest.mark.skipif(not RUNS, reason="needs PPG_BASE_RUNS (trained policies)")
def test_fork_without_removal_gives_zero(monkeypatch):
    """Placebo: if nothing is removed, every difference is exactly zero (the whole pipeline is deterministic)."""
    monkeypatch.setattr(c.Sim, "remove", lambda self, nums: None)
    out = c.run(RUNS, 43, 9, scale=4, burn=60, forks=2, steps=60, spacing=20, copies=2)
    assert out["end"] == "step limit" and len(out["forks"]) == 2
    for fk in out["forks"]:
        assert fk["focals"] > 0 and not fk["delta"].any() and not np.abs(fk["eaten"]).sum()
        assert fk["count"].sum() > 0


@pytest.mark.skipif(not RUNS, reason="needs PPG_BASE_RUNS (trained policies)")
def test_fork_with_removal_tallies():
    out = c.run(RUNS, 43, 9, scale=4, burn=60, forks=1, steps=60, spacing=20, copies=2)
    fk = out["forks"][0]
    cnt = fk["count"]
    assert cnt.shape[1:] == (c.RMAX + 1, len(c.DEPTHS) + 1, 2) and fk["eaten"].shape[:2] == (len(c.WINDOWS), fk["focals"])
    assert (cnt[:, 0] == 0).all()  # no predator shares a cell with a focal
    per_depth = cnt.sum((1, 3))
    assert (per_depth == per_depth[:, :1]).all()  # every recipient is kin or not at every depth
    assert np.abs(fk["eaten"]).sum() > 0
    assert len(fk["focal_eaten"]) == fk["focals"]


def fake_run(k, i, arm, signal, kin_near, rng, end="step limit"):
    """Forks with recipients at every distance; near recipients eat `signal` more; a share `kin_near` of the near ones are kin."""
    from . import ks03_runs as r

    forks = []
    for _ in range(4):
        count = np.zeros((c.RMAX + 1, len(c.DEPTHS) + 1, 2), np.int64)
        eaten = np.zeros((len(c.WINDOWS), c.RMAX + 1, len(c.DEPTHS) + 1, 2))
        for d in range(1, c.RMAX + 1):
            n = 8 * d
            kin = int(round(n * (kin_near if d <= 5 else 0.01)))
            count[d, :, 1], count[d, :, 0] = kin, n - kin
            noise = rng.normal(0, 0.5, (len(c.WINDOWS), len(c.DEPTHS) + 1, 2)) * n
            eaten[:, d] = noise + (signal * count[d] if d <= 5 else 0)
        forks.append({"step": 0, "focals": 40, "shared": [0.01] * 4, "predators": 1200, "prey": 1200, "count": count.tolist(),
                      "delta": np.zeros_like(count).tolist(), "eaten": eaten.tolist(), "focal_eaten": 400.0, "focal_children": 30})
    return {"policy": k, "i": i, "arm": arm, "seed": r.seed_of(k, i), "end": end, "forks": forks}


def fake_rows(signal, kin_local, extinct=0, seeds=None):
    from . import ks03_runs as r

    rng, rows = np.random.default_rng(0), []
    for k in r.POLICIES:
        for i in range(seeds or r.SEEDS):
            rows.append(fake_run(k, i, "local", signal, kin_local, rng, "extinct" if extinct and i < extinct else "step limit"))
            rows.append(fake_run(k, i, "scatter", signal, 0.01, rng))
    return rows


def test_judge_finds_local_competition_on_kin():
    from . import ks03_runs as r

    v = r.judge(fake_rows(2.0, 0.4))
    assert v["H3a"]["verdict"] == "met" and v["H3b"]["verdict"] == "met"
    rc = v["described"]["local"]["by depth"]["500"]["r_c d1-5"]
    assert 0.3 < rc[0] < 0.5  # gain proportional to headcount: r_c close to the relatedness in d1-5
    assert abs(v["described"]["scatter"]["by depth"]["500"]["r_c d1-5"][0]) < 0.1


def test_judge_without_signal_and_with_extinction():
    from . import ks03_runs as r

    v = r.judge(fake_rows(0.0, 0.4))
    assert v["H3a"]["verdict"] != "met"
    v = r.judge(fake_rows(2.0, 0.4, extinct=2))  # 10 of 25 pairs lost
    assert v["H3a"]["verdict"] == "invalid" and v["extinct"] == 10
    with pytest.raises(ValueError):
        r.judge(fake_rows(2.0, 0.4)[:-1])


def test_stop_rule_and_stopped_judge():
    from . import ks03_runs as r

    assert r.futile(fake_rows(-1.0, 0.4, seeds=r.INTERIM))
    assert not r.futile(fake_rows(2.0, 0.4, seeds=r.INTERIM))
    v = r.judge(fake_rows(2.0, 0.4, seeds=r.INTERIM), stopped=True)
    assert v["H3a"]["verdict"] == "not met" and v["H3a"]["stopped_halfway"]


def test_kin_excess_by_hand():
    """One fork: near ring 2 kin (gain 5 each) and 2 non-kin (gain 1 each); far ring 10 recipients with gain 0.5 each; P = 0.1."""
    from . import ks03_runs as r

    count = np.zeros((c.RMAX + 1, len(c.DEPTHS) + 1, 2), np.int64)
    eaten = np.zeros((len(c.WINDOWS), c.RMAX + 1, len(c.DEPTHS) + 1, 2))
    count[1, :, 1], count[2, :, 0], count[16, :, 0] = 2, 2, 10
    eaten[:, 1, :, 1], eaten[:, 2, :, 0], eaten[:, 16, :, 0] = 10.0, 2.0, 5.0
    run = {"forks": [{"focals": 2, "shared": [0.1] * 4, "count": count.tolist(), "eaten": eaten.tolist(), "delta": np.zeros_like(count).tolist()}]}
    excess, gain, n, bg, focals = r.parts(run)
    assert bg == 0.5 and n == 4 and gain == 12 - 0.5 * 4
    assert np.isclose(excess, ((10 - 0.5 * 2) - 0.1 * 10) / 0.9)
    assert np.isclose(r.kin_excess(run), excess / 2) and np.isclose(r.local(run), 10 / 4)
    assert np.isclose(r.headcount(run), (2 - 0.1 * 2) / 0.9 / 2)  # all neighbours at distance 1 are kin: r = 1


def test_extinct_scatter_run_drops_the_pair_from_both_tests():
    from . import ks03_runs as r

    rows = fake_rows(2.0, 0.4)
    for x in rows:
        if x["arm"] == "scatter" and x["i"] < 2:
            x["end"] = "extinct"
    v = r.judge(rows)
    assert v["H3a"]["pairs"] == v["H3b"]["pairs"] == 15 and v["H3a"]["verdict"] == "invalid"


def test_r_c_not_estimable_without_gain():
    from . import ks03_runs as r

    v = r.judge(fake_rows(-1.0, 0.4))
    assert v["described"]["local"]["by depth"]["500"]["r_c d1-5"] is None
    assert v["described"]["local"]["by depth"]["500"]["r next door minus r_c d1-5"] is None


def test_keyed_child_genome_does_not_depend_on_birth_order():
    import torch

    from .predators import Genomes

    anc = [torch.randn(3, 2), torch.randn(3)]
    founders = [p.expand(2, *p.shape).clone() for p in anc]
    out = []
    for order in ((2, 3), (3, 2)):
        b = Genomes(anc, founders, 0.1, 10, torch.Generator().manual_seed(0), keyed=True)
        w = type("W", (), {})()
        w.t, w.n = 5, 4
        w.a = np.zeros((len(f.INT), 4), np.int64)
        w.a[0] = f.PRED
        w.a[8] = [0, 0, 5, 5]
        w.a[7] = [0, 1, 0, 1]  # children carry their mother's row until births() gives them their own
        w.a[f.KEY] = [11, 12, 101, 202]
        w.a[:, 2:] = w.a[:, list(order)]
        b.births(w)
        out.append({int(w.a[f.KEY, i]): [p[w.a[7, i]].clone() for p in b.w] for i in (2, 3)})
    for k in (101, 202):
        assert all(torch.equal(x, y) for x, y in zip(out[0][k], out[1][k], strict=True))
    assert not torch.equal(out[0][101][0], founders[0][0])


@pytest.mark.skipif(not RUNS, reason="needs PPG_BASE_RUNS (trained policies)")
def test_fixed_batches_do_not_depend_on_batch_size_or_place():
    import torch

    from .networks import load_weights

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    w = load_weights(RUNS, 43, "prey", dev)
    g = torch.Generator().manual_seed(0)
    obs = (torch.rand((700, 4, 9, 9), generator=g) * 5).to(dev)
    perm = torch.randperm(700, generator=g).to(dev)
    full = c.fixed_batches(w, obs)
    assert torch.equal(full[:333], c.fixed_batches(w, obs[:333])) and torch.equal(full[perm], c.fixed_batches(w, obs[perm]))


def test_r_c_none_if_any_resample_has_no_gain(monkeypatch):
    """Codex's case: most runs with zero gain and zero excess, a few with gain."""
    from . import ks03_runs as r

    vals = iter([(0.0, 0.0)] * 21 + [(1.0, 1.0)] * 4)
    runs = list(range(25))
    monkeypatch.setattr(r, "parts", lambda run, **kw: (*next(vals), 0, 0, 0))
    assert r.pooled_ratio(runs) is None
