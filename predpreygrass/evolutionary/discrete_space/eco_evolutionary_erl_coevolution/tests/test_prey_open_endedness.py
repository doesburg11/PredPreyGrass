import json
import time
from types import SimpleNamespace

import numpy as np
import pytest

from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution import analyze_prey_open_endedness as po
from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution import prey_marker_gate as gate
from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution.networks import action_probs
from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution.study import PreyLog, prey_logged, splitmix64


# ---- probes and descriptors ----

def test_probes_count_order_and_values():
    probes = po.probe_observations()
    assert probes.shape == (648, 7)
    assert len(np.unique(probes, axis=0)) == 648
    assert set(np.unique(probes[:, :4])) == {0.0, 0.5, 1.0}
    assert set(probes[:, 4]) == {0.0, 1.0}
    assert set(probes[:, 5]) == {0.5, 1.0}  # health before energy, as in world._observe_agent
    assert set(probes[:, 6]) == {0.25, 0.75}


def test_probe_layout_matches_world_observation():
    world = gate.make_world(1, False)
    agent = world.agents[0]
    agent.health, agent.energy = 5.0, 7.5
    obs = world._observe_agent(agent)
    assert obs[5] == pytest.approx(5.0 / world.cfg["max_health_agent"])
    assert obs[6] == pytest.approx(7.5 / world.cfg["max_energy_agent"])
    assert len(obs) == po.probe_observations().shape[1]


def test_descriptors_match_world_action_probs():
    rng = np.random.default_rng(0)
    w, b = rng.normal(0, 3, size=(3, 7, 4)), rng.normal(0, 3, size=(3, 4))
    probes = po.probe_observations()
    d = po.descriptors(w, b, probes)
    for c in range(3):
        for p in range(0, 648, 37):
            np.testing.assert_allclose(d[c, p], action_probs(probes[p], w[c], b[c]), atol=1e-12)


# ---- logging rule ----

def test_splitmix64_reference_value():
    # First output of the reference SplitMix64 generator seeded with 0.
    assert splitmix64(0) == 0xE220A8397B1DCDAF


def test_prey_logged_rate_and_not_periodic():
    picks = np.array([prey_logged(i, 20) for i in range(200_000)])
    assert abs(picks.mean() - 0.05) < 0.003
    # not a fixed residue class of the id
    residues = {i % 20 for i in np.flatnonzero(picks[:2000])}
    assert len(residues) > 10


# ---- markers ----

def _fake(world, value):
    a = world.agents[0]
    k = world.n_prey_markers
    return SimpleNamespace(marker_w=np.full((k, 7, 4), value), marker_b=np.full((k, 4), value))


def test_marker_inheritance_operators():
    world = gate.make_world(1, True)
    world.cfg = {**world.cfg, "mutation_rate": 0.0}
    p, m = _fake(world, 1.0), _fake(world, 2.0)
    w, b = world._child_markers(p, None, mutate_markers=True)
    assert (w == 1.0).all() and (b == 1.0).all()  # no mate, no mutation at rate 0: a copy
    w, b = world._child_markers(p, m, mutate_markers=True)
    assert set(np.unique(w)) == {1.0, 2.0}  # per-site crossover
    world.cfg = {**world.cfg, "mutation_rate": 1.0}
    w, b = world._child_markers(p, None, mutate_markers=False)
    assert (w == 1.0).all()  # L/F strategies: copy without mutation
    w, b = world._child_markers(p, None, mutate_markers=True)
    assert (w != 1.0).all()


def test_founders_and_newborns_carry_markers():
    world = gate.make_world(2, True)
    for _ in range(40):
        world.step()
    assert world.agents and all(a.marker_w.shape == (3, 7, 4) and a.marker_b.shape == (3, 4) for a in world.agents)
    assert any(a.generation > 0 for a in world.agents)


def test_gate_passes_short(tmp_path):
    r = gate.smoke(1, 120, tmp_path / "s.npz")
    assert r["passed"], r


def test_gate_catches_marker_using_main_rng(tmp_path, monkeypatch):
    real = gate.make_world

    def sabotaged(seed, markers_on, strategy="ERL"):
        w = real(seed, markers_on, strategy)
        if markers_on:
            w.marker_rng = w.rng
        return w

    monkeypatch.setattr(gate, "make_world", sabotaged)
    r = gate.smoke(1, 60, tmp_path / "s.npz")
    assert not r["passed"] and r["first_mismatch_step"] >= 1


def test_prey_log_integrity_and_contents(tmp_path):
    world = gate.make_world(3, True)
    log = PreyLog(world, 20)
    for _ in range(60):
        world.step()
    n = log.finish(tmp_path / "ok.npz")
    data = po.load_prey(tmp_path / "ok.npz")
    assert len(data["agent_id"]) == n > 0
    assert all(prey_logged(int(i), 20) for i in data["agent_id"])
    world2 = gate.make_world(3, True)
    log2 = PreyLog(world2, 20)
    for _ in range(60):
        world2.step()
    log2.rows.pop(0)
    with pytest.raises(RuntimeError):
        log2.finish(tmp_path / "bad.npz")


# ---- analysis on synthetic lineage files ----

LOGGED_IDS = np.array([i for i in range(200_000) if prey_logged(i, 20)][:2000])
SEEDS = tuple(range(1, 13))

ARGS = SimpleNamespace(strategy="ERL", start=0, end=2000, window=100, late=1000, final=1500,
                       n_sub=30, n_perm=8, seed=1)


def _biases(kind, n_windows, per, rng, noise, span):
    out = []
    for t in range(n_windows):
        b = rng.normal(0, noise, size=(per, 4))
        if kind == "drift":
            b[:, 0] += -span / 2 + span * t / (n_windows - 1)
        out.append(b)
    return np.concatenate(out)


def _write(dirpath, seed, a_kind, m_kind, a_noise=0.3, m_noise=0.3, a_span=8.0, m_span=8.0, per=40):
    rng = np.random.default_rng(seed)
    n = 20 * per
    a_b = _biases(a_kind, 20, per, rng, a_noise, a_span)
    m_b = np.stack([_biases(m_kind, 20, per, rng, m_noise, m_span) for _ in range(3)], axis=1)
    born = np.concatenate([t * 100 + np.arange(per) for t in range(20)])
    np.savez_compressed(
        dirpath / f"sel_ERL_seed{seed}.npz",
        agent_id=LOGGED_IDS[:n], born_step=born, generation=np.ones(n, dtype=np.int64), death_step=born + 50,
        censored=np.zeros(n, dtype=np.int8),
        a_w=np.zeros((n, 7, 4), np.float32), a_b=a_b.astype(np.float32),
        m_w=np.zeros((n, 3, 7, 4), np.float32), m_b=m_b.astype(np.float32),
        l_w=np.zeros((n, 7, 4), np.float32), l_b=a_b.astype(np.float32),
    )


def _batch(tmp_path, seeds=SEEDS, extra=(), per=40, **kw):
    lin = tmp_path / "prey_lineage"
    lin.mkdir()
    lines = []
    for s in seeds:
        _write(lin, s, per=per, **kw)
        lines.append({"tag": "sel", "strategy": "ERL", "seed": s, "end_reason": "budget", "end_step": 2000,
                      "n_prey_logged": 20 * per})
    lines += list(extra)
    (tmp_path / "results.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    return lin


def test_end_to_end_open(tmp_path):
    _batch(tmp_path, a_kind="drift", m_kind="stationary")
    s = po.summarize(po.analyze_batch(tmp_path, "sel", ARGS, SEEDS))
    assert s["verdict"] == "OPEN", s


def test_end_to_end_marker_faster_not_shown(tmp_path):
    _batch(tmp_path, a_kind="stationary", m_kind="drift")
    s = po.summarize(po.analyze_batch(tmp_path, "sel", ARGS, SEEDS))
    assert s["verdict"] == "NOT_SHOWN"
    assert s["descriptive"]["p_reverse_marker_greater_raw_late"] < 0.05


def test_small_denominator_alone_does_not_give_open(tmp_path):
    # A barely moves but is very uniform (tiny permutation null); markers move more in absolute terms.
    _batch(tmp_path, a_kind="drift", m_kind="drift", a_noise=0.005, a_span=0.4, m_noise=1.5, m_span=2.0)
    s = po.summarize(po.analyze_batch(tmp_path, "sel", ARGS, SEEDS))
    assert s["p_excess_late"] < 0.05  # the excess-only endpoint would have said "faster"
    assert s["p_raw_late"] > 0.05
    assert s["verdict"] == "NOT_SHOWN"


def test_missing_lineage_is_integrity_failure(tmp_path):
    _batch(tmp_path, a_kind="drift", m_kind="stationary",
           extra=[{"tag": "sel", "strategy": "ERL", "seed": 99, "end_reason": "budget", "end_step": 2000}])
    with pytest.raises(po.IntegrityError):
        po.analyze_batch(tmp_path, "sel", ARGS, SEEDS + (99,))


def test_incomplete_and_low_birth_runs_excluded(tmp_path):
    lin = _batch(tmp_path, a_kind="drift", m_kind="stationary",
                 extra=[{"tag": "sel", "strategy": "ERL", "seed": 90, "end_reason": "agent_extinct", "end_step": 50,
                         "n_prey_logged": 800},
                        {"tag": "sel", "strategy": "ERL", "seed": 91, "end_reason": "budget", "end_step": 2000,
                         "n_prey_logged": 200}])
    _write(lin, 90, "drift", "stationary")
    _write(lin, 91, "drift", "stationary", per=10)
    res = po.analyze_batch(tmp_path, "sel", ARGS, SEEDS + (90, 91))
    assert res["runs"][90] == "excluded_incomplete_agent_extinct"
    assert res["runs"][91] == "excluded_low_births"
    s = po.summarize(res)
    assert s["exclusions"] == {"excluded_incomplete_agent_extinct": 1, "excluded_low_births": 1}
    assert s["n_usable"] == 12


def test_insufficient_data_precedence(tmp_path):
    _batch(tmp_path, seeds=range(1, 6), a_kind="drift", m_kind="stationary")
    res = po.analyze_batch(tmp_path, "sel", ARGS, tuple(range(1, 6)))
    assert po.summarize(res)["verdict"] == "INSUFFICIENT_DATA"
    assert po.interim(res)["decision"] == "INSUFFICIENT_DATA_PAUSE"


def test_interim_decisions(tmp_path):
    _batch(tmp_path, a_kind="stationary", m_kind="drift")
    assert po.interim(po.analyze_batch(tmp_path, "sel", ARGS, SEEDS))["decision"] == "STOP_NOT_SHOWN"


def test_interim_continue(tmp_path):
    _batch(tmp_path, a_kind="drift", m_kind="stationary")
    assert po.interim(po.analyze_batch(tmp_path, "sel", ARGS, SEEDS))["decision"] == "CONTINUE"


def test_interim_requires_all_interim_seeds(tmp_path):
    _batch(tmp_path, a_kind="drift", m_kind="stationary")
    with pytest.raises(RuntimeError, match="not ended"):
        po.analyze_batch(tmp_path, "sel", ARGS, po.INTERIM_SEEDS)
    with pytest.raises(RuntimeError, match="not ended"):
        po.analyze_batch(tmp_path, "sel", ARGS, po.FINAL_SEEDS)  # no final verdict on an unfinished batch


def test_same_subsample_and_permutations_for_all_networks(tmp_path):
    # If A and every marker hold the same networks, all their metrics must be identical.
    lin = tmp_path
    rng = np.random.default_rng(0)
    n = 800
    b = rng.normal(0, 1, size=(n, 4))
    born = np.concatenate([t * 100 + np.arange(40) for t in range(20)])
    np.savez_compressed(lin / "x.npz", agent_id=LOGGED_IDS[:n], born_step=born, generation=np.ones(n, dtype=np.int64),
                        death_step=born, censored=np.zeros(n, dtype=np.int8),
                        a_w=np.zeros((n, 7, 4), np.float32), a_b=b.astype(np.float32),
                        m_w=np.zeros((n, 3, 7, 4), np.float32), m_b=np.repeat(b[:, None], 3, 1).astype(np.float32),
                        l_w=np.zeros((n, 7, 4), np.float32), l_b=b.astype(np.float32))
    r = po.analyze_run(lin / "x.npz", po.probe_observations(), 7, ARGS)
    for k in po.METRIC_KEYS:
        assert r["networks"]["A"][k] == r["networks"]["B1"][k] == r["networks"]["B3"][k] == r["marker_median"][k]


def test_identity_check(tmp_path):
    ref = tmp_path / "ref.jsonl"
    base = {"strategy": "ERL", "end_step": 60000, "end_reason": "budget", "final_agents": 5, "final_carnivores": 3,
            "carnivore_births": 10, "carnivore_kills": 20}
    ref.write_text("\n".join(json.dumps({**base, "tag": "old", "seed": s}) for s in (1, 2)) + "\n")
    (tmp_path / "results.jsonl").write_text(
        json.dumps({**base, "tag": "new", "seed": 1}) + "\n"
        + json.dumps({**base, "tag": "new", "seed": 2, "final_agents": 6}) + "\n")
    mm = po.identity_check(tmp_path, "new", ref, "old", "ERL")
    assert mm == [(2, {"final_agents": (5, 6)})]


# ---- integrity: corrupt logs raise, never become exclusions ----

def _corrupt(tmp_path, seed, **changes):
    path = tmp_path / "prey_lineage" / f"sel_ERL_seed{seed}.npz"
    with np.load(path) as z:
        data = {k: z[k] for k in z.files}
    for k, f in changes.items():
        data[k] = f(data[k])
    np.savez_compressed(path, **data)


@pytest.mark.parametrize("changes", [
    {"agent_id": lambda x: x[:-1], "born_step": lambda x: x[:-1], "generation": lambda x: x[:-1],
     "death_step": lambda x: x[:-1], "censored": lambda x: x[:-1], "a_w": lambda x: x[:-1], "a_b": lambda x: x[:-1],
     "m_w": lambda x: x[:-1], "m_b": lambda x: x[:-1], "l_w": lambda x: x[:-1], "l_b": lambda x: x[:-1]},
    {"generation": lambda x: np.where(np.arange(len(x)) == 3, np.nan, x.astype(float))},
    {"agent_id": lambda x: x + 1},
    {"death_step": lambda x: x - 1000},
    {"m_b": lambda x: np.where(np.arange(x.size).reshape(x.shape) == 5, np.nan, x)},
])
def test_corrupt_log_raises(tmp_path, changes):
    _batch(tmp_path, a_kind="drift", m_kind="stationary")
    _corrupt(tmp_path, 3, **changes)
    with pytest.raises(po.IntegrityError):
        po.analyze_batch(tmp_path, "sel", ARGS, SEEDS)


def test_corrupt_log_of_incomplete_run_still_raises(tmp_path):
    _batch(tmp_path, a_kind="drift", m_kind="stationary",
           extra=[{"tag": "sel", "strategy": "ERL", "seed": 90, "end_reason": "agent_extinct", "end_step": 50,
                   "n_prey_logged": 800}])
    _write(tmp_path / "prey_lineage", 90, "drift", "stationary")
    _corrupt(tmp_path, 90, generation=lambda x: x.astype(float))
    with pytest.raises(po.IntegrityError):
        po.analyze_batch(tmp_path, "sel", ARGS, SEEDS + (90,))


def test_fingerprint_covers_occupancy():
    w = gate.make_world(1, False)
    before = gate.fingerprint(w)
    w.occupant.clear()
    assert gate.fingerprint(w) != before


# ---- decision logic, condition by condition (synthetic per-run metrics) ----

def _pair(a_excess_late=2.0, a_excess_final=2.0, a_late=0.2, a_final=0.2, m_excess=1.0, m_raw=0.1, markers=None):
    def net(el, ef, rl, rf):
        return {"late_novelty": rl, "final_novelty": rf, "null_late_novelty": rl / el,
                "null_final_novelty": rf / ef, "excess_late": el, "excess_final": ef, "late_change": rl,
                "return_ratio": 1.0, "net_displacement": 0.1,
                "diagnostics": {"logit_spread": [1, 1], "entropy": [1, 1], "diversity": [1, 1]}}
    nets = {"A": net(a_excess_late, a_excess_final, a_late, a_final), "learned": net(1, 1, 0.1, 0.1)}
    vals = markers or [(m_excess, m_raw)] * 3
    for k, (e, r) in enumerate(vals):
        nets[f"B{k + 1}"] = net(e, e, r, r)
    mm = {key: float(np.median([nets[f"B{k + 1}"][key] for k in range(3)])) for key in po.METRIC_KEYS}
    return {"networks": nets, "marker_median": mm, "marker_spread_excess_late": 0.0,
            "learned_age_at_death_median": 50.0, "learned_censored_fraction": 0.0}


def _result(pairs):
    return {"runs": dict(enumerate(pairs))}


def _jitter(i):
    return 1 + 0.01 * i


def test_all_conditions_met_gives_open():
    pairs = [_pair(a_excess_late=2 * _jitter(i), a_excess_final=2 * _jitter(i), a_late=0.2 * _jitter(i),
                   a_final=0.2 * _jitter(i)) for i in range(12)]
    assert po.summarize(_result(pairs))["verdict"] == "OPEN"


@pytest.mark.parametrize("which", ["excess_late", "excess_final", "raw_late", "raw_final", "ratio"])
def test_each_condition_alone_blocks_open(which):
    pairs = []
    for i in range(12):
        j = _jitter(i)
        kw = dict(a_excess_late=2 * j, a_excess_final=2 * j, a_late=0.2 * j, a_final=0.2 * j)
        if which == "excess_late":
            kw["a_excess_late"] = 0.9 * j
        elif which == "excess_final":
            kw["a_excess_final"] = 0.9 * j
        elif which == "raw_late":
            kw["a_late"] = 0.09 * j
        elif which == "raw_final":
            kw["a_final"] = 0.09 * j
        else:
            kw["a_excess_late"] = 1.15 * j  # significant but median below the 1.25 size gate
        pairs.append(_pair(**kw))
    s = po.summarize(_result(pairs))
    assert s["verdict"] == "NOT_SHOWN", (which, s)


def test_one_invalid_marker_excludes_the_pair():
    good = [_pair(a_excess_late=2 * _jitter(i)) for i in range(12)]
    bad = _pair(markers=[(1.0, 0.1), (1.0, 0.0), (1.0, 0.1)])  # marker B2 has zero raw novelty
    pairs, excl = po.usable_pairs(_result(good + [bad]))
    assert len(pairs) == 12 and excl == {"excluded_nonfinite_or_zero": 1}


def test_marker_median_is_per_metric_median():
    r = _pair(markers=[(1.0, 0.1), (3.0, 0.3), (2.0, 0.5)])
    assert r["marker_median"]["excess_late"] == 2.0
    assert r["marker_median"]["late_novelty"] == 0.3


def test_interim_thresholds_are_strict(monkeypatch):
    pairs = [_pair() for _ in range(12)]
    for ratio, p, expected in [(0.99, 0.51, "STOP_NOT_SHOWN"), (1.0, 0.9, "CONTINUE"), (0.5, 0.5, "CONTINUE")]:
        monkeypatch.setattr(po, "confirmatory", lambda prs, r=ratio, q=p: {
            "p_excess_late": q, "p_excess_final": q, "p_raw_late": q, "p_raw_final": q,
            "median_ratio_excess_late": r})
        assert po.interim(_result(pairs))["decision"] == expected, (ratio, p)


# ---- controller guards ----

def test_missing_logged_count_is_integrity_failure(tmp_path):
    _batch(tmp_path, a_kind="drift", m_kind="stationary")
    lines = (tmp_path / "results.jsonl").read_text().splitlines()
    rec = json.loads(lines[2])
    del rec["n_prey_logged"]
    lines[2] = json.dumps(rec)
    (tmp_path / "results.jsonl").write_text("\n".join(lines) + "\n")
    with pytest.raises(po.IntegrityError):
        po.analyze_batch(tmp_path, "sel", ARGS, SEEDS)


def test_saved_interim_decision_binds_restart(tmp_path):
    from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution import run_prey_batch as rb
    assert rb.existing_interim_allows_start(tmp_path, "t")[0]
    f = tmp_path / rb.INTERIM_FILE
    for saved, ok in [({"tag": "t", "summary": {"decision": "CONTINUE"}}, True),
                      ({"tag": "t", "summary": {"decision": "STOP_NOT_SHOWN"}}, False),
                      ({"tag": "t", "summary": {"decision": "INSUFFICIENT_DATA_PAUSE"}}, False),
                      ({"tag": "other", "summary": {"decision": "CONTINUE"}}, False)]:
        f.write_text(json.dumps(saved))
        assert rb.existing_interim_allows_start(tmp_path, "t")[0] is ok, saved


def test_terminate_group_kills_children():
    import subprocess
    import sys as _sys
    from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution import run_prey_batch as rb
    # leader exits on SIGTERM, a child in the same group ignores it: the child must still die
    import os
    code = ("import os, signal, subprocess, sys, time;"
            "c = subprocess.Popen([sys.executable, '-c', 'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(120)']);"
            "print(c.pid, flush=True); time.sleep(120)")
    monkey = rb.KILL_GRACE_SECONDS
    rb.KILL_GRACE_SECONDS = 2
    try:
        proc = subprocess.Popen([_sys.executable, "-c", code], start_new_session=True, stdout=subprocess.PIPE, text=True)
        child = int(proc.stdout.readline())
        time.sleep(0.5)
        rb.terminate_group(proc)
    finally:
        rb.KILL_GRACE_SECONDS = monkey
    assert proc.poll() is not None
    time.sleep(0.5)
    stat = f"/proc/{child}/stat"
    assert not os.path.exists(stat) or open(stat).read().split()[2] == "Z"  # gone, or a reaped-later zombie
