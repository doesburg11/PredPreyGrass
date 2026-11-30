import json

import numpy as np
import pytest

from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution import analyze_prey_modes as pm
from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution import analyze_prey_open_endedness as po
from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution.study import prey_logged


# ---- probes / types ----

def test_level_probe_sets():
    probes = po.probe_observations()
    idx = pm.level_probe_index(probes)
    assert len(idx["L0"]) == 648 and len(idx["L1"]) == 32 and len(idx["L2"]) == 16
    l1 = probes[idx["L1"]]
    assert set(np.unique(l1[:, :4])) == {0.0, 1.0}
    assert set(l1[:, 4]) == {0.0, 1.0} and set(l1[:, 5]) == {1.0} and set(l1[:, 6]) == {0.75}
    assert set(probes[idx["L2"]][:, 4]) == {0.0}
    assert set(idx["L2"]) <= set(idx["L1"])


def test_argmax_ties_go_to_lowest_action():
    lg = np.array([[[1.0, 3.0, 3.0, 0.0], [2.0, 2.0, 2.0, 2.0]]])
    assert pm.type_codes(lg).tolist() == [[1, 0]]


def test_mask_is_strict_and_symbol_is_ordinary():
    lg = np.array([[[1.0, 1.1, 0.0, 0.0], [1.0, 1.0999, 0.0, 0.0], [0.0, 0.0, 0.0, 5.0]]])
    codes = pm.type_codes(lg, masked=True)
    # margin of exactly 0.1 (in float64 ~0.1000000000000000888) is not masked; 0.0999 is
    assert codes[0, 0] == 1
    assert codes[0, 1] == pm.MASK_SYMBOL
    assert codes[0, 2] == 3
    assert pm.as_types(codes)[0] == bytes([1, pm.MASK_SYMBOL, 3])


def test_logits_are_float64_and_match_network():
    rng = np.random.default_rng(0)
    w = rng.normal(size=(3, 7, 4)).astype(np.float32)
    b = rng.normal(size=(3, 4)).astype(np.float32)
    probes = po.probe_observations()[:5]
    lg = pm.logits(w, b, probes)
    assert lg.dtype == np.float64
    assert np.allclose(lg[1, 2], probes[2] @ w[1].astype(np.float64) + b[1])


# ---- MODES metrics ----

def T(*names):
    return [n.encode() for n in names]


def test_modes_series_hand_computed():
    windows = [
        T("a", "a", "b", "b", "c"),        # F0 = {a, b}; seeds archive
        T("a", "a", "d", "d", "e", "e"),   # F1 = {a, d, e}: change 2 (d, e), novelty 2
        T("b", "b", "d", "d", "x"),        # F2 = {b, d}: change 1 (b), novelty 0 (b in S0)
        T("f", "g", "h"),                  # F3 = {}: change 0, novelty 0, fraction 0
        T("e", "e", "f", "f"),             # F4 = {e, f}: change 2, novelty 1 (f)
    ]
    s = pm.modes_series(windows)
    assert s["change"] == [2, 1, 0, 2]
    assert s["novelty"] == [2, 0, 0, 1]
    assert s["novelty_fraction"] == pytest.approx([2 / 3, 0, 0, 0.5])
    assert s["n_passing"] == [3, 2, 0, 2]
    assert s["carrier_fraction"] == pytest.approx([1.0, 4 / 5, 0.0, 1.0])
    assert s["ecology"][0] == pytest.approx(np.log(3))
    assert s["ecology"][2] == 0.0
    assert s["ecology"][3] == pytest.approx(np.log(2))


def test_failing_type_is_not_archived():
    # 'c' fails in window 0 (singleton), passes in window 1 -> novel there
    s = pm.modes_series([T("a", "a", "c"), T("c", "c")])
    assert s["novelty"] == [1]


def test_period_means_use_window_starts():
    starts = pm.window_edges(pm.START, pm.END, pm.WINDOW)[1:]
    series = {"novelty": list(range(len(starts)))}
    m = pm.period_means(series, starts)
    late = [v for v, s in zip(range(len(starts)), starts) if s >= 40_000]
    assert len(late) == 10
    assert m["late_novelty"] == pytest.approx(np.mean(late))
    assert m["final_novelty"] == pytest.approx(np.mean([v for v, s in zip(range(len(starts)), starts) if s >= 50_000]))


# ---- ladder ----

def test_singleton_count_and_choose_level():
    assert pm.singleton_count(T("a", "b", "b", "c")) == 2
    lv, fr = pm.choose_level({"L0": 90, "L1": 50, "L2": 10}, {"L0": 100, "L1": 100, "L2": 100})
    assert lv == "L1" and fr["L1"] == 0.5
    lv, _ = pm.choose_level({"L0": 90, "L1": 60, "L2": 51}, {"L0": 100, "L1": 100, "L2": 100})
    assert lv is None


def _nets(rng, n_windows, spread):
    n = n_windows * pm.N_SUB
    return {name: (rng.normal(0, spread, (n, 7, 4)), rng.normal(0, spread, (n, 4))) for name in pm.LADDER_NETS + ("learned",)}


def test_ladder_groups_are_per_network_and_label_invariant():
    rng = np.random.default_rng(1)
    probes = po.probe_observations()
    idx = pm.level_probe_index(probes)
    nets = _nets(rng, 2, 1.0)
    s1, t1 = pm.run_singletons(nets, probes, idx, 2)
    perm = dict(zip(pm.LADDER_NETS, ["B2", "A", "B3", "B1"]))
    s2, t2 = pm.run_singletons({k: nets[perm.get(k, k)] for k in nets}, probes, idx, 2)
    assert s1 == s2 and t1 == t2
    assert t1["L0"] == 4 * 2 * pm.N_SUB
    # learned network never enters the ladder
    nets3 = dict(nets, learned=(nets["learned"][0] * 100, nets["learned"][1]))
    assert pm.run_singletons(nets3, probes, idx, 2)[0] == s1


def test_ladder_does_not_pool_across_networks():
    # identical A and B1 types: if pooled, nothing would be a singleton
    probes = po.probe_observations()
    idx = pm.level_probe_index(probes)
    rng = np.random.default_rng(2)
    w, b = rng.normal(0, 3, (pm.N_SUB, 7, 4)), rng.normal(0, 3, (pm.N_SUB, 4))
    nets = {name: (w, b) for name in pm.LADDER_NETS}
    s, t = pm.run_singletons(nets, probes, idx, 1)
    one = pm.singleton_count(pm.as_types(pm.type_codes(pm.logits(w, b, probes))))
    assert s["L0"] == 4 * one and one > 0


# ---- statistics / verdict ----

def test_sign_test_ties_are_non_successes():
    r = pm.sign_test_greater([1, 1, 2, 3], [1, 0, 2, 1])
    assert r["k"] == 2 and r["n"] == 4
    from scipy.stats import binomtest
    assert r["p"] == pytest.approx(binomtest(2, 4, 0.5, alternative="greater").pvalue)


def _run(a_nov, m_nov, a_frac=None, m_frac=None, a_mask=None, m_mask=None):
    def net(nov, frac, mask):
        base = {f"{p}_{k}": 0.0 for p in ("late", "final")
                for k in ("change", "novelty", "novelty_fraction", "ecology", "n_passing", "carrier_fraction")}
        u = dict(base, late_novelty=nov, late_novelty_fraction=frac if frac is not None else nov / 10)
        m = dict(base, late_novelty=mask if mask is not None else nov)
        return {"unmasked": u, "masked": m, "median_margin": 1.0, "masked_probe_fraction": 0.1}
    run = {"A": net(a_nov, a_frac, a_mask), "learned": net(0.0, 0.0, 0.0)}
    for k, mk in enumerate(pm.MARKERS):
        run[mk] = net(m_nov + k - 1, None if m_frac is None else m_frac, None if m_mask is None else m_mask)
    return run


def test_decide_open_requires_all_four():
    runs = [_run(5.0, 2.0) for _ in range(12)]  # marker median = 2
    s = pm.decide("L1", runs)
    assert s["verdict"] == "OPEN"
    assert s["c3_median_ratio_plus1"] == pytest.approx(6 / 3)
    # size gate fails: A=3.1 vs marker 2 -> (4.1/3)=1.37 passes; A=2.5 -> 3.5/3=1.17 fails
    assert pm.decide("L1", [_run(2.5, 2.0) for _ in range(12)])["verdict"] == "NOT_SHOWN"
    # masked condition fails alone
    runs = [_run(5.0, 2.0, a_mask=1.0, m_mask=1.0) for _ in range(12)]
    assert pm.decide("L1", runs)["verdict"] == "NOT_SHOWN"
    # fraction condition fails alone
    runs = [_run(5.0, 2.0, a_frac=0.1, m_frac=0.2) for _ in range(12)]
    assert pm.decide("L1", runs)["verdict"] == "NOT_SHOWN"


def test_verdict_order():
    assert pm.decide(None, [_run(5.0, 2.0)] * 50)["verdict"] == "DEGENERATE"
    assert pm.decide("L0", [_run(5.0, 2.0)] * 9)["verdict"] == "INSUFFICIENT_DATA"
    assert pm.decide("L0", [_run(5.0, 2.0)] * 10)["verdict"] == "OPEN"


def test_marker_median_and_unilateral_zero_fraction():
    run = _run(0.0, 0.0, a_frac=0.3, m_frac=0.0)
    assert pm.marker_median(run, "unmasked", "late_novelty") == 0.0
    a, m = pm.paired([run], "unmasked", "late_novelty_fraction")
    assert a == [0.3] and m == [0.0]


# ---- cohort / end to end ----

LOGGED = [i for i in range(600_000) if prey_logged(i, po.LOG_MOD)]


def _write_run(batch, tag, seed, rng, a_spread, m_spread):
    n_windows = 20
    per = pm.N_SUB + 20
    n = per * n_windows + 30
    born = np.concatenate([np.repeat(np.arange(pm.START, pm.END, pm.WINDOW), per) + 5,
                           np.full(30, 100)]).astype(np.int64)
    gen = np.ones(n, dtype=np.int64)
    gen[-30:] = 0
    ids = np.array(LOGGED[(seed - 1) * 7_000:(seed - 1) * 7_000 + n], dtype=np.int64)
    assert len(ids) == n
    data = dict(agent_id=ids, born_step=born, generation=gen, death_step=born + 50,
                censored=np.zeros(n, dtype=np.int64),
                a_w=rng.normal(0, a_spread, (n, 7, 4)).astype(np.float32), a_b=rng.normal(0, a_spread, (n, 4)).astype(np.float32),
                m_w=rng.normal(0, m_spread, (n, 3, 7, 4)).astype(np.float32), m_b=rng.normal(0, m_spread, (n, 3, 4)).astype(np.float32),
                l_w=rng.normal(0, 1, (n, 7, 4)).astype(np.float32), l_b=rng.normal(0, 1, (n, 4)).astype(np.float32))
    (batch / "prey_lineage").mkdir(exist_ok=True)
    np.savez_compressed(batch / "prey_lineage" / f"{tag}_ERL_seed{seed}.npz", **data)
    return {"tag": tag, "strategy": "ERL", "seed": seed, "end_reason": "budget", "end_step": 60_000, "n_prey_logged": n}


EXP = {"expected_tag": "prey_test", "expected_seeds": (1, 3)}


def test_registered_cohort_constants():
    assert pm.REGISTERED_TAG == "prey_07d404a"
    assert pm.REGISTERED_SEEDS == tuple(s for s in range(1, 51) if s != 28) and len(pm.REGISTERED_SEEDS) == 49


def _batch(tmp_path, n_runs=3, excluded=(2,)):
    tag = "prey_test"
    rng = np.random.default_rng(5)
    recs, runs = [], {}
    for seed in range(1, n_runs + 1):
        recs.append(_write_run(tmp_path, tag, seed, rng, 1.0, 1.0))
        runs[str(seed)] = "excluded_incomplete_agent_extinct" if seed in excluded else {"networks": {}}
    (tmp_path / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    (tmp_path / pm.INTERIM_FILE).write_text(json.dumps({"tag": tag, "runs": runs}))
    return tag


def test_cohort_is_the_interim_runs(tmp_path):
    tag = _batch(tmp_path)
    assert pm.cohort(tmp_path, tag, **EXP) == [1, 3]
    with pytest.raises(po.IntegrityError):
        pm.cohort(tmp_path, "other_tag", expected_tag="other_tag", expected_seeds=(1, 3))
    with pytest.raises(po.IntegrityError):  # seed swapped
        pm.cohort(tmp_path, tag, expected_tag=tag, expected_seeds=(1, 2))
    with pytest.raises(po.IntegrityError):  # default: only the registered tag is accepted
        pm.cohort(tmp_path, tag)


def test_missing_log_is_integrity_error(tmp_path):
    tag = _batch(tmp_path)
    (tmp_path / "prey_lineage" / f"{tag}_ERL_seed3.npz").unlink()
    with pytest.raises(po.IntegrityError):
        pm.load_cohort(tmp_path, tag, **EXP)


def test_run_networks_uses_section12_subsample(tmp_path):
    tag = _batch(tmp_path)
    data = pm.load_cohort(tmp_path, tag, **EXP)[1]
    _, picks = pm.run_networks(data, 1)
    born = data["born_step"]
    eligible = (data["generation"] > 0) & (born >= pm.START) & (born < pm.END)
    ref = po.subsample_windows(np.where(eligible, born, -1), pm.window_edges(pm.START, pm.END, pm.WINDOW),
                               pm.WINDOW, pm.N_SUB, np.random.default_rng([12345, 1]))
    assert all(np.array_equal(a, b) for a, b in zip(picks, ref))
    assert all((data["generation"][p] > 0).all() for p in picks)


def test_end_to_end_small(tmp_path):
    tag = _batch(tmp_path)
    res = pm.analyze(pm.load_cohort(tmp_path, tag, **EXP))
    assert set(res["ladder"]["pooled_singleton_fraction"]) == set(pm.LEVELS)
    if res["ladder"]["chosen_level"] is None:
        assert res["summary"]["verdict"] == "DEGENERATE"
    else:
        assert res["summary"]["verdict"] == "INSUFFICIENT_DATA"  # only 2 runs
        assert set(res["runs"]) == {"1", "3"}
        r = res["runs"]["1"]
        assert set(r) == {"A", "B1", "B2", "B3", "learned"}
        assert "masked" not in r["learned"] and "masked" in r["A"]


def test_cohort_seed_swap_detected(tmp_path):
    tag = _batch(tmp_path)
    saved = json.loads((tmp_path / pm.INTERIM_FILE).read_text())
    saved["runs"]["2"], saved["runs"]["3"] = {"networks": {}}, "excluded"
    (tmp_path / pm.INTERIM_FILE).write_text(json.dumps(saved))
    with pytest.raises(po.IntegrityError):
        pm.cohort(tmp_path, tag, **EXP)


def test_count_mismatch_is_integrity_error(tmp_path):
    tag = _batch(tmp_path)
    lines = (tmp_path / "results.jsonl").read_text().splitlines()
    rec = json.loads(lines[0]); rec["n_prey_logged"] += 1; lines[0] = json.dumps(rec)
    (tmp_path / "results.jsonl").write_text("\n".join(lines) + "\n")
    with pytest.raises(po.IntegrityError):
        pm.load_cohort(tmp_path, tag, **EXP)


def test_low_births_is_integrity_error(tmp_path):
    tag = _batch(tmp_path)
    data = pm.load_cohort(tmp_path, tag, **EXP)[1]
    data = dict(data, generation=np.where(data["born_step"] < 22_000, 0, data["generation"]))
    with pytest.raises(po.IntegrityError):
        pm.run_networks(data, 1)


def test_networks_align_on_same_individuals(tmp_path):
    tag = _batch(tmp_path)
    data = pm.load_cohort(tmp_path, tag, **EXP)[1]
    nets, picks = pm.run_networks(data, 1)
    idx = np.concatenate(picks)
    assert np.array_equal(nets["A"][0], data["a_w"][idx]) and np.array_equal(nets["A"][1], data["a_b"][idx])
    assert np.array_equal(nets["B2"][0], data["m_w"][idx, 1]) and np.array_equal(nets["B3"][1], data["m_b"][idx, 2])
    assert np.array_equal(nets["learned"][0], data["l_w"][idx])


def test_eligibility_boundaries():
    n_windows = 20
    born = np.concatenate([np.repeat(np.arange(pm.START, pm.END, pm.WINDOW), pm.N_SUB), [pm.END, pm.START - 1]])
    gen = np.ones(len(born), dtype=np.int64)
    # generation-0 prey inside an eligible window: must never be picked
    extra_born = np.full(50, pm.START + 10)
    born = np.concatenate([born, extra_born]); gen = np.concatenate([gen, np.zeros(50, dtype=np.int64)])
    n = len(born)
    rng = np.random.default_rng(0)
    data = {"born_step": born, "generation": gen, "a_w": rng.normal(size=(n, 7, 4)), "a_b": rng.normal(size=(n, 4)),
            "l_w": rng.normal(size=(n, 7, 4)), "l_b": rng.normal(size=(n, 4)),
            "m_w": rng.normal(size=(n, 3, 7, 4)), "m_b": rng.normal(size=(n, 3, 4))}
    _, picks = pm.run_networks(data, 1)
    idx = np.concatenate(picks)
    assert len(idx) == n_windows * pm.N_SUB
    assert (gen[idx] > 0).all() and (born[idx] >= pm.START).all() and (born[idx] < pm.END).all()


def test_entropy_unequal_abundances_and_singletons_excluded():
    s = pm.modes_series([T("z"), T("a", "a", "a", "b", "b", "c")])
    p = np.array([3, 2]) / 5
    assert s["ecology"] == [pytest.approx(float(-(p * np.log(p)).sum()))]
    assert s["carrier_fraction"] == [pytest.approx(5 / 6)]


def test_masked_types_flow_through_archive():
    lg_a = np.array([[[1.0, 1.05, 0, 0]], [[1.0, 1.05, 0, 0]]])   # masked '?'
    lg_b = np.array([[[5.0, 0, 0, 0]], [[5.0, 0, 0, 0]]])         # action 0
    w0 = pm.as_types(pm.type_codes(lg_b, masked=True))
    w1 = pm.as_types(pm.type_codes(lg_a, masked=True))
    s = pm.modes_series([w0, w1, w0 + w1])
    assert s["novelty"] == [1, 0] and s["change"] == [1, 1]


def test_count_sign_test_alone_can_fail():
    # A > marker in only half the runs but big where it is: count test fails
    # fraction and masked tests pass in every run, size gate passes: only c1 fails
    ok = dict(a_frac=0.9, m_frac=0.1, a_mask=9.0, m_mask=1.0)
    runs = [_run(20.0, 2.0, **ok) for _ in range(6)] + [_run(1.0, 2.0, **ok) for _ in range(6)]
    s = pm.decide("L0", runs)
    assert s["c2_late_novelty_fraction"]["p"] < 0.05 and s["c4_masked_late_novelty"]["p"] < 0.05
    assert s["c3_median_ratio_plus1"] >= pm.SIZE_GATE
    assert s["c1_late_novelty"]["k"] == 6 and s["c1_late_novelty"]["p"] > 0.05
    assert s["verdict"] == "NOT_SHOWN"


def test_ratio_gate_equality_passes():
    # (A + 1) / (2 + 1) == 1.25 exactly -> A = 2.75
    s = pm.decide("L0", [_run(2.75, 2.0) for _ in range(12)])
    assert s["c3_median_ratio_plus1"] == pytest.approx(1.25)
    assert s["c3_median_ratio_plus1"] >= pm.SIZE_GATE and s["verdict"] == "OPEN"


def test_marker_median_after_period_averaging():
    starts = pm.window_edges(pm.START, pm.END, pm.WINDOW)[1:]
    late = [i for i, s in enumerate(starts) if s >= pm.LATE]
    def series(vals):
        v = np.zeros(len(starts)); v[late] = vals
        return pm.period_means({"novelty": v.tolist()}, starts)["late_novelty"]
    # crossing trajectories: per-window median differs from median of period means
    b1 = series([10] * 5 + [0] * 5); b2 = series([0] * 5 + [10] * 5); b3 = series([1] * 10)
    run = {m: {"unmasked": {"late_novelty": v}} for m, v in zip(pm.MARKERS, (b1, b2, b3))}
    assert pm.marker_median(run, "unmasked", "late_novelty") == pytest.approx(5.0)


def test_level_fixed_before_any_network_metric(tmp_path, monkeypatch):
    tag = _batch(tmp_path)
    events = []
    orig_choose, orig_metrics = pm.choose_level, pm.run_metrics
    monkeypatch.setattr(pm, "choose_level", lambda *a: (events.append("choose"), orig_choose(*a))[1])
    monkeypatch.setattr(pm, "run_metrics", lambda *a: (events.append("metrics"), orig_metrics(*a))[1])
    monkeypatch.setattr(pm, "margins", (lambda f: lambda lg: (events.append("margins"), f(lg))[1])(pm.margins))
    pm.analyze(pm.load_cohort(tmp_path, tag, **EXP))
    assert events and events[0] == "choose" and events.count("choose") == 1


def test_degenerate_path_computes_no_metrics(monkeypatch, tmp_path):
    tag = _batch(tmp_path)
    monkeypatch.setattr(pm, "SINGLETON_BAR", -1.0)
    monkeypatch.setattr(pm, "run_metrics", lambda *a: pytest.fail("metrics computed on DEGENERATE path"))
    res = pm.analyze(pm.load_cohort(tmp_path, tag, **EXP))
    assert res["summary"]["verdict"] == "DEGENERATE" and "runs" not in res


def test_cli_refuses_existing_output_dirty_source_and_lock(tmp_path, monkeypatch):
    tag = _batch(tmp_path)
    clean = {"git_head": "abc", "module_dirty": False, "versions": {}}
    monkeypatch.setattr(pm, "provenance", lambda: dict(clean, module_dirty=True))
    with pytest.raises(SystemExit, match="uncommitted"):
        pm.run_cli(tmp_path, tag, **EXP)
    monkeypatch.setattr(pm, "provenance", lambda: clean)
    (tmp_path / pm.LOCK_FILE).write_text("")
    with pytest.raises(SystemExit, match="another"):
        pm.run_cli(tmp_path, tag, **EXP)
    (tmp_path / pm.LOCK_FILE).unlink()
    res = pm.run_cli(tmp_path, tag, **EXP)
    saved = json.loads((tmp_path / pm.OUT_FILE).read_text())
    assert saved["git_head"] == "abc" and saved["seeds"] == [1, 3] and saved["summary"] == res["summary"]
    assert not (tmp_path / pm.LOCK_FILE).exists()
    with pytest.raises(SystemExit, match="exists"):
        pm.run_cli(tmp_path, tag, **EXP)


def test_failed_run_writes_no_result(tmp_path, monkeypatch):
    tag = _batch(tmp_path)
    monkeypatch.setattr(pm, "provenance", lambda: {"git_head": "abc", "module_dirty": False, "versions": {}})
    (tmp_path / "prey_lineage" / f"{tag}_ERL_seed1.npz").write_bytes(b"corrupt")
    with pytest.raises(po.IntegrityError):
        pm.run_cli(tmp_path, tag, **EXP)
    assert not (tmp_path / pm.OUT_FILE).exists() and not (tmp_path / pm.LOCK_FILE).exists()


def test_paired_differences_keyed_by_seed():
    runs = [_run(5.0, 2.0), _run(1.0, 2.0)]
    d = pm.descriptives(runs, [4, 9])
    assert d["diff_A_minus_marker_late_novelty_by_seed"] == {"4": 3.0, "9": -1.0}


def test_failed_serialisation_writes_no_result(tmp_path, monkeypatch):
    tag = _batch(tmp_path)
    monkeypatch.setattr(pm, "provenance", lambda: {"git_head": "abc", "module_dirty": False, "versions": {}})
    monkeypatch.setattr(pm, "analyze", lambda d: {"ladder": {}, "summary": {}, "bad": object()})
    with pytest.raises(TypeError):
        pm.run_cli(tmp_path, tag, **EXP)
    assert not (tmp_path / pm.OUT_FILE).exists() and not (tmp_path / pm.LOCK_FILE).exists()
