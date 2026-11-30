import json
from types import SimpleNamespace

import numpy as np
import pytest

from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution import analyze_open_endedness as oe
from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution.networks import action_probs
from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution.study import carnivore_fields

L = oe.LAYOUT


def _prey_block(obs):
    prey = np.stack([obs[L["prey"][k]:L["prey"][k] + 4] for k in oe.PREY_KINDS])
    return prey, obs[L["block"]:L["block"] + 4]


def test_probes_consistent_unique_and_cover_corpse_in_tree():
    probes = oe.probe_observations()
    assert len(np.unique(probes, axis=0)) == len(probes)
    seen_corpse_tree = seen_corpse_open = False
    for obs in probes:
        prey, block = _prey_block(obs)
        assert (prey > 0).sum() <= 1
        assert obs[L["prev"]:L["prev"] + 4].sum() <= 1
        if (prey > 0).any():
            kind, d = np.argwhere(prey > 0)[0]
            s, name = prey[kind, d], oe.PREY_KINDS[kind]
            if s == 0.5:
                assert block[d] == 0
            elif name == "sheltered":
                assert block[d] == 1
            elif name == "living":
                assert block[d] == 0
            else:
                seen_corpse_tree |= block[d] == 1
                seen_corpse_open |= block[d] == 0
    assert seen_corpse_tree and seen_corpse_open


def test_descriptors_match_world_action_probs():
    rng = np.random.default_rng(0)
    w = rng.normal(0, 5, size=(3, 22, 4))
    b = rng.normal(0, 5, size=(3, 4))
    probes = oe.probe_observations()[:50]
    d = oe.descriptors(w, b, probes)
    for c in range(3):
        for p in range(0, 50, 7):
            np.testing.assert_allclose(d[c, p], action_probs(probes[p], w[c], b[c]), atol=1e-12)


def test_tv_distance_and_hand_novelty():
    a = np.tile([1.0, 0, 0, 0], (5, 1))
    b = np.tile([0, 1.0, 0, 0], (5, 1))
    c = np.tile([0.5, 0.5, 0, 0], (5, 1))
    assert oe.tv_distance(a, b) == pytest.approx(1.0)
    novelty, change, _ = oe._novelty_change(np.stack([a, b, c, a]))
    np.testing.assert_allclose(change, [1.0, 0.5, 0.5])
    np.testing.assert_allclose(novelty, [1.0, 0.5, 0.0])  # last window returns to the first


def test_window_edges_validation():
    assert oe.window_edges(0, 10, 5) == [0, 5]
    for bad in [(0, 10, 3), (10, 0, 5), (0, 10, 0)]:
        with pytest.raises(ValueError):
            oe.window_edges(*bad)


def test_subsample_exact_boundaries_and_low_births():
    born = np.array([0, 4, 5, 9, 10])  # 10 is outside [0, 10)
    rng = np.random.default_rng(0)
    picks = oe.subsample_windows(born, [0, 5], 5, 2, rng)
    assert [sorted(born[p]) for p in picks] == [[0, 4], [5, 9]]
    assert oe.subsample_windows(born, [0, 5], 5, 3, rng) is None


def _population(kind, n_windows, per_window, rng, spread=0.05):
    """Per-window list of (n, 10, 4) descriptors."""
    out = []
    for t in range(n_windows):
        frac = t / (n_windows - 1)
        if kind == "stationary":
            center = 0.5
        elif kind == "drift":
            center = 0.05 + 0.9 * frac
        elif kind == "settle":  # moves during the first 3/4, then stops
            center = 0.05 + 0.9 * min(frac / 0.7, 1.0)
        else:  # cycle
            center = 0.2 if t % 2 == 0 else 0.8
        n = per_window[t] if hasattr(per_window, "__len__") else per_window
        p = np.clip(center + rng.normal(0, spread, size=(n, 10)), 0, 1)
        out.append(np.stack([p, 1 - p, 0 * p, 0 * p], axis=2))
    return out


def _metrics(kind, n_sub=40, per_window=60, seed=0):
    rng = np.random.default_rng(seed)
    pops = _population(kind, 20, per_window, rng)
    edges = list(range(0, 2000, 100))
    desc = np.concatenate([w[rng.choice(len(w), n_sub, replace=False)] for w in pops])
    return oe.window_metrics(desc, 20, edges, 1000, 1500, 10, rng)


def test_window_metrics_patterns():
    st, dr, cy, se = _metrics("stationary"), _metrics("drift"), _metrics("cycle"), _metrics("settle")
    assert st["excess_late"] < 1.3
    assert dr["excess_late"] > 3
    assert dr["return_ratio"] > 0.9
    assert cy["return_ratio"] < 0.3
    assert dr["net_displacement"] > 0.8
    assert se["excess_final"] < 1.3  # settled at the end even though it moved earlier


# ---- end-to-end on synthetic lineage files ----

def _bias_for(kind, t, rng):
    bias = rng.normal(0, 0.3, 4)
    if kind == "drift":
        bias[0] += -4 + 8 * t / 19
    elif kind == "settle":
        bias[0] += -4 + 8 * min(t / 13, 1.0)
    return bias


def _write_run(dirpath, tag, strategy, seed, kind, births_per_window, immigrants_at_start=0):
    rng = np.random.default_rng(seed)
    fields = carnivore_fields(22)
    rows = []
    cid = 0
    for t in range(20):
        n = births_per_window if np.isscalar(births_per_window) else births_per_window[t]
        for k in range(n):
            gen = 0 if (t == 0 and k < immigrants_at_start) else 1
            bias = rng.normal(0, 0.3, 4) + (20 if gen == 0 else 0) if gen == 0 else _bias_for(kind, t, rng)
            row = {"carnivore_id": cid, "generation": gen, "born_step": t * 100 + (k % 100),
                   "death_step": t * 100 + 150, "censored": 0, "offspring_count": 0, "kills": 0,
                   "live_persist": "nan"}
            cid += 1
            for i in range(22):
                for j in range(4):
                    row[f"w{i}_{j}"] = 0.0
            for j in range(4):
                row[f"b{j}"] = bias[j]
            rows.append(",".join(str(row[f]) for f in fields))
    (dirpath / f"{tag}_{strategy}_seed{seed}.csv").write_text(",".join(fields) + "\n" + "\n".join(rows) + "\n")


def _batch(tmp_path, arms, extra_records=()):
    lin = tmp_path / "carnivore_lineage"
    lin.mkdir()
    lines = []
    for tag, kind, seeds, births in arms:
        for seed in seeds:
            _write_run(lin, tag, "ERL", seed, kind, births)
            lines.append({"tag": tag, "strategy": "ERL", "seed": seed, "end_reason": "budget", "end_step": 2000})
    lines += list(extra_records)
    (tmp_path / "results.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    return lin


ARGS = SimpleNamespace(strategy="ERL", start=0, end=2000, window=100, late=1000, final=1500,
                       n_sub=30, n_perm=8, seed=1)


def test_end_to_end_open_and_not_shown(tmp_path):
    _batch(tmp_path, [("sel", "drift", range(1, 13), 40), ("neu", "stationary", range(21, 33), 40)])
    res = oe.analyze_batch(tmp_path, ("sel", "neu"), ARGS)
    assert oe.summarize(res, "sel", "neu")["verdict"] == "OPEN"
    assert oe.summarize(res, "neu", "sel")["verdict"] == "NOT_SHOWN"


def test_unequal_birth_counts_alone_do_not_give_open(tmp_path):
    # Codex counterexample: identical stationary phenotypes, 30 vs 320 births/window
    _batch(tmp_path, [("sel", "stationary", range(1, 13), 30), ("neu", "stationary", range(21, 33), 320)])
    res = oe.analyze_batch(tmp_path, ("sel", "neu"), ARGS)
    assert oe.summarize(res, "sel", "neu")["verdict"] == "NOT_SHOWN"


def test_settling_population_is_not_open(tmp_path):
    _batch(tmp_path, [("sel", "settle", range(1, 13), 40), ("neu", "stationary", range(21, 33), 40)])
    res = oe.analyze_batch(tmp_path, ("sel", "neu"), ARGS)
    assert oe.summarize(res, "sel", "neu")["verdict"] == "NOT_SHOWN"


def test_inclusion_reasons_and_strategy_identity(tmp_path):
    lin = _batch(tmp_path, [("sel", "drift", range(1, 13), 40), ("neu", "stationary", range(21, 33), 40)],
                 extra_records=[
                     {"tag": "sel", "strategy": "ERL", "seed": 90, "end_reason": "agent_extinct", "end_step": 50},
                     {"tag": "sel", "strategy": "ERL", "seed": 91, "end_reason": "budget", "end_step": 2000},
                     {"tag": "sel", "strategy": "L", "seed": 92, "end_reason": "budget", "end_step": 2000},
                     {"tag": "sel", "strategy": "ERL", "seed": 93, "end_reason": "budget", "end_step": 2000},
                 ])
    _write_run(lin, "sel", "ERL", 90, "drift", 40)       # incomplete despite a file
    _write_run(lin, "sel", "L", 92, "stationary", 40)     # other strategy: ignored
    _write_run(lin, "sel", "ERL", 93, "drift", 10)        # too few births
    res = oe.analyze_batch(tmp_path, ("sel", "neu"), ARGS)
    runs = res["arms"]["sel"]
    assert runs[90] == "excluded_incomplete_agent_extinct"
    assert runs[91] == "excluded_missing_lineage"
    assert runs[93] == "excluded_low_births"
    assert 92 not in runs
    s = oe.summarize(res, "sel", "neu")
    assert s["exclusions"]["sel"] == {"excluded_incomplete_agent_extinct": 1, "excluded_missing_lineage": 1,
                                      "excluded_low_births": 1}


def test_immigrants_excluded(tmp_path):
    lin = tmp_path / "carnivore_lineage"
    lin.mkdir()
    # 30 generation-0 immigrants in window 0 + only 20 born carnivores there -> too few once excluded
    _write_run(lin, "sel", "ERL", 1, "stationary", [50] + [40] * 19, immigrants_at_start=30)
    (tmp_path / "results.jsonl").write_text(json.dumps(
        {"tag": "sel", "strategy": "ERL", "seed": 1, "end_reason": "budget", "end_step": 2000}) + "\n")
    res = oe.analyze_batch(tmp_path, ("sel",), ARGS)
    assert res["arms"]["sel"][1] == "excluded_low_births"


def test_duplicate_records_rejected(tmp_path):
    rec = json.dumps({"tag": "sel", "strategy": "ERL", "seed": 1, "end_reason": "budget", "end_step": 2000})
    (tmp_path / "results.jsonl").write_text(rec + "\n" + rec + "\n")
    with pytest.raises(ValueError):
        oe.run_records(tmp_path / "results.jsonl", "sel", "ERL")


def test_insufficient_data_and_zero_novelty_guard():
    zero = {"excess_late": float("nan"), "excess_final": float("nan"), "return_ratio": float("nan"),
            "net_displacement": 0.0}
    res = {"arms": {"sel": {i: dict(zero) for i in range(12)}, "neu": {i: dict(zero) for i in range(12)}}}
    s = oe.summarize(res, "sel", "neu")
    assert s["verdict"] == "INSUFFICIENT_DATA"
    assert s["exclusions"]["sel"] == {"excluded_nonfinite_excess": 12}


def test_load_lineage_rejects_basic_layout_and_nan(tmp_path):
    fields = carnivore_fields(10)
    path = tmp_path / "x.csv"
    path.write_text(",".join(fields) + "\n" + ",".join("0" for _ in fields) + "\n")
    with pytest.raises(ValueError):
        oe.load_lineage(path)
    fields = carnivore_fields(22)
    vals = ["0"] * len(fields)
    vals[fields.index("w3_1")] = "nan"
    path.write_text(",".join(fields) + "\n" + ",".join(vals) + "\n")
    with pytest.raises(ValueError):
        oe.load_lineage(path)
