"""Judge of KS-04 stage 1 on made-up runs (PREREG_KS04.md)."""
import pytest

from . import ks04_runs as r

EFFECT = {"kin": (1.0, 0.6, 45.0), "random": (0.7, 0.7, 55.0), "sham": (0.4, 0.4, 56.0), "scatter": (0.6, 0.6, 52.0)}


def run(arm, k, i, effect=EFFECT, lost=0.3, end="step limit"):
    gk, go, onset = effect[arm]
    j = ((r.POLICIES.index(k) * 3 + i) % 5) * 0.02
    rows = [{"t": t, "mean g_kin": gk + j, "mean g_other": go, "mean onset": onset, "share helping": 0.3, "kin minus other": gk + j - go,
             "predators": 500, "prey": 3000} for t in range(250, r.STEPS + 1, 250)]
    for x in rows:
        x.update({"encounters": 100, "encounters true kin": 20, "applied mark": 22 if arm != "kin" else 21,
                  "applied mark true kin": 4 if arm != "kin" else 18})
    w = [{"surviving children lost": lost + j, "own children lost": lost + j, "descendants lost": 0.5, "age": 45.0}] * 5 if arm != "sham" else []
    return {"arm": arm, "policy": k, "i": i, "seed": r.seed_of(k, i), "end": end, "rows": rows, "withhold": w,
            "withhold status": ["done"] * 3 if arm != "sham" else []}


def rows(seeds=r.SEEDS, **kw):
    return [run(a, k, i, **kw) for (a, k, i) in r.jobs(range(seeds))]


def test_all_met_with_clear_effects():
    v = r.judge(rows())
    assert [v[t]["verdict"] for t in ("T1 help above drift", "T2 recognition used", "T3 help costs the helper")] == ["met"] * 3
    assert v["described"]["kin"]["mean onset"] == pytest.approx(45.0)


def test_not_met_without_recognition_or_cost():
    eff = dict(EFFECT, kin=(0.7, 0.7, 55.0))
    v = r.judge(rows(effect=eff, lost=-0.3))
    assert v["T2 recognition used"]["verdict"] == "not met" and v["T3 help costs the helper"]["verdict"] == "not met"


def test_dead_runs_drop_pairs_and_can_invalidate():
    x = rows()
    for q in x[:12]:
        if q["arm"] == "kin":
            q["end"] = "extinct"
    v = r.judge(x)
    assert v["runs complete per arm"]["kin"] == 17 and v["T1 help above drift"]["verdict"] == "invalid"


def test_halfway_stop_rule_and_stopped_verdict():
    eff = {a: (0.5, 0.5, 55.0) for a in r.ARMS}
    half = rows(seeds=r.SEEDS // 2, effect=eff)
    assert r.futile(half)
    assert not r.futile(rows(seeds=r.SEEDS // 2))
    v = r.judge(half, stopped=True)
    assert all(v[t]["verdict"] == "not met" for t in ("T1 help above drift", "T2 recognition used", "T3 help costs the helper"))
    with pytest.raises(ValueError):
        r.judge(half)


def test_t2_needs_kin_preferred_within_the_kin_arm():
    """Codex's counterexample: kin (1.0, 1.2) and random (0.2, 1.2): the contrast is positive, but kin get less than others."""
    eff = dict(EFFECT, kin=(1.0, 1.2, 45.0), random=(0.2, 1.2, 55.0))
    assert r.judge(rows(effect=eff))["T2 recognition used"]["verdict"] == "not met"


def test_t2_invalid_if_the_random_cue_leaks():
    x = rows()
    for q in x:
        if q["arm"] == "random":
            for row in q["rows"]:
                row["applied mark true kin"] = 18
    assert r.judge(x)["T2 recognition used"]["verdict"] == "invalid"


def test_runs_with_an_extinct_withhold_copy_do_not_count_for_t3():
    x = rows()
    for q in x[:16]:
        if q["arm"] == "kin":
            q["withhold status"] = ["done", "extinct"]
    v = r.judge(x)
    assert v["T3 help costs the helper"]["verdict"] == "invalid" and v["described"]["withhold copies died out (runs)"] == 4


def test_halfway_stops_when_pairs_can_no_longer_suffice():
    half = rows(seeds=r.SEEDS // 2)
    for q in half:
        if q["arm"] == "kin" and q["i"] == 0 and q["policy"] in (43, 44, 45):
            q["end"] = "extinct"
    assert r.futile(half)


def test_halfway_counts_a_pair_once_when_both_runs_died():
    half = rows(seeds=r.SEEDS // 2)
    for q in half:
        if q["i"] == 0 and q["policy"] in (43, 44) and q["arm"] in ("kin", "sham"):
            q["end"] = "extinct"
            q["withhold status"] = []
    assert not r.futile(half)  # 2 pairs lost: 18 still possible
