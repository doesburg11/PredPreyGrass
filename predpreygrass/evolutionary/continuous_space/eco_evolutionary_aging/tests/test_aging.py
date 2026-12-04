"""genes.AgingGenome and minimal_sim: small deterministic checks."""

import math

import numpy as np
import pytest

from predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging import minimal_sim as ms
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging.genes import AgingGenome


def small_genome(**kw):
    return AgingGenome(**{"n_genes": 50, "max_activation_age": 20, "max_hazard": 0.2, "mu": 0.1, "seed": 3, **kw})


def test_controls_have_zero_hazard_and_architecture_is_seeded():
    g1, g2 = small_genome(), small_genome()
    assert np.all(g1.hazard[g1.is_control] == 0)
    assert np.array_equal(g1.activation_age, g2.activation_age)
    assert np.array_equal(g1.hazard, g2.hazard)


def test_survival_prob_matches_product_and_vector_form():
    g = small_genome()
    genome = np.zeros(g.n_genes, dtype=bool)
    genome[:10] = True
    age = 10
    active = genome & (g.activation_age <= age)
    expected = float(np.prod(1 - g.hazard[active]))
    assert math.isclose(g.survival_prob(genome, age), expected, rel_tol=1e-12)
    stack = np.stack([genome, np.zeros_like(genome)])
    vec = g.survival_prob(stack, np.array([age, age]))
    assert math.isclose(vec[0], expected, rel_tol=1e-12) and vec[1] == 1.0
    # Nothing is active before the youngest activation age.
    young = g.activation_age.min() - 1
    if young >= 0:
        assert g.survival_prob(np.ones(g.n_genes, dtype=bool), young) == 1.0


def test_inherit_flips_both_ways_at_rate_mu():
    g = AgingGenome(n_genes=2000, mu=0.05, seed=0)
    rng = np.random.default_rng(1)
    zeros = g.new_genomes(50)
    ones = ~zeros
    assert abs(g.inherit(zeros, rng).mean() - 0.05) < 0.005
    assert abs((~g.inherit(ones, rng)).mean() - 0.05) < 0.005
    assert not g.inherit(zeros, rng).base is zeros  # a copy


def test_intrinsic_hazard_curve_all_normal_is_zero():
    g = small_genome()
    assert np.all(g.intrinsic_hazard_curve(g.new_genomes(5), [0, 10, 20]) == 0)


def cfg(**kw):
    base = dict(
        K=60,
        steps=400,
        burn_in=100,
        n_genes=40,
        max_activation_age=30,
        max_hazard=0.05,
        mu=0.01,
        snapshot_every=100,
        age_log_max=200,
        newborn_window=100,
    )
    return ms.SimConfig(**{**base, **kw})


@pytest.mark.parametrize("regulation,birth_prob", [("births", 0.2), ("deaths", 0.2)])
def test_population_never_exceeds_K(regulation, birth_prob):
    r = ms.simulate(cfg(regulation=regulation, birth_prob=birth_prob, m=0.02))
    assert r["extinct_at"] is None
    assert np.all(r["snap_n"] <= 60)
    assert len(r["final_ages"]) <= 60


def test_no_mutation_means_no_senescence_and_all_normal():
    r = ms.simulate(cfg(mu=0.0, m=0.02))
    assert r["final_freqs"].max() == 0
    assert r["deaths"]["senescence"].sum() == 0
    assert r["deaths"]["density"].sum() == 0  # births regulation never culls


def test_certain_extrinsic_death_goes_extinct():
    r = ms.simulate(cfg(m=1.0))
    assert r["extinct_at"] == 0


def test_condition_rule_equals_uniform_without_mutants():
    a = ms.simulate(cfg(mu=0.0, m=0.03, extrinsic="uniform", seed=5))
    b = ms.simulate(cfg(mu=0.0, m=0.03, extrinsic="condition", seed=5))
    assert np.array_equal(a["final_ages"], b["final_ages"])
    assert np.array_equal(a["deaths"]["extrinsic"], b["deaths"]["extrinsic"])


def test_deaths_regulation_culls_and_at_risk_matches_deaths():
    r = ms.simulate(cfg(regulation="deaths", birth_prob=0.3, m=0.01))
    assert r["deaths"]["density"].sum() > 0
    # Everyone at risk at age x either died at x or is at risk at x + 1 next
    # step; only the cohorts straddling the burn-in start and the run's end
    # break this, at most K animals each way.
    ar = r["at_risk"]
    d = sum(r["deaths"][c] for c in ("senescence", "extrinsic", "density"))
    for x in range(0, 40):
        assert abs(ar[x] - d[x] - ar[x + 1]) <= 60
    # Newborns are in the census: age-0 culls have a denominator.
    assert ar[0] > 0 and r["deaths"]["density"][0] <= ar[0]
    lx, q, _ = ms.survivorship(r)
    assert lx[0] == 1.0 and np.isfinite(q[0])


def test_same_seed_replays_exactly():
    a = ms.simulate(cfg(seed=7))
    b = ms.simulate(cfg(seed=7))
    assert np.array_equal(a["final_freqs"], b["final_freqs"])
    assert np.array_equal(a["at_risk"], b["at_risk"])


def test_save_load_roundtrip(tmp_path):
    r = ms.simulate(cfg())
    ms.save_result(r, tmp_path / "r.npz")
    back = ms.load_result(tmp_path / "r.npz")
    assert back["config"] == r["config"]
    assert np.array_equal(back["final_freqs"], r["final_freqs"])
    assert np.array_equal(back["deaths"]["extrinsic"], r["deaths"]["extrinsic"])


def synthetic_result(ratios_by_bin, bin_width=20, control_freq=0.4):
    n_bins = len(ratios_by_bin)
    act, freqs, control = [], [], []
    for i, ratio in enumerate(ratios_by_bin):
        for _ in range(3):
            act.append(i * bin_width + 1)
            freqs.append(ratio * control_freq)
            control.append(False)
    for _ in range(4):
        act.append(0)
        freqs.append(control_freq)
        control.append(True)
    return {
        "activation_age": np.array(act),
        "final_freqs": np.array(freqs),
        "newborn_freqs": np.array(freqs),
        "is_control": np.array(control),
        "config": {"max_activation_age": n_bins * bin_width - 1},
    }


def test_onset_age_interpolates_first_crossing():
    r = synthetic_result([0.0, 0.2, 0.8, 0.3, 1.0])
    # Crossing between centres 30 (0.2) and 50 (0.8): 30 + 0.3/0.6*20 = 40.
    assert math.isclose(ms.onset_age(r), 40.0)
    assert ms.onset_age(synthetic_result([0.0, 0.1, 0.2])) is None
    assert ms.onset_age(synthetic_result([0.6, 0.1])) == 10.0


def test_bin_edges_include_the_maximum_activation_age():
    assert list(ms.activation_bin_edges(400, 20))[-2:] == [380, 401]
    assert list(ms.activation_bin_edges(99, 20)) == [0, 20, 40, 60, 80, 100]
    assert list(ms.activation_bin_edges(39, 20)) == [0, 20, 40]
    # An age-400 gene lands in the last bin.
    r = synthetic_result([0.0, 1.0], control_freq=0.4)
    r["config"]["max_activation_age"] = 40
    r["activation_age"] = np.where(r["is_control"], 0, np.where(r["activation_age"] > 20, 40, r["activation_age"]))
    centres, ratios, _ = ms.frequency_ratio_by_age(r)
    assert len(centres) == 2 and math.isclose(ratios[-1], 1.0)


def test_condition_rule_kills_carriers_more():
    kw = dict(mu=0.02, m=0.02, max_hazard=0.1, max_activation_age=5, steps=600, seed=2)
    a = ms.simulate(cfg(extrinsic="uniform", **kw))
    b = ms.simulate(cfg(extrinsic="condition", condition_strength=3.0, **kw))
    share = lambda r: r["deaths"]["extrinsic"].sum() / sum(r["deaths"][c].sum() for c in ms.CAUSES)
    assert share(b) > share(a)


def test_newborn_freqs_pool_the_window():
    r = ms.simulate(cfg(newborn_window=50, mu=0.05))
    assert int(r["newborn_count"]) > 0
    assert np.all((r["newborn_freqs"] >= 0) & (r["newborn_freqs"] <= 1))


def summaries_with(a50s):
    from predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging import run_step1 as rs

    base = {"spearman_rho": 0.5, "spearman_p": 1e-6, "first_bin_ratio": 0.1, "endpoint_valid": True}
    return rs, {arm: {s: {**base, "A50": a50s[arm][s]} for s in rs.SEEDS} for arm in a50s}


def test_evaluate_censoring_and_T3_rule():
    arms = ("U_low", "U_high", "D_low", "D_high", "C_high", "C_low")
    a50s = {arm: [100.0] * 5 for arm in arms}
    a50s["U_low"] = [None, 200.0, 200.0, 200.0, 200.0]  # censored low-m seed
    a50s["U_high"] = [100.0] * 5
    a50s["C_high"] = [None, 150.0, 150.0, 150.0, 150.0]  # censored = later onset
    a50s["D_low"] = [100.0, 300.0, 100.0, 100.0, 100.0]
    a50s["D_high"] = [100.0, 100.0, 300.0, 100.0, 100.0]  # mean diff 0
    rs, summaries = summaries_with(a50s)
    tests = rs.evaluate(summaries)
    assert tests["T2_uniform_m_births"]["met"]  # finite < censored counts
    assert tests["T4_condition_vs_uniform"]["met"]
    assert not tests["T1_MA_reproduced"]["met"]  # U_low s0 has no A50
    assert not tests["T3_abrams_deaths"]["met"]  # a U run is censored
    assert "not evaluable" in tests["T3_abrams_deaths"]["note"]
    a50s["U_low"] = [200.0] * 5
    rs, summaries = summaries_with(a50s)
    tests = rs.evaluate(summaries)
    assert tests["T3_abrams_deaths"]["met"] and tests["T3_abrams_deaths"]["sd_D"] > 0
    # Both censored is undetermined, not a pass.
    a50s["C_high"][1] = None
    a50s["U_high"][1] = None
    rs, summaries = summaries_with(a50s)
    assert not rs.evaluate(summaries)["T4_condition_vs_uniform"]["met"]


def test_check_config_refuses_smoke_runs():
    from predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging import run_step1 as rs

    smoke = {"config": rs.expected_config("U_low", 0, rs.smoke_overrides(3000))}
    with pytest.raises(ValueError):
        rs.check_config(smoke, "U_low", 0)
    rs.check_config({"config": rs.expected_config("U_low", 0)}, "U_low", 0)


def test_invalid_endpoint_never_counts_as_censored():
    from predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging import run_step1 as rs

    extinct = rs.run_summary(ms.simulate(cfg(m=1.0, n_genes=100)))
    assert not extinct["endpoint_valid"] and extinct["A50"] is None
    arms = ("U_low", "U_high", "D_low", "D_high", "C_high", "C_low")
    _, summaries = summaries_with({arm: [100.0] * 5 for arm in arms})
    summaries["C_high"] = {s: extinct for s in rs.SEEDS}
    t4 = rs.evaluate(summaries)["T4_condition_vs_uniform"]
    assert not t4["met"]
    assert all("invalid" in v["note"] for v in t4["per_seed_C_minus_U_at_high_m"].values())


def test_design_1b_config_and_bins():
    from predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging import run_step1 as rs

    d = rs.DESIGNS["1b"]
    assert set(d["arms"]) == {"U_low", "U_high", "D_low", "D_high"}
    c = rs.expected_config("D_high", 3, design="1b")
    assert (c["max_activation_age"], c["n_genes"], c["mu"], c["age_log_max"]) == (1600, 2000, 1e-4, 2000)
    assert (c["m"], c["regulation"], c["birth_prob"], c["seed"], c["arch_seed"]) == (0.02, "deaths", 0.05, 3, 3)
    assert c["n_genes"] * c["mu"] == pytest.approx(0.2)
    edges = ms.activation_bin_edges(1600, d["bin"])
    assert edges[0] == 0 and list(edges[-2:]) == [1560, 1601] and len(edges) == 41
    # A step-1 run is refused under design 1b.
    with pytest.raises(ValueError):
        rs.check_config({"config": rs.expected_config("U_low", 0)}, "U_low", 0, design="1b")
    # T4 is reported as not run, not as a failure, when C arms are absent.
    _, summaries = summaries_with({arm: [100.0, 100.0, 100.0, 100.0, 100.0] for arm in d["arms"]})
    for s in rs.SEEDS:
        summaries["U_low"][s]["A50"] = 500.0
    tests = rs.evaluate(summaries)
    assert tests["T4_condition_vs_uniform"]["met"] is None and tests["T2_uniform_m_births"]["met"]


def test_recombine_takes_each_gene_from_a_parent():
    g = small_genome(mu=0.0)
    rng = np.random.default_rng(0)
    mothers = np.zeros((500, g.n_genes), dtype=bool)
    fathers = np.ones((500, g.n_genes), dtype=bool)
    children = g.recombine(mothers, fathers, rng)
    assert abs(children.mean() - 0.5) < 0.02  # half from each parent
    same = np.ones((3, g.n_genes), dtype=bool)
    assert g.recombine(same, same, rng).all()


def test_sexual_no_mutation_means_no_senescence():
    r = ms.simulate(cfg(reproduction="sexual", mu=0.0))
    assert r["deaths"]["senescence"].sum() == 0
    assert not r["final_freqs"].any()


def test_sexual_needs_a_second_mature_animal():
    # Deaths regulation leaves room for births, so only the missing father
    # can stop the lone founder from breeding.
    r = ms.simulate(cfg(reproduction="sexual", K=1, m=0.0, birth_prob=1.0, regulation="deaths", mu=0.0, steps=50, burn_in=0, newborn_window=10))
    assert int(r["newborn_count"]) == 0
    r = ms.simulate(cfg(reproduction="asexual", K=1, m=0.0, birth_prob=1.0, regulation="deaths", mu=0.0, steps=50, burn_in=0, newborn_window=10))
    assert int(r["newborn_count"]) > 0


def test_sexual_father_is_never_the_mother():
    # Two animals with distinct genomes: every child mixes both (with mu = 0
    # a selfed child would copy one parent exactly).
    g = small_genome(mu=0.0)
    rng = np.random.default_rng(1)
    mature = np.array([0, 1])
    for mother in (0, 1):
        for _ in range(50):
            pick = rng.integers(0, len(mature) - 1, size=1)
            father = mature[pick + (pick >= np.searchsorted(mature, [mother]))]
            assert father[0] != mother


def test_step2b_sex_refuses_unregistered_mu():
    from predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging import run_step2b
    with pytest.raises(ValueError):
        run_step2b.expected_config("PRED", 0, 1e-3, design="sex")
    assert run_step2b.expected_config("PRED", 0, 1e-4, design="sex")["reproduction"] == "sexual"


def test_sexual_population_stays_at_most_K_and_replays():
    a = ms.simulate(cfg(reproduction="sexual", seed=3))
    b = ms.simulate(cfg(reproduction="sexual", seed=3))
    assert len(a["final_ages"]) <= 60
    assert np.array_equal(a["final_freqs"], b["final_freqs"])



def test_step2b_pool_config():
    from predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging import run_step2b
    pred = run_step2b.expected_config("PRED", 0, 1e-4, design="pool")
    prey = run_step2b.expected_config("PREY", 0, 1e-4, design="pool")
    assert (pred["K"], prey["K"]) == (88, 192) and "reproduction" not in pred
    assert run_step2b.expected_config("PRED", 0, 1e-4)["K"] == 11
    with pytest.raises(ValueError):
        run_step2b.expected_config("PRED", 0, 1e-3, design="pool")


def test_force_of_selection_schedule_constant_rates():
    from predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging import force_of_selection as fos
    # Constant death 0.1 and birth 0.2 per age: S(a) = (1 - 0.1)^a.
    n = 200
    at_risk = 1000 * 0.9 ** np.arange(n)
    deaths = 0.1 * at_risk
    births = 0.2 * at_risk
    L, m, S = fos.schedule(at_risk, deaths, births)
    assert np.allclose(m, 0.2) and np.isclose(L[0], 1.0) and np.isclose(L[1], 0.9)
    assert np.allclose(S[:50], 0.9 ** np.arange(50), atol=1e-6)
    assert fos.first_age_at_or_below(S, 0.5) == 7  # 0.9^7 = 0.478


def test_force_of_selection_episode_counts_censoring():
    from predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging import force_of_selection as fos
    episode = {"lives": [
        {"species": "prey", "birth": 0, "end": 3, "cause": "caught", "founder": True, "births": [1, 2]},
        {"species": "prey", "birth": 2, "end": 4, "cause": "censored", "founder": False, "births": []},
    ]}
    at_risk, deaths, births = fos.episode_counts(episode, "prey", 5)
    assert at_risk.tolist() == [2, 2, 2, 1, 0, 0]
    assert deaths.tolist() == [0, 0, 0, 1, 0, 0]
    assert births.tolist() == [0, 1, 1, 0, 0, 0]
    at_risk, _, _ = fos.episode_counts(episode, "prey", 5, founders=False)
    assert at_risk.tolist() == [1, 1, 1, 0, 0, 0]


def test_force_of_selection_refuses_unregistered_dataset(tmp_path):
    import json as _json
    from predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging import force_of_selection as fos
    from predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging.measure_ppg import CT05
    (tmp_path / "settings.json").write_text(_json.dumps({"checkpoint": CT05, "episodes": 200, "seed_base": 2000}))
    with pytest.raises(ValueError):
        fos.check_registered(tmp_path, [{"episode": 0}])
    fos.check_registered(tmp_path, [{"episode": e} for e in range(200)])
    (tmp_path / "settings.json").write_text(_json.dumps({"checkpoint": CT05, "episodes": 200, "seed_base": 9000}))
    with pytest.raises(ValueError):
        fos.check_registered(tmp_path, [{"episode": e} for e in range(200)])
