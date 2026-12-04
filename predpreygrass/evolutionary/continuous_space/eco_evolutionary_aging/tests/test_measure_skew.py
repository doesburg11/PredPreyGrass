import numpy as np

from predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging.measure_skew import sample_genomes, skew_stats


def test_equal_offspring_no_skew():
    s = skew_stats([2, 2, 2, 2])
    assert s["gini"] == 0 and s["dispersion"] == 0 and s["births"] == 8 and s["parents"] == 4


def test_one_parent_has_everything():
    s = skew_stats([0] * 9 + [10])
    assert np.isclose(s["gini"], 0.9) and s["top10_share"] == 1.0 and s["parents"] == 1
    assert np.isclose(s["dispersion"], np.var([0] * 9 + [10], ddof=1) / 1.0)


def test_no_births_and_empty():
    assert np.isnan(skew_stats([0, 0, 0])["gini"])
    assert skew_stats([])["n"] == 0


def test_sample_genomes_follow_freqs():
    G = sample_genomes(np.array([0.0, 1.0, 0.5, np.nan]), 20000, np.random.default_rng(0))
    assert G[:, 0].sum() == 0 and G[:, 1].all() and abs(G[:, 2].mean() - 0.5) < 0.02 and G[:, 3].sum() == 0
