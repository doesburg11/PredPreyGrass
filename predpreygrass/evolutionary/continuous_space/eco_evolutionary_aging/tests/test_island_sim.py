import numpy as np
import pytest

from predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging import island_sim as isim


def icfg(**kw):
    base = dict(n_islands=4, K=10, founders=4, episode_length=50, migration=0.25, m=0.01, steps=600, burn_in=100,
                newborn_window=100, n_genes=50, max_activation_age=100, mu=1e-3, snapshot_every=100, age_log_max=300)
    return isim.IslandConfig(**{**base, **kw})


def test_draw_founders_counts_and_no_migration_stays_home():
    rng = np.random.default_rng(0)
    cfg = icfg(migration=0.0)
    island = np.repeat(np.arange(4), 10)
    kept, new_island = isim._draw_founders(rng, island, cfg)
    assert len(kept) == 16 and len(set(kept.tolist())) == 16
    assert np.array_equal(island[kept], new_island)  # everyone stays on their own island
    assert np.array_equal(np.bincount(new_island, minlength=4), [4, 4, 4, 4])


def test_draw_founders_full_migration_mixes_and_empty_island_uses_pool():
    rng = np.random.default_rng(1)
    cfg = icfg(migration=1.0)
    island = np.repeat(np.arange(4), 10)
    kept, new_island = isim._draw_founders(rng, island, cfg)
    assert (island[kept] != new_island).mean() > 0.5
    cfg = icfg(migration=0.0)
    island = np.array([0] * 10 + [1] * 10 + [2] * 10)  # island 3 empty
    kept, new_island = isim._draw_founders(rng, island, cfg)
    assert np.bincount(new_island, minlength=4)[3] == 4 and len(set(kept.tolist())) == 16


def test_islands_never_exceed_K_and_ages_survive_resets():
    r = isim.simulate(icfg(m=0.0, mu=0.0, steps=520))
    assert (r["final_island_sizes"] <= 10).all()
    assert r["final_ages"].max() > 50  # founders keep their age across resets
    assert r["deaths"]["senescence"].sum() == 0
    assert int(r["resets"]) == 10


def test_island_replay_and_run_summary():
    from predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging.run_step1 import run_summary
    a = isim.simulate(icfg(seed=4))
    b = isim.simulate(icfg(seed=4))
    assert np.array_equal(a["final_freqs"], b["final_freqs"])
    s = run_summary(a, 20)
    assert s["endpoint_valid"] in (True, False)


def test_island_config_validation():
    with pytest.raises(ValueError):
        isim.simulate(icfg(founders=11))
