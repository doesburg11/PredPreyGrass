from pathlib import Path

import numpy as np
import pytest

from predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging.measure_ppg import CT05
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging.ppg_aging import SPECIES, PPGAgingConfig, draw_all_founders

COUNTS = {"predator": 6, "prey": 8}


def _surv(sizes, n_genes=10):
    return {
        k: {s: (np.zeros((n, n_genes), dtype=bool), np.arange(n, dtype=np.int64) + 100 * k) for s, n in sz.items()}
        for k, sz in enumerate(sizes)
    }


def test_founders_full_counts_and_ages_kept():
    cfg = PPGAgingConfig(n_islands=3, n_genes=10)
    surv = _surv([{"predator": 10, "prey": 20}] * 3)
    out, extinct = draw_all_founders(np.random.default_rng(0), surv, cfg, COUNTS)
    assert extinct is None
    all_ages = {s: np.concatenate([surv[k][s][1] for k in surv]) for s in SPECIES}
    for k in range(3):
        for s in SPECIES:
            g, a = out[k][s]
            assert len(a) == COUNTS[s] and g.shape == (COUNTS[s], 10)
            assert np.isin(a, all_ages[s]).all()
    # no animal used twice when survivors suffice
    ages = np.concatenate([out[k]["prey"][1] for k in range(3)])
    assert len(set(ages.tolist())) == len(ages)


def test_shortfall_filled_with_copies_and_extinction_detected():
    cfg = PPGAgingConfig(n_islands=3, n_genes=10)
    surv = _surv([{"predator": 2, "prey": 20}, {"predator": 0, "prey": 20}, {"predator": 1, "prey": 20}])
    out, extinct = draw_all_founders(np.random.default_rng(1), surv, cfg, COUNTS)
    assert extinct is None
    assert all(len(out[k]["predator"][1]) == 6 for k in range(3))
    surv = _surv([{"predator": 0, "prey": 5}] * 3)
    out, extinct = draw_all_founders(np.random.default_rng(1), surv, cfg, COUNTS)
    assert out is None and extinct == "predator"


@pytest.mark.skipif(not Path(CT05).is_dir(), reason="CT-05 checkpoint not available")
def test_traits_drawn_from_fixed_pool_per_species():
    from predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging.ppg_aging import _env_class
    from predpreygrass.evolutionary.continuous_space.eco_evolutionary_continuous_traits.checkpoints import checkpoint_env_config, load_gene_pool

    env = _env_class()(checkpoint_env_config(CT05))
    pool = load_gene_pool(CT05)
    env.fixed_pool = {s: np.asarray(pool[s]) for s in SPECIES}
    env.freeze_gene_pool = True
    env.trait_rng = np.random.default_rng(0)
    env.reset(seed=0)
    rows = {s: {tuple(r) for r in env.fixed_pool[s].tolist()} for s in SPECIES}
    for a in env.predators + env.prey:
        assert tuple(a.genome.tolist()) in rows[a.species]
    for s in SPECIES:
        env._birth_species = s
        child = env._mutated(np.zeros(3))
        assert tuple(child.tolist()) in rows[s]
