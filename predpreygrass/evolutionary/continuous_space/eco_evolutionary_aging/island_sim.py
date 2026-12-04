"""Step 2e: the toy with PPG's island and episode structure (DESIGN.md).

n_islands islands, each regulated via births to K animals (constant extrinsic
hazard m, asexual inheritance, the AgingGenome of minimal_sim). Every
episode_length steps every island is reset to `founders` animals drawn
from the survivors, as PPG's reset draws each episode's founders from the
animals alive at its end. Founders keep their genome AND their age (step-2
design). Each founder comes, with probability `migration`, from the survivors
of all islands pooled, otherwise from its own island; an island with no
survivors draws from the pool. Animals not drawn are removed (logged as
cause "density", the reset cull).

All islands live in one array with an island label, so a step costs about
the same as one minimal_sim population of n_islands * K animals. The result
has the keys minimal_sim.simulate returns, so run_step1.run_summary works
on it; newborn frequencies pool all islands.
"""

from dataclasses import asdict, dataclass

import numpy as np

from predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging.genes import AgingGenome
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging.minimal_sim import CAUSES, REGULATION_KEYS


@dataclass
class IslandConfig:
    n_islands: int = 8
    K: int = 13  # per island
    founders: int = 6  # per island, at every episode start
    episode_length: int = 1243
    migration: float = 0.25  # probability a founder comes from the pooled survivors
    m: float = 0.0017
    birth_prob: float = 0.1
    maturity_age: int = 5
    steps: int = 2_000_000
    burn_in: int = 1_000_000
    newborn_window: int = 200_000
    n_genes: int = 2000
    max_activation_age: int = 6000
    max_hazard: float = 0.02
    control_fraction: float = 0.1
    mu: float = 1e-4
    arch_seed: int = 0
    seed: int = 0
    snapshot_every: int = 20_000
    age_log_max: int = 8000

    def validate(self):
        if self.n_islands < 1 or self.K < 1 or not 1 <= self.founders <= self.K:
            raise ValueError("need n_islands >= 1, K >= 1 and 1 <= founders <= K")
        if self.episode_length < 1 or self.steps < 1 or not 0 <= self.burn_in < self.steps:
            raise ValueError("need episode_length >= 1, steps >= 1 and 0 <= burn_in < steps")
        if not 0.0 <= self.migration <= 1.0 or not 0.0 <= self.m <= 1.0 or not 0.0 <= self.birth_prob <= 1.0:
            raise ValueError("migration, m and birth_prob must be probabilities")
        if not 1 <= self.newborn_window <= self.steps:
            raise ValueError("newborn_window must be in [1, steps]")


def _draw_founders(rng, island, cfg):
    """Indices of the animals kept at an episode reset: per island,
    cfg.founders draws (without replacement within the source while it
    lasts), each from the pooled survivors with probability migration, else
    from its own island. Returns kept indices (an animal can be drawn once:
    a draw that would repeat an index takes the next unused animal of the
    same source, or of the pool)."""
    n = len(island)
    if n == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)
    used = np.zeros(n, dtype=bool)
    order_pool = rng.permutation(n)
    by_island = {k: rng.permutation(np.flatnonzero(island == k)) for k in range(cfg.n_islands)}
    pointer = {k: 0 for k in range(cfg.n_islands)}
    pool_pointer = 0
    kept, new_island = [], []

    def next_from(candidates, start):
        i = start
        while i < len(candidates) and used[candidates[i]]:
            i += 1
        return i

    # Founder slots are filled in a random order of (island, slot) each reset,
    # so no island draws systematically first (exchangeable islands; under
    # scarcity the survivors go to random slots).
    slots = rng.permutation(np.repeat(np.arange(cfg.n_islands), cfg.founders))
    for k in slots:
        for _ in range(1):
            own = by_island[k]
            take_pool = rng.random() < cfg.migration
            if not take_pool:
                pointer[k] = next_from(own, pointer[k])
                if pointer[k] >= len(own):
                    take_pool = True
            if take_pool:
                pool_pointer = next_from(order_pool, pool_pointer)
                if pool_pointer >= n:
                    continue  # everyone is already a founder somewhere
                idx = order_pool[pool_pointer]
            else:
                idx = own[pointer[k]]
            used[idx] = True
            kept.append(idx)
            new_island.append(k)
    return np.array(kept, dtype=np.int64), np.array(new_island, dtype=np.int64)


def simulate(cfg):
    cfg.validate()
    genome = AgingGenome(
        n_genes=cfg.n_genes,
        max_activation_age=cfg.max_activation_age,
        max_hazard=cfg.max_hazard,
        control_fraction=cfg.control_fraction,
        mu=cfg.mu,
        seed=cfg.arch_seed,
    )
    rng = np.random.default_rng(cfg.seed)
    N = cfg.n_islands * cfg.K
    genomes = genome.new_genomes(N)
    ages = np.zeros(N, dtype=np.int64)
    generation = np.zeros(N, dtype=np.int64)
    island = np.repeat(np.arange(cfg.n_islands), cfg.K)

    amax = cfg.age_log_max
    deaths = {cause: np.zeros(amax + 1, dtype=np.int64) for cause in CAUSES}
    at_risk = np.zeros(amax + 1, dtype=np.int64)
    snap_steps, snap_freqs, snap_n, snap_gen = [], [], [], []
    extinct_at = None
    newborn_sum = np.zeros(cfg.n_genes, dtype=np.int64)
    newborn_count = 0
    newborn_from = cfg.steps - cfg.newborn_window
    regulation_log = {"steps_logged": 0, "steps_culled": 0, "culled": 0, "steps_full": 0}
    resets = 0

    for t in range(cfg.steps):
        logging = t >= cfg.burn_in
        if t > 0 and t % cfg.episode_length == 0:
            kept, new_island = _draw_founders(rng, island, cfg)
            if logging:
                gone = np.ones(len(ages), dtype=bool)
                gone[kept] = False
                np.add.at(deaths["density"], np.minimum(ages[gone], amax), 1)
                if gone.any():
                    regulation_log["steps_culled"] += 1
                    regulation_log["culled"] += int(gone.sum())
            genomes, ages, generation, island = genomes[kept], ages[kept], generation[kept], new_island
            resets += 1
        ages += 1
        n = len(ages)
        if logging:
            np.add.at(at_risk, np.minimum(ages, amax), 1)
        surv = genome.survival_prob(genomes, ages)
        senescent = rng.random(n) >= surv
        extrinsic = ~senescent & (rng.random(n) < cfg.m)
        if logging:
            np.add.at(deaths["senescence"], np.minimum(ages[senescent], amax), 1)
            np.add.at(deaths["extrinsic"], np.minimum(ages[extrinsic], amax), 1)
        keep = ~(senescent | extrinsic)
        genomes, ages, generation, island = genomes[keep], ages[keep], generation[keep], island[keep]
        if len(ages) == 0:
            extinct_at = t
            break

        candidates = np.flatnonzero((ages >= cfg.maturity_age) & (rng.random(len(ages)) < cfg.birth_prob))
        if len(candidates):
            # Births only into vacancies of the parent's island, chosen at random.
            vacancies = cfg.K - np.bincount(island, minlength=cfg.n_islands)
            candidates = rng.permutation(candidates)
            isl = island[candidates]
            order = np.argsort(isl, kind="stable")
            sorted_isl = isl[order]
            first = np.searchsorted(sorted_isl, sorted_isl)
            rank = np.empty(len(candidates), dtype=np.int64)
            rank[order] = np.arange(len(candidates)) - first
            candidates = candidates[rank < vacancies[isl]]
        if len(candidates):
            children = genome.inherit(genomes[candidates], rng)
            if logging:
                at_risk[0] += len(candidates)
            if t >= newborn_from:
                newborn_sum += children.sum(axis=0)
                newborn_count += len(candidates)
            genomes = np.concatenate([genomes, children])
            ages = np.concatenate([ages, np.zeros(len(candidates), dtype=np.int64)])
            generation = np.concatenate([generation, generation[candidates] + 1])
            island = np.concatenate([island, island[candidates]])
        if logging:
            regulation_log["steps_logged"] += 1
            regulation_log["steps_full"] += int(len(ages) >= N)
        if (t + 1) % cfg.snapshot_every == 0:
            snap_steps.append(t + 1)
            snap_freqs.append(genome.allele_frequencies(genomes).astype(np.float32))
            snap_n.append(len(ages))
            snap_gen.append(float(generation.mean()))

    curve_ages = np.arange(0, cfg.max_activation_age + 1, 5)
    return {
        "config": asdict(cfg),
        "extinct_at": extinct_at,
        "activation_age": genome.activation_age,
        "hazard": genome.hazard,
        "is_control": genome.is_control,
        "final_freqs": genome.allele_frequencies(genomes),
        "newborn_freqs": newborn_sum / newborn_count if newborn_count else np.full(cfg.n_genes, np.nan),
        "newborn_count": np.array(newborn_count),
        "regulation_log": np.array([regulation_log[k] for k in REGULATION_KEYS]),
        "final_ages": ages,
        "final_generation": generation,
        "deaths": deaths,
        "at_risk": at_risk,
        "snap_steps": np.array(snap_steps),
        "snap_freqs": np.array(snap_freqs).reshape(len(snap_steps), cfg.n_genes),
        "snap_n": np.array(snap_n),
        "snap_gen": np.array(snap_gen),
        "curve_ages": curve_ages,
        "intrinsic_hazard_curve": genome.intrinsic_hazard_curve(genomes, curve_ages),
        "resets": np.array(resets),
        "final_island_sizes": np.bincount(island, minlength=cfg.n_islands),
    }
