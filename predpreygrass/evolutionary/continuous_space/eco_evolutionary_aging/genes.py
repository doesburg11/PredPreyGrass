"""Aging genome (DESIGN.md): haploid, asexual, one instance per species.

A genome is a bool vector: False the normal allele, True a mutant aging
allele. Every gene has an activation age (steps) and, when mutant and active,
a per-step death hazard. About control_fraction of the genes are neutral
controls (hazard 0): they drift with selection switched off, the baseline the
hazard genes are compared against.

The gene architecture (activation ages, hazards, which genes are controls) is
fixed by `seed`, so arms of one experiment can share it (paired design).
Mutation draws come from the rng the caller passes, so the architecture and
the population's history use separate random streams.

Per step an animal survives the intrinsic hazard with
prod(1 - hazard[active mutant genes]); a death from it has cause
"senescence". At birth the child copies its parent's genome and every allele
flips with probability mu (both directions).
"""

import numpy as np


class AgingGenome:
    def __init__(
        self,
        n_genes=1000,
        max_activation_age=400,
        max_hazard=0.02,
        control_fraction=0.1,
        mu=1e-4,
        seed=None,
    ):
        if n_genes < 1:
            raise ValueError("n_genes must be at least 1")
        if max_activation_age < 0:
            raise ValueError("max_activation_age must be >= 0")
        if not 0.0 <= max_hazard < 1.0:
            raise ValueError("max_hazard must be in [0, 1)")
        if not 0.0 <= control_fraction <= 1.0:
            raise ValueError("control_fraction must be in [0, 1]")
        if not 0.0 <= mu <= 1.0:
            raise ValueError("mu must be in [0, 1]")
        arch = np.random.default_rng(seed)
        self.n_genes = n_genes
        self.mu = mu
        self.max_hazard = max_hazard
        self.activation_age = arch.integers(0, max_activation_age + 1, n_genes)
        self.hazard = arch.uniform(0.0, max_hazard, n_genes)
        self.is_control = arch.random(n_genes) < control_fraction
        self.hazard[self.is_control] = 0.0
        self.log_survival = np.log1p(-self.hazard)

    def new_genomes(self, count):
        """count all-normal genomes, shape (count, n_genes)."""
        return np.zeros((count, self.n_genes), dtype=bool)

    def inherit(self, parents, rng):
        """Children of parents (one genome or a (k, n_genes) stack): copies
        with every allele flipped with probability mu."""
        parents = np.asarray(parents, dtype=bool)
        if self.mu == 0.0:
            return parents.copy()
        flips = rng.random(parents.shape) < self.mu
        return parents ^ flips

    def recombine(self, mothers, fathers, rng):
        """Children of (mother, father) pairs, (k, n_genes) each: every gene
        comes from either parent with probability 1/2 (free recombination,
        haploid), then flips with probability mu as in inherit."""
        mothers = np.asarray(mothers, dtype=bool)
        fathers = np.asarray(fathers, dtype=bool)
        if mothers.shape != fathers.shape:
            raise ValueError("mothers and fathers must have the same shape")
        from_mother = rng.random(mothers.shape) < 0.5
        return self.inherit(np.where(from_mother, mothers, fathers), rng)

    def survival_prob(self, genomes, ages):
        """Per-step intrinsic survival of each genome at its age.

        genomes (N, n_genes) and ages (N,) give an (N,) array; a single genome
        (n_genes,) with a scalar age gives a float."""
        genomes = np.asarray(genomes, dtype=bool)
        if genomes.ndim == 1:
            active = genomes & (self.activation_age <= ages)
            return float(np.exp(self.log_survival[active].sum()))
        ages = np.asarray(ages)
        active = genomes & (self.activation_age[None, :] <= ages[:, None])
        return np.exp(active.astype(np.float64) @ self.log_survival)

    def survives_step(self, genome, age, rng):
        return rng.random() < self.survival_prob(genome, age)

    def allele_frequencies(self, genomes):
        """Mutant-allele frequency per gene over a (N, n_genes) stack (zeros
        for an empty population)."""
        genomes = np.asarray(genomes, dtype=bool)
        if genomes.size == 0:
            return np.zeros(self.n_genes)
        return genomes.mean(axis=0)

    def intrinsic_hazard_curve(self, genomes, ages):
        """Population-mean per-step intrinsic death probability at each age in
        `ages`, if every genome in the stack were that age: the evolved
        senescence curve."""
        genomes = np.asarray(genomes, dtype=bool)
        if genomes.shape[0] == 0:
            return np.full(len(ages), np.nan)
        g = genomes.astype(np.float64)
        out = np.empty(len(ages))
        for i, age in enumerate(ages):
            mask = (self.activation_age <= age) * self.log_survival
            out[i] = np.mean(1.0 - np.exp(g @ mask))
        return out
