"""Step 1 (DESIGN.md): minimal non-RL aging model, pure NumPy.

One population of at most K animals in discrete time, no space, no episodes:
one long run. Every step, in this order:

1. every animal ages one step;
2. intrinsic death: each animal survives with its genome's survival
   probability at its age (cause "senescence");
3. extrinsic death among the survivors (cause "extrinsic"):
   - "uniform": probability m for everyone;
   - "condition": probability min(1, m * (1 + c * h / max_hazard)), with h the
     animal's own intrinsic death probability this step, so animals already
     weakened by active mutant genes are easier to kill;
4. reproduction: every mature animal (age >= maturity_age) is a candidate
   with probability birth_prob; the child copies the parent's genome with
   mutation (AgingGenome.inherit) and starts at age 0, one generation deeper.
   Density regulation:
   - "births": births only fill vacancies (K minus the living); if there are
     more candidates than vacancies, a random subset gives birth;
   - "deaths": every candidate gives birth; if the population then exceeds K,
     random animals of any age (newborns too) die (cause "density") until K
     remain (Abrams 1993: density-dependent survival at all ages).

Founders: K animals of age 0 with all-normal genomes (an age-synchronised
cohort; demographic logs start after burn-in).

Logged: death counts by age and cause, animals at risk by age (both after
burn-in, for l(x) and q(x); newborns enter at age 0), how often density
regulation was active, allele-frequency snapshots of the living, population
size, mean generation depth; the pooled genomes of all newborns of the last
newborn_window steps (the primary genetic endpoint); at the end the final
census allele frequencies and the evolved intrinsic hazard curve.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .genes import AgingGenome

CAUSES = ("senescence", "extrinsic", "density")
REGULATION_KEYS = ("steps_logged", "steps_culled", "culled", "steps_full")


@dataclass
class SimConfig:
    K: int = 1000
    steps: int = 200_000
    burn_in: int = 100_000  # demographic logs start here
    extrinsic: str = "uniform"  # "uniform" | "condition"
    m: float = 0.01
    condition_strength: float = 1.0  # c in the condition rule
    regulation: str = "births"  # "births" | "deaths"
    # "asexual": a child copies its parent; "sexual": haploid, no separate
    # sexes, father a random other mature animal, free recombination.
    reproduction: str = "asexual"
    birth_prob: float = 0.1
    maturity_age: int = 5
    n_genes: int = 1000
    max_activation_age: int = 400
    max_hazard: float = 0.02
    control_fraction: float = 0.1
    mu: float = 1e-4
    arch_seed: int = 0  # gene architecture (shared across paired arms)
    seed: int = 0  # population history
    snapshot_every: int = 2000
    age_log_max: int = 1000  # ages above this are logged in the last bin
    # Newborn genomes of the last newborn_window steps are pooled into the
    # primary genetic endpoint (inherited frequencies, before any mortality).
    newborn_window: int = 20_000

    def validate(self):
        if self.extrinsic not in ("uniform", "condition"):
            raise ValueError(f"unknown extrinsic mode {self.extrinsic!r}")
        if self.regulation not in ("births", "deaths"):
            raise ValueError(f"unknown regulation {self.regulation!r}")
        if self.reproduction not in ("asexual", "sexual"):
            raise ValueError(f"unknown reproduction {self.reproduction!r}")
        if self.K < 1 or self.steps < 1 or not 0 <= self.burn_in < self.steps:
            raise ValueError("need K >= 1, steps >= 1 and 0 <= burn_in < steps")
        if not 0.0 <= self.m <= 1.0 or not 0.0 <= self.birth_prob <= 1.0:
            raise ValueError("m and birth_prob must be probabilities")
        if self.condition_strength < 0 or self.maturity_age < 0 or self.snapshot_every < 1:
            raise ValueError("condition_strength, maturity_age must be >= 0, snapshot_every >= 1")
        if not 1 <= self.newborn_window <= self.steps:
            raise ValueError("newborn_window must be in [1, steps]")


def make_genome(cfg):
    return AgingGenome(
        n_genes=cfg.n_genes,
        max_activation_age=cfg.max_activation_age,
        max_hazard=cfg.max_hazard,
        control_fraction=cfg.control_fraction,
        mu=cfg.mu,
        seed=cfg.arch_seed,
    )


def simulate(cfg):
    cfg.validate()
    genome = make_genome(cfg)
    rng = np.random.default_rng(cfg.seed)
    genomes = genome.new_genomes(cfg.K)
    ages = np.zeros(cfg.K, dtype=np.int64)
    generation = np.zeros(cfg.K, dtype=np.int64)

    amax = cfg.age_log_max
    deaths = {cause: np.zeros(amax + 1, dtype=np.int64) for cause in CAUSES}
    at_risk = np.zeros(amax + 1, dtype=np.int64)
    snap_steps, snap_freqs, snap_n, snap_gen = [], [], [], []
    extinct_at = None
    newborn_sum = np.zeros(cfg.n_genes, dtype=np.int64)
    newborn_count = 0
    newborn_from = cfg.steps - cfg.newborn_window
    regulation_log = {"steps_logged": 0, "steps_culled": 0, "culled": 0, "steps_full": 0}

    for t in range(cfg.steps):
        logging = t >= cfg.burn_in
        ages += 1
        n = len(ages)
        if logging:
            np.add.at(at_risk, np.minimum(ages, amax), 1)

        surv = genome.survival_prob(genomes, ages)
        senescent = rng.random(n) >= surv
        if cfg.extrinsic == "uniform":
            p_ext = cfg.m
        else:
            h = 1.0 - surv
            scale = cfg.max_hazard if cfg.max_hazard > 0 else 1.0
            p_ext = np.minimum(1.0, cfg.m * (1.0 + cfg.condition_strength * h / scale))
        extrinsic = ~senescent & (rng.random(n) < p_ext)
        if logging:
            np.add.at(deaths["senescence"], np.minimum(ages[senescent], amax), 1)
            np.add.at(deaths["extrinsic"], np.minimum(ages[extrinsic], amax), 1)
        keep = ~(senescent | extrinsic)
        genomes, ages, generation = genomes[keep], ages[keep], generation[keep]

        if len(ages) == 0:
            extinct_at = t
            break

        candidates = np.flatnonzero((ages >= cfg.maturity_age) & (rng.random(len(ages)) < cfg.birth_prob))
        if cfg.regulation == "births":
            vacancies = cfg.K - len(ages)
            if len(candidates) > vacancies:
                candidates = rng.choice(candidates, size=vacancies, replace=False)
        if len(candidates) and cfg.reproduction == "sexual":
            # Each mother needs another mature animal as father; a candidate
            # without one does not breed.
            mature = np.flatnonzero(ages >= cfg.maturity_age)
            if len(mature) < 2:
                candidates = candidates[:0]
            else:
                pick = rng.integers(0, len(mature) - 1, size=len(candidates))
                position = np.searchsorted(mature, candidates)
                fathers = mature[pick + (pick >= position)]  # skip the mother herself
        if len(candidates):
            if cfg.reproduction == "sexual":
                children = genome.recombine(genomes[candidates], genomes[fathers], rng)
                child_generation = np.maximum(generation[candidates], generation[fathers]) + 1
            else:
                children = genome.inherit(genomes[candidates], rng)
                child_generation = generation[candidates] + 1
            if logging:
                # Newborns enter the census at age 0 (exposed only to the
                # density cull this step; age 1 is their first full step).
                at_risk[0] += len(candidates)
            if t >= newborn_from:
                newborn_sum += children.sum(axis=0)
                newborn_count += len(candidates)
            genomes = np.concatenate([genomes, children])
            ages = np.concatenate([ages, np.zeros(len(candidates), dtype=np.int64)])
            generation = np.concatenate([generation, child_generation])
        if logging:
            regulation_log["steps_logged"] += 1
            regulation_log["steps_full"] += int(len(ages) >= cfg.K)
        if cfg.regulation == "deaths" and len(ages) > cfg.K:
            cull = rng.choice(len(ages), size=len(ages) - cfg.K, replace=False)
            if logging:
                np.add.at(deaths["density"], np.minimum(ages[cull], amax), 1)
                regulation_log["steps_culled"] += 1
                regulation_log["culled"] += len(cull)
            keep = np.ones(len(ages), dtype=bool)
            keep[cull] = False
            genomes, ages, generation = genomes[keep], ages[keep], generation[keep]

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
    }


def save_result(result, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {k: v for k, v in result.items() if isinstance(v, np.ndarray)}
    for cause, counts in result["deaths"].items():
        arrays[f"deaths_{cause}"] = counts
    meta = {"config": result["config"], "extinct_at": result["extinct_at"]}
    np.savez_compressed(path, meta=json.dumps(meta), **arrays)


def load_result(path):
    data = np.load(path, allow_pickle=False)
    meta = json.loads(str(data["meta"]))
    out = {k: data[k] for k in data.files if k != "meta" and not k.startswith("deaths_")}
    out["deaths"] = {cause: data[f"deaths_{cause}"] for cause in CAUSES}
    out.update(meta)
    return out


# ---------------------------------------------------------------- analysis


def activation_bin_edges(max_age, bin_width):
    """Bin edges covering activation ages 0..max_age inclusive; a remainder
    bin narrower than half a bin is merged into the one before it."""
    edges = list(range(0, max_age + 1, bin_width)) + [max_age + 1]
    if edges[-2] == edges[-1]:
        edges.pop()
    if len(edges) > 2 and edges[-1] - edges[-2] < bin_width / 2:
        del edges[-2]
    return np.array(edges)


def frequency_ratio_by_age(result, bin_width=20, source="newborn_freqs"):
    """Binned mean mutant frequency of hazard genes over the mean frequency
    of all controls, per activation-age bin. source "newborn_freqs" (the
    primary endpoint: newborns of the last newborn_window steps, inherited
    frequencies before any mortality) or "final_freqs" (the final living
    census). Returns (bin centres, ratios, control mean)."""
    act = result["activation_age"]
    freqs = result[source]
    control = result["is_control"]
    control_mean = float(freqs[control].mean())
    max_age = result["config"]["max_activation_age"]
    edges = activation_bin_edges(max_age, bin_width)
    centres, ratios = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = ~control & (act >= lo) & (act < hi)
        if sel.any():
            centres.append((lo + hi) / 2)
            ratios.append(freqs[sel].mean() / control_mean if control_mean > 0 else np.nan)
    return np.array(centres), np.array(ratios), control_mean


def onset_age(result, bin_width=20, threshold=0.5, source="newborn_freqs"):
    """A50: the activation age at which the binned hazard-gene / control
    frequency ratio first reaches `threshold`, linearly interpolated between
    bin centres. None if it never does (right-censored: beyond the range)."""
    centres, ratios, _ = frequency_ratio_by_age(result, bin_width, source)
    for i, r in enumerate(ratios):
        if np.isfinite(r) and r >= threshold:
            if i == 0:
                return float(centres[0])
            r0, r1 = ratios[i - 1], r
            return float(centres[i - 1] + (threshold - r0) / (r1 - r0) * (centres[i] - centres[i - 1]))
    return None


def spearman(x, y):
    """Spearman rank correlation and its two-sided p-value (scipy)."""
    from scipy.stats import spearmanr

    res = spearmanr(x, y)
    return float(res.statistic), float(res.pvalue)


def survivorship(result):
    """l(x) from birth (at_risk[0] counts the newborns) and
    q(x) = deaths(x) / at_risk(x), total and by cause. Causes are competing
    risks applied in order (senescence, extrinsic, density), so q by cause
    is the probability of dying of that cause, not its raw hazard. Ages with
    nobody at risk give nan."""
    at_risk = result["at_risk"].astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = {cause: result["deaths"][cause] / at_risk for cause in CAUSES}
        total = sum(result["deaths"][c] for c in CAUSES) / at_risk
    lx = at_risk / at_risk[0] if at_risk[0] > 0 else at_risk
    return lx, total, q


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for field, default in asdict(SimConfig()).items():
        p.add_argument(f"--{field}", type=type(default), default=default)
    p.add_argument("--out", required=True)
    args = vars(p.parse_args())
    out = args.pop("out")
    result = simulate(SimConfig(**args))
    save_result(result, out)
    print(json.dumps({"onset_age": onset_age(result), "extinct_at": result["extinct_at"]}))


if __name__ == "__main__":
    main()
