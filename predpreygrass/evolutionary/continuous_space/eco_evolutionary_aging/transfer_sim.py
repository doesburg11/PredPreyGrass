"""Step T1: transfers and aging on islands (TRANSFERS_PREREG_DRAFT.md).

Extends the step-2e island model (island_sim.py; founder draw reused) with
- sexual reproduction with free recombination; the father is drawn on the
  mother's island with probability proportional to his fertility multiplier;
- an imposed fertility schedule (STOP, GRADUAL, NONE) and death at L_max;
- one heritable transfer locus: a carrier aged >= help_age gives, with
  probability give_prob per step and only if it has a living eligible
  descendant (child or grandchild via either parent, same island, younger
  than help_age), protection to one recipient: the recipient's extrinsic
  hazard is halved for `benefit_duration` steps (timer reset, no stacking);
  the giver's extrinsic hazard rises by `cost` in that step.

Event order per step: reset (if due) -> ages + 1 -> transfers -> deaths
(L_max, senescence, extrinsic) -> births -> timers - 1.
Reset culls are logged separately ("cull") and treated as censoring.
"""

from dataclasses import asdict, dataclass

import numpy as np

from predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging.genes import AgingGenome
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging.island_sim import _draw_founders

ARMS = {
    # arm: (fertility schedule, recipients, transfers active)
    "KIN": ("STOP", "kin", True),
    "SHUFFLED": ("STOP", "island", True),
    "KIN_G": ("GRADUAL", "kin", True),
    "NO_STOP": ("NONE", "kin", True),
    "OFF": ("STOP", None, False),
}


@dataclass
class TransferConfig:
    arm: str = "OFF"
    n_islands: int = 8
    K: int = 13
    founders: int = 6
    episode_length: int = 1243
    migration: float = 0.25
    m: float = 0.0017
    birth_prob: float = 0.1
    maturity_age: int = 5
    L_max: int = 1500
    stop_age: int = 600
    gradual_start: int = 300
    gradual_end: int = 900
    help_age: int = 600
    give_prob: float = 0.1
    benefit_duration: int = 50
    cost: float = 0.002
    transfer_mu: float = 1e-3
    transfer_initial: float = 0.05
    steps: int = 2_000_000
    burn_in: int = 1_000_000
    n_genes: int = 2000
    max_activation_age: int = 6000
    max_hazard: float = 0.02
    control_fraction: float = 0.1
    mu: float = 1e-4
    arch_seed: int = 0
    seed: int = 0
    snapshot_every: int = 1000
    block_size: int = 100_000  # demography and screen sums kept per block of steps, from step 0
    newborn_genome_window: int = 20_000
    futility_window: tuple = (800_000, 1_000_000)
    final_window: int = 200_000

    def validate(self):
        if self.arm not in ARMS:
            raise ValueError(f"arm must be one of {sorted(ARMS)}")
        if not 1 <= self.founders <= self.K or self.n_islands < 1:
            raise ValueError("need n_islands >= 1 and 1 <= founders <= K")
        if not 0 <= self.burn_in < self.steps:
            raise ValueError("need 0 <= burn_in < steps")
        for name in ("migration", "m", "birth_prob", "give_prob", "transfer_mu", "transfer_initial"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be a probability")
        if not 0.0 <= self.m / 2 + self.cost <= 1.0 or self.cost < 0:
            raise ValueError("cost must keep the hazard a probability")
        if self.block_size < 1 or self.burn_in % self.block_size:
            raise ValueError("burn_in must be a multiple of block_size")
        if not self.maturity_age < self.gradual_start < self.gradual_end <= self.L_max:
            raise ValueError("need maturity < gradual_start < gradual_end <= L_max")


def fertility(ages, schedule, cfg):
    """Birth-probability multiplier in [0, 1] by age (0 before maturity)."""
    ages = np.asarray(ages)
    if schedule == "STOP":
        mult = (ages <= cfg.stop_age).astype(float)
    elif schedule == "GRADUAL":
        mult = np.clip((cfg.gradual_end - ages) / (cfg.gradual_end - cfg.gradual_start), 0.0, 1.0)
    elif schedule == "NONE":
        mult = np.ones(ages.shape)
    else:
        raise ValueError(schedule)
    return np.where(ages >= cfg.maturity_age, mult, 0.0)


def is_descendant(anc, giver_id):
    """Rows of anc (n, 6: parents then grandparents) descended from giver_id."""
    return (anc == giver_id).any(axis=1)


def _pair_sums(x, y, p):
    """Frequency-normalized covariance sums for haploid 0/1 pairs (x, y:
    (k, L) each, p: (L,)): numerator sum (x-p)(y-p), denominator
    sum ((x-p)^2 + (y-p)^2)/2. Their ratio over many pairs is a
    Queller-Goodnight-type relatedness estimate."""
    dx, dy = x - p, y - p
    return float((dx * dy).sum()), float(0.5 * (dx * dx + dy * dy).sum())


def simulate(cfg):
    cfg.validate()
    schedule, recipients, active = ARMS[cfg.arm]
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
    tl = rng.random(N) < cfg.transfer_initial
    ages = np.zeros(N, dtype=np.int64)
    island = np.repeat(np.arange(cfg.n_islands), cfg.K)
    ids = np.arange(N, dtype=np.int64)
    next_id = N
    anc = np.full((N, 6), -1, dtype=np.int64)
    timer = np.zeros(N, dtype=np.int64)

    amax = cfg.L_max + 1
    nb = -(-cfg.steps // cfg.block_size)
    at_risk = np.zeros((nb, amax + 1), dtype=np.int64)
    deaths = np.zeros((nb, amax + 1), dtype=np.int64)
    culls = np.zeros((nb, amax + 1), dtype=np.int64)
    parentage = np.zeros((nb, amax + 1), dtype=np.float64)  # 0.5 per birth for each parent, by parent age
    transfers = {"given": 0, "attempts": 0, "no_recipient": 0}
    REL = ("desc_num", "desc_den", "desc_pairs", "local_num", "local_den", "local_pairs")
    rel = np.zeros((nb, len(REL)))
    old = np.zeros((nb, 2), dtype=np.int64)  # old animals with an eligible descendant, all old animals
    giver_age_hist = np.zeros((nb, amax + 1), dtype=np.int64)  # old animals with an eligible descendant, by age
    recipient_age_hist = np.zeros((nb, amax + 1), dtype=np.float64)  # recipient chance by age: 1/len(pool) per descendant
    tl_block = np.zeros((nb, 2), dtype=np.int64)  # newborn carriers, newborns
    fut_lo, fut_hi = cfg.futility_window
    final_from = cfg.steps - cfg.final_window
    tl_sums = {"futility": [0, 0], "final": [0, 0]}
    nb_from = cfg.steps - cfg.newborn_genome_window
    newborn_genomes = []
    extinct_at = None
    loci_ctrl = np.flatnonzero(genome.is_control)

    for t in range(cfg.steps):
        blk = t // cfg.block_size
        if t > 0 and t % cfg.episode_length == 0:
            kept, new_island = _draw_founders(rng, island, cfg)
            gone = np.ones(len(ages), dtype=bool)
            gone[kept] = False
            np.add.at(culls[blk], np.minimum(ages[gone], amax), 1)
            genomes, tl, ages, ids, anc, timer = genomes[kept], tl[kept], ages[kept], ids[kept], anc[kept], timer[kept]
            island = new_island
        ages += 1
        n = len(ages)

        # Transfers.
        paid = np.zeros(n, dtype=bool)
        if active:
            attempt = np.flatnonzero(tl & (ages >= cfg.help_age) & (rng.random(n) < cfg.give_prob))
            for g in rng.permutation(attempt):
                transfers["attempts"] += 1
                elig = (island == island[g]) & (ages < cfg.help_age)
                elig[g] = False
                desc = elig & is_descendant(anc, ids[g])
                if not desc.any():
                    transfers["no_recipient"] += 1
                    continue
                pool = np.flatnonzero(desc if recipients == "kin" else elig)
                timer[pool[rng.integers(len(pool))]] = cfg.benefit_duration
                paid[g] = True
                transfers["given"] += 1

        # Deaths.
        np.add.at(at_risk[blk], np.minimum(ages, amax), 1)
        hazard = np.where(timer > 0, cfg.m / 2, cfg.m) + cfg.cost * paid
        senescent = rng.random(n) >= genome.survival_prob(genomes, ages)
        dead = (ages >= cfg.L_max) | senescent | (rng.random(n) < hazard)
        np.add.at(deaths[blk], np.minimum(ages[dead], amax), 1)
        keep = ~dead
        genomes, tl, ages, island, ids, anc, timer = genomes[keep], tl[keep], ages[keep], island[keep], ids[keep], anc[keep], timer[keep]
        if len(ages) == 0:
            extinct_at = t
            break

        # Births: mothers by fertility, into vacancies of their island.
        mult = fertility(ages, schedule, cfg)
        mothers = np.flatnonzero(rng.random(len(ages)) < cfg.birth_prob * mult)
        if len(mothers):
            vacancies = cfg.K - np.bincount(island, minlength=cfg.n_islands)
            child_g, child_tl, child_isl, child_anc = [], [], [], []
            for mo in rng.permutation(mothers):
                k = island[mo]
                if vacancies[k] <= 0:
                    continue
                w = np.where(island == k, mult, 0.0)
                w[mo] = 0.0
                if w.sum() <= 0:
                    continue
                fa = int(rng.choice(len(w), p=w / w.sum()))
                vacancies[k] -= 1
                child_g.append((mo, fa))
                child_tl.append(tl[mo] if rng.random() < 0.5 else tl[fa])
                child_isl.append(k)
                child_anc.append([ids[mo], ids[fa], anc[mo, 0], anc[mo, 1], anc[fa, 0], anc[fa, 1]])
                parentage[blk, min(ages[mo], amax)] += 0.5
                parentage[blk, min(ages[fa], amax)] += 0.5
            if child_g:
                mo_idx = np.array([p[0] for p in child_g])
                fa_idx = np.array([p[1] for p in child_g])
                kids = genome.recombine(genomes[mo_idx], genomes[fa_idx], rng)
                ktl = np.array(child_tl) ^ (rng.random(len(child_g)) < cfg.transfer_mu)
                c = len(child_g)
                at_risk[blk, 0] += c
                tl_block[blk] += (int(ktl.sum()), c)
                for name, (lo, hi) in (("futility", (fut_lo, fut_hi)), ("final", (final_from, cfg.steps))):
                    if lo <= t < hi:
                        tl_sums[name][0] += int(ktl.sum())
                        tl_sums[name][1] += c
                if t >= nb_from:
                    newborn_genomes.append(kids)
                genomes = np.concatenate([genomes, kids])
                tl = np.concatenate([tl, ktl])
                ages = np.concatenate([ages, np.zeros(c, dtype=np.int64)])
                island = np.concatenate([island, np.array(child_isl, dtype=np.int64)])
                ids = np.concatenate([ids, np.arange(next_id, next_id + c, dtype=np.int64)])
                next_id += c
                anc = np.concatenate([anc, np.array(child_anc, dtype=np.int64)])
                timer = np.concatenate([timer, np.zeros(c, dtype=np.int64)])
        timer = np.maximum(timer - 1, 0)

        # Snapshots for the theory screen: relatedness and descendant availability.
        if (t + 1) % cfg.snapshot_every == 0:
            p = genomes[:, loci_ctrl].mean(axis=0)
            loci = (p > 0.05) & (p < 0.95)
            X = genomes[:, loci_ctrl[loci]].astype(float)
            pl = p[loci]
            for k in range(cfg.n_islands):
                members = np.flatnonzero(island == k)
                if loci.any() and len(members) >= 2:
                    a, b = np.triu_indices(len(members), 1)
                    num, den = _pair_sums(X[members[a]], X[members[b]], pl)
                    rel[blk, 3:] += (num, den, len(a))
                for g in members[ages[members] >= cfg.help_age]:
                    elig = (island == k) & (ages < cfg.help_age)
                    elig[g] = False
                    d = np.flatnonzero(elig & is_descendant(anc, ids[g]))
                    old[blk, 1] += 1
                    if len(d):
                        old[blk, 0] += 1
                        giver_age_hist[blk, min(ages[g], amax)] += 1
                        np.add.at(recipient_age_hist[blk], ages[d], 1.0 / len(d))
                        if loci.any():
                            num, den = _pair_sums(np.repeat(X[g][None], len(d), 0), X[d], pl)
                            rel[blk, :3] += (num, den, len(d))

    b0 = cfg.burn_in // cfg.block_size

    def freq(name):
        s, c = tl_sums[name]
        return s / c if c else float("nan")

    return {
        "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(cfg).items()},
        "extinct_at": extinct_at,
        "tl_futility": freq("futility"),
        "tl_final": freq("final"),
        "tl_counts": {k: list(v) for k, v in tl_sums.items()},
        "transfers": transfers,
        # Aggregates over the logged phase (blocks from burn_in on) ...
        "relatedness": dict(zip(REL, rel[b0:].sum(axis=0).tolist())),
        "old_with_desc": int(old[b0:, 0].sum()),
        "old_total": int(old[b0:, 1].sum()),
        "giver_age_hist": giver_age_hist[b0:].sum(axis=0),
        "recipient_age_hist": recipient_age_hist[b0:].sum(axis=0),
        "at_risk": at_risk[b0:].sum(axis=0),
        "deaths": deaths[b0:].sum(axis=0),
        "culls": culls[b0:].sum(axis=0),
        "parentage": parentage[b0:].sum(axis=0),
        # ... and per block from step 0 (the race and the early-phase screen).
        "blocks": {
            "relatedness": rel, "old": old, "giver_age_hist": giver_age_hist,
            "recipient_age_hist": recipient_age_hist, "at_risk": at_risk, "deaths": deaths,
            "culls": culls, "parentage": parentage, "tl": tl_block,
        },
        "newborn_genomes": np.concatenate(newborn_genomes) if newborn_genomes else np.zeros((0, cfg.n_genes), dtype=bool),
        "activation_age": genome.activation_age,
        "hazard": genome.hazard,
    }


def post_fertility_survival(genomes, activation_age, hazard, start=600, end=1499):
    """H4 assay: per genome, intrinsic survival over ages start+1..end from
    hazard loci with activation age > start only (deterministic)."""
    # A late locus active from age act contributes log(1-h) on every age in
    # [act, end] (act > start), i.e. end - act + 1 steps if act <= end.
    late = activation_age > start
    steps_on = np.where(late, np.maximum(end - activation_age + 1, 0), 0)
    weight = np.log1p(-hazard) * steps_on
    return np.exp(np.asarray(genomes, dtype=float) @ weight)
