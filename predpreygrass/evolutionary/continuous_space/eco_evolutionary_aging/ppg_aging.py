"""Step 2c: the AgingGenome evolving in continuous PPG (STEP2C_PREREG_DRAFT.md).

CT-05's frozen policies play the continuous_traits environment on 8
islands (processes) in lockstep by episode index. Every animal carries an
AgingGenome (one architecture for both species) and an age in decisions
that survive episode resets. Speed/vision/FOV traits do not evolve: every
founder and newborn gets an independent draw from CT-05's fixed gene pool.

Per decision: the environment step (moves, catches, starvation, births),
then every animal alive before it ages by 1 and dies of senescence with
probability 1 - survival(genome, age); newborns start at age 0 and age
from the next decision. Run length and the newborn window are in
decisions per island (lockstep by episode index; the run ends at the
first episode end at which the mean island has played `decisions`). Newborns inherit the parent's AgingGenome
with mutation, age 0. At each episode end the main process draws the next
founders (6 predators, 8 prey) per species from the survivors with
island_sim._draw_founders (migration d), keeping genome and age; a
shortfall of pooled survivors is filled with copies of random survivors.

    python -m predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging.ppg_aging \\
        run <out> --episodes N [--seed 0]
"""

import argparse
import json
import os
import time
from dataclasses import asdict, dataclass
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging.genes import AgingGenome
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging.island_sim import _draw_founders
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging.measure_ppg import CT05

SPECIES = ("predator", "prey")
CAUSES_PPG = ("senescent", "caught", "starved", "cull")


@dataclass
class PPGAgingConfig:
    n_islands: int = 8
    decisions: int = 2_000_000  # per island (mean); each island must reach min_decisions
    min_decisions: int = 1_000_000
    max_episodes: int = 4000
    migration: float = 0.25
    n_genes: int = 2000
    max_activation_age: int = 2000
    max_hazard: float = 0.02
    control_fraction: float = 0.1
    mu: float = 1e-4
    arch_seed: int = 0
    seed: int = 0
    window_fraction: float = 0.2  # newborns of the last 20% of decisions, per island
    age_log_max: int = 4000
    checkpoint: str = CT05
    min_predators: float = 4.0  # demographic stop: mean predators per island below this ...
    min_predators_episodes: int = 50  # ... for this many consecutive episodes


def make_genome(cfg):
    return AgingGenome(
        n_genes=cfg.n_genes,
        max_activation_age=cfg.max_activation_age,
        max_hazard=cfg.max_hazard,
        control_fraction=cfg.control_fraction,
        mu=cfg.mu,
        seed=cfg.arch_seed,
    )


def _env_class():
    from predpreygrass.evolutionary.continuous_space.eco_evolutionary_continuous_traits.environment import PredPreyGrassContinuous

    class AgingEnv(PredPreyGrassContinuous):
        """Traits drawn independently from a fixed pool at founding and birth;
        the pool never updates; senescent animals can be removed between
        decisions."""

        def _mutated(self, genome):
            pool = self.fixed_pool[self._birth_species]
            return np.array(pool[self.trait_rng.integers(len(pool))], dtype=float)

        def _founder_genomes(self, species, count):
            pool = self.fixed_pool[species]
            return [np.array(pool[k], dtype=float) for k in self.trait_rng.integers(len(pool), size=count)]

        def _reproduce(self, rewards, terminateds, truncateds, infos):
            # _mutated does not know the species: run the base loop once per
            # species (predators first, as the base order) with the other
            # species' list hidden. Each species' cap counts its own list only.
            born = []
            prey = self.prey
            self._birth_species, self.prey = "predator", []
            born += super()._reproduce(rewards, terminateds, truncateds, infos)
            predators = self.predators
            self._birth_species, self.prey, self.predators = "prey", prey, []
            born += super()._reproduce(rewards, terminateds, truncateds, infos)
            self.predators = predators
            return born

        def remove_senescent(self, animal_ids):
            for aid in animal_ids:
                animal = next((a for a in self.predators + self.prey if a.id == aid), None)
                if animal is None:
                    continue
                animal.alive = False
                (self.predators if animal.species == "predator" else self.prey).remove(animal)
                self.entities.remove(animal)
                if aid in self.active:
                    self.active.remove(aid)

    return AgingEnv


def _island_worker(conn, k, cfg_dict):
    import torch

    from predpreygrass.evolutionary.continuous_space.eco_evolutionary_continuous_traits.checkpoints import (
        checkpoint_env_config,
        load_gene_pool,
        load_modules,
    )
    from predpreygrass.evolutionary.continuous_space.eco_evolutionary_continuous_traits.tournament import sample_actions

    cfg = PPGAgingConfig(**cfg_dict)
    torch.set_num_threads(1)
    genome = make_genome(cfg)
    Env = _env_class()
    env = Env(checkpoint_env_config(cfg.checkpoint))
    pool = load_gene_pool(cfg.checkpoint)
    env.fixed_pool = {s: np.asarray(pool[s]) for s in SPECIES}
    env.freeze_gene_pool = True
    rng = np.random.default_rng([cfg.seed, k])
    env.trait_rng = np.random.default_rng([cfg.seed, k, 1])
    modules = load_modules(cfg.checkpoint)
    generator = torch.Generator().manual_seed(cfg.seed * 1000 + k)
    amax = cfg.age_log_max

    while True:
        msg = conn.recv()
        if msg is None:
            break
        episode, founders, played_before, window_from = msg
        stats = {
            s: {
                "at_risk": np.zeros(amax + 1, dtype=np.int64),
                "deaths": {c: np.zeros(amax + 1, dtype=np.int64) for c in CAUSES_PPG},
                "newborn_sum": np.zeros(cfg.n_genes, dtype=np.int64),
                "newborn_count": 0,
                "births": 0,
            }
            for s in SPECIES
        }
        obs, _ = env.reset(seed=int(rng.integers(2**31)))
        g = {}  # agent id -> aging genome
        age = {}
        for s, animals in (("predator", env.predators), ("prey", env.prey)):
            fg, fa = founders[s]
            for i, a in enumerate(animals):
                g[a.id] = fg[i]
                age[a.id] = int(fa[i])
        decisions, pred_sum = 0, 0
        while env.predators and env.prey:
            before = {a.id: a.species for a in env.predators + env.prey}
            for aid in before:
                age[aid] += 1
                stats[before[aid]]["at_risk"][min(age[aid], amax)] += 1
            obs, _, terms, truncs, infos = env.step(sample_actions(modules, obs, generator, env))
            decisions += 1
            now = {a.id for a in env.predators + env.prey}
            newborns = [a.id for a in env.predators + env.prey if a.id not in before]  # birth order
            for aid in newborns:
                parent = infos[aid]["parent"]
                sp = before[parent]
                child = genome.inherit(g[parent][None], rng)[0]
                g[aid] = child
                age[aid] = 0
                stats[sp]["births"] += 1
                stats[sp]["at_risk"][0] += 1
                if played_before + decisions >= window_from:
                    stats[sp]["newborn_sum"] += child
                    stats[sp]["newborn_count"] += 1
            for aid in [a for a in before if a not in now]:  # caught or starved
                cause = "starved" if infos.get(aid, {}).get("starved") else "caught"
                stats[before[aid]]["deaths"][cause][min(age[aid], amax)] += 1
            ended = bool(terms.get("__all__") or truncs.get("__all__"))
            if True:
                # Senescence after the step, for animals alive before it
                # (also on the episode's last decision, before founders are drawn).
                olds = [a for a in env.predators + env.prey if a.id in before]
                ids = [a.id for a in olds]
                if ids:
                    G = np.array([g[i] for i in ids])
                    A = np.array([age[i] for i in ids])
                    senescent = rng.random(len(ids)) >= genome.survival_prob(G, A)
                    dead = [i for i, d in zip(ids, senescent) if d]
                    for a in olds:
                        if a.id in dead:
                            stats[a.species]["deaths"]["senescent"][min(age[a.id], amax)] += 1
                    env.remove_senescent(dead)
            pred_sum += len(env.predators)
            if ended or not env.predators or not env.prey:
                break
            obs = env._observations()  # fresh, after senescent removals
        survivors = {}
        for s, animals in (("predator", env.predators), ("prey", env.prey)):
            ids = [a.id for a in animals]
            survivors[s] = (
                np.array([g[i] for i in ids], dtype=bool).reshape(len(ids), cfg.n_genes),
                np.array([age[i] for i in ids], dtype=np.int64),
            )
        conn.send((k, survivors, stats, decisions, pred_sum / max(decisions, 1)))


def draw_all_founders(rng, survivors, cfg, counts):
    """survivors: {island: {species: (genomes, ages)}}. Returns
    ({island: {species: (genomes, ages)}}, extinct species or None) and
    cull counts are computed by the caller."""
    out = {k: {} for k in range(cfg.n_islands)}
    for s in SPECIES:
        G = [survivors[k][s][0] for k in range(cfg.n_islands)]
        A = [survivors[k][s][1] for k in range(cfg.n_islands)]
        isl = np.concatenate([np.full(len(a), k) for k, a in enumerate(A)]) if A else np.array([], dtype=int)
        Gall = np.concatenate(G) if len(isl) else np.zeros((0, cfg.n_genes), dtype=bool)
        Aall = np.concatenate(A) if len(isl) else np.zeros(0, dtype=np.int64)
        if len(isl) == 0:
            return None, s
        ns = SimpleNamespace(n_islands=cfg.n_islands, founders=counts[s], migration=cfg.migration)
        kept, new_island = _draw_founders(rng, isl, ns)
        for k in range(cfg.n_islands):
            idx = kept[new_island == k]
            short = counts[s] - len(idx)
            if short > 0:  # pooled survivors fewer than slots: copies of random survivors
                idx = np.concatenate([idx, rng.integers(len(isl), size=short)])
            out[k][s] = (Gall[idx], Aall[idx])
    return out, None


def simulate(cfg, out_dir=None, progress=True):
    genome = make_genome(cfg)
    ctx = get_context("spawn")
    pipes, procs = [], []
    for k in range(cfg.n_islands):
        a, b = ctx.Pipe()
        p = ctx.Process(target=_island_worker, args=(b, k, asdict(cfg)), daemon=True)
        p.start()
        pipes.append(a)
        procs.append(p)
    from predpreygrass.evolutionary.continuous_space.eco_evolutionary_continuous_traits.checkpoints import checkpoint_env_config

    env_cfg = checkpoint_env_config(cfg.checkpoint)
    counts = {"predator": env_cfg["predator_count"], "prey": env_cfg["prey_count"]}
    rng = np.random.default_rng([cfg.seed, 999])
    founders = {k: {s: (genome.new_genomes(counts[s]), np.zeros(counts[s], dtype=np.int64)) for s in SPECIES} for k in range(cfg.n_islands)}
    amax = cfg.age_log_max
    tot = {
        s: {
            "at_risk": np.zeros(amax + 1, dtype=np.int64),
            "deaths": {c: np.zeros(amax + 1, dtype=np.int64) for c in CAUSES_PPG},
            "newborn_sum": np.zeros(cfg.n_genes, dtype=np.int64),
            "newborn_count": 0,
            "births": 0,
        }
        for s in SPECIES
    }
    window_from = cfg.decisions * (1 - cfg.window_fraction)
    played = np.zeros(cfg.n_islands)
    log = {"decisions": [], "mean_predators": [], "seconds": []}
    invalid, low_streak, start = None, 0, time.time()
    last_survivors = None
    for e in range(cfg.max_episodes):
        for k, pipe in enumerate(pipes):
            pipe.send((e, founders[k], played[k], window_from))
        results = [pipe.recv() for pipe in pipes]
        survivors = {}
        decs, preds = [], []
        for k, surv, stats, decisions, mean_pred in results:
            survivors[k] = surv
            played[k] += decisions
            decs.append(decisions)
            preds.append(mean_pred)
            for s in SPECIES:
                t, st = tot[s], stats[s]
                t["at_risk"] += st["at_risk"]
                for c in CAUSES_PPG:
                    t["deaths"][c] += st["deaths"][c]
                t["newborn_sum"] += st["newborn_sum"]
                t["newborn_count"] += st["newborn_count"]
                t["births"] += st["births"]
        log["decisions"].append(decs)
        log["mean_predators"].append(float(np.mean(preds)))
        log["seconds"].append(time.time() - start)
        last_survivors = survivors
        low_streak = low_streak + 1 if np.mean(preds) < cfg.min_predators else 0
        if low_streak >= cfg.min_predators_episodes:
            invalid = f"demographic stop at episode {e}"
            break
        if any(sum(len(survivors[k][s][1]) for k in survivors) == 0 for s in SPECIES):
            invalid = "a species extinct on all islands at episode %d" % e
            break
        if played.mean() >= cfg.decisions or e == cfg.max_episodes - 1:
            break  # no further reset: no founder draw, no culls
        founders, extinct = draw_all_founders(rng, survivors, cfg, counts)
        if extinct:
            invalid = f"{extinct} extinct on all islands at episode {e}"
            break
        # Reset culls: survivors not chosen as founders (approximate by count).
        for s in SPECIES:
            n_surv = sum(len(survivors[k][s][1]) for k in survivors)
            ages_all = np.concatenate([survivors[k][s][1] for k in survivors]) if n_surv else np.zeros(0, dtype=np.int64)
            kept_ages = np.concatenate([founders[k][s][1] for k in founders])
            # Culled = survivors minus founders, matched by age multiset.
            ca, cc = np.unique(ages_all, return_counts=True)
            ka, kc = np.unique(kept_ages, return_counts=True)
            kd = dict(zip(ka.tolist(), kc.tolist()))
            for a_, c_ in zip(ca.tolist(), cc.tolist()):
                culled = c_ - kd.get(a_, 0)
                if culled > 0:
                    tot[s]["deaths"]["cull"][min(a_, amax)] += culled
        if progress and (e + 1) % 10 == 0:
            print(f"episode {e + 1}, decisions/island {played.mean():.0f}/{cfg.decisions}, {log['seconds'][-1] / 60:.1f} min, mean decisions {np.mean(decs):.0f}, predators {np.mean(preds):.1f}", flush=True)
    if invalid is None and played.mean() < cfg.decisions:
        invalid = f"max_episodes {cfg.max_episodes} reached before {cfg.decisions} decisions"
    if invalid is None and played.min() < cfg.min_decisions:
        invalid = f"an island played only {played.min():.0f} decisions"
    for pipe in pipes:
        pipe.send(None)
    for p in procs:
        p.join(timeout=30)
    result = {}
    for s in SPECIES:
        t = tot[s]
        final = np.concatenate([last_survivors[k][s][0] for k in last_survivors]) if last_survivors else np.zeros((0, cfg.n_genes), dtype=bool)
        result[s] = {
            "newborn_freqs": t["newborn_sum"] / t["newborn_count"] if t["newborn_count"] else np.full(cfg.n_genes, np.nan),
            "newborn_count": t["newborn_count"],
            "final_freqs": final.mean(axis=0) if len(final) else np.full(cfg.n_genes, np.nan),
            "at_risk": t["at_risk"],
            "deaths": t["deaths"],
            "births": t["births"],
        }
    return {
        "config": asdict(cfg),
        "invalid": invalid,
        "activation_age": genome.activation_age,
        "hazard": genome.hazard,
        "is_control": genome.is_control,
        "species": result,
        "log": log,
        "decisions_per_island": played.tolist(),
        "episodes_played": len(log["decisions"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("out")
    r.add_argument("--decisions", type=int, default=2_000_000)
    r.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = PPGAgingConfig(decisions=args.decisions, seed=args.seed)
    res = simulate(cfg)
    import pickle

    with open(out / f"ppg_aging_s{args.seed}.pkl", "wb") as f:
        pickle.dump(res, f)
    print(json.dumps({"invalid": res["invalid"], "seconds": res["log"]["seconds"][-1] if res["log"]["seconds"] else None}))


if __name__ == "__main__":
    main()
