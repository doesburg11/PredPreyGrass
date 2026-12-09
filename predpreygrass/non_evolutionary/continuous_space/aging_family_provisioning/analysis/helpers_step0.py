"""Helpers at the nest, step 0 (PREREG_FAMILY_HELPERS.md): is there kin to
help? No new rule: plays the reference world (section 13's fathers who
bring it home) and counts, at the end of every physics step,

- helper-steps: a living, mature male (post-fertile included) with no
  living dependent child of his own and at least one living target, once
  per male however many targets he has;
- father-steps: a living male with a living dependent child of his own.

A dependent child is a target of male H if (a) its mother is H's mother,
(b) its mother is a female whose mother is H's mother, or (c) its mother is
a female whose father is H. Mothers are read from the maternal descent
lines (the latest ancestor); a grown animal's father is the father recorded
for it as a dependent child. Fostering is off, so a dependent child's
carrier is its mother.

    python -m predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis.helpers_step0 \\
        --episodes 100 --seed 14000 --workers 8
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
SEED = 14000
EPISODES = 100
BAR = 0.25  # helper-steps at least 25% of father-steps
WORLD = {
    "dependency_carry_speed": 0.85,
    "predator_father_provisioning": "father",
    "predator_father_provisioning_keep": 12.0,
    "predator_father_provisioning_range": 100,
    "predator_father_provisioning_carry": True,
}


def mother_of(animal):
    """The latest ancestor (IDs rise with time of birth); None for a founder."""
    from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.environment import _number

    return max(animal.ancestors, key=_number) if animal.ancestors else None


class Counter:
    """Counts helper-steps and father-steps after every physics step, and
    keeps the father of every animal that came of age."""

    def __init__(self, env):
        self.env = env
        self.father = {}  # grown animal id -> its father's id
        self.logged = 0  # rows of env.dependent_log already read
        self.helper_steps = 0
        self.father_steps = 0
        self.by_relation = {"sibling": 0, "sister_child": 0, "daughter_child": 0}
        original = env._physics_step

        def wrapped(actions):
            out = original(actions)
            self.count()
            return out

        env._physics_step = wrapped

    def _learn_fathers(self):
        """Independence rows: the new agent's father is the father of the
        dependent record it came from (looked up by mother and birth step)."""
        env = self.env
        rows = env.dependent_log[self.logged :]
        self.logged = len(env.dependent_log)
        if not any(row[3] == "independent" for row in rows):
            return
        father_at = {(row[0], row[1]): row[2] for row in env.conception_log}
        for mother, born_at, _, fate, child in rows:
            if fate == "independent":
                if (mother, born_at) not in father_at:
                    raise RuntimeError(f"no conception row for {child} (mother {mother}, born {born_at})")
                self.father[child] = father_at[(mother, born_at)]

    def count(self):
        env = self.env
        self._learn_fathers()
        maturity = env.aging["predator"]["maturity_age"]
        alive = [a for a in env.predators if a.alive]
        by_id = {a.id: a for a in alive}
        # Carriers (mothers) of living dependent children, and the fathers
        # of those children.
        fathers_now = set()
        carriers = []
        for animal in alive:
            if animal.dependents:
                carriers.append(animal)
                fathers_now.update(record[4] for record in animal.dependents)
        mother_id = {a.id: mother_of(a) for a in alive}
        for male in alive:
            if male.sex != "male":
                continue
            if male.id in fathers_now:
                self.father_steps += 1
                continue
            if male.age < maturity:
                continue
            relations = self.relations(male, carriers, mother_id, by_id)
            if relations:
                self.helper_steps += 1
                for relation in relations:
                    self.by_relation[relation] += 1

    def relations(self, male, carriers, mother_id, by_id):
        """The kinds of relation through which this male has a target."""
        found = set()
        his_mother = mother_id[male.id]
        for carrier in carriers:
            if carrier is male:
                continue
            carrier_mother = mother_id.get(carrier.id)
            if his_mother is not None and carrier.id == his_mother:
                found.add("sibling")
            if his_mother is not None and carrier_mother == his_mother:
                found.add("sister_child")
            if self.father.get(carrier.id) == male.id:
                found.add("daughter_child")
        return found


def play(job):
    seed, overrides = job
    import torch

    from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.checkpoints import (
        checkpoint_env_config,
        load_modules,
    )
    from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.config.config_env import SEXES
    from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.environment import PredPreyGrassContinuous
    from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.eval import select_actions
    from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.measure_lifespans import BE01

    torch.set_num_threads(1)
    config = checkpoint_env_config(BE01)
    config.update(SEXES)
    config.update(WORLD)
    config.update(overrides)
    env = PredPreyGrassContinuous(config)
    modules = load_modules(BE01)
    generator = torch.Generator().manual_seed(seed)
    obs, _ = env.reset(seed=seed)
    counter = Counter(env)
    while True:
        actions = select_actions(modules, {agent: obs[agent] for agent in env.active}, generator, True)
        obs, _, terms, truncs, _ = env.step(actions)
        if terms["__all__"] or truncs["__all__"]:
            break
    return {
        "seed": seed,
        "physics_steps": env.time_step,
        "coexist": bool(env.predators and env.prey),
        "helper_steps": counter.helper_steps,
        "father_steps": counter.father_steps,
        "by_relation": counter.by_relation,
        "grown_with_known_father": len(counter.father),
    }


def verdict(rows):
    helper = sum(r["helper_steps"] for r in rows)
    father = sum(r["father_steps"] for r in rows)
    ratio = helper / father if father else None
    return {
        "episodes": len(rows),
        "coexist": sum(r["coexist"] for r in rows),
        "helper_steps": helper,
        "father_steps": father,
        "ratio": ratio,
        "by_relation": {k: sum(r["by_relation"][k] for r in rows) for k in rows[0]["by_relation"]} if rows else {},
        "episodes_with_helper_steps": sum(r["helper_steps"] > 0 for r in rows),
        "passed": bool(ratio is not None and ratio >= BAR),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=EPISODES)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--name", default="helpers_step0")
    args = parser.parse_args()
    jobs = [(args.seed + i, {}) for i in range(args.episodes)]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(play, jobs, chunksize=1))
    report = {"verdict": verdict(rows), "settings": {"world": "SEXES", "overrides": WORLD, "first_seed": args.seed}, "episodes": rows}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{args.name}.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report["verdict"], indent=1))


if __name__ == "__main__":
    main()
