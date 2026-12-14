"""Control runs of the KS world with the base environment's trained policies (PREREG_TRAINED.md). No treatment arm."""
import argparse
import glob
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .analysis import describe, summary
from .simulation import run, run_jobs

POLICIES = (43, 44, 45, 46, 47)  # training seeds of the five independent runs
CHECKPOINT = "checkpoint_000029"  # last one, after 300 iterations
STEPS, SEEDS = 1000, range(20)
MIN_RUNS, MIN_POLICIES = 16, 4
_loaded = {}


def module_dir(runs_dir, training_seed):
    found = glob.glob(f"{runs_dir}/PPO_BASE_ENVIRONMENT_SEED{training_seed}_MULTISEED/PPO_*/{CHECKPOINT}")
    if len(found) != 1:
        raise FileNotFoundError(f"expected one {CHECKPOINT} for training seed {training_seed}, found {found}")
    return Path(found[0]).resolve() / "learner_group" / "learner" / "rl_module"


def load(runs_dir, training_seed):
    """{"predator": logits function, "prey": ...}, loaded once per process; CPU only."""
    key = str(runs_dir), training_seed
    if key not in _loaded:
        import torch
        from ray.rllib.core.rl_module.rl_module import RLModule

        torch.set_num_threads(1)

        def logits_of(module):
            def f(batch):
                with torch.no_grad():
                    out = module._forward_inference({"obs": torch.from_numpy(batch).float()})
                return out["action_dist_inputs"].double().numpy()
            return f

        root = module_dir(runs_dir, training_seed)
        _loaded[key] = {s: logits_of(RLModule.from_checkpoint(str(root / f"{s}_policy"))) for s in ("predator", "prey")}
    return _loaded[key]


def sampled_actions(logits):
    """Actions drawn from the policies' own probabilities, as in training (Gumbel-max, from the run's policy stream)."""
    def choose(env, obs, agents, rng):
        actions = {}
        for species, f in logits.items():
            group = [a for a in agents if a.startswith(species + "_")]
            if group:
                x = f(np.stack([obs[a] for a in group]))
                actions.update(zip(group, map(int, np.argmax(x + rng.gumbel(size=x.shape), axis=1))))
        return {a: actions[a] for a in agents}  # the engine handles agents in this order
    return choose


def _job(job):
    runs_dir, training_seed, seed, steps = job
    out = run(seed, steps, choose_actions=sampled_actions(load(runs_dir, training_seed)))
    return dict(training_seed=training_seed, seed=seed, **out)


def hopeless(runs):
    """Interim rule: too many policies have already lost more runs than the test allows."""
    lost = Counter(r["training_seed"] for r in runs if r["end_reason"] != "step limit")
    return sum(n > len(SEEDS) - MIN_RUNS for n in lost.values()) > len(POLICIES) - MIN_POLICIES


def first_step(run, condition):
    return next((x["step"] for x in run["rows"] if condition(x)), None)


def analyse(runs, steps):
    out = {}
    for k in sorted({r["training_seed"] for r in runs}):
        mine = [r for r in runs if r["training_seed"] == k]
        ends = [summary(r, steps) for r in mine]
        full = [r["end_reason"] == "step limit" for r in mine]
        # survivors only: the other runs have no predators at the last step
        alive = [e for e, ok in zip(ends, full) if ok]
        tail = [r["rows"][steps // 2:] for r, ok in zip(mine, full) if ok]
        out[k] = dict(
            runs=len(mine), survived=sum(full), end_steps=sorted(r["episode_end"] for r in mine if r["end_reason"] != "step limit"),
            end_reasons={x: sum(r["end_reason"] == x for r in mine) for x in sorted({r["end_reason"] for r in mine})},
            prey_ids_exhausted=sum(r["prey_ids_exhausted"] for r in mine),
            mean_predators_second_half=describe([np.mean([x["predators"] for x in t]) for t in tail]),
            mean_prey_second_half=describe([np.mean([x["prey"] for x in t]) for t in tail]),
            single_lineage_left=sum(e["lineages"] == 1 for e in alive),
            allele_lost_or_fixed=sum(e["allele_frequency"] in (0, 1) for e in alive),
            # only runs in which it happened; compare with the counts above
            step_single_lineage=describe([first_step(r, lambda x: x["lineages"] == 1) for r, ok in zip(mine, full) if ok]),
            step_allele_lost_or_fixed=describe(
                [first_step(r, lambda x: x["allele_frequency"] in (0, 1)) for r, ok in zip(mine, full) if ok]),
            relatedness_at_step_100=describe([r["rows"][100]["local_relatedness"] if r["episode_end"] >= 100 else None
                                              for r in mine]),
            **{m: describe([e[m] for e in alive]) for m in
               ("births", "caught", "starved", "lineages", "local_relatedness", "allele_frequency")})
    ok = sum(v["survived"] >= MIN_RUNS for v in out.values())
    registered = (steps == STEPS and all(r["rows"][-1]["step"] == STEPS for r in runs if r["end_reason"] == "step limit")
                  and sorted((r["training_seed"], r["seed"]) for r in runs) == [(k, s) for k in POLICIES for s in SEEDS])
    verdict = "not the registered design" if not registered else "met" if ok >= MIN_POLICIES else "not met"
    return dict(policies=out, policies_passing=ok, verdict=verdict)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-dir", required=True, help="base_environment_discrete/runs (not in git)")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--first-seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--output", required=True, help="new folder")
    args = p.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True)
    hashes = {k: {s: hashlib.sha256((module_dir(args.runs_dir, k) / f"{s}_policy" / "module_state.pkl").read_bytes()).hexdigest()
                  for s in ("predator", "prey")} for k in POLICIES}
    seeds = range(args.first_seed, args.first_seed + args.seeds)
    runs, stopped = [], False
    for half in (seeds[: args.seeds // 2], seeds[args.seeds // 2:]):
        new = run_jobs(_job, [(args.runs_dir, k, seed, args.steps) for k in POLICIES for seed in half], args.workers)
        runs += new
        with gzip.open(out / "trained.jsonl.gz", "at") as f:
            for r in new:
                f.write(json.dumps(r) + "\n")
        print("runs:", len(runs), "survived:", Counter(r["training_seed"] for r in runs if r["end_reason"] == "step limit"),
              flush=True)
        if hopeless(runs):
            stopped = len(runs) < len(POLICIES) * args.seeds
            break
    result = dict(analyse(runs, args.steps), stopped_at_interim=stopped, checkpoint_sha256=hashes)
    if stopped and (args.steps, seeds) == (STEPS, SEEDS):  # the rule belongs to the registered design only
        result["verdict"] = "not met"
    (out / "trained_summary.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
