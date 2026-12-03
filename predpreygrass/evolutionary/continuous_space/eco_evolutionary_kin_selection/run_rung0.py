"""Rung 0 runs (DESIGN.md): play episodes in KinTrackingDeerStagHunt and save
each episode's kin record, then the summary and the gate.

Two modes:

- checkpoint (the gate): an eco_evolutionary_deer_stag_hunt checkpoint of any arm,
  played as its evaluate.py plays it (seeded episodes 0, 1, ..., founders
  drawn from the checkpoint's pooled gene pool, actions sampled from the
  policies with one torch generator per episode). Only the environment class
  differs, and it draws nothing, so the episodes are evaluate.py's.

      python -m predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.run_rung0 \\
          checkpoint <checkpoint dir> <episodes> <out dir> [--workers N]

  --workers sets the processes for playing and for the analysis.

- screen (no trained policies; tests the pipeline, not the gate): hunters
  and deer move by hand-coded rules (screen_predator_logits,
  screen_deer_logits), in the module's touch world. The genes are inherited
  but not expressed. (The E arm's gene rule starves: at founder genes near
  zero it hardly turns towards deer.) One environment plays consecutive episodes, so founders are the
  previous episode's survivors and lineages carry over, as in training.

      python -m predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.run_rung0 \\
          screen <episodes> <out dir> [--seed S] [--set KEY=JSON ...]

Writes <out dir>/records.jsonl (one kin record per episode, with the
episode's seed, outcome and physics steps), summary.json
(relatedness.summarise_records) and gate.json (relatedness.bootstrap_gate
on the neutral gene, and gate_verdict). `analyse OUT --from DIR ...` pools
several runs' records (the gate pools each arm's six runs); `--workers N`
spreads the analysis over N processes.
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

import numpy as np

from predpreygrass.evolutionary.continuous_space.eco_evolutionary_deer_stag_hunt import genes
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_deer_stag_hunt.environment import SPECIES, species_of
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection import relatedness
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.kin_tracking import KinTrackingDeerStagHunt

_worker = {}

# Screen mode's world: the module's touch world, with lone touches catching
# every young deer and more animals, so the hand-coded hunters live and breed
# (chosen in a 3-episode try of three settings; a screen, not the gate).
SCREEN_OVERRIDES = {"deer_young_solo": "certain", "predator_count": 12, "deer_count": 20}


def outcome(env):
    alive = [s for s in SPECIES if env.animals[s]]
    return "coexisting" if len(alive) == len(SPECIES) else "only_" + "_".join(alive) if alive else "none"


# --- Screen mode -----------------------------------------------------------


def screen_deer_logits(obs, env, temperature=0.25):
    """Hand-coded deer (screen mode only): run straight away from the nearest
    predator in view; else walk (half speed) to the nearest grass in view;
    else keep the current heading at half speed. Logits are the cosine to
    the wanted direction over the chosen speed's moves, divided by
    temperature."""
    obs = np.asarray(obs, dtype=float).reshape(-1, env.obs_size["deer"])
    predator = env.slot_start[("deer", "predator")]
    food = env.obs_size["deer"] - 1 - 4
    want = np.zeros((len(obs), 2))
    speed = np.full(len(obs), 0.5)
    sees_predator = obs[:, predator] > 0.5
    sees_food = obs[:, food] > 0.5
    heading = np.stack([obs[:, 3], -obs[:, 2]], axis=1)  # as genes.cruise_move
    want[:] = heading
    want[sees_food] = obs[sees_food, food + 1 : food + 3]
    want[sees_predator] = -obs[sees_predator, predator + 1 : predator + 3]
    speed[sees_predator] = 1.0
    norm = np.linalg.norm(want, axis=1, keepdims=True)
    want = np.divide(want, norm, out=np.zeros_like(want), where=norm > 0)
    logits = (want @ genes.DIRECTION_TABLE.T) / temperature
    logits[genes.SPEED_TABLE[None, :] != speed[:, None]] = -np.inf
    return logits


def screen_predator_logits(obs, layout, temperature=0.25):
    """Hand-coded hunters (screen mode only): full speed towards the nearest
    deer in view; else cruise along the current heading. Logits as
    screen_deer_logits."""
    obs = np.asarray(obs, dtype=float).reshape(-1, layout["obs_size"])
    deer = layout["deer_start"]
    want = np.stack([obs[:, 3], -obs[:, 2]], axis=1)
    sees = obs[:, deer] > 0.5 if layout["deer_count"] else np.zeros(len(obs), dtype=bool)
    want[sees] = obs[sees, deer + 1 : deer + 3]
    norm = np.linalg.norm(want, axis=1, keepdims=True)
    want = np.divide(want, norm, out=np.zeros_like(want), where=norm > 0)
    logits = (want @ genes.DIRECTION_TABLE.T) / temperature
    logits[:, genes.SPEED_TABLE != 1.0] = -np.inf
    return logits


def screen_actions(env, obs, rng, layout):
    actions = {}
    for species in SPECIES:
        agents = [a for a in sorted(obs) if a in env.active and species_of(a) == species]
        if not agents:
            continue
        batch = np.stack([obs[a] for a in agents])
        logits = screen_predator_logits(batch, layout) if species == "predator" else screen_deer_logits(batch, env)
        actions.update(zip(agents, (int(m) for m in genes.sample(logits, rng))))
    return actions


def run_screen(episodes, seed, overrides=None):
    """Consecutive seeded episodes in one environment; yields one row per
    episode."""
    from predpreygrass.evolutionary.continuous_space.eco_evolutionary_deer_stag_hunt.config.config_env import config_env

    env = KinTrackingDeerStagHunt(dict(config_env, **SCREEN_OVERRIDES, **(overrides or {})))
    layout = genes.layout(env)
    seeds = np.random.default_rng(seed)
    for _ in range(episodes):
        episode_seed = int(seeds.integers(2**31 - 1))
        rng = np.random.default_rng(episode_seed)
        obs, _ = env.reset(seed=episode_seed)
        while True:
            obs, _, terms, truncs, _ = env.step(screen_actions(env, obs, rng, layout))
            if terms["__all__"] or truncs["__all__"]:
                break
        yield dict(env.kin_record(), seed=episode_seed, outcome=outcome(env))


# --- Checkpoint mode -------------------------------------------------------


def _init(checkpoint, overrides=None):
    import torch

    from predpreygrass.evolutionary.continuous_space.eco_evolutionary_deer_stag_hunt.checkpoints import (
        evaluation_env_config,
        load_actors,
    )
    from predpreygrass.evolutionary.continuous_space.eco_evolutionary_deer_stag_hunt.environment import pooled_gene_pool

    torch.set_num_threads(1)
    config = evaluation_env_config(checkpoint, overrides)
    _worker["env"] = KinTrackingDeerStagHunt(config)
    _worker["pool"] = pooled_gene_pool(config["gene_initial_pool"])
    _worker["actors"] = load_actors(checkpoint, _worker["env"])


def _play(seed):
    from predpreygrass.evolutionary.continuous_space.eco_evolutionary_deer_stag_hunt.evaluate import play

    env = _worker["env"]
    row = play(env, _worker["actors"], seed, _worker["pool"])
    return dict(env.kin_record(), seed=seed, outcome=row["outcome"])


def run_checkpoint(checkpoint, episodes, workers):
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=_init, initargs=(checkpoint,)) as pool:
        yield from pool.map(_play, range(episodes))


# --- Output ----------------------------------------------------------------


def write_outputs(records, out, workers=1):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    summary, gate = relatedness.analyse(records, workers=workers)
    summary["outcomes"] = {o: sum(r["outcome"] == o for r in records) for o in sorted({r["outcome"] for r in records})}
    gate.update(relatedness.gate_verdict(gate))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "gate.json").write_text(json.dumps(gate, indent=1))
    return summary, gate


def load_records(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    c = sub.add_parser("checkpoint")
    c.add_argument("checkpoint")
    c.add_argument("episodes", type=int)
    c.add_argument("out")
    c.add_argument("--workers", type=int, default=10)
    s = sub.add_parser("screen")
    s.add_argument("episodes", type=int)
    s.add_argument("out")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--set", nargs="*", default=[], metavar="KEY=JSON")
    s.add_argument("--workers", type=int, default=1, help="processes for the analysis")
    a = sub.add_parser(
        "analyse", help="recompute summary.json and gate.json from records.jsonl (of OUT, or pooled over --from dirs)"
    )
    a.add_argument("out")
    a.add_argument("--from", dest="sources", nargs="*", default=None, metavar="DIR")
    a.add_argument("--workers", type=int, default=1, help="processes for the analysis")
    args = parser.parse_args()

    if args.mode == "analyse":
        records = [r for d in (args.sources or [args.out]) for r in load_records(Path(d) / "records.jsonl")]
    else:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        if args.mode == "checkpoint":
            rows = run_checkpoint(args.checkpoint, args.episodes, args.workers)
        else:
            overrides = {key: json.loads(value) for key, value in (item.split("=", 1) for item in args.set)}
            rows = run_screen(args.episodes, args.seed, overrides)
        records = []
        with open(Path(args.out) / "records.jsonl", "w") as log:
            for record in rows:
                records.append(record)
                log.write(json.dumps(record) + "\n")
                log.flush()
                print(
                    f"episode seed {record['seed']}: {record['outcome']}, {record['physics_steps']} steps, {len(record['parent'])} predators",
                    flush=True,
                )
    summary, gate = write_outputs(records, args.out, args.workers)
    print(
        json.dumps(
            {
                "outcomes": summary["outcomes"],
                "near": summary["near"],
                "far": summary["far"],
                "catch_recipients": summary["catch_recipients"],
            },
            indent=1,
        )
    )
    print(json.dumps(gate, indent=1))


if __name__ == "__main__":
    main()
