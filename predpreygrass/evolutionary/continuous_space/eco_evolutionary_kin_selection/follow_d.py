"""Follow-up D (DESIGN.md, pre-registered 2026-12-03): does a helping gene
spread when help goes to parents and children?

Follow-up B with Follow-up C's label and k, nothing else changed.
ParentChildHelpingDeerStagHunt subclasses B's HelpingDeerStagHunt and
overrides only:

- the family pool: a living hunter at lifetime pedigree distance d <= FAMILY_D
  = 1 (parent, child, or a co-copy at d = 0), using B's family_distance;
- k: the recipient gains K * C with K = 2.27 (C's k_run for d <= 1), in both
  helping arms.

The runs, the readout and the gate are B's (follow_b.h_late, follow_b.gate,
follow_b.report). The neutral arm does not depend on the label or k, so with
--b-dir it is compared row for row with B's neutral runs.

    python -m predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.follow_d OUT \\
        --checkpoints DIR [DIR ...] [--episodes 200] [--workers N] [--b-dir B_OUT]
    python -m ... follow_d OUT --report [--b-dir B_OUT]

writes OUT/<arm>_<run>.json per run, then OUT/summary.json and OUT/output.txt
(B's gate, plus the neutral comparison).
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

from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection import follow_b
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.follow_b import (
    ARMS,
    C,
    EPISODES,
    HelpingDeerStagHunt,
)
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.relatedness import NEUTRAL

FAMILY_D = 1
K = 2.27


class ParentChildHelpingDeerStagHunt(HelpingDeerStagHunt):
    def _pool(self, catcher, living):
        others = [p for p in living if p is not catcher]
        if self.arm == "global":
            return others
        me = self.uid[catcher.id]
        return [p for p in others if (d := self.family_distance(me, self.uid[p.id])) is not None and d <= FAMILY_D]

    def _help(self, catcher, living):
        # B's act with K instead of B's k; the order of draws is B's.
        self.help_stats["catcher_events"] += 1
        if self.arm == "neutral":
            return
        if self.help_rng.random() >= self.h[self.uid[catcher.id]]:
            return
        self.help_stats["intended"] += 1
        pool = self._pool(catcher, living)
        if not pool:
            self.help_stats["no_recipient"] += 1
            return
        recipient = pool[int(self.help_rng.integers(len(pool)))]
        if catcher.energy < C:
            self.help_stats["unable"] += 1
            return
        catcher.energy -= C
        recipient.energy = min(float(self.max_energy["predator"]), recipient.energy + K * C)
        self.help_stats["helped"] += 1
        if len(living) >= 2:
            g = np.array([p.genome[NEUTRAL] for p in living], dtype=float)
            if g.var() > 1e-12:
                z = (g - g.mean()) / g.std()
                index = {id(p): i for i, p in enumerate(living)}
                self.help_stats["r_sum"] += float(z[index[id(catcher)]] * z[index[id(recipient)]]) + 1.0 / (len(living) - 1)
                self.help_stats["r_count"] += 1


def run(checkpoint, arm, episodes=EPISODES, overrides=None):
    import torch

    from predpreygrass.evolutionary.continuous_space.eco_evolutionary_deer_stag_hunt.checkpoints import (
        evaluation_env_config,
        load_actors,
    )
    from predpreygrass.evolutionary.continuous_space.eco_evolutionary_deer_stag_hunt.environment import pooled_gene_pool
    from predpreygrass.evolutionary.continuous_space.eco_evolutionary_deer_stag_hunt.evaluate import play

    torch.set_num_threads(1)
    config = evaluation_env_config(checkpoint, overrides)
    env = ParentChildHelpingDeerStagHunt(config, arm=arm, help_seed=0)
    actors = load_actors(checkpoint, env)
    pool = pooled_gene_pool(config["gene_initial_pool"])
    rows = []
    for k in range(episodes):
        row = play(env, actors, k, pool if k == 0 else None)
        rows.append({"episode": k + 1, "outcome": row["outcome"], **env.episode_row()})
    return rows


def run_name(checkpoint):
    p = Path(checkpoint)
    return p.resolve().parent.name if p.name.startswith("checkpoint") else p.name


def _job(args):
    checkpoint, arm, episodes, out = args
    rows = run(checkpoint, arm, episodes)
    path = Path(out) / f"{arm}_{run_name(checkpoint)}.json"
    path.write_text(json.dumps({"checkpoint": str(checkpoint), "arm": arm, "rows": rows}) + "\n")
    return str(path)


def neutral_match(out, b_dir):
    """{run: True if D's neutral rows equal B's, False if not, None if B's is missing}."""
    out, b_dir = Path(out), Path(b_dir)
    result = {}
    for path in sorted(out.glob("neutral_*.json")):
        b_path = b_dir / path.name
        if not b_path.exists():
            result[path.stem] = None
            continue
        result[path.stem] = json.loads(path.read_text())["rows"] == json.loads(b_path.read_text())["rows"]
    return result


def report(out, b_dir=None):
    follow_b.report(out)  # B's table and gate: summary.json and output.txt
    if b_dir is None:
        return
    out = Path(out)
    match = neutral_match(out, b_dir)
    summary = json.loads((out / "summary.json").read_text())
    summary["neutral_matches_follow_b"] = match
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    line = "neutral runs identical to Follow-up B's: " + ", ".join(f"{k}: {v}" for k, v in match.items())
    with open(out / "output.txt", "a") as f:
        f.write("\n" + line + "\n")
    print(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out")
    parser.add_argument("--checkpoints", nargs="*", default=[])
    parser.add_argument("--episodes", type=int, default=EPISODES)
    parser.add_argument("--workers", type=int, default=18)
    parser.add_argument("--b-dir", default=None, help="Follow-up B's output directory, for the neutral comparison")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    if not args.report:
        jobs = [(c, arm, args.episodes, args.out) for c in args.checkpoints for arm in ARMS]
        with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
            for path in pool.map(_job, jobs):
                print("done", path, flush=True)
    report(args.out, args.b_dir)


if __name__ == "__main__":
    main()
