"""Curves of handing over for TensorBoard, for a run that is still training.

The training log holds only returns. This follows a run's checkpoint folder
and plays every STEP-th iteration's checkpoint for a few episodes with the
run's own settings (measure_lifespans.py), then writes the means per episode
as scalars to <run>/tensorboard/handover, so they appear next to the run's
own curves. A look, not a test: the seeds are not those of any registered
check, and the episodes are few.

    python -m predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis.handover_tensorboard \
        <run folder> [--until 3000]
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter

MODULE = "predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning"
STEP = 100
EPISODES = 20
SEED = 13000


def scalars(rows):
    n = len(rows)
    steps = sum(row["physics_steps"] for row in rows)
    return {
        "energy_handed_over_per_episode": sum(row["energy_handed_over"] for row in rows) / n,
        "energy_received_per_episode": sum(row["energy_received"] for row in rows) / n,
        "hand_overs_per_episode": sum(row["transfers"] - row["transfers_without_recipient"] for row in rows) / n,
        "energy_eaten_per_episode": sum(row["energy_eaten"] for row in rows) / n,
        "children_coming_of_age_per_episode": sum(row["children"]["all"]["independent"] for row in rows) / n,
        "predator_births_per_episode": sum(row["predator_births"] for row in rows) / n,
        "share_of_episodes_both_species_last": sum(row["outcome"] == "coexist" for row in rows) / n,
        "mean_predators": sum(row["predator_steps"] for row in rows) / steps,
        "mean_prey": sum(row["prey_steps"] for row in rows) / steps,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--until", type=int, default=3000)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run = Path(args.run)
    cache = run / "handover_replays"
    cache.mkdir(exist_ok=True)
    out = run / "tensorboard" / "handover"
    for old in out.glob("events.out.tfevents.*"):  # rewritten from the cache below
        old.unlink()
    writer = SummaryWriter(str(out))
    for iteration in range(STEP, args.until + 1, STEP):
        checkpoint = run / "checkpoint" / f"iter_{iteration:06d}"
        summary = cache / f"iter_{iteration:06d}.json"
        if not summary.exists():
            # the next checkpoint's folder shows that this one is complete
            while not (run / "checkpoint" / f"iter_{iteration + 10:06d}").exists() and not (
                iteration == args.until and (run / "checkpoint" / "rllib_checkpoint.json").exists()
            ):
                time.sleep(120)
            if not checkpoint.exists():  # the last iteration is saved in the checkpoint folder itself
                checkpoint = run / "checkpoint"
            subprocess.run(
                [sys.executable, "-m", f"{MODULE}.measure_lifespans", "--settings", "base",
                 "--checkpoint", str(checkpoint), "--episodes", str(EPISODES), "--seed", str(SEED),
                 "--workers", str(args.workers), "--out", str(summary)],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        for name, value in scalars(json.loads(summary.read_text())["per_episode"]).items():
            writer.add_scalar(f"handover/{name}", value, iteration)
        writer.flush()
        print(f"iteration {iteration} written", flush=True)
    writer.close()


if __name__ == "__main__":
    main()
