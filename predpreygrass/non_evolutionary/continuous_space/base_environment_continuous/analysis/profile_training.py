"""Profile training: where an iteration's wall time goes.

Runs train.main() for a few iterations with the settings in config/, without
checkpoints or TensorBoard, and records RLlib's timers per iteration
(sampling, learner update, env step, inference, connectors).

Usage, from the repository root:

    python -m predpreygrass.non_evolutionary.continuous_space.base_environment_continuous.analysis.profile_training \
        OUTPUT.json ITERATIONS [--init-checkpoint DIR] [--minibatch-size N]

Run it with the machine to itself: other jobs change the timings.
"""

import argparse
import json
import math
import os
import re
import statistics
import time

for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_variable] = "1"

import numpy as np

from predpreygrass.non_evolutionary.continuous_space.base_environment_continuous import train

KEEP = (
    "wall",
    "timers/training_iteration",
    "timers/env_runner_sampling_timer",
    "timers/learner_update_timer",
    "env_runners/env_step_timer",
    "env_runners/rlmodule_inference_timer",
    "env_runners/env_to_module_connector/connector_pipeline_timer",
    "env_runners/module_to_env_connector/connector_pipeline_timer",
    "env_runners/num_env_steps_sampled",
    "env_runners/num_episodes",
    "learners/__all_modules__/learner_connector/connector_pipeline_timer",
)
AGENT_STEPS = re.compile(r"env_runners/num_agent_steps_sampled/(predator|prey)_\d+$")


def _flat(prefix, value, out):
    if isinstance(value, dict):
        for key, sub in value.items():
            _flat(f"{prefix}/{key}" if prefix else str(key), sub, out)
    elif isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool) and math.isfinite(value):
        out[prefix] = float(value)


def summarize(records, skip):
    """Medians over the iterations after the first `skip` (warm-up).
    RLlib's timers are moving averages; 'wall' is the raw time per iteration."""
    rest = records[skip:]
    summary = {}
    for key in (*KEEP, "agent_steps"):
        values = [r[key] for r in rest if key in r]
        if values:  # e.g. no num_episodes while no episode has ended
            summary[key] = statistics.median(values)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output")
    parser.add_argument("iterations", type=int)
    parser.add_argument("--init-checkpoint", default=None)
    parser.add_argument("--minibatch-size", type=int, default=None)
    parser.add_argument("--skip", type=int, default=5, help="warm-up iterations left out of the summary")
    args = parser.parse_args()

    train.config_ppo.update(
        iterations=args.iterations,
        tensorboard_dir=None,
        checkpoint_dir=None,
        checkpoint_every=0,
        init_checkpoint=os.path.abspath(args.init_checkpoint) if args.init_checkpoint else None,
        frozen_policies=[],
    )
    if args.minibatch_size is not None:
        train.config_ppo["minibatch_size"] = args.minibatch_size
    records = []

    def save():
        out = {"settings": {k: train.config_ppo[k] for k in ("minibatch_size", "train_batch_size", "num_epochs", "num_env_runners", "init_checkpoint")},
               "iterations": records}
        if len(records) > args.skip:
            out["median_after_warmup"] = summarize(records, args.skip)
        with open(args.output, "w") as f:
            json.dump(out, f, indent=1)

    class Recording(train.LocalPPO):
        def train(self):
            start = time.time()
            result = super().train()
            values = {"wall": time.time() - start}
            _flat("", result, values)
            record = {key: values[key] for key in KEEP if key in values}
            record["agent_steps"] = sum(v for k, v in values.items() if AGENT_STEPS.match(k))
            records.append(record)
            save()
            return result

    train.LocalPPO = Recording
    train.main()


if __name__ == "__main__":
    main()
