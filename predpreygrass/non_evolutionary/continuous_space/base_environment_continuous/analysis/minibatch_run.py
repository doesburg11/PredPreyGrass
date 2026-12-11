"""One run of the minibatch test (RESULTS.md, section 4): train from scratch
for 3,000 iterations with 14 simulation workers and the given minibatch
size; every other setting as in config/.

Usage, from the repository root:

    python -m predpreygrass.non_evolutionary.continuous_space.base_environment_continuous.analysis.minibatch_run MINIBATCH_SIZE
"""

import sys

from predpreygrass.non_evolutionary.continuous_space.base_environment_continuous import train

ITERATIONS = 3000
ENV_RUNNERS = 14  # Two runs side by side share the 28 workers of one run.

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("1024", "4096"):
        raise SystemExit("usage: minibatch_run.py {1024|4096}")
    train.config_ppo.update(
        iterations=ITERATIONS,
        num_env_runners=ENV_RUNNERS,
        minibatch_size=int(sys.argv[1]),
        init_checkpoint=None,
        frozen_policies=[],
    )
    sys.argv = sys.argv[:1]
    train.main()
