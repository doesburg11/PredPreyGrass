"""Launch a run of the kin training experiment (RESULTS.md, section 9).

    python -m predpreygrass.non_evolutionary.continuous_space.aging_continuous.train_kin treatment
    python -m predpreygrass.non_evolutionary.continuous_space.aging_continuous.train_kin control

Both species are trained from scratch for 3,000 iterations on 14 simulation
workers (two runs side by side). A third argument is the folder for a short
trial run of 2 iterations.
"""

import sys

from predpreygrass.non_evolutionary.continuous_space.aging_continuous import train
from predpreygrass.non_evolutionary.continuous_space.aging_continuous.config import config_env

ARMS = {
    "treatment": config_env.TRAIN_KIN,
    "control": config_env.TRAIN_KIN_CONTROL,
    # The fathers training (RESULTS.md, section 14), same PPO settings.
    "fathers_treatment": config_env.TRAIN_FATHERS,
    "fathers_control": config_env.TRAIN_FATHERS_CONTROL,
}

if __name__ == "__main__":
    arm = sys.argv[1]
    train.config_env.update(ARMS[arm])
    train.config_ppo.update(iterations=3000, num_env_runners=14, init_checkpoint=None, frozen_policies=[])
    if len(sys.argv) > 2:
        train.config_ppo.update(
            iterations=2,
            checkpoint_every=1,
            checkpoint_dir=f"{sys.argv[2]}/{arm}/checkpoint",
            tensorboard_dir=f"{sys.argv[2]}/{arm}/tensorboard",
        )
    train.main()
