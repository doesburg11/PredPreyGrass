"""Launch a run of the kin training experiment (RESULTS.md, section 9).

    python -m predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.train_kin treatment
    python -m predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.train_kin control

Both species are trained from scratch for 3,000 iterations (the arms of
sections 16 and 21: 1,000) on 14 simulation
workers (two runs side by side). A third argument is the folder for a short
trial run of 2 iterations.
"""

import sys

from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning import train
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.config import config_env

ARMS = {
    "treatment": config_env.TRAIN_KIN,
    "control": config_env.TRAIN_KIN_CONTROL,
    # The fathers training (RESULTS.md, section 14), same PPO settings.
    "fathers_treatment": config_env.TRAIN_FATHERS,
    "fathers_control": config_env.TRAIN_FATHERS_CONTROL,
    # The hand-over reward (RESULTS.md, section 16): 1,000 iterations.
    "reward_treatment": config_env.TRAIN_FATHERS_REWARD,
    "reward_reference": config_env.TRAIN_FATHERS,
    # The same where children cost more (RESULTS.md, section 21): 1,000 iterations.
    "costly_reward": config_env.TRAIN_FATHERS_COSTLY_REWARD,
    "costly_reference": config_env.TRAIN_FATHERS_COSTLY,
}
ITERATIONS = {"reward_treatment": 1000, "reward_reference": 1000, "costly_reward": 1000, "costly_reference": 1000}

if __name__ == "__main__":
    arm = sys.argv[1]
    train.config_env.update(ARMS[arm])
    train.config_ppo.update(iterations=ITERATIONS.get(arm, 3000), num_env_runners=14, init_checkpoint=None, frozen_policies=[])
    if len(sys.argv) > 2:
        train.config_ppo.update(
            iterations=2,
            checkpoint_every=1,
            checkpoint_dir=f"{sys.argv[2]}/{arm}/checkpoint",
            tensorboard_dir=f"{sys.argv[2]}/{arm}/tensorboard",
        )
    train.main()
