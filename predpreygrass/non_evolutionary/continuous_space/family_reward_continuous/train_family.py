"""Launch one training run of the family reward experiment (RESULTS.md).

    python -m predpreygrass.non_evolutionary.continuous_space.family_reward_continuous.train_family control
    python -m predpreygrass.non_evolutionary.continuous_space.family_reward_continuous.train_family half
    python -m predpreygrass.non_evolutionary.continuous_space.family_reward_continuous.train_family all

The arms of section 2 are the family world with the give action and a
family share of 0 (control), 0.5 and 1 of the birth reward. The arms of
section 4 have no give action: share 0 (families) and 1 (families_all):

    python -m predpreygrass.non_evolutionary.continuous_space.family_reward_continuous.train_family families
    python -m predpreygrass.non_evolutionary.continuous_space.family_reward_continuous.train_family families_all
 Both species are trained from scratch for 3,000
iterations on 14 simulation workers (two runs side by side). A second
argument is the folder for a short trial run of 2 iterations.
"""

import sys

from predpreygrass.non_evolutionary.continuous_space.family_reward_continuous import train
from predpreygrass.non_evolutionary.continuous_space.family_reward_continuous.config import config_env

ARMS = {
    "control": config_env.GIVE,
    "half": config_env.GIVE_SHARE_HALF,
    "all": config_env.GIVE_SHARE_ALL,
    "families": config_env.FAMILIES,
    "families_all": config_env.FAMILIES_SHARE_ALL,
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
