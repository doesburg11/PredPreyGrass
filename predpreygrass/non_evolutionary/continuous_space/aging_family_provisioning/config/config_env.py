"""Environment settings. Edit this dictionary before running train.py.

The values are those of the milestone world (runs AW-17 to AW-22 in
add_walls); environment.DEFAULT_CONFIG holds the same defaults. See SPEC.md
for what each setting does.
"""

config_env = {
    "width": 800,
    "height": 800,
    # Physics steps per episode (it lasts at most max_time_steps + 2).
    "max_time_steps": 8000,
    # Each decision is applied for 8 physics steps, so one decision equals
    # one PredPreyGrass grid step: ~1000 decisions per episode. A physics
    # step with a birth ends its decision early.
    "action_repeat": 8,
    # Initial populations (PredPreyGrass base_environment_discrete: 6 and 8).
    "predator_count": 6,
    "prey_count": 8,
    # Movement, in arena units per physics step. Prey are a little faster.
    "predator_mass": 10,
    "prey_mass": 3,
    "predator_radius": 16,  # A catch: centres closer than the sum of radii.
    "prey_radius": 16,
    "predator_max_velocity": 5,  # Top speed.
    "prey_max_velocity": 6.0,
    "predator_max_acceleration": 0.6,  # Speed gained per step.
    "prey_max_acceleration": 1,
    "predator_max_steer_force": 0.6,  # How sharply it can turn.
    "prey_max_steer_force": 0.6,
    # View cones (radius in arena units, angle in degrees).
    "predator_view_distance": 200,
    "prey_view_distance": 267,
    "predator_fov": 150,
    "prey_fov": 240,
    # Observation slots for the nearest predators and prey in view.
    "predator_observe_count": 1,
    "prey_observe_count": 3,
    # Grass: 100 patches in 20 clusters of 5 that move as prey graze them
    # (seed dispersal) and collapse when grazed bare (overgrazing).
    "grass_count": 100,
    "grass_consume_radius": 12.0,
    "grass_respawn_delay": 400,  # Physics steps until an eaten patch regrows.
    "grass_clustered": True,
    "grass_cluster_count": 20,
    "grass_cluster_spread": 24.0,
    "grass_random_respawn": False,
    "grass_dispersal": True,
    "grass_dispersal_distance": 24.0,
    "grass_overgrazing": True,
    "grass_overgrazing_threshold": 0.0,
    "grass_overgrazing_delay": 400,
    # Energy, in PredPreyGrass base_environment_discrete units per physics step (its
    # per-step rates divided by 8). 75% of the cost at full speed comes from
    # movement, linear in speed (Taylor, Heglund & Maloiy 1982).
    "energy_predator_initial": 5.0,
    "energy_prey_initial": 3.0,
    "energy_predator_max": 24.0,
    "energy_prey_max": 16.0,
    "energy_predator_resting_metabolic_cost": 0.25 * 0.15 / 8,
    "energy_prey_resting_metabolic_cost": 0.25 * 0.05 / 8,
    "energy_predator_speed_cost": 0.75 * 0.15 / 8 / 5,
    "energy_prey_speed_cost": 0.75 * 0.05 / 8 / 5,
    "energy_grass_gain": 2.0,
    # Share of a caught prey's energy the catching predator gains.
    "energy_catch_efficiency_predator": 0.5,
    # Reproduction: at the threshold an animal has one offspring with the
    # initial energy, paid by the parent, and is rewarded (the only reward).
    "reproduction_predator_threshold": 12.0,
    "reproduction_prey_threshold": 8.0,
    "reproduction_predator_reward": 10.0,
    "reproduction_prey_reward": 10.0,
    "reproduction_max_predators": 50,
    "reproduction_max_prey": 100,
    # Agent IDs per species, never reused within an episode.
    "reproduction_predator_pool": 2000,
    "reproduction_prey_pool": 2000,
    # Aging: off here (environment.DEFAULT_CONFIG lists every aging_*
    # setting); AGING below turns it on.
    # Fixes of Aquarium's quirks (SPEC.md, section 9). All False reproduces
    # add_walls exactly; environment.FIXES turns them all on.
    "fix_simultaneous_movement": False,  # Everyone moves on the same positions.
    "fix_caught_prey_does_not_move": False,  # A caught prey is removed first.
    "fix_keep_heading_when_stopped": False,  # The view cone stays put.
    "fix_wrap_borders": False,  # Crossing an edge keeps the overshoot.
    "fix_same_collisions_for_both": False,  # Prey bumps add to acceleration too.
    "fix_all_contacts": False,  # A bump pushes away from every animal touched.
    "fix_episode_length": False,  # Exactly max_time_steps physics steps.
    "fix_no_spare_spawn_draw": False,  # No unused random draw per initial prey.
}

# Aging settings, scaled to lifespans measured with the trained base policies
# and no aging (analysis/results/lifespans_base.json): predators live a
# median of about 2,100 physics steps and 10% reach 7,200; prey live a median
# of about 150 and 10% reach 720. Ages are in physics steps.
#
# Predators stand for humans, with 100 physics steps as one year: maturity at
# 15, fertility falling from 35 to none at 50, most deaths of old age around
# 72 with the death rate doubling every 8 years (Gurven & Kaplan 2007), top
# speed falling from 40 to 60% at 70. Prey age like most mammals: fertility
# and survival fade together, with hardly any life after the last birth.
# Use as config_env.update(AGING) or as env_overrides.
_PREDATOR_DOUBLING = 800.0
_PREDATOR_MODAL_AGE_AT_DEATH = 7200.0
_PREY_DOUBLING = 200.0
_PREY_MODAL_AGE_AT_DEATH = 1600.0


def gompertz_base(doubling, modal_age):
    """The death chance per physics step at age 0 for which deaths of old
    age alone are most frequent at modal_age."""
    import math

    rate = math.log(2) / doubling
    return rate * math.exp(-rate * modal_age)


AGING = {
    "aging_predator_initial_age_max": 4000,
    "aging_predator_mortality_base": gompertz_base(_PREDATOR_DOUBLING, _PREDATOR_MODAL_AGE_AT_DEATH),
    "aging_predator_mortality_doubling": _PREDATOR_DOUBLING,
    "aging_predator_maturity_age": 1500,
    "aging_predator_fertility_decline_start": 3500,
    "aging_predator_fertility_end": 5000,
    "aging_predator_fertility_retry_delay": 80,
    "aging_predator_speed_decline_start": 4000,
    "aging_predator_speed_decline_end": 7000,
    "aging_predator_speed_old_fraction": 0.6,
    "energy_predator_satiation": 0.75,
    "aging_prey_initial_age_max": 300,
    "aging_prey_mortality_base": gompertz_base(_PREY_DOUBLING, _PREY_MODAL_AGE_AT_DEATH),
    "aging_prey_mortality_doubling": _PREY_DOUBLING,
    "aging_prey_fertility_decline_start": 1000,
    "aging_prey_fertility_end": 2000,
    "aging_prey_fertility_retry_delay": 80,
    "aging_prey_speed_decline_start": 800,
    "aging_prey_speed_decline_end": 1600,
    "aging_prey_speed_old_fraction": 0.7,
}


def _only(*words):
    """AGING's settings whose name contains one of the words."""
    return {key: value for key, value in AGING.items() if any(word in key for word in words)}


# One rule at a time (RESULTS.md, section 2), each with AGING's mixed
# initial ages, and AGES with the mixed initial ages alone.
AGES = _only("initial_age")
ONLY_MORTALITY = _only("initial_age", "mortality")
ONLY_FERTILITY = _only("initial_age", "maturity", "fertility")
ONLY_SPEED = _only("initial_age", "speed")
ONLY_SATIATION = _only("initial_age", "satiation")

# AGING plus hard-coded provisioning by post-fertile predators (RESULTS.md,
# section 3).
PROVISION_DESCENDANT = dict(AGING, aging_predator_provisioning="descendant")
PROVISION_DESCENDANT_LOCAL = dict(PROVISION_DESCENDANT, aging_predator_provisioning_range=200)
PROVISION_ANY = dict(AGING, aging_predator_provisioning="any")

# Dependent children (RESULTS.md, section 4): predators only, so no prey
# aging. A child stays with its parent for 15 years; the parent has at most
# 3 at once, at least 3 years apart. Below 3 energy the parent's youngest
# goes unfed and dies after a year unfed in all. Founders are adults.
# The pilot grid varies what a catch yields and what a child costs.
DEPENDENTS = dict(
    _only("predator"),
    aging_predator_initial_age_min=1500,
    dependency_duration=1500,
    dependency_floor=3.0,
    dependency_hunger_limit=100,
    dependency_max=3,
    dependency_spacing=300,
)
DEPENDENTS_GRID = {
    f"e{round(100 * efficiency)}_c{round(10000 * cost)}": dict(
        DEPENDENTS, energy_catch_efficiency_predator=efficiency, dependency_cost=cost
    )
    for efficiency in (0.75, 1.0)
    for cost in (0.0025, 0.005, 0.01)
}

# The cell the pilot chose (analysis/results/dependency_pilot.json), and the
# confirm run's subsidy arm: a parent with children receives one child's cost
# per physics step.
DEPENDENTS_MAIN = DEPENDENTS_GRID["e75_c50"]
DEPENDENTS_SUBSIDY = dict(DEPENDENTS_MAIN, dependency_subsidy=DEPENDENTS_MAIN["dependency_cost"])

# Rung 2's best-case screen (RESULTS.md, section 5): in the DEPENDENTS_MAIN
# world a post-fertile predator always hunts, keeps energy up to the birth
# threshold (12) and passes the rest of a catch to its nearest descendants.
GIVE = dict(DEPENDENTS_MAIN, aging_predator_provisioning="descendant", aging_predator_provisioning_keep=12.0)
GIVE_KEEP_SATIATION = dict(DEPENDENTS_MAIN, aging_predator_provisioning="descendant")
GIVE_LOCAL = dict(GIVE, aging_predator_provisioning_range=100)
GIVE_ANY = dict(GIVE, aging_predator_provisioning="any")

# The fostering screen (RESULTS.md, section 6): in the DEPENDENTS_MAIN world
# a child that would go unfed, or whose parent dies, moves to a post-fertile
# grandparent (or older ancestor) with room and energy.
FOSTER = dict(DEPENDENTS_MAIN, dependency_fostering="ancestor")
FOSTER_LOCAL = dict(FOSTER, dependency_fostering_range=100)
FOSTER_ANY = dict(DEPENDENTS_MAIN, dependency_fostering="any")
FOSTER_GIVE = dict(FOSTER, aging_predator_provisioning="descendant", aging_predator_provisioning_keep=12.0)

# The founding-families screen (RESULTS.md, section 7): the DEPENDENTS_MAIN
# world, but the founders are 3 families of a post-fertile parent (50 to 60
# years) with 2 grown children (15 to 30) beside it: 9 predators, 6 of them
# able to breed, as the 6 founders before.
FAMILIES = dict(DEPENDENTS_MAIN, predator_count=9, founders_predator_families=3, founders_predator_family_children=2)
_GIVE = {"aging_predator_provisioning": "descendant", "aging_predator_provisioning_keep": 12.0}
FAMILIES_GIVE = dict(FAMILIES, **_GIVE)
FAMILIES_FOSTER = dict(FAMILIES, dependency_fostering="ancestor")
FAMILIES_GIVE_LOCAL = dict(FAMILIES_GIVE, aging_predator_provisioning_range=100)
FAMILIES_FOSTER_LOCAL = dict(FAMILIES_FOSTER, dependency_fostering_range=100)
FAMILIES_GIVE_ANY = dict(FAMILIES_GIVE, aging_predator_provisioning="any")
FAMILIES_FOSTER_ANY = dict(FAMILIES, dependency_fostering="any")

# The fathers screen (RESULTS.md, section 11): the dependent-children world
# with two sexes and 8 founders (4 females, 4 males). The handicap of a
# carrying mother and the giving rule are added per arm
# (analysis/fathers_screen.py).
SEXES = dict(DEPENDENTS_MAIN, predator_count=8, predator_sexes=True)

# The training run (RESULTS.md, section 9): the family world, giving only
# within 100 units, predators sense their kin, and a child's coming of age
# is rewarded. The control is the same, but what is given is lost.
TRAIN_KIN = dict(FAMILIES_GIVE_LOCAL, predator_kin_sense=True, reproduction_predator_independence_reward=10.0)
TRAIN_KIN_CONTROL = dict(TRAIN_KIN, aging_predator_provisioning_void=True)

# The fathers training (RESULTS.md, section 14): the two-sex world with
# carrying mothers at 85% speed; a father carries his surplus and hands it
# over within 100 units, but moves by his own policy; predators sense their
# mate; both parents are rewarded alike: at a birth, for each year a
# dependent child completes, and at its coming of age (no grandparent).
# The control is the same, but what is handed over is lost.
TRAIN_FATHERS = dict(
    SEXES,
    dependency_carry_speed=0.85,
    predator_father_provisioning="father",
    predator_father_provisioning_keep=12.0,
    predator_father_provisioning_range=100,
    predator_father_provisioning_carry=True,
    predator_father_provisioning_steer=False,
    predator_mate_sense=True,
    reproduction_predator_independence_reward=10.0,
    reproduction_predator_father_reward=True,
    reproduction_predator_yearly_reward=1.0,
    reproduction_predator_independence_reward_grandparent=False,
)
TRAIN_FATHERS_CONTROL = dict(TRAIN_FATHERS, predator_father_provisioning_void=True)

# The hand-over reward (RESULTS.md, section 16): the fathers training world,
# and the father is also rewarded for each unit of energy the mother
# receives from him. The reference is TRAIN_FATHERS itself, trained beside it.
TRAIN_FATHERS_REWARD = dict(TRAIN_FATHERS, predator_father_handover_reward=1.0)

# The hand-over reward where children cost more (RESULTS.md, section 21):
# section 16's two arms with each dependent child costing twice as much
# (0.01 per step instead of 0.005), the world with the largest observed
# proportional gain in children from more food in section 19.
TRAIN_FATHERS_COSTLY = dict(TRAIN_FATHERS, dependency_cost=0.01)
TRAIN_FATHERS_COSTLY_REWARD = dict(TRAIN_FATHERS_COSTLY, predator_father_handover_reward=1.0)
