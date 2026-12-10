"""Continuous-space Predator-Prey-Grass environment for RLlib (SPEC.md).

Predators and prey move on a torus with steering physics, prey graze grass
clusters that move as they are grazed, both species pay energy to live and
move, starve at zero energy and give birth at an energy threshold. Each
agent chooses a direction and a speed, and observes the nearest animals and
grass patch in its view cone, egocentrically.

With the default settings the dynamics reproduce add_walls (Aquarium 0.1.10
with its patches) in the milestone configuration exactly, including
Aquarium's quirks. Each quirk can be fixed with its own fix_* setting
(SPEC.md, section 9); FIXES turns them all on.
"""

import math
import random

import numpy as np
from gymnasium.spaces import Box, Dict, Discrete
from ray.rllib.env.multi_agent_env import MultiAgentEnv
from ray.tune.registry import register_env

from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.geometry import Torus, Vector, direction_vector, heading_degrees
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.grass import Grass

ENV_NAME = "predpreygrass_aging_family_provisioning"
SPECIES = ("predator", "prey")
DIRECTIONS = 16
SPEEDS = (1.0, 0.5, 0.0)  # full, half, stopped
SELF_SIZE = 4  # own vx, vy (/ top speed), sin and cos of own heading
SLOT_SIZE = 6  # seen flag, dx, dy, distance (/ view distance), vx, vy
GRASS_SIZE = 4  # seen flag, dx, dy, distance (/ view distance)
MATE_SIZE = 6  # is male, load (/ energy maximum), has a mate target, its dx, dy, distance (scaled as for kin)
KIN_SIZE = 5  # fertility, has a kin target, its dx, dy (/ half the arena), distance (/ half its diagonal)
# Below this speed an animal counts as stopped (fix_keep_heading_when_stopped).
STOPPED_SPEED = 1e-6

# The milestone world (runs AW-17 to AW-22).
DEFAULT_CONFIG = {
    "width": 800,
    "height": 800,
    # Physics steps; an episode lasts at most max_time_steps + 2 (SPEC.md 1).
    "max_time_steps": 8000,
    # Physics steps per decision (fewer when a birth or the episode's end
    # cuts a decision short).
    "action_repeat": 8,
    "predator_count": 6,
    "prey_count": 8,
    "predator_mass": 10,
    "prey_mass": 3,
    "predator_radius": 16,
    "prey_radius": 16,
    "predator_max_velocity": 5,
    "prey_max_velocity": 6.0,
    "predator_max_acceleration": 0.6,
    "prey_max_acceleration": 1,
    "predator_max_steer_force": 0.6,
    "prey_max_steer_force": 0.6,
    "predator_view_distance": 200,
    "prey_view_distance": 267,
    "predator_fov": 150,
    "prey_fov": 240,
    # Observation slots for the nearest predators and prey in view.
    "predator_observe_count": 1,
    "prey_observe_count": 3,
    "grass_count": 100,
    "grass_consume_radius": 12.0,
    "grass_respawn_delay": 400,
    "grass_clustered": True,
    "grass_cluster_count": 20,
    "grass_cluster_spread": 24.0,
    "grass_random_respawn": False,
    "grass_dispersal": True,
    "grass_dispersal_distance": 24.0,
    "grass_overgrazing": True,
    "grass_overgrazing_threshold": 0.0,
    "grass_overgrazing_delay": 400,
    "energy_predator_initial": 5.0,
    "energy_prey_initial": 3.0,
    "energy_predator_max": 24.0,
    "energy_prey_max": 16.0,
    # 75% of the cost at full speed comes from movement (Taylor, Heglund &
    # Maloiy 1982; add_walls README).
    "energy_predator_resting_metabolic_cost": 0.25 * 0.15 / 8,
    "energy_prey_resting_metabolic_cost": 0.25 * 0.05 / 8,
    "energy_predator_speed_cost": 0.75 * 0.15 / 8 / 5,
    "energy_prey_speed_cost": 0.75 * 0.05 / 8 / 5,
    "energy_grass_gain": 2.0,
    "energy_catch_efficiency_predator": 0.5,
    "reproduction_predator_threshold": 12.0,
    "reproduction_prey_threshold": 8.0,
    "reproduction_predator_reward": 10.0,
    "reproduction_prey_reward": 10.0,
    "reproduction_max_predators": 50,
    "reproduction_max_prey": 100,
    "reproduction_predator_pool": 2000,
    "reproduction_prey_pool": 2000,
    # Aging (README.md). Ages count physics steps since birth. Every default
    # is "off": the base environment exactly. config_env.AGING turns it on.
    # Initial animals start at an age drawn uniformly from 0 to this.
    "aging_predator_initial_age_max": 0,
    "aging_prey_initial_age_max": 0,
    # The youngest initial age (applies when initial_age_max is above 0).
    "aging_predator_initial_age_min": 0,
    "aging_prey_initial_age_min": 0,
    # Gompertz deaths: the chance of dying per physics step is
    # mortality_base * 2 ** (age / mortality_doubling). 0 turns it off.
    "aging_predator_mortality_base": 0.0,
    "aging_prey_mortality_base": 0.0,
    "aging_predator_mortality_doubling": 1000.0,
    "aging_prey_mortality_doubling": 1000.0,
    # Fertility: none before maturity_age, full until
    # fertility_decline_start, then falling linearly to none at
    # fertility_end (None: never ends; decline_start None: a hard stop at
    # fertility_end). Fertility is the chance that a birth attempt at the
    # energy threshold succeeds; after a failed attempt the animal waits
    # fertility_retry_delay physics steps and loses no energy.
    "aging_predator_maturity_age": 0,
    "aging_prey_maturity_age": 0,
    "aging_predator_fertility_decline_start": None,
    "aging_prey_fertility_decline_start": None,
    "aging_predator_fertility_end": None,
    "aging_prey_fertility_end": None,
    "aging_predator_fertility_retry_delay": 80,
    "aging_prey_fertility_retry_delay": 80,
    # Top speed: full until speed_decline_start, then falling linearly to
    # speed_old_fraction of it at speed_decline_end (None: no decline).
    "aging_predator_speed_decline_start": None,
    "aging_prey_speed_decline_start": None,
    "aging_predator_speed_decline_end": None,
    "aging_prey_speed_decline_end": None,
    "aging_predator_speed_old_fraction": 1.0,
    "aging_prey_speed_old_fraction": 1.0,
    # Satiation: a predator with at least this share of its maximum energy
    # does not catch prey (None: it always does).
    "energy_predator_satiation": None,
    # Provisioning (a hard-coded rule, for screening; needs satiation): a
    # post-fertile predator catches even when satiated; what a catch would
    # lift it above the satiation level goes to the nearest "descendant"
    # (child, grandchild, ...) or "any" other predator that is not
    # post-fertile, within provisioning_range (None: any distance). None: off.
    "aging_predator_provisioning": None,
    "aging_predator_provisioning_range": None,
    # The energy a provider keeps for itself from a catch (None: up to the
    # satiation level).
    "aging_predator_provisioning_keep": None,
    # A control: what a provider passes on is lost instead of received.
    "aging_predator_provisioning_void": False,
    # Kin sense: KIN_SIZE more inputs at the end of every observation (zeros
    # for prey): the predator's fertility (1 fertile, 0 post-fertile or
    # immature, in between while declining), whether it has a kin target
    # alive, and the target's dx, dy and distance, at any distance. The
    # target of a post-fertile predator is its nearest living descendant
    # that is an agent and not post-fertile; of any other predator, its
    # nearest living post-fertile ancestor.
    "predator_kin_sense": False,
    # A reward when a child that was dependent comes of age: this much to
    # its parent and half of it to its grandparent, if alive (needs
    # dependency_duration). The reward at birth is unchanged.
    "reproduction_predator_independence_reward": 0.0,
    # Dependent children (predators only; None: off, a newborn is an agent
    # at once). A predator's child stays with its parent, as part of the
    # parent, for dependency_duration physics steps and then becomes an
    # agent of that age. Each child costs the parent dependency_cost energy
    # per physics step. While the parent's energy is below dependency_floor
    # its youngest child goes unfed (no cost) and dies after
    # dependency_hunger_limit unfed steps in total. A parent has at most
    # dependency_max children at once (None: no limit) and at least
    # dependency_spacing physics steps between births. Children die with
    # their parent. dependency_subsidy (for screening only) is energy a
    # parent with children receives per physics step from nowhere.
    "dependency_duration": None,
    "dependency_cost": 0.0,
    "dependency_floor": 0.0,
    "dependency_hunger_limit": 1,
    "dependency_max": None,
    "dependency_spacing": 0,
    "dependency_subsidy": 0.0,
    # Fostering (a hard-coded rule, for screening; None: off): a child that
    # would go unfed, or whose parent dies, moves to the nearest living
    # post-fertile "ancestor" of that parent (the child's grandparent,
    # great-grandparent, ...) or "any" post-fertile predator, if one has
    # room (dependency_max) and energy of at least dependency_floor, within
    # dependency_fostering_range (None: any distance). The carer pays for
    # the child from then on.
    "dependency_fostering": None,
    "dependency_fostering_range": None,
    # Two sexes (predators only; needs dependency_duration). Founders are
    # female and male in turn; a child's sex is a fair draw at conception.
    # Only females bear: a female conceives as before, if a living male that
    # is mature and not post-fertile exists; the nearest one, at any
    # distance, is the father.
    "predator_sexes": False,
    # A predator with at least one dependent child has its top speed
    # multiplied by this (1.0: no handicap; needs dependency_duration).
    "dependency_carry_speed": 1.0,
    # Provisioning by males (a hard-coded rule, for screening; needs
    # predator_sexes and satiation; None: off). "father": a male with a
    # living dependent child catches even when satiated; what a catch would
    # lift him above the keep level goes to the predator carrying his
    # youngest dependent child, if within the range (None: any distance);
    # what she cannot hold, or all of it when she is out of range, is lost.
    # "any_male": every male, while any other predator carries a child,
    # does the same for the nearest predator carrying a child.
    "predator_father_provisioning": None,
    "predator_father_provisioning_range": None,
    # The energy such a male keeps for himself from a catch (None: up to
    # the satiation level).
    "predator_father_provisioning_keep": None,
    # Bringing it home (needs the "father" rule and a range): the surplus
    # is not passed at the catch but carried (at most energy_predator_max;
    # more is lost). While he carries, his action is overridden: he heads
    # for the carrier of his youngest dependent child at top speed, still
    # catching what he touches, and hands over all of it once within the
    # range. What she cannot hold is lost; so is the load when no such
    # carrier lives any more.
    "predator_father_provisioning_carry": False,
    # False: a carrying father moves by his own action (no override); the
    # hand-over within the range stays automatic. For training.
    "predator_father_provisioning_steer": True,
    # A control: what a male hands over or passes on is lost instead of
    # received.
    "predator_father_provisioning_void": False,
    # Two kinds of male (needs the "father" rule): every male is a
    # "provider" or a "keeper" for life, and the "father" rule applies to
    # providers only. Half of the founding males (rounded down), drawn from
    # a random stream of its own, are providers; a son's kind is a fair
    # draw at conception from that stream. The kind is not inherited.
    "predator_male_kinds": False,
    # Staying (needs predator_male_kinds; None: off). Four kinds of male
    # instead of two: "staying_provider", "leaving_provider",
    # "staying_keeper", "leaving_keeper"; providers fall under the "father"
    # rule, keepers do not. The founding males are the four kinds in turn,
    # in an order shuffled by the kinds' stream (one of each when there are
    # four); a son's kind is drawn from the four with equal chance at
    # conception, from that stream. Not inherited. While a male of a
    # staying kind has a living dependent child and is farther than this
    # distance from the carrier of his youngest dependent child, his action
    # is overridden: he heads for her at top speed, still catching what he
    # touches.
    "predator_male_stay_range": None,
    # With predator_male_stay_range (step 5, RESULTS.md): in a staying step
    # (a male of a staying kind with a living dependent child, farther than
    # the range from the carrier of his youngest one, moved by the staying
    # override and not by a load) the override asks for this fraction of his
    # top speed (1.0: section 18's rule). With predator_male_stay_free, he
    # pays the resting cost in such a step but not the cost of movement.
    "predator_male_stay_speed": 1.0,
    "predator_male_stay_free": False,
    # Who the father of a child is (needs predator_sexes). "nearest": the
    # nearest fertile male. "last_giver": the male who most recently handed
    # the mother food of which she received more than 0, if he is alive and
    # fertile, at any distance; otherwise the nearest fertile male (earlier
    # givers are not looked up).
    "predator_father_choice": "nearest",
    # With "last_giver": the remembered male is the father only within
    # this distance of the mother (None: at any distance).
    "predator_father_choice_range": None,
    # Two kinds of female (needs "last_giver"): every female is a
    # "returner" or a "non_returner" for life, and "last_giver" applies to
    # returners only. Half of the founding females (rounded down), drawn
    # from a random stream of its own, are returners; a daughter's kind is
    # a fair draw at conception from that stream. Not inherited.
    "predator_female_kinds": False,
    # Mate sense (needs predator_sexes): MATE_SIZE more inputs at the end
    # of every observation (zeros for prey): whether the predator is male,
    # its load, whether it has a mate target alive, and the target's dx, dy
    # and distance, at any distance. The target of a male is the carrier of
    # his youngest dependent child; of a predator with dependent children,
    # the father of the youngest of them.
    "predator_mate_sense": False,
    # The father of a child gets the mother's rewards too: the birth reward
    # at its conception and reproduction_predator_independence_reward when
    # it comes of age (needs predator_sexes).
    "reproduction_predator_father_reward": False,
    # A reward to the carrier of a dependent child each time the child
    # completes a year (YEAR physics steps) before it comes of age, and to
    # its father too with reproduction_predator_father_reward (needs
    # dependency_duration).
    "reproduction_predator_yearly_reward": 0.0,
    # A reward to a father for each unit of energy that the carrier of his
    # youngest dependent child receives from a load he hands over (needs
    # predator_father_provisioning_carry). Nothing for what she cannot
    # hold, or for a load lost (no carrier, or the void control).
    "predator_father_handover_reward": 0.0,
    # False: the grandparent's half of
    # reproduction_predator_independence_reward is not paid.
    "reproduction_predator_independence_reward_grandparent": True,
    # Founding families (predators only; 0: off, founders are unrelated).
    # The founders are founders_predator_families families of one parent
    # and founders_predator_family_children grown children of it, so
    # predator_count must equal families * (1 + children). The children
    # start beside their parent (the grandparent of the children they will
    # have). Ages are drawn uniformly from the two
    # [youngest, oldest] ranges, in physics steps.
    "founders_predator_families": 0,
    "founders_predator_family_children": 2,
    "founders_predator_parent_age": [5000, 6000],
    "founders_predator_child_age": [1500, 3000],
    # Fixes of Aquarium's quirks (SPEC.md, section 9). All off reproduces
    # add_walls exactly.
    "fix_simultaneous_movement": False,
    "fix_caught_prey_does_not_move": False,
    "fix_keep_heading_when_stopped": False,
    "fix_wrap_borders": False,
    "fix_same_collisions_for_both": False,
    "fix_all_contacts": False,
    "fix_episode_length": False,
    "fix_no_spare_spawn_draw": False,
}

# Every fix on: the cleaned-up world.
FIXES = {key: True for key in DEFAULT_CONFIG if key.startswith("fix_")}

STAGES = ("immature", "fertile", "declining", "post_fertile")
AGE_BAND = 500  # physics steps per band in the age_exposure record

YEAR = 100  # physics steps (reproduction_predator_yearly_reward)
KIN_SAMPLE = 100  # physics steps between records in kin_log
# The kinds of male with predator_male_stay_range.
STAY_KINDS = ("staying_provider", "leaving_provider", "staying_keeper", "leaving_keeper")
GIVING_KINDS = ("provider", "staying_provider", "leaving_provider")

DEPENDENCY_KEYS = ("duration", "cost", "floor", "hunger_limit", "max", "spacing", "subsidy", "fostering", "fostering_range")

AGING_KEYS = (
    "initial_age_max",
    "initial_age_min",
    "mortality_base",
    "mortality_doubling",
    "maturity_age",
    "fertility_decline_start",
    "fertility_end",
    "fertility_retry_delay",
    "speed_decline_start",
    "speed_decline_end",
    "speed_old_fraction",
)

GRASS_KEYS = (
    "count",
    "consume_radius",
    "respawn_delay",
    "clustered",
    "cluster_count",
    "cluster_spread",
    "random_respawn",
    "dispersal",
    "dispersal_distance",
    "overgrazing",
    "overgrazing_threshold",
    "overgrazing_delay",
)


class Animal:
    """One predator or prey."""

    __slots__ = (
        "id",
        "species",
        "position",
        "velocity",
        "acceleration",
        "orientation",
        "energy",
        "alive",
        "radius",
        "mass",
        "max_speed",
        "max_acceleration",
        "max_steer_force",
        "view_distance",
        "fov",
        "age",
        "retry_at",
        "ancestors",
        "dependents",
        "last_birth",
        "sex",
        "load",
        "kind",
        "last_giver",
        "last_father",
    )

    def __init__(self, agent_id, species, position, velocity, energy, settings):
        self.age = 0  # physics steps since birth
        self.retry_at = 0  # earliest physics step of the next birth attempt
        self.ancestors = frozenset()  # IDs of parent, grandparent, ...
        # Per child, oldest first: [age, unfed steps, physics step of birth,
        # its ancestors if it was fostered (None: those of its carrier)],
        # and with predator_sexes also [..., its father's id, its sex],
        # and with predator_male_kinds or predator_female_kinds also
        # [..., the child's kind or None].
        self.dependents = []
        self.sex = None  # "female" or "male" with predator_sexes
        self.load = 0.0  # food a father carries home (predator_father_provisioning_carry)
        # "provider" or "keeper": a male with predator_male_kinds (one of
        # STAY_KINDS with predator_male_stay_range); "returner" or
        # "non_returner": a female with predator_female_kinds
        self.kind = None
        self.last_giver = None  # id of the last male from whom it received more than 0
        self.last_father = None  # id of the father of its latest conception (predator_sexes)
        self.last_birth = None  # physics step of its latest birth
        self.id = agent_id
        self.species = species
        self.position = position
        self.velocity = velocity
        self.acceleration = Vector(0, 0)
        # Not rounded until the animal first moves (SPEC.md, section 2).
        self.orientation = heading_degrees(velocity)
        self.energy = energy
        self.alive = True
        (
            self.radius,
            self.mass,
            self.max_speed,
            self.max_acceleration,
            self.max_steer_force,
            self.view_distance,
            self.fov,
        ) = settings


class PredPreyGrassContinuous(MultiAgentEnv):
    """RLlib multi-agent environment; see SPEC.md for the rules.

    Agent IDs come from a fixed pool per species (predator_0 ...
    predator_<pool - 1>, likewise prey), never reused within an episode.
    """

    def __init__(self, config=None):
        super().__init__()
        unknown = set(config or {}) - set(DEFAULT_CONFIG)
        if unknown:
            raise ValueError(f"unknown settings: {sorted(unknown)}")
        c = dict(DEFAULT_CONFIG, **(config or {}))
        self.config = c
        for name in ("width", "height", "max_time_steps", "action_repeat"):
            if isinstance(c[name], bool) or not isinstance(c[name], int) or c[name] < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.width, self.height = c["width"], c["height"]
        self.max_time_steps = c["max_time_steps"]
        self.action_repeat = c["action_repeat"]
        self.torus = Torus(self.width, self.height)
        self.grass = Grass(self.width, self.height, **{key: c[f"grass_{key}"] for key in GRASS_KEYS})
        self.settings = {}
        self.count = {}
        self.observe_count = {}
        self.initial_energy = {}
        self.max_energy = {}
        self.resting_cost = {}
        self.speed_cost = {}
        self.threshold = {}
        self.birth_reward = {}
        self.max_population = {}
        self.pool = {}
        for species in SPECIES:
            group = "predators" if species == "predator" else "prey"
            self.settings[species] = tuple(
                c[f"{species}_{name}"]
                for name in (
                    "radius",
                    "mass",
                    "max_velocity",
                    "max_acceleration",
                    "max_steer_force",
                    "view_distance",
                    "fov",
                )
            )
            self.count[species] = c[f"{species}_count"]
            self.observe_count[species] = c[f"{species}_observe_count"]
            self.initial_energy[species] = c[f"energy_{species}_initial"]
            self.max_energy[species] = c[f"energy_{species}_max"]
            self.resting_cost[species] = c[f"energy_{species}_resting_metabolic_cost"]
            self.speed_cost[species] = c[f"energy_{species}_speed_cost"]
            self.threshold[species] = c[f"reproduction_{species}_threshold"]
            self.birth_reward[species] = c[f"reproduction_{species}_reward"]
            self.max_population[species] = c[f"reproduction_max_{group}"]
            self.pool[species] = c[f"reproduction_{species}_pool"]
        self.grass_gain = c["energy_grass_gain"]
        self.catch_efficiency = c["energy_catch_efficiency_predator"]
        self.top_speed = {species: self.settings[species][2] for species in SPECIES}
        self.aging = {
            species: {key: c[f"aging_{species}_{key}"] for key in AGING_KEYS} for species in SPECIES
        }
        satiation = c["energy_predator_satiation"]
        self.satiation = None if satiation is None else satiation * self.max_energy["predator"]
        self.provisioning = c["aging_predator_provisioning"]
        self.provisioning_range = c["aging_predator_provisioning_range"]
        self.provisioning_keep = c["aging_predator_provisioning_keep"]
        self.provisioning_void = c["aging_predator_provisioning_void"]
        self.kin_sense = c["predator_kin_sense"]
        self.independence_reward = c["reproduction_predator_independence_reward"]
        self.dependency = {key: c[f"dependency_{key}"] for key in DEPENDENCY_KEYS}
        self.families = c["founders_predator_families"]
        self.family_children = c["founders_predator_family_children"]
        self.family_ages = (c["founders_predator_parent_age"], c["founders_predator_child_age"])
        self.dependent = self.dependency["duration"] is not None
        self.sexes = c["predator_sexes"]
        self.carry_speed = c["dependency_carry_speed"]
        self.father_provisioning = c["predator_father_provisioning"]
        self.father_range = c["predator_father_provisioning_range"]
        self.father_keep = c["predator_father_provisioning_keep"]
        self.father_carry = c["predator_father_provisioning_carry"]
        self.father_steer = c["predator_father_provisioning_steer"]
        self.father_void = c["predator_father_provisioning_void"]
        self.male_kinds = c["predator_male_kinds"]
        self.stay_range = c["predator_male_stay_range"]
        self.stay_speed = c["predator_male_stay_speed"]
        self.stay_free = c["predator_male_stay_free"]
        self.father_choice = c["predator_father_choice"]
        self.father_choice_range = c["predator_father_choice_range"]
        self.female_kinds = c["predator_female_kinds"]
        self.mate_sense = c["predator_mate_sense"]
        self.father_reward = c["reproduction_predator_father_reward"]
        self.yearly_reward = c["reproduction_predator_yearly_reward"]
        self.handover_reward = c["predator_father_handover_reward"]
        self.handover_rewards = {}  # father: reward earned in this physics step
        self.grandparent_reward = c["reproduction_predator_independence_reward_grandparent"]
        for key in FIXES:
            if not isinstance(c[key], bool):
                raise ValueError(f"{key} must be True or False")
        self.fix = {key[len("fix_") :]: c[key] for key in FIXES}
        self._validate()

        self.obs_size = SELF_SIZE + SLOT_SIZE * (self.observe_count["predator"] + self.observe_count["prey"]) + GRASS_SIZE + 1
        if self.kin_sense:
            self.obs_size += KIN_SIZE
        if self.mate_sense:
            self.obs_size += MATE_SIZE
        obs_space = Box(-1.0, 1.0, shape=(self.obs_size,), dtype=np.float32)
        action_space = Discrete(DIRECTIONS * len(SPEEDS))
        self.possible_agents = [f"{species}_{i}" for species in SPECIES for i in range(self.pool[species])]
        self.observation_spaces = {agent: obs_space for agent in self.possible_agents}
        self.action_spaces = {agent: action_space for agent in self.possible_agents}
        self.observation_space = Dict(self.observation_spaces)
        self.action_space = Dict(self.action_spaces)
        # For RLlib callers that still use get_agent_ids().
        self._agent_ids = set(self.possible_agents)
        self.agents = []

        self.predators = []
        self.prey = []
        self.entities = []  # movement order
        self.active = []  # agents still acting (Aquarium's agent list)
        self.time_step = 0
        self.birth_rng = random.Random()
        self.aging_rng = random.Random()
        self.sex_rng = random.Random()
        self.kind_rng = random.Random()
        self.female_kind_rng = random.Random()
        self.next_id = {}
        self.births = {}
        # This episode's records, for analysis (not part of the dynamics).
        # An age in a record counts the physics steps the animal took part
        # in, the one of the event included.
        self.death_log = []  # (id, species, age, cause, physics step)
        self.birth_log = []  # (parent id, species, parent's age, physics step)
        self.meal_log = []  # (predator id, its age, its life stage, energy gained, physics step)
        # Physics steps lived per species and life stage (by animals alive
        # after the step's catches and starvation).
        self.exposure = {species: dict.fromkeys(STAGES, 0) for species in SPECIES}
        # Physics steps lived per species and age band of AGE_BAND steps.
        self.age_exposure = {species: {} for species in SPECIES}
        # (giver id, nearest recipient's id or None, energy offered, energy
        # received by all recipients, physics step)
        self.transfer_log = []
        # (parent id, physics step of birth, physics step of the end,
        # "independent", "hungry" (died unfed) or "orphaned" (died with its
        # parent), the new agent's id or None)
        self.dependent_log = []
        # With predator_sexes, for analysis. conception_log: (mother id,
        # physics step of birth, father id, his kind or None, whether he is
        # the male the mother's memory named (predator_father_choice), the
        # nearest fertile male's id, the child's sex, the mother's kind or
        # None, whether the male she remembers could be a father, her
        # distance to him (None: she remembers none, or he is dead), the id
        # of the carrier of the father's youngest dependent child before
        # this conception or None, the mother's distance to the father, the
        # father of her conception before (None: none), whether he could be
        # a father now, whether she carries a dependent child of his, and
        # whether she carries his youngest dependent child). With
        # the mother's id and the step of birth a row joins dependent_log
        # (without fostering).
        self.conception_log = []
        # Per male that could be a father (alive, mature, not post-fertile,
        # when births are decided), by id: [kind or None, first such
        # physics step, number of such steps].
        self.male_log = {}
        # With predator_male_stay_range, per male: [physics steps in which
        # he moved with a living dependent child, of which farther than the
        # range from its carrier (for a staying kind: moved by the override)].
        self.stay_log = {}
        # With predator_male_stay_range, per male of a staying kind: [staying
        # steps, movement energy he paid in them]; and the ids of the males
        # in a staying step of the current physics step.
        self.stay_cost_log = {}
        self.staying_now = set()
        # The same per female that could conceive by her age.
        self.female_log = {}
        # Physics steps of mature predators, by "<life stage>|with" or
        # "|without" children: [steps, of which satiated].
        self.carry_exposure = {}
        # Every KIN_SAMPLE physics steps, per predator with children:
        # (physics step, id, distance to its living parent, to the nearest
        # mature relative without children, to the nearest mature predator
        # without children; None where there is none). Relatives: one is
        # the other's ancestor, or they share an ancestor.
        self.kin_log = []
        self.subsidy_paid = 0.0
        # (physics step of the child's birth, from, to, "short" or "orphan",
        # physics step)
        self.foster_log = []
        # Every KIN_SAMPLE physics steps, per post-fertile predator: (physics
        # step, id, distance to its kin target or None).
        self.elder_log = []

    def _validate(self):
        c = self.config
        for species in SPECIES:
            group = "predators" if species == "predator" else "prey"
            for name in ("count", "observe_count"):
                if (
                    isinstance(c[f"{species}_{name}"], bool)
                    or not isinstance(c[f"{species}_{name}"], int)
                    or c[f"{species}_{name}"] < 0
                ):
                    raise ValueError(f"{species}_{name} must be a nonnegative integer")
            for name in (
                "radius",
                "mass",
                "max_velocity",
                "max_acceleration",
                "max_steer_force",
                "view_distance",
                "fov",
                f"energy_{species}_initial",
                f"energy_{species}_max",
                f"reproduction_{species}_threshold",
            ):
                key = name if name.startswith(("energy", "reproduction")) else f"{species}_{name}"
                value = c[key]
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not (math.isfinite(value) and value > 0):
                    raise ValueError(f"{key} must be finite and positive")
            for key in (
                f"energy_{species}_resting_metabolic_cost",
                f"energy_{species}_speed_cost",
                f"reproduction_{species}_reward",
            ):
                value = c[key]
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not (math.isfinite(value) and value >= 0):
                    raise ValueError(f"{key} must be finite and nonnegative")
            for key in (f"reproduction_max_{group}", f"reproduction_{species}_pool"):
                if isinstance(c[key], bool) or not isinstance(c[key], int) or c[key] < 1:
                    raise ValueError(f"{key} must be a positive integer")
            if self.initial_energy[species] > self.max_energy[species]:
                raise ValueError(f"energy_{species}_initial must not exceed energy_{species}_max")
            # A parent pays the offspring's initial energy; at or below it a
            # parent could breed while left with nothing.
            if not self.initial_energy[species] < self.threshold[species] <= self.max_energy[species]:
                raise ValueError(
                    f"reproduction_{species}_threshold must exceed " f"energy_{species}_initial and not exceed energy_{species}_max"
                )
            if self.count[species] > min(self.max_population[species], self.pool[species]):
                raise ValueError(f"{species}_count must not exceed reproduction_max_{group} " "or the pool")
            # The observation's view check tests only the nearest image.
            if c[f"{species}_view_distance"] > min(self.width, self.height) / 2:
                raise ValueError(f"{species}_view_distance must not exceed half the arena")
        for key in ("energy_grass_gain", "energy_catch_efficiency_predator"):
            value = c[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not (math.isfinite(value) and value >= 0):
                raise ValueError(f"{key} must be finite and nonnegative")
        if self.catch_efficiency > 1:
            raise ValueError("energy_catch_efficiency_predator must be in [0, 1]")
        satiation = c["energy_predator_satiation"]
        if satiation is not None and (
            isinstance(satiation, bool) or not isinstance(satiation, (int, float)) or not 0 < satiation <= 1
        ):
            raise ValueError("energy_predator_satiation must be None or in (0, 1]")
        if self.provisioning not in (None, "descendant", "any"):
            raise ValueError('aging_predator_provisioning must be None, "descendant" or "any"')
        if self.provisioning is not None and satiation is None:
            raise ValueError("aging_predator_provisioning needs energy_predator_satiation")
        reach = self.provisioning_range
        if reach is not None and (
            isinstance(reach, bool) or not isinstance(reach, (int, float)) or not (math.isfinite(reach) and reach > 0)
        ):
            raise ValueError("aging_predator_provisioning_range must be None or positive")
        keep = self.provisioning_keep
        if keep is not None and (
            isinstance(keep, bool)
            or not isinstance(keep, (int, float))
            or not 0 < keep <= self.max_energy["predator"]
            or self.provisioning is None
        ):
            raise ValueError("aging_predator_provisioning_keep must be None or in (0, energy_predator_max], with provisioning on")
        d = self.dependency

        def plain(value, lowest, integer=False):
            kinds = int if integer else (int, float)
            return not isinstance(value, bool) and isinstance(value, kinds) and math.isfinite(value) and value >= lowest

        if d["duration"] is not None and not plain(d["duration"], 1, integer=True):
            raise ValueError("dependency_duration must be None or a positive integer")
        for key in ("cost", "floor", "subsidy"):
            if not plain(d[key], 0):
                raise ValueError(f"dependency_{key} must be finite and nonnegative")
        if not plain(d["hunger_limit"], 1, integer=True):
            raise ValueError("dependency_hunger_limit must be a positive integer")
        if not plain(d["spacing"], 0, integer=True):
            raise ValueError("dependency_spacing must be a nonnegative integer")
        if d["max"] is not None and not plain(d["max"], 1, integer=True):
            raise ValueError("dependency_max must be None or a positive integer")
        if d["fostering"] not in (None, "ancestor", "any"):
            raise ValueError('dependency_fostering must be None, "ancestor" or "any"')
        if d["fostering_range"] is not None and (not plain(d["fostering_range"], 0) or d["fostering_range"] == 0):
            raise ValueError("dependency_fostering_range must be None or positive")
        if d["fostering_range"] is not None and d["fostering"] is None:
            raise ValueError("dependency_fostering_range needs dependency_fostering")
        if not self.dependent and (
            d["cost"] or d["floor"] or d["subsidy"] or d["spacing"] or d["max"] is not None or d["fostering"] is not None
        ):
            raise ValueError("the dependency_* settings need dependency_duration")
        for key in ("aging_predator_provisioning_void", "predator_kin_sense"):
            if not isinstance(c[key], bool):
                raise ValueError(f"{key} must be True or False")
        if self.provisioning_void and self.provisioning is None:
            raise ValueError("aging_predator_provisioning_void needs aging_predator_provisioning")
        if not plain(self.independence_reward, 0):
            raise ValueError("reproduction_predator_independence_reward must be finite and nonnegative")
        if self.independence_reward and not self.dependent:
            raise ValueError("reproduction_predator_independence_reward needs dependency_duration")
        if not isinstance(self.sexes, bool):
            raise ValueError("predator_sexes must be True or False")
        if self.sexes and not self.dependent:
            raise ValueError("predator_sexes needs dependency_duration")
        if not isinstance(self.male_kinds, bool):
            raise ValueError("predator_male_kinds must be True or False")
        if self.male_kinds and self.father_provisioning != "father":
            raise ValueError('predator_male_kinds needs predator_father_provisioning "father"')
        if self.stay_range is not None and (not plain(self.stay_range, 0) or self.stay_range == 0 or not self.male_kinds):
            raise ValueError("predator_male_stay_range must be None or positive, with predator_male_kinds")
        if not plain(self.stay_speed, 0) or not 0 < self.stay_speed <= 1:
            raise ValueError("predator_male_stay_speed must be in (0, 1]")
        if not isinstance(self.stay_free, bool):
            raise ValueError("predator_male_stay_free must be True or False")
        if (self.stay_speed != 1 or self.stay_free) and self.stay_range is None:
            raise ValueError("predator_male_stay_speed and predator_male_stay_free need predator_male_stay_range")
        if self.father_choice not in ("nearest", "last_giver"):
            raise ValueError('predator_father_choice must be "nearest" or "last_giver"')
        if self.father_choice != "nearest" and not self.sexes:
            raise ValueError("predator_father_choice needs predator_sexes")
        if self.father_choice_range is not None and (
            not plain(self.father_choice_range, 0) or self.father_choice_range == 0 or self.father_choice != "last_giver"
        ):
            raise ValueError('predator_father_choice_range must be None or positive, with predator_father_choice "last_giver"')
        if not isinstance(self.female_kinds, bool):
            raise ValueError("predator_female_kinds must be True or False")
        if self.female_kinds and self.father_choice != "last_giver":
            raise ValueError('predator_female_kinds needs predator_father_choice "last_giver"')
        if not plain(self.carry_speed, 0) or not 0 < self.carry_speed <= 1:
            raise ValueError("dependency_carry_speed must be in (0, 1]")
        if self.carry_speed != 1 and not self.dependent:
            raise ValueError("dependency_carry_speed needs dependency_duration")
        if self.father_provisioning not in (None, "father", "any_male"):
            raise ValueError('predator_father_provisioning must be None, "father" or "any_male"')
        if self.father_provisioning is not None and not (self.sexes and satiation is not None):
            raise ValueError("predator_father_provisioning needs predator_sexes and energy_predator_satiation")
        if self.father_range is not None and (
            not plain(self.father_range, 0) or self.father_range == 0 or self.father_provisioning is None
        ):
            raise ValueError("predator_father_provisioning_range must be None or positive, with predator_father_provisioning on")
        if not isinstance(self.father_carry, bool):
            raise ValueError("predator_father_provisioning_carry must be a boolean")
        for key, value in (
            ("predator_father_provisioning_steer", self.father_steer),
            ("predator_father_provisioning_void", self.father_void),
            ("predator_mate_sense", self.mate_sense),
            ("reproduction_predator_father_reward", self.father_reward),
        ):
            if not isinstance(value, bool):
                raise ValueError(f"{key} must be a boolean")
        if not plain(self.yearly_reward, 0):
            raise ValueError("reproduction_predator_yearly_reward must be finite and nonnegative")
        if self.yearly_reward and not self.dependent:
            raise ValueError("reproduction_predator_yearly_reward needs dependency_duration")
        if not isinstance(self.grandparent_reward, bool):
            raise ValueError("reproduction_predator_independence_reward_grandparent must be a boolean")
        if not plain(self.handover_reward, 0):
            raise ValueError("predator_father_handover_reward must be finite and nonnegative")
        if self.handover_reward and not self.father_carry:
            raise ValueError("predator_father_handover_reward needs predator_father_provisioning_carry")
        if self.father_void and self.father_provisioning is None:
            raise ValueError("predator_father_provisioning_void needs predator_father_provisioning")
        if (self.mate_sense or self.father_reward) and not self.sexes:
            raise ValueError("predator_mate_sense and reproduction_predator_father_reward need predator_sexes")
        if self.father_carry and (self.father_provisioning != "father" or self.father_range is None):
            raise ValueError(
                'predator_father_provisioning_carry needs predator_father_provisioning "father" and a range'
            )
        if self.father_keep is not None and (
            not plain(self.father_keep, 0)
            or not 0 < self.father_keep <= self.max_energy["predator"]
            or self.father_provisioning is None
        ):
            raise ValueError(
                "predator_father_provisioning_keep must be None or in (0, energy_predator_max], "
                "with predator_father_provisioning on"
            )
        for key in ("founders_predator_families", "founders_predator_family_children"):
            if not plain(c[key], 0, integer=True):
                raise ValueError(f"{key} must be a nonnegative integer")
        for key in ("founders_predator_parent_age", "founders_predator_child_age"):
            ages = c[key]
            if not (
                isinstance(ages, (list, tuple))
                and len(ages) == 2
                and all(plain(age, 0, integer=True) for age in ages)
                and ages[0] <= ages[1]
            ):
                raise ValueError(f"{key} must be [youngest, oldest] in whole physics steps")
        if self.families and self.count["predator"] != self.families * (1 + self.family_children):
            raise ValueError("predator_count must equal founders_predator_families * (1 + founders_predator_family_children)")
        for species in SPECIES:
            self._validate_aging(species)

    def _validate_aging(self, species):
        a = self.aging[species]

        def number(key, lowest, integer=False, optional=False):
            value = a[key]
            if value is None and optional:
                return
            kinds = int if integer else (int, float)
            if isinstance(value, bool) or not isinstance(value, kinds) or not (math.isfinite(value) and value >= lowest):
                raise ValueError(f"aging_{species}_{key} must be {'an integer' if integer else 'a number'} >= {lowest}")

        number("initial_age_max", 0, integer=True)
        number("initial_age_min", 0, integer=True)
        if a["initial_age_min"] > a["initial_age_max"]:
            raise ValueError(f"aging_{species}_initial_age_min must not exceed aging_{species}_initial_age_max")
        number("mortality_base", 0)
        number("mortality_doubling", 0)
        number("maturity_age", 0)
        number("fertility_decline_start", 0, optional=True)
        number("fertility_end", 0, optional=True)
        number("fertility_retry_delay", 1, integer=True)
        number("speed_decline_start", 0, optional=True)
        number("speed_decline_end", 0, optional=True)
        number("speed_old_fraction", 0)
        if a["mortality_base"] > 1:
            raise ValueError(f"aging_{species}_mortality_base must not exceed 1")
        if a["mortality_doubling"] == 0:
            raise ValueError(f"aging_{species}_mortality_doubling must be positive")
        if a["fertility_end"] is None:
            if a["fertility_decline_start"] is not None:
                raise ValueError(f"aging_{species}_fertility_decline_start needs aging_{species}_fertility_end")
        else:
            start = a["fertility_end"] if a["fertility_decline_start"] is None else a["fertility_decline_start"]
            if not a["maturity_age"] <= start <= a["fertility_end"]:
                raise ValueError(f"aging_{species}: maturity_age <= fertility_decline_start <= fertility_end must hold")
        if (a["speed_decline_start"] is None) != (a["speed_decline_end"] is None):
            raise ValueError(f"aging_{species}: set both speed_decline_start and speed_decline_end, or neither")
        if a["speed_decline_start"] is not None and not a["speed_decline_start"] < a["speed_decline_end"]:
            raise ValueError(f"aging_{species}_speed_decline_start must be below aging_{species}_speed_decline_end")
        if not 0 < a["speed_old_fraction"] <= 1:
            raise ValueError(f"aging_{species}_speed_old_fraction must be in (0, 1]")

    # --- Episode ---------------------------------------------------------

    def reset(self, *, seed=None, options=None):
        self.birth_rng = random.Random(None if seed is None else seed + 1)
        # Its own stream, so the other three are those of the base environment.
        self.aging_rng = random.Random(None if seed is None else seed + 2)
        # Its own stream too: the sexes of children.
        self.sex_rng = random.Random(None if seed is None else seed + 3)
        # Its own stream too: the kinds of males (predator_male_kinds).
        self.kind_rng = random.Random(None if seed is None else seed + 4)
        # And one for the kinds of females (predator_female_kinds).
        self.female_kind_rng = random.Random(None if seed is None else seed + 5)
        self.conception_log, self.male_log, self.female_log, self.stay_log = [], {}, {}, {}
        self.stay_cost_log, self.staying_now = {}, set()
        self.death_log, self.birth_log, self.meal_log, self.transfer_log = [], [], [], []
        self.dependent_log, self.kin_log, self.carry_exposure, self.subsidy_paid = [], [], {}, 0.0
        self.foster_log, self.elder_log = [], []
        self.exposure = {species: dict.fromkeys(STAGES, 0) for species in SPECIES}
        self.age_exposure = {species: {} for species in SPECIES}
        self.grass.reset(seed)
        spawn = random.Random(seed)
        self.prey = []
        for i in range(self.count["prey"]):
            position = Vector(spawn.randint(20, self.width - 20), spawn.randint(20, self.height - 20))
            if not self.fix["no_spare_spawn_draw"]:
                spawn.randint(150, 250)  # Aquarium's unused replication age
            self.prey.append(self._animal("prey", i, position))
        self.predators = []
        for i in range(self.count["predator"]):
            position = Vector(spawn.randint(0, self.width), spawn.randint(0, self.height))
            self.predators.append(self._animal("predator", i, position))
        self.entities = self.prey + self.predators
        if self.sexes:
            for index, animal in enumerate(self.predators):
                animal.sex = "male" if index % 2 else "female"
        if self.male_kinds and self.stay_range is not None:
            males = [animal for animal in self.predators if animal.sex == "male"]
            kinds = [STAY_KINDS[index % len(STAY_KINDS)] for index in range(len(males))]
            self.kind_rng.shuffle(kinds)
            for animal, kind in zip(males, kinds):
                animal.kind = kind
        elif self.male_kinds:
            males = [animal for animal in self.predators if animal.sex == "male"]
            providers = set(self.kind_rng.sample(range(len(males)), len(males) // 2))
            for index, animal in enumerate(males):
                animal.kind = "provider" if index in providers else "keeper"
        if self.female_kinds:
            females = [animal for animal in self.predators if animal.sex == "female"]
            returners = set(self.female_kind_rng.sample(range(len(females)), len(females) // 2))
            for index, animal in enumerate(females):
                animal.kind = "returner" if index in returners else "non_returner"
        if self.families:
            self._found_families()
        for animal in ([] if self.families else self.predators) + self.prey:
            oldest = self.aging[animal.species]["initial_age_max"]
            if oldest:
                animal.age = self.aging_rng.randint(self.aging[animal.species]["initial_age_min"], oldest)
                self._set_speed(animal)
        self.time_step = 0
        self.next_id = dict(self.count)
        self.births = {species: 0 for species in SPECIES}
        self.active = [a.id for a in self.predators + self.prey]
        self.agents = list(self.active)
        obs = self._observations()
        return obs, {agent: {} for agent in self.active}

    def _found_families(self):
        """The founding predators as families: per family the first is the
        parent, the others its children, beside it (as newborns are), with
        ages from the aging stream."""
        size = 1 + self.family_children
        for index, animal in enumerate(self.predators):
            parent = self.predators[index - index % size]
            youngest, oldest = self.family_ages[0 if animal is parent else 1]
            animal.age = self.aging_rng.randint(youngest, oldest)
            if animal is not parent:
                animal.ancestors = frozenset({parent.id})
                angle = self.aging_rng.uniform(0, 2 * math.pi)
                distance = 2 * parent.radius
                animal.position = Vector(
                    (parent.position.x + distance * math.cos(angle)) % self.width,
                    (parent.position.y + distance * math.sin(angle)) % self.height,
                )
            self._set_speed(animal)

    def _animal(self, species, number, position):
        # Initial velocity as in Aquarium: predators (0, -1), prey (-1, 0).
        velocity = Vector(0, -1) if species == "predator" else Vector(-1, 0)
        return Animal(
            f"{species}_{number}",
            species,
            position,
            velocity,
            self.initial_energy[species],
            self.settings[species],
        )

    def step(self, action_dict):
        """One decision: each agent's action for up to action_repeat physics
        steps, ending early after a birth or at the end of the episode.
        Actions for agents that no longer act are ignored."""
        missing = [agent for agent in self.active if agent not in action_dict]
        if missing:
            raise ValueError(f"no action for acting agents {missing}")
        obs, rewards, terminateds, truncateds, infos = {}, {}, {}, {}, {}
        actions = {agent: action_dict[agent] for agent in self.active}
        totals = {"grass_eaten": {}, "births": {}}
        zeros = np.zeros(self.obs_size, dtype=np.float32)
        for _ in range(self.action_repeat):
            step_agents, step_rewards, step_terms, step_truncs, step_infos, born = self._physics_step(actions)
            for agent in step_agents:
                obs[agent] = zeros  # replaced below for every living animal
            for agent, reward in step_rewards.items():
                rewards[agent] = rewards.get(agent, 0.0) + reward
            terminateds.update(step_terms)
            truncateds.update(step_truncs)
            for agent, info in step_infos.items():
                infos.setdefault(agent, {}).update(info)
                for key, total in totals.items():
                    if key in info:
                        total[agent] = total.get(agent, 0) + info[key]
            if step_terms["__all__"] or step_truncs["__all__"]:
                break
            if born:
                # So RLlib registers each newborn while its parent is alive.
                break
            actions = {agent: action for agent, action in actions.items() if not (step_terms.get(agent) or step_truncs.get(agent))}
            if not actions:
                break
        obs.update(self._observations())
        for key, total in totals.items():
            for agent, count in total.items():
                infos[agent][key] = count
        self.agents = [agent for agent in terminateds if agent != "__all__"]
        return obs, rewards, terminateds, truncateds, infos

    # --- One physics step ------------------------------------------------

    def _physics_step(self, actions):
        """Move every animal once, then grass, energy and births (SPEC.md,
        section 3). Returns (agents in this step, rewards, terminateds,
        truncateds, infos, whether anyone was born)."""
        agents = list(self.active)
        catches = []  # (catching predator, prey energy at the catch)
        self.staying_now = set()
        if self.fix["simultaneous_movement"]:
            # Every contact from the positions at the start of the step,
            # then every move.
            moves = [(animal, *self._contacts(animal)) for animal in self.entities]
            for animal, catcher, aways in moves:
                self._move(animal, actions[animal.id], catcher, aways, catches)
        else:
            for animal in list(self.entities):
                self._move(animal, actions[animal.id], *self._contacts(animal), catches)

        living = {a.id for a in self.predators} | {a.id for a in self.prey}
        terminateds = {agent: agent not in living for agent in agents}
        truncateds = {agent: False for agent in agents}
        if self.fix["episode_length"]:
            # Exactly max_time_steps physics steps.
            out_of_time = self.time_step + 1 >= self.max_time_steps
        else:
            out_of_time = self.time_step > self.max_time_steps
        if out_of_time or not self.prey or not self.predators:
            truncateds = {agent: True for agent in agents}
        self.time_step += 1
        self.active = [agent for agent in agents if not (terminateds[agent] or truncateds[agent])]

        eaten = self.grass.advance(self.prey)
        rewards = {agent: 0.0 for agent in agents}
        infos = {
            agent: {
                "grass_eaten": eaten.get(agent, 0),
                "grass_eaten_total": self.grass.total_consumed,
            }
            for agent in agents
        }

        self.handover_rewards = {}
        self._energy(catches, eaten, terminateds, truncateds, infos)
        for father, reward in self.handover_rewards.items():
            # A father with a load acted in this step, so he is among its agents.
            rewards[father] += reward
        self._age(terminateds, truncateds, infos)

        born = []
        if self.active:
            if self.dependent:
                born = self._independence(rewards)
                self._record_kin()
            born += self._reproduce(rewards, terminateds, truncateds, infos)
        if self.carry_speed != 1.0:
            # Children came or went in this step (births, coming of age,
            # deaths, fostering): the next move uses the new top speed.
            for predator in self.predators:
                self._set_speed(predator)
        for child, parent in born:
            # A son who came of age in this step can already be the father
            # of a conception in it; he has not acted yet, so he starts
            # with reward 0 (the father's birth reward is not paid then).
            rewards[child] = 0.0
            terminateds[child] = False
            truncateds[child] = False
            infos[child] = {"born": True, "parent": parent, "energy": self.initial_energy[child.split("_")[0]]}
            agents.append(child)

        terminateds["__all__"] = all(terminateds.values())
        truncateds["__all__"] = all(truncateds.values())
        if not self.prey:
            # Nothing is left to catch: the episode ended, not interrupted.
            terminateds = {agent: True for agent in terminateds}
            truncateds = {agent: False for agent in truncateds}
        elif not self.active and not (terminateds["__all__"] or truncateds["__all__"]):
            # A mixed ending (a starved predator terminated, surviving prey
            # truncated) sets neither flag, but no agent is left.
            truncateds["__all__"] = True
        return agents, rewards, terminateds, truncateds, infos, bool(born)

    def _desired_velocity(self, action, animal):
        if not isinstance(action, (int, np.integer)) or isinstance(action, bool) or not 0 <= action < DIRECTIONS * len(SPEEDS):
            raise ValueError("action must be an integer in the action space")
        velocity = direction_vector(int(action) % DIRECTIONS, DIRECTIONS)
        velocity.normalize()
        velocity.mult(animal.max_speed)
        velocity.mult(SPEEDS[int(action) // DIRECTIONS])
        return velocity

    def _first_contact(self, animal, others):
        """The first of others closer than the sum of radii, or None."""
        for other in others:
            if self.torus.distance(animal.position, other.position) < animal.radius + other.radius and other is not animal:
                return other
        return None

    def _contacts(self, animal):
        """(catching predator or None, unit vectors pointing away from the
        animals of its own species it bumps into), from the current
        positions."""
        catcher = None
        if animal.species == "prey":
            hunters = self.predators
            if self.satiation is not None:
                hunters = [predator for predator in hunters if predator.energy < self.satiation or self._provider(predator)]
            catcher = self._first_contact(animal, hunters)
        own = self.prey if animal.species == "prey" else self.predators
        if self.fix["all_contacts"]:
            others = [
                other
                for other in own
                if other is not animal and self.torus.distance(animal.position, other.position) < animal.radius + other.radius
            ]
        else:
            other = self._first_contact(animal, own)
            others = [] if other is None else [other]
        aways = []
        for other in others:
            away = self.torus.away_vector(animal.position, other.position)
            away.negate()
            away.normalize()
            aways.append(away)
        return catcher, aways

    def _steer(self, animal, desired):
        """Acceleration towards the desired velocity: the steering force,
        limited, over the mass, rescaled to the effective maximum
        acceleration (at most the remaining velocity error)."""
        error = desired.copy()
        error.sub(animal.velocity)
        max_acceleration = min(animal.max_acceleration, error.mag())
        animal.acceleration.mult(0)
        error.limit(animal.max_steer_force)
        error.div(animal.mass)
        animal.acceleration.add(error)
        animal.acceleration.normalize()
        animal.acceleration.mult(max_acceleration)

    def _finish_move(self, animal):
        animal.velocity.limit(animal.max_speed)
        animal.position.add(animal.velocity)
        if self.fix["wrap_borders"]:
            animal.position.x %= self.width
            animal.position.y %= self.height
        else:
            # Borders: set to the opposite edge, not wrapped (SPEC.md, 3.2).
            if animal.position.x > self.width:
                animal.position.x = 0
            elif animal.position.x < 0:
                animal.position.x = self.width
            if animal.position.y > self.height:
                animal.position.y = 0
            elif animal.position.y < 0:
                animal.position.y = self.height
        if not (self.fix["keep_heading_when_stopped"] and animal.velocity.mag() < STOPPED_SPEED):
            animal.orientation = round(heading_degrees(animal.velocity), 1)

    def _move(self, animal, action, catcher, aways, catches):
        """One animal's update (SPEC.md, 3.2 and 3.3), given its contacts."""
        desired = self._desired_velocity(action, animal)
        home = None
        staying = False
        if animal.load > 0 and self.father_steer:
            # A father with a load heads for the mother, whatever his action.
            home = self._youngest_child_carrier(animal)
        if self.stay_range is not None and animal.sex == "male":
            carrier = self._youngest_child_carrier(animal)
            if carrier is not None:
                record = self.stay_log.setdefault(animal.id, [0, 0])
                record[0] += 1
                if self.torus.distance(animal.position, carrier.position) > self.stay_range:
                    record[1] += 1
                    if animal.kind.startswith("staying"):
                        # A staying male too far from her heads for her; a
                        # staying step only without a load (a loaded
                        # provider heads for her by section 13's rule).
                        home = carrier
                        staying = animal.load == 0
        if home is not None:
            desired = Vector(*self.torus.offset(animal.position, home.position))
            desired.normalize()
            desired.mult(animal.max_speed * (self.stay_speed if staying else 1.0))
            if staying:
                self.staying_now.add(animal.id)
        if catcher is not None:
            animal.alive = False
            catches.append((catcher, animal.energy))
            self.death_log.append((animal.id, "prey", animal.age + 1, "caught", self.time_step))
            if self.fix["caught_prey_does_not_move"]:
                self.entities.remove(animal)
                self.prey.remove(animal)
                return
        self._steer(animal, desired)
        if animal.species == "prey" and not self.fix["same_collisions_for_both"]:
            if aways:
                # A bump replaces the acceleration: a unit push away.
                for away in aways:
                    animal.velocity.add(away)
            else:
                animal.velocity.add(animal.acceleration)
        else:
            # A bump adds to the acceleration: a push of top speed / 8.
            for away in aways:
                away.mult(animal.max_speed / 8)
                animal.acceleration.add(away)
            animal.velocity.add(animal.acceleration)
        self._finish_move(animal)
        if catcher is not None:
            self.entities.remove(animal)
            self.prey.remove(animal)

    def _gain(self, animal, amount):
        animal.energy = min(self.max_energy[animal.species], animal.energy + amount)

    def _energy(self, catches, eaten, terminateds, truncateds, infos):
        """Food, metabolic costs and starvation (SPEC.md, section 5)."""
        for predator, prey_energy in catches:
            if predator.alive:
                before = predator.energy
                gain = self.catch_efficiency * prey_energy
                kind = self._provider(predator)
                if kind:
                    keep = self.provisioning_keep if kind == "elder" else self.father_keep
                    if keep is None:
                        keep = self.satiation
                    own = min(gain, max(0.0, keep - predator.energy))
                    self._gain(predator, own)
                    if gain > own and kind == "father" and self.father_carry:
                        predator.load = min(self.max_energy["predator"], predator.load + gain - own)
                    elif gain > own:
                        (self._provide if kind == "elder" else self._father_provide)(predator, gain - own)
                else:
                    self._gain(predator, gain)
                self.meal_log.append(
                    (predator.id, predator.age + 1, self._stage(predator, 1), predator.energy - before, self.time_step - 1)
                )
        for prey in self.prey:
            count = eaten.get(prey.id, 0)
            if count:
                self._gain(prey, count * self.grass_gain)
        if self.father_carry:
            self._deliver()
        living = self.predators + self.prey
        for animal in living:
            movement = self.speed_cost[animal.species] * animal.velocity.mag()
            if animal.id in self.staying_now:
                record = self.stay_cost_log.setdefault(animal.id, [0, 0.0])
                record[0] += 1
                if self.stay_free:
                    movement = 0.0
                record[1] += movement
            animal.energy = animal.energy - (self.resting_cost[animal.species] + movement)
        if self.dependent:
            self._feed_dependents()
        starved = [animal for animal in living if animal.energy <= 0]
        self._die(starved, "starved", terminateds, truncateds, infos, age_offset=1)
        for animal in self.predators + self.prey:
            infos.setdefault(animal.id, {})["energy"] = animal.energy

    def _die(self, dead, cause, terminateds, truncateds, infos, age_offset=0):
        """Remove the dead; the episode ends for everyone when a species is
        gone. cause: "starved" or "died_of_age" (also the info key).
        age_offset: 1 when this step is not yet counted in the ages."""
        for animal in dead:
            animal.alive = False  # all first: the dead foster nobody
        for animal in dead:
            (self.predators if animal.species == "predator" else self.prey).remove(animal)
            self.entities.remove(animal)
            if animal.id in self.active:
                self.active.remove(animal.id)
            terminateds[animal.id] = True
            truncateds[animal.id] = False
            infos.setdefault(animal.id, {})[cause] = True
            # time_step was already advanced in this physics step.
            self.death_log.append((animal.id, animal.species, animal.age + age_offset, cause, self.time_step - 1))
            for child in animal.dependents:
                if not self._foster(animal, child, "orphan", age_offset):
                    self.dependent_log.append((animal.id, child[2], self.time_step - 1, "orphaned", None))
            animal.dependents = []
        if dead and (not self.prey or not self.predators):
            for agent in self.active:
                truncateds[agent] = True
            self.active.clear()

    # --- Aging -----------------------------------------------------------

    def _provider(self, predator):
        """How the predator provisions others, or None: "elder" when that
        rule is on and it is post-fertile (in the physics step now being
        played), "father" when the males' rule is on and applies to it."""
        if self.provisioning is not None and self._stage(predator, 1) == "post_fertile":
            return "elder"
        if self.father_provisioning is not None and predator.sex == "male":
            if self.male_kinds and predator.kind not in GIVING_KINDS:
                return None
            if self.father_provisioning == "father":
                if self._youngest_child_carrier(predator) is not None:
                    return "father"
            elif any(other.dependents for other in self.predators if other is not predator and other.alive):
                return "father"
        return None

    def _youngest_child_carrier(self, father):
        """The living predator that carries the father's youngest dependent
        child (the latest born of equals), or None."""
        best = None
        for carrier in self.predators:
            if not carrier.alive:
                continue
            for child in carrier.dependents:
                if len(child) > 4 and child[4] == father.id:
                    key = (child[0], -child[2])
                    if best is None or key < best[0]:
                        best = (key, carrier)
        return None if best is None else best[1]

    def _father_provide(self, giver, amount):
        """Pass energy to one predator that carries a child (see
        predator_father_provisioning). What it cannot hold is lost; all is
        lost when there is none within the range."""
        if self.father_provisioning == "father":
            recipient = self._youngest_child_carrier(giver)
            if recipient is not None and self.father_range is not None:
                if self.torus.distance(giver.position, recipient.position) > self.father_range:
                    recipient = None
        else:
            recipient = None
            nearest = None
            for other in self.predators:
                if other is giver or not other.alive or not other.dependents:
                    continue
                distance = self.torus.distance(giver.position, other.position)
                if self.father_range is not None and distance > self.father_range:
                    continue
                if nearest is None or distance < nearest:
                    nearest, recipient = distance, other
        received = 0.0
        if recipient is not None and not self.father_void:
            before = recipient.energy
            self._gain(recipient, amount)
            received = recipient.energy - before
            if received > 0:
                recipient.last_giver = giver.id
        self.transfer_log.append((giver.id, None if recipient is None else recipient.id, amount, received, self.time_step - 1))

    def _deliver(self):
        """Fathers with a load hand it over once within the range of the
        carrier of their youngest dependent child; without such a carrier
        the load is lost (logged as a transfer without recipient)."""
        for father in self.predators:
            if father.load <= 0 or not father.alive:
                continue
            recipient = self._youngest_child_carrier(father)
            if recipient is not None and self.torus.distance(father.position, recipient.position) > self.father_range:
                continue  # still on his way
            received = 0.0
            if recipient is not None and not self.father_void:
                before = recipient.energy
                self._gain(recipient, father.load)
                received = recipient.energy - before
                if received > 0:
                    recipient.last_giver = father.id
                    if self.handover_reward:
                        self.handover_rewards[father.id] = (
                            self.handover_rewards.get(father.id, 0.0) + self.handover_reward * received
                        )
            self.transfer_log.append(
                (father.id, None if recipient is None else recipient.id, father.load, received, self.time_step - 1)
            )
            father.load = 0.0

    def _provide(self, giver, amount):
        """Pass energy to the eligible living predators, nearest first:
        what one cannot hold (energy is capped) goes to the next. What
        nobody can hold is lost."""
        eligible = []
        for other in self.predators:
            if other is giver or not other.alive or self._stage(other, 1) == "post_fertile":
                continue
            if self.provisioning == "descendant" and giver.id not in other.ancestors:
                continue
            distance = self.torus.distance(giver.position, other.position)
            if self.provisioning_range is not None and distance > self.provisioning_range:
                continue
            eligible.append((distance, other))
        eligible.sort(key=lambda entry: entry[0])  # stable: list order breaks ties
        left = amount
        for _, other in eligible:
            if left <= 0:
                break
            if self.provisioning_void:
                break  # the control: nobody receives
            before = other.energy
            self._gain(other, left)
            left -= other.energy - before
        nearest = eligible[0][1].id if eligible else None
        self.transfer_log.append((giver.id, nearest, amount, amount - max(left, 0.0), self.time_step - 1))

    def _feed_dependents(self):
        """Each child costs its parent energy. While the parent is below
        the floor its youngest child goes unfed, and dies once it has gone
        unfed for hunger_limit physics steps in all."""
        d = self.dependency
        # Children fostered in this step join their carer after everyone
        # has paid: no carer pays for a child in the step it arrives,
        # whatever the order of the predators.
        arrivals = []
        for parent in self.predators:
            if not parent.dependents:
                continue
            if d["subsidy"]:
                before = parent.energy
                self._gain(parent, d["subsidy"])
                self.subsidy_paid += parent.energy - before
            fed = len(parent.dependents)
            if parent.energy < d["floor"]:
                fed -= 1
                youngest = parent.dependents[-1]
                if self._foster(parent, youngest, "short", 1, arrivals):
                    parent.dependents.pop()
                else:
                    youngest[1] += 1
                    if youngest[1] >= d["hunger_limit"]:
                        parent.dependents.pop()
                        self.dependent_log.append((parent.id, youngest[2], self.time_step - 1, "hungry", None))
            parent.energy -= fed * d["cost"]
        for carer, child in arrivals:
            self._join(carer, child)

    def _join(self, carer, child):
        """Add a fostered child: oldest first, after those of its age."""
        place = sum(1 for other in carer.dependents if other[0] >= child[0])
        carer.dependents.insert(place, child)

    def _foster(self, parent, child, reason, age_offset, arrivals=None):
        """Move the child from parent to the nearest eligible carer (see
        dependency_fostering); False if there is none. The child keeps its
        age, unfed steps and own ancestors. With arrivals (a list), the
        child is added to it instead of to the carer, and those already in
        it count towards a carer's room."""
        d = self.dependency
        if d["fostering"] is None:
            return False
        ancestors = child[3] if child[3] is not None else parent.ancestors | {parent.id}
        best = None
        for other in self.predators:
            if (
                other is parent
                or not other.alive
                or self._stage(other, age_offset) != "post_fertile"
                or other.energy < d["floor"]
                or (
                    d["max"] is not None
                    and len(other.dependents) + sum(1 for carer, _ in arrivals or () if carer is other) >= d["max"]
                )
                or (d["fostering"] == "ancestor" and other.id not in ancestors)
            ):
                continue
            distance = self.torus.distance(parent.position, other.position)
            if d["fostering_range"] is not None and distance > d["fostering_range"]:
                continue
            if best is None or distance < best[0]:
                best = (distance, other)
        if best is None:
            return False
        child[3] = ancestors
        if arrivals is None:
            self._join(best[1], child)
        else:
            arrivals.append((best[1], child))
        self.foster_log.append((child[2], parent.id, best[1].id, reason, self.time_step - 1))
        return True

    def _independence(self, rewards):
        """Children that reach dependency_duration become agents beside
        their parent, with the initial energy (paid at their birth); their
        parent and grandparent are rewarded (independence_reward).
        Returns [(child, parent)]."""
        born = []
        active = set(self.active)
        for parent in list(self.predators):
            if parent.id not in active:
                continue
            duration = self.dependency["duration"]
            ready = [c for c in parent.dependents if c[0] >= duration]
            parent.dependents = [c for c in parent.dependents if c[0] < duration]
            if self.yearly_reward:
                for record in parent.dependents:
                    if record[0] > 0 and record[0] % YEAR == 0:
                        rewards[parent.id] = rewards.get(parent.id, 0.0) + self.yearly_reward
                        if self.father_reward and len(record) > 4 and record[4] in active:
                            rewards[record[4]] = rewards.get(record[4], 0.0) + self.yearly_reward
            for record in ready:
                age, born_at, ancestors = record[0], record[2], record[3]
                child = self._place_child(parent)
                if ancestors is not None:
                    child.ancestors = ancestors
                if self.sexes:
                    child.sex = record[5]
                if self.male_kinds or self.female_kinds:
                    child.kind = record[6]
                child.age = age
                self._set_speed(child)
                born.append((child.id, parent.id))
                self.dependent_log.append((parent.id, born_at, self.time_step - 1, "independent", child.id))
                if self.independence_reward:
                    # IDs rise with time of birth: the latest two ancestors
                    # are the parent and the grandparent.
                    line = sorted(child.ancestors, key=_number, reverse=True)[: 2 if self.grandparent_reward else 1]
                    for generation, ancestor in enumerate(line):
                        if ancestor in active:
                            rewards[ancestor] = rewards.get(ancestor, 0.0) + self.independence_reward / 2**generation
                    if self.father_reward and record[4] in active:
                        rewards[record[4]] = rewards.get(record[4], 0.0) + self.independence_reward
        return born

    def _place_child(self, parent):
        """A new agent of the parent's species beside it."""
        species = parent.species
        distance = 2 * parent.radius
        angle = self.birth_rng.uniform(0, 2 * math.pi)
        position = Vector(
            (parent.position.x + distance * math.cos(angle)) % self.width,
            (parent.position.y + distance * math.sin(angle)) % self.height,
        )
        child = self._animal(species, self.next_id[species], position)
        child.ancestors = parent.ancestors | {parent.id}
        self.next_id[species] += 1
        (self.predators if species == "predator" else self.prey).append(child)
        self.entities.append(child)
        self.active.append(child.id)
        return child

    def _record_kin(self):
        """kin_log's records, every KIN_SAMPLE physics steps."""
        if self.time_step % KIN_SAMPLE:
            return
        maturity = self.aging["predator"]["maturity_age"]
        free = [p for p in self.predators if not p.dependents and p.age >= maturity]
        by_id = {p.id: p for p in self.predators}

        def nearest(parent, others):
            distances = [self.torus.distance(parent.position, o.position) for o in others if o is not parent]
            return min(distances) if distances else None

        for elder in self.predators:
            if self._stage(elder) == "post_fertile":
                target = self._kin_target(elder)
                distance = None if target is None else self.torus.distance(elder.position, target.position)
                self.elder_log.append((self.time_step, elder.id, distance))
        for parent in self.predators:
            if not parent.dependents:
                continue
            # IDs rise with time of birth: the parent is the latest ancestor.
            mother = max(parent.ancestors, key=_number) if parent.ancestors else None
            own = [by_id[mother]] if mother in by_id else []
            family = parent.ancestors | {parent.id}
            kin = [o for o in free if (o.ancestors | {o.id}) & family]
            self.kin_log.append((self.time_step, parent.id, nearest(parent, own), nearest(parent, kin), nearest(parent, free)))

    def _kin_target(self, predator):
        """The predator's kin target (see predator_kin_sense), or None."""
        old = self._stage(predator) == "post_fertile"
        best = None
        for other in self.predators:
            if other is predator or not other.alive:
                continue
            other_old = self._stage(other) == "post_fertile"
            if old:
                if other_old or predator.id not in other.ancestors:
                    continue
            elif not other_old or other.id not in predator.ancestors:
                continue
            distance = self.torus.distance(predator.position, other.position)
            if best is None or distance < best[0]:
                best = (distance, other)
        return None if best is None else best[1]

    def _mate_target(self, predator):
        """The predator's mate target (see predator_mate_sense), or None."""
        if predator.sex == "male":
            carrier = self._youngest_child_carrier(predator)
            if carrier is not None:
                return carrier
        if predator.dependents:
            youngest = min(predator.dependents, key=lambda child: (child[0], -child[2]))
            if len(youngest) > 4:
                for other in self.predators:
                    if other.id == youngest[4] and other.alive and other is not predator:
                        return other
        return None

    def _set_speed(self, animal):
        """Top speed at the animal's age."""
        a = self.aging[animal.species]
        start, end = a["speed_decline_start"], a["speed_decline_end"]
        if start is None and self.carry_speed == 1.0:
            return
        progress = 0.0 if start is None else min(1.0, max(0.0, (animal.age - start) / (end - start)))
        carry = self.carry_speed if animal.dependents else 1.0
        animal.max_speed = self.top_speed[animal.species] * (1.0 - progress * (1.0 - a["speed_old_fraction"])) * carry

    def _fertility(self, animal, age_offset=0):
        """The chance that a birth attempt succeeds at the animal's age."""
        a = self.aging[animal.species]
        age = animal.age + age_offset
        if age < a["maturity_age"]:
            return 0.0
        end = a["fertility_end"]
        if end is None:
            return 1.0
        if age >= end:
            return 0.0
        start = a["fertility_decline_start"]
        if start is None or age <= start:
            return 1.0
        return (end - age) / (end - start)

    def _stage(self, animal, age_offset=0):
        """The life stage by age: one of STAGES."""
        a = self.aging[animal.species]
        fertility = self._fertility(animal, age_offset)
        if fertility >= 1.0:
            return "fertile"
        if fertility > 0.0:
            return "declining"
        return "immature" if animal.age + age_offset < a["maturity_age"] else "post_fertile"

    def _age(self, terminateds, truncateds, infos):
        """Everyone alive grows one physics step older and slower, and may
        die of old age. Nobody dies once the episode is over (no agent is
        acting any more): its ending stays as it was decided."""
        died = []
        acting = set(self.active)
        for animal in self.predators + self.prey:
            animal.age += 1
            self._set_speed(animal)
            self.exposure[animal.species][self._stage(animal)] += 1
            bands = self.age_exposure[animal.species]
            band = animal.age // AGE_BAND
            bands[band] = bands.get(band, 0) + 1
            for child in animal.dependents:
                child[0] += 1
            if self.dependent and animal.species == "predator" and animal.age >= self.aging["predator"]["maturity_age"]:
                key = f"{self._stage(animal)}|{'with' if animal.dependents else 'without'}"
                record = self.carry_exposure.setdefault(key, [0, 0])
                record[0] += 1
                record[1] += self.satiation is not None and animal.energy >= self.satiation
            a = self.aging[animal.species]
            if a["mortality_base"] > 0 and animal.id in acting:
                # Certain death where the exponential would exceed 1 (or
                # overflow).
                doublings = animal.age / a["mortality_doubling"]
                exponent = math.log2(a["mortality_base"]) + doublings
                if exponent >= 0:
                    chance = 1.0
                elif doublings < 1000:
                    chance = a["mortality_base"] * 2.0**doublings
                else:  # 2.0 ** doublings alone would overflow
                    chance = 2.0**exponent
                if self.aging_rng.random() < chance:
                    died.append(animal)
        self._die(died, "died_of_age", terminateds, truncateds, infos)

    def _can_father(self, animal):
        return animal.sex == "male" and animal.alive and self._fertility(animal) > 0.0

    def _nearest_father(self, mother):
        """The nearest living male that is mature and not post-fertile
        (the first in list order of equals), or None."""
        best = None
        for other in self.predators:
            if not self._can_father(other):
                continue
            distance = self.torus.distance(mother.position, other.position)
            if best is None or distance < best[0]:
                best = (distance, other)
        return None if best is None else best[1]

    def _father(self, mother):
        """The father of a child conceived now, or None: by
        predator_father_choice the male the mother remembers, if he can be
        a father (and is within predator_father_choice_range, and she is a
        returner with predator_female_kinds), and otherwise the nearest
        male that can."""
        return self._named_father(mother) or self._nearest_father(mother)

    def _named_father(self, mother):
        """The male predator_father_choice names as father, or None."""
        if self.father_choice == "last_giver" and not (self.female_kinds and mother.kind != "returner"):
            other = self._remembered(mother)
            if other is not None and self._can_father(other):
                near = self.father_choice_range
                if near is None or self.torus.distance(mother.position, other.position) <= near:
                    return other
        return None

    def _remembered(self, mother):
        """The living male from whom the mother last received food, or None."""
        if mother.last_giver is not None:
            for other in self.predators:
                if other.id == mother.last_giver:
                    return other if other.alive else None
        return None

    def _count_males(self):
        """male_log: the males that could be a father in this physics step."""
        for animal in self.predators:
            if self._can_father(animal):
                record = self.male_log.setdefault(animal.id, [animal.kind, self.time_step - 1, 0])
                record[2] += 1
            elif animal.sex == "female" and animal.alive and self._fertility(animal) > 0.0:
                record = self.female_log.setdefault(animal.id, [animal.kind, self.time_step - 1, 0])
                record[2] += 1

    def _reproduce(self, rewards, terminateds, truncateds, infos):
        """Births at the energy threshold (SPEC.md, section 6). Returns
        [(child, parent)]."""
        # Children still with their parent count as predators for the limits.
        waiting = sum(len(p.dependents) for p in self.predators)
        population = {"predator": len(self.predators) + waiting, "prey": len(self.prey)}
        active = set(self.active)
        born = []
        d = self.dependency
        if self.sexes:
            self._count_males()
        for parent in self.predators + self.prey:
            species = parent.species
            if (
                parent.energy < self.threshold[species]
                or parent.id not in active
                or population[species] >= self.max_population[species]
                or self.next_id[species] + (waiting if species == "predator" else 0) >= self.pool[species]
            ):
                continue
            carries = self.dependent and species == "predator"
            if carries and (
                (d["max"] is not None and len(parent.dependents) >= d["max"])
                or (parent.last_birth is not None and self.time_step - 1 - parent.last_birth < d["spacing"])
            ):
                continue
            fertility = self._fertility(parent)
            if fertility <= 0.0 or parent.retry_at > self.time_step:
                continue
            father = None
            if carries and self.sexes:
                if parent.sex != "female":
                    continue
                father = self._father(parent)
                if father is None:
                    continue
            if fertility < 1.0 and self.aging_rng.random() >= fertility:
                parent.retry_at = self.time_step + self.aging[species]["fertility_retry_delay"]
                continue
            if carries:
                child = [0, 0, self.time_step - 1, None]
                if self.sexes:
                    child += [father.id, "female" if self.sex_rng.random() < 0.5 else "male"]
                    if self.male_kinds or self.female_kinds:
                        kind = None
                        if child[5] == "male" and self.male_kinds and self.stay_range is not None:
                            kind = self.kind_rng.choice(STAY_KINDS)
                        elif child[5] == "male" and self.male_kinds:
                            kind = "provider" if self.kind_rng.random() < 0.5 else "keeper"
                        elif child[5] == "female" and self.female_kinds:
                            kind = "returner" if self.female_kind_rng.random() < 0.5 else "non_returner"
                        child.append(kind)
                    known = self._remembered(parent)
                    remembered = self._named_father(parent) is not None  # the rule named him (he may be the nearest too)
                    nearest = self._nearest_father(parent).id
                    home = self._youngest_child_carrier(father)  # before this child is added
                    earlier = None
                    for other in self.predators:
                        if other.id == parent.last_father and other.alive:
                            earlier = other
                    self.conception_log.append(
                        (
                            parent.id,
                            child[2],
                            father.id,
                            father.kind,
                            remembered,
                            nearest,
                            child[5],
                            parent.kind,
                            known is not None and self._can_father(known),
                            None if known is None else self.torus.distance(parent.position, known.position),
                            None if home is None else home.id,
                            self.torus.distance(parent.position, father.position),
                            parent.last_father,
                            earlier is not None and self._can_father(earlier),
                            parent.last_father is not None
                            and any(len(c) > 4 and c[4] == parent.last_father for c in parent.dependents),
                            earlier is not None and self._youngest_child_carrier(earlier) is parent,
                        )
                    )
                    parent.last_father = father.id
                parent.dependents.append(child)
                waiting += 1
            else:
                born.append((self._place_child(parent).id, parent.id))
            parent.last_birth = self.time_step - 1
            parent.energy -= self.initial_energy[species]
            population[species] += 1
            self.births[species] += 1
            self.birth_log.append((parent.id, species, parent.age, self.time_step - 1))
            rewards[parent.id] = rewards.get(parent.id, 0.0) + self.birth_reward[species]
            if father is not None and self.father_reward and father.id in active:
                rewards[father.id] = rewards.get(father.id, 0.0) + self.birth_reward[species]
            infos.setdefault(parent.id, {})["births"] = 1
            infos[parent.id]["energy"] = parent.energy
        return born

    # --- Observations ----------------------------------------------------

    def _observations(self):
        return {animal.id: self._observe(animal) for animal in self.predators + self.prey}

    def _slots(self, observer, animals, count):
        seen = []
        for animal in animals:
            if animal is observer:
                continue
            if not self.torus.in_view(observer, animal.position, observer.view_distance, observer.fov):
                continue
            dx, dy = self.torus.offset(observer.position, animal.position)
            seen.append((math.hypot(dx, dy), dx, dy, animal))
        seen.sort(key=lambda entry: entry[0])
        values = []
        reach = observer.view_distance
        for distance, dx, dy, animal in seen[:count]:
            values += [
                1.0,
                dx / reach,
                dy / reach,
                distance / reach,
                animal.velocity.x / self.top_speed[animal.species],
                animal.velocity.y / self.top_speed[animal.species],
            ]
        return values + [0.0] * (SLOT_SIZE * count - len(values))

    def _observe(self, animal):
        """SPEC.md, section 7.1."""
        heading = math.radians(animal.orientation)
        values = [
            animal.velocity.x / self.top_speed[animal.species],
            animal.velocity.y / self.top_speed[animal.species],
            math.sin(heading),
            math.cos(heading),
        ]
        values += self._slots(animal, self.predators, self.observe_count["predator"])
        values += self._slots(animal, self.prey, self.observe_count["prey"])
        obs = np.asarray(values, dtype=np.float32)
        # Speeds are capped at the top speed, so only rounding can overshoot.
        if not np.all(np.abs(obs) <= 1.0 + 1e-4):
            raise RuntimeError(f"observation out of [-1, 1]: {obs}")
        obs = np.clip(obs, -1.0, 1.0)
        grass = self.grass.observation(animal, animal.view_distance, animal.fov)
        energy = np.float32(np.clip(animal.energy / self.max_energy[animal.species], 0.0, 1.0))
        obs = np.append(np.concatenate((obs, grass)), energy)
        if self.kin_sense:
            kin = [0.0] * KIN_SIZE
            if animal.species == "predator":
                kin[0] = self._fertility(animal)
                target = self._kin_target(animal)
                if target is not None:
                    dx, dy = self.torus.offset(animal.position, target.position)
                    kin[1:] = [
                        1.0,
                        dx / (self.width / 2),
                        dy / (self.height / 2),
                        math.hypot(dx, dy) / (math.hypot(self.width, self.height) / 2),
                    ]
            obs = np.append(obs, np.clip(np.asarray(kin, dtype=np.float32), -1.0, 1.0)).astype(np.float32)
        if self.mate_sense:
            mate = [0.0] * MATE_SIZE
            if animal.species == "predator":
                mate[0] = 1.0 if animal.sex == "male" else 0.0
                mate[1] = animal.load / self.max_energy["predator"]
                target = self._mate_target(animal)
                if target is not None:
                    dx, dy = self.torus.offset(animal.position, target.position)
                    mate[2:] = [
                        1.0,
                        dx / (self.width / 2),
                        dy / (self.height / 2),
                        math.hypot(dx, dy) / (math.hypot(self.width, self.height) / 2),
                    ]
            obs = np.append(obs, np.clip(np.asarray(mate, dtype=np.float32), -1.0, 1.0)).astype(np.float32)
        return obs


def _number(agent_id):
    return int(agent_id.split("_")[1])


def register() -> None:
    """Register the environment with Ray Tune under ENV_NAME."""
    register_env(ENV_NAME, PredPreyGrassContinuous)
