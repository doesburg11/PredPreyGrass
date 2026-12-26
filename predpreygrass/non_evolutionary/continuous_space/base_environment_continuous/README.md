# Predator-Prey-Grass continuous base environment

<p align="center">
  <img src="../../../../assets/images/gifs/arena_no_walls.gif" alt="Animation of predators (hunters) hunting prey (antelopes) that graze clusters of grass" width="480">
</p>

*About 240 decisions (1,900 physics steps) of `add_walls` without walls,
with the policies trained in run T (speed actions, fixed energy cost), in
the development repository: predators hunt prey, and prey graze clusters of
grass. The two shaded cones are the view of one predator (blue, 150°) and
one prey (grey, 240°); both wrap across the arena's edges.*

A continuous-space Predator-Prey-Grass environment for RLlib: predators
(hunters) and prey (antelopes) move with steering physics on an 800 × 800
torus, prey graze grass clusters that move as they are grazed, both
species pay energy to live and to move, starve at zero energy and give
birth at an energy threshold. Each agent chooses one of 16 directions at
full speed, half speed or standing still, and sees the nearest animals and
grass patch in its view cone. The only reward is +10 per birth, as in
[`base_environment_discrete`](../../discrete_space/base_environment_discrete/).

The environment was developed in the
[PredPreyGrassContinuous](https://github.com/doesburg11/PredPreyGrassContinuous)
repository, first on top of the physics-based
[Aquarium](https://github.com/michaelkoelle/marl-aquarium) package
(unmaintained since 2024) with a stack of patches (its `add_walls`
module), then as this standalone `MultiAgentEnv` without Aquarium or
PettingZoo. It contains the world of that repository's milestone runs
(AW-17 to AW-22): no walls, 75% of the energy cost at full speed from
movement (Taylor, Heglund & Maloiy 1982), prey a little faster than
predators, and grass in 20 small clusters. In that world predators and prey
keep improving against each other for about 2,000 training iterations, a
Red Queen arms race.

By default it reproduces `add_walls` **exactly**, including Aquarium's
quirks, so the results obtained there remain valid here.
[SPEC.md](SPEC.md) records every rule. Section 9 lists the quirks, each
with a `fix_*` setting in `config/config_env.py` that removes it (all off by
default; `environment.FIXES` turns them all on).

## How the environment was built

The [PredPreyGrassContinuous](https://github.com/doesburg11/PredPreyGrassContinuous)
repository added one ingredient per module on top of Aquarium, trained with
RLlib's new API stack (RLModule + Learner):

- `dying_prey`: Aquarium PPO training with permanent prey deaths.
- `add_grass`: stationary grass, food rewards, delayed regrowth, and
  nearest-visible-grass inputs for prey.
- `add_energy`: metabolic energy: decay, food from grass and catches,
  starvation for both species, and an own-energy input.
- `add_reproduction`: births at an energy threshold, populations that change
  during an episode, PredPreyGrass's starting populations, its sparse
  +10-per-birth reward, and grass in clusters that move as prey graze them.
- `add_walls`: walls that block movement and sight (off in the milestone
  world), actions at full speed, half speed or stopped with movement energy
  costs, and observations computed once per decision.
- `add_group_hunting`: `add_walls` (walls off) plus catches as a contest
  between the summed energy of nearby predators and the prey's energy,
  shared among the hunters.
- `base_environment_continuous`: this environment, the milestone world of
  `add_walls` without Aquarium.

### Grass: from static patches to moving clusters

Grass consists of patches that prey eat when they come close. An eaten
patch disappears and regrows after a delay. In `add_grass` and `add_energy`
patches are scattered at random and always regrow in the same spot, so the
food landscape stays fixed for a whole episode. From `add_reproduction` on
(and here) grass grows in **clusters that move**, driven by the prey
themselves through two mechanisms modeled on vegetation ecology:

- **Seed dispersal:** an eaten patch regrows next to a surviving patch of
  its own cluster. Grass spreads where it survives and retreats where it is
  eaten, so a cluster creeps away from heavy grazing.
- **Overgrazing:** a cluster grazed completely bare dies back and, after a
  delay, regrows in a different, unoccupied part of the arena.

Together these create a shifting food landscape: prey must keep finding
food, and predators can learn where prey gather. Each mechanism has its own
switch in [`grass.py`](grass.py), alongside scattered placement and random
regrowth, so static and moving grass can be compared.

### Population dynamics within an episode

<p align="center">
  <img src="../../../../assets/images/readme/add_reproduction_population_single_episode.png" alt="Predator and prey counts at each simulation step: predators range from 2 to 12 on the orange left axis, prey from 1 to 46 on the blue right axis" width="900">
</p>

*Exact counts over 8,002 physics steps in an evaluation of the
`add_reproduction` run `2026-10-07_09-38-10_103867`, checkpoint 990, seed 0.
Orange: predators, left axis. Blue: prey, right axis. The axes use different
scales; line heights and crossings do not represent equal populations.
Counts include the initial state and every subsequent physics step, with no
averaging.*

The populations show irregular predator–prey oscillations resembling a
Lotka–Volterra pattern: prey can grow when food is available and predator
numbers are low, while predator growth follows successful feeding. Near the
end of this episode, prey peak around step 7,000 and predators around step
7,500. Grass availability, energy reserves, starvation and threshold-based
reproduction modify the feedback; this single rollout does not establish a
classical Lotka–Volterra cycle.

Prey turn over much faster than predators. The saved first evaluation
episode for this checkpoint recorded 458 prey births and 449 catches,
compared with 36 predator births and 35 predator starvation deaths. Prey
feed directly on grass; predators receive 50% of a caught prey's energy and
reproduce at an energy threshold of 12, versus 8 for prey. Energy reserves
delay predator starvation after prey decline. Predator counts therefore
change less often, even while individual predators are replaced. They still
range from 2 to 12 in the plotted rollout, compared with 1 to 46 prey: a
sixfold predator change, so their smaller absolute swings should not be
mistaken for constant numbers.

### The arms race in `add_walls`

With realistic movement costs, prey a little faster than their predators
and grass spread over many small clusters, predators and prey kept
improving against each other for about 2,000 iterations of training while
staying evenly matched, the "Red Queen" pattern, before the race levelled
off. The result held in five independent `add_walls` runs (its RESULTS,
sections 22 to 25). This is the world this environment reproduces; the
sections below repeat the test here.

<p align="center">
  <img src="../../../../assets/images/readme/add_walls_arms_race.png" alt="Line chart over 3,000 training iterations: predators' catch risk against all prey rises from 2.1 to about 3.5, prey's catch risk against all predators falls from 4.4 to about 2.7, and each checkpoint against its own training partner stays around 3 to 4; after about 2,200 iterations all three level off" width="760">
</p>

*Tournament over runs AW-17 and AW-18: every predator checkpoint plays every
prey checkpoint. Orange: the predators of a checkpoint against all prey
(rising: better hunters). Blue: the prey of a checkpoint against all
predators (falling: better at escaping). Green: each checkpoint against its
own training partner (flat: still evenly matched).*

## Files

- [`environment.py`](environment.py): `PredPreyGrassContinuous`, an RLlib
  `MultiAgentEnv` (animals, physics, energy, reproduction, observations,
  decisions).
- [`grass.py`](grass.py): grass patches, seed dispersal and overgrazing.
- [`geometry.py`](geometry.py): 2D vectors and torus distances, offsets and
  view cones.
- [`config/config_env.py`](config/config_env.py) and
  [`config/config_ppo.py`](config/config_ppo.py): settings for training.
- [`train.py`](train.py): PPO training, one policy per species.
- [`eval.py`](eval.py) with [`config/config_eval.py`](config/config_eval.py):
  play a trained checkpoint (or random actions) in a window, to an mp4, or
  without rendering.
- [`render.py`](render.py): the pygame viewer (hunters and antelopes facing
  their direction of movement, grass, one predator's and one
  prey's view cone, and the populations over the episode). It only reads
  the state, so watching never changes an episode.
- [`tournament.py`](tournament.py): every predator checkpoint of a run
  against every prey checkpoint, to see an arms race.
- [`checkpoints.py`](checkpoints.py): a checkpoint's settings and policies.
- [`analysis/arms_race_three_runs.py`](analysis/arms_race_three_runs.py):
  the arms-race test over BE-01, BE-02 and BE-03 (tables, figure).
- [`analysis/arms_race_quirks_fixed.py`](analysis/arms_race_quirks_fixed.py):
  the same test for BE-04 and BE-05 (every quirk fixed) next to BE-01 to
  BE-03.
- [`analysis/final_check.py`](analysis/final_check.py): final check of a
  trained checkpoint (outcomes, catch risk, populations, speed choices,
  time and catches near grass).
- [`analysis/profile_training.py`](analysis/profile_training.py): where an
  iteration's wall time goes (sampling, learner, environment step).
- [`analysis/minibatch_run.py`](analysis/minibatch_run.py),
  [`analysis/minibatch_queue.sh`](analysis/minibatch_queue.sh) and
  [`analysis/minibatch_check.py`](analysis/minibatch_check.py): the
  minibatch test (RESULTS.md, section 4).
- [`assets/`](assets/): the sprites.
- [`tests/`](tests/): the regression test against `add_walls` and unit
  tests.

## Usage

From the repository root:

```bash
python predpreygrass/non_evolutionary/continuous_space/base_environment_continuous/train.py
python predpreygrass/non_evolutionary/continuous_space/base_environment_continuous/eval.py
python predpreygrass/non_evolutionary/continuous_space/base_environment_continuous/tournament.py \
    predpreygrass/non_evolutionary/continuous_space/base_environment_continuous/runs/<run> --every 300
python -m pytest predpreygrass/non_evolutionary/continuous_space/base_environment_continuous/tests
```

Training and evaluation take no command-line arguments: edit the config
files. Runs are saved in the module's `runs/` folder (gitignored;
`RUNS_DIR` in `config/config_ppo.py`), each with a copy of the code and
settings it was started with in `source_code/`. Videos are written with
OpenCV (mp4v); on a machine without a display, set `SDL_VIDEODRIVER=dummy`.

## How the equivalence was checked

- In the development repository, `tests/test_equivalence.py` records
  trajectories of `add_walls`'s environment with random actions (in a
  separate process, since both modules use the same file names), replays
  the same actions here and compares every decision bit for bit:
  observations, rewards, flags, infos and the full state, including the
  random-number generators. 61 episodes, about 12,500 decisions, covering
  births, catches, starvation, grass collapse, extinction, the time limit,
  one physics step per decision, population caps and exhausted ID pools.
- Here, [`tests/test_regression.py`](tests/test_regression.py) checks the
  same trajectories without `add_walls` or Aquarium, against a digest of
  every decision of `add_walls`'s results
  ([`tests/data/reference_digests.json`](tests/data/reference_digests.json),
  a SHA-256 digest per decision written by the development repository's
  `tests/make_fixture.py`).
  It also passes with this repository's NumPy 1.26 and Torch 2.13 (the
  development repository uses NumPy 2.4 and Torch 2.14).
- Run AW-21's trained policies played the same 50 seeded episodes in both
  environments with identical results (55,298 decisions, 21,873 births,
  19,860 catches).

Two deliberate differences, neither affecting the dynamics: with
`reset(seed=None)` each environment has its own spawn stream instead of
Python's process-global one, and the keys of the returned dictionaries come
in a different order.

## Validation runs

BE-01 and BE-02 trained the milestone world from scratch with this
environment (3,000 iterations, 14 simulation workers each, side by side),
as AW-21 and AW-22 did with `add_walls`. They reached the same state: both
species survived in 72 of 100 evaluation episodes (35 and 37 of 50 per
run) against 71 of 100 for AW-21 and AW-22 (33 and 38 of 50), the same catch risk, populations and behaviour
(predators waiting near grass), and the same arms race. Details in
[RESULTS.md](RESULTS.md). Their run folders are in `runs/`;
`config/config_eval.py` plays BE-01's final policies by default.

Training took 8–15% less wall time than with `add_walls` (about 9 hours
instead of 10 for 3,000 iterations): the environment plays episodes about
twice as fast, but the learner takes most of the time.

BE-01 and BE-02 were trained in the development repository under NumPy 2.
RLlib cannot restore such checkpoints under this repository's NumPy 1.26,
so `checkpoints.py` then rebuilds RLlib's default PPO network, which
`train.py` always uses, from the run's saved settings and loads the
trained weights, refusing any mismatch in their names or shapes. For BE-01
the rebuilt policies give bit-identical outputs, and its 50-episode final
check gives identical episodes in both repositories.

## Arms-race test: BE-03

BE-03 trained both species from scratch for 4,000 iterations. A cross-play
tournament provides strong evidence of an arms race **within this run**:
newer prey evade fixed predators better, and newer predators catch fixed
prey better. Both trends persist in late training.

![BE-03 arms-race test: improvement shares and 95% confidence intervals](../../../../assets/images/readme/be03_arms_race.png)

The tournament crossed six predator checkpoints with the same six prey
checkpoints (iterations 300, 900, 1,800, 2,100, 3,000 and 3,990), playing
100 episodes per matchup: **3,600 episodes** in total. Each matchup used
the same 100 fresh evaluation seeds (10,000–10,099), with sampled actions
and the saved training environment settings. Iteration 3,990 is the last
numbered checkpoint in the 4,000-iteration run.

Improvement means lower catch risk for newer prey against the same predator,
or higher catch risk for newer predators against the same prey. Catch risk
is prey caught per prey alive per 1,000 physics steps, pooled over episodes.
The chart shows the fraction of checkpoint comparisons that improve,
averaging equally over checkpoint pairs and fixed opponents (ties receive
half credit). The full tournament gives **77% for prey (95% interval:
73–82%)** and **71% for predators (64–77%)**.

Restricting both species and their fixed opponents to iterations 2,100,
3,000 and 3,990 gives **89% for prey (67–100%)** and **67% for predators
(56–78%)**. All four intervals exceed the 50% no-directional-trend
benchmark. Average catch-risk changes also support late improvement:
newer prey reduce risk by 0.292 (95% interval: 0.209–0.375), while newer
predators increase it by 0.100 (0.022–0.178), in the catch-risk units above.
This supports continued co-adaptation through late training, with smaller
late predator gains, rather than a complete plateau.

Intervals use 10,000 paired-seed bootstrap replicates: each replicate
resamples episode seeds jointly across every matchup, preserving the
pairing and dependence between comparisons. These are pointwise 95%
intervals without a multiplicity correction, conditional on this training
run and these selected checkpoints. They quantify evaluation uncertainty;
the repeat over three runs is in the next section.
The numerical results are saved in
[`analysis/results/be03_arms_race.json`](analysis/results/be03_arms_race.json).

Reproduce the tournament from the repository root, with `RUN` set to
`predpreygrass/non_evolutionary/continuous_space/base_environment_continuous/runs/base_environment_continuous_2026-10-14_00-27-11_018144`:

```bash
python -m predpreygrass.non_evolutionary.continuous_space.base_environment_continuous.tournament \
    "$RUN" --iterations 300,900,1800,2100,3000,3990 \
    --episodes 100 --seed 10000 --workers 30 --out "$RUN/tournament_100ep.csv"
```

## Arms race in three runs

The same test on an evenly spaced grid, repeated in BE-01, BE-02 and BE-03:
in each run, checkpoints 300, 600, ..., 2,700 and 2,990 play against each
other, 100 episodes per matchup with the same seeds (30,000 episodes in
all). The three runs have the same environment and PPO settings; BE-03 is cut at 2,990 to
match the others.

![Arms race in three runs: catch-risk matrices and improvement shares](../../../../assets/images/readme/arms_race_three_runs.png)

The same directional pattern appears **in all three runs**: over all
checkpoints, newer prey evade fixed predators better (90%, 96% and 69% of
comparisons) and newer predators catch fixed prey better (80%, 72% and
72%), all intervals well above 50%. Late in training (2,100–2,990)
predators still improve in all three runs and prey in BE-01 and BE-02; for
BE-03's prey, which make most of their gain by iteration 600, the late
window shows no clear evidence of further improvement.
Whether that comes from BE-03's 28 simulation workers (BE-01 and BE-02: 14)
or is ordinary variation between runs is open. Details in
[RESULTS.md](RESULTS.md), section 2; reproduce with
`python -m predpreygrass.non_evolutionary.continuous_space.base_environment_continuous.analysis.arms_race_three_runs`
after running `tournament.py` with `--iterations 300,600,900,1200,1500,1800,2100,2400,2700,2990
--episodes 100 --seed 10000 --out <run>/tournament_grid300_100ep.csv` on each run.

## Without Aquarium's quirks: BE-04 and BE-05

BE-04 and BE-05 trained the same world with every quirk of SPEC.md section
9 fixed (`environment.FIXES`), the design of BE-01 and BE-02. The arms race
remains (over all checkpoints, newer prey evade fixed predators better in
84% and 97% of comparisons, newer predators catch fixed prey better in 83%
in both), and 47 and 46 of 50 final-check episodes ended with both species
alive (BE-01 to BE-03: 35, 37 and 43). The balance in these runs is
shifted towards the prey: predators catch about half as often, and prey are
almost twice as numerous. Late in training BE-05 still improves strongly in
both species; BE-04 is the only run of the five in which neither does.
These runs were also trained with a different repository and Ray version
than BE-01 and BE-02, so whether the quirks cause the shift is not yet
established.
Details in [RESULTS.md](RESULTS.md), section 3.

![Arms race with and without the quirks: catch-risk matrices and improvement shares of five runs](../../../../assets/images/readme/arms_race_quirks_fixed.png)

## Faster training: minibatch 4096 (closed, not met)

A profile of training (2026-12-11) found that the environment takes only
11–12% of each iteration and the learner about two thirds: 1,000–1,300
small gradient steps per iteration, each dominated by fixed overhead. A
faster environment alone (for example a JAX port) could therefore make
training at most ~12% faster. Minibatch 4096 instead of 1024 makes
iterations 36–45% shorter, but in the pre-registered test it reached
much lower returns with more extinctions, also per hour: after 3 hours side by side the 4096 run
still had frequent extinctions (17 episodes per iteration against 5) and
about a third of the return. Stopped for futility after 3 hours (not met);
the default stays 1024. Details in [RESULTS.md](RESULTS.md), section 4.


## Population cap (count, 2026-12-25)

The cap of 50 predators (100 prey) did not bind in 100 episodes of BE-01 to BE-05: predators peaked at 19, prey
at 84, and no birth was blocked. The modules that keep the cap show the same from their records (RESULTS.md section 5).

## Relatedness of neighbours (measurement, 2026-12-26)

How related a predator's neighbours are, by founder lineage relative to the population (RESULTS.md section 6, asked
for after `research_notes/why_arising_fails`): in BE-01 to BE-05, r was 0.03-0.04 within 200 (about 2.5 neighbours,
about as many as in the grid model, where r was about 0.46), 0.08-0.09 within 100 and 0.14-0.16 within 50. Shuffled tags gave
about 0. Per 2,000-step window, on average 35-40% of lineages were lost and the most fertile one had 41-54% of the
window's births. The
comparison with the grid is qualitative (different neighbourhoods; there r was a slope, here an identity measure).
