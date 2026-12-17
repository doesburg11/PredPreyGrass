# aging_family_provisioning: results

(The module was named `aging_continuous` until 2026-12-09. The text below uses
the new name throughout, also in commands that were run under the old one; run
folders of that time keep the name `runs/aging_continuous_<date>`.)

## 1. Life tables with frozen base policies (2026-12-04)

**Question:** how long do animals live in the base world, and what do the four
aging rules do to deaths, births and eating when the policies stay the same?

**This is a measurement, not a test.** Nothing was predicted in advance. The
policies are those of base run BE-01 (3,000 iterations, trained without aging),
frozen; they cannot see age and never met an aging world in training.

**Runs:** 100 episodes each (seeds 0-99, stochastic actions), with
[measure_lifespans.py](measure_lifespans.py): `base` (no aging) and `AGING`
([config/config_env.py](config/config_env.py)). Summaries:
[analysis/results/lifespans_base.json](analysis/results/lifespans_base.json) and
[analysis/results/lifespans_aging.json](analysis/results/lifespans_aging.json).
Ages are in physics steps (8 per decision; an episode lasts at most 8,002).
Survival ages allow for animals still alive at the end of an episode
(Kaplan-Meier) and leave out the initial animals that started with a drawn age.

### 1.1 Base world: the lifespans the settings were scaled to

| | Predators | Prey |
|---|---:|---:|
| Mean number alive | 11.3 | 15.9 |
| Deaths: caught / starved | - / 100% | 97.4% / 2.6% |
| Age that 75% reach | 914 | 38 |
| Age that 50% reach | 2,130 | 153 |
| Age that 25% reach | 4,271 | 418 |
| Age that 10% reach | 7,231 | 724 |
| Parent's age at a birth, median | 1,547 | 261 |
| Births per life (of those that died) | 0.65 | 0.98 |
| Died without offspring | 69% | 63% |

Predators and prey both coexisted to the end in 73 of 100 episodes; prey went
extinct in the other 27.

Predators already die at a steady rate from starvation, with a long tail: one in
ten lives close to a whole episode. With 100 physics steps as a human year, that
tail reaches about 72 "years", which is why the `AGING` settings use that scale.

### 1.2 With aging on

| | Predators, base | Predators, aging | Prey, base | Prey, aging |
|---|---:|---:|---:|---:|
| Mean number alive | 11.3 | 10.1 | 15.9 | 18.7 |
| Deaths: caught | - | - | 97.4% | 91.7% |
| Deaths: starved | 100% | 83.7% | 2.6% | 3.9% |
| Deaths: old age | - | 16.3% | - | 4.4% |
| Age that 50% reach | 2,130 | 2,784 | 153 | 194 |
| Age that 25% reach | 4,271 | 4,965 | 418 | 481 |
| Age that 10% reach | 7,231 | 6,705 | 724 | 852 |
| Parent's age at a birth, median | 1,547 | 2,240 | 261 | 314 |
| Births per life (of those that died) | 0.65 | 0.60 | 0.98 | 0.94 |

Both species coexisted to the end in 93 of 100 episodes (prey extinct in 6,
predators in 1).

- **Deaths of old age happen, and mostly late.** One in six predator deaths is of
  old age, at a median age of 5,850 (half between 4,553 and 6,799). Starvation
  remains the main cause of death for predators, and being caught for prey.
- **Fewer predators reach a very old age** (10% reach 6,705, against 7,231), while
  more reach middle age (50% reach 2,784, against 2,130).
- **Births come later:** the median parent is about 700 steps older, as expected
  with no births before age 1,500.

### 1.3 What predators of each life stage eat

| Life stage (age) | Share of predator time | Share of energy eaten | Energy eaten per 1,000 steps | Catches per 1,000 steps |
|---|---:|---:|---:|---:|
| Immature (under 1,500) | 42.5% | 42.5% | 12.1 | 5.2 |
| Fertile (1,500-3,500) | 33.4% | 36.0% | 13.0 | 5.6 |
| Fertility declining (3,500-5,000) | 15.3% | 15.8% | 12.5 | 5.4 |
| Post-fertile (5,000 and over) | 8.8% | 5.7% | 7.8 | 3.3 |

A post-fertile predator ate about 60% of what a fertile one ate per step. The
post-fertile were present 8.8% of predator time and took 5.7% of the food. The
measurement does not separate the three causes (satiation, slower top speed, and
which predators survive to that age).

### 1.4 Limits

- **The comparison with the base is not clean.** Besides the four rules, the aging
  runs start with animals of mixed ages, the base runs with everyone at age 0. The
  higher coexistence (93 against 73 of 100) and the longer middle lifespans are
  not attributed to any one rule.
- **Policies were not trained for this world.** What trained policies would do
  (for example whether the old still hunt) is not shown.
- **Episodes are short for predators.** An episode is 8,000 physics steps, so the
  oldest ages are seen mainly in animals that started the episode already old.
- **One checkpoint.** All numbers come from a single trained run (BE-01).
- **Prey aging hardly bites.** More than nine in ten prey are caught, mostly young,
  so few live to the ages where the rules act.

### 1.5 Checks

- With every aging setting off, the environment replays the base environment bit
  for bit ([tests/test_regression.py](tests/test_regression.py)).
- 85 tests pass, 37 of them for the aging rules
  ([tests/test_aging.py](tests/test_aging.py)).
- An independent review (Codex) found six defects in the first version, all fixed
  before these numbers were produced: a death of old age could overwrite an
  episode ending that was already decided; starvation ages were one step short;
  time per life stage was counted per decision, not per physics step; a rounding
  error in the survival ages; an overflow for extreme mortality settings; and
  births per life counted initial animals whose earlier life was not observed.

## 2. One rule at a time (2026-12-05)

**Question:** which rule produces what section 1 saw (the post-fertile eating
less, higher coexistence)? Section 1 compared a world with all four rules and mixed
starting ages against a world with neither.

**Runs:** 100 episodes each (seeds 0-99), frozen BE-01 policies, settings from
[config/config_env.py](config/config_env.py): `AGES` (mixed starting ages only),
then `ONLY_MORTALITY`, `ONLY_FERTILITY`, `ONLY_SPEED` and `ONLY_SATIATION` (each
with the mixed starting ages), next to section 1's `base` and `AGING`.

**A description, with no test and no verdict.** Eating is reported per fixed age
band (under 1,500; 1,500-3,500; 3,500-5,000; 5,000 and over), the same in every
world.

The plan above was written before the runs.

### 2.1 Result

| World | Both species last (of 100) | Predators alive | Prey alive | Predator births per episode | Predator deaths of old age | Energy eaten per 1,000 steps, age 5,000 and over | Same, ages 1,500-3,500 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `base` | 73 | 11.3 | 15.9 | 31.3 | - | 11.4 | 11.1 |
| `AGES` | 73 | 11.3 | 15.9 | 31.3 | - | 11.5 | 11.8 |
| `ONLY_MORTALITY` | 81 | 10.7 | 16.4 | 31.4 | 13% | 11.7 | 12.2 |
| `ONLY_FERTILITY` | 79 | 10.3 | 17.7 | 23.1 | - | 12.8 | 12.6 |
| `ONLY_SPEED` | 81 | 11.6 | 15.8 | 32.8 | - | 6.8 | 12.2 |
| `ONLY_SATIATION` | 73 | 11.3 | 15.9 | 31.3 | - | 11.5 | 11.8 |
| `AGING` (all four) | 93 | 10.1 | 18.7 | 27.6 | 16% | 7.8 | 13.0 |

- **Lower eating by the old goes with the speed rule.** Only the two worlds with
  the speed rule show the drop at age 5,000 and over (6.8 and 7.8, against 11.4 to
  12.8 elsewhere). In the fertility-only world the post-fertile eat as much as
  anyone.
- **Satiation alone does nothing.** `ONLY_SATIATION` replays `AGES` episode for
  episode (identical outcomes, populations and births): with everyone fertile, no
  predator ever reached 75% of its maximum energy while touching a prey. `AGES` in
  turn has the same episodes as `base`, as it must: age without rules changes
  nothing (only the age bookkeeping differs).
- **The fertility-only world had fewer predator births** (23.1 against 31.3 per
  episode) and more prey alive.
- **Coexistence:** each single rule gives 79 to 81 of 100, against 73 without rules
  and 93 with all four. No test was set for this comparison, and these runs do not
  show which combination of rules carries the difference.

## 3. Screen: is there a surplus worth giving? (pre-registered and run 2026-12-05)

**Question:** before training anything, would food passed on by post-fertile
predators raise predator births at all? A training run on giving costs hours; this
checks first, in minutes, whether the best case shows a gain.

**The rule (hard-coded, not learned):** a post-fertile predator catches even when
satiated. From a catch it keeps what brings it up to the satiation level; the rest
goes, at any distance, to the nearest living descendant (child, grandchild, ...)
that is not itself post-fertile. What that one cannot hold (energy is capped at the
maximum) goes to the next nearest, and so on; what no such descendant can hold is
lost. This is a best case for giving: no cost of carrying, no distance limit.

**Runs:** 200 episodes each (seeds 0-199), frozen BE-01 policies, all in one batch:

| Arm | Settings |
|---|---|
| Reference | `AGING` |
| Main | `PROVISION_DESCENDANT` |
| Local (reported only) | `PROVISION_DESCENDANT_LOCAL`: recipients within 200 units |
| Any (reported only) | `PROVISION_ANY`: the nearest predator that is not post-fertile, kin or not |

**Tests, set before the runs** ([analysis/provisioning_screen.py](analysis/provisioning_screen.py)):

- **H1, births:** predator births in the main arm, summed over the 200 episodes,
  are at least 10% above the reference's (checked in whole births), and the 95%
  bootstrap interval of the difference in births per episode (10,000 resamples of
  seeds, paired by seed) lies above 0.
- **H2, coexistence:** the main arm has at most 10 fewer coexisting episodes (of
  200) than the reference.

**Verdict:** the screen passes only if H1 and H2 both hold. If it passes, the next
step is a training plan (age observed, a reward for descendants' births, a give
action), to be agreed first. If it fails, this module does not train on giving, and
the line stops here unless the world is changed. A failure would not prove that
trained givers could not do better: it only says the best case with these policies
shows no gain worth hours of training.

**What to expect, worked out beforehand from section 1:** the post-fertile are 8.8%
of predator time and eat 7.8 energy per 1,000 steps against 13.0 for the fertile.
If they caught like the fertile and passed on the difference, that would be about
4% of all the food predators eat: roughly 35 energy per episode, or at most about 7
births (5 energy each) on top of the roughly 28 seen in section 1's aging runs, if every unit became a
birth. Most energy is burned, not turned into births, so the real gain should be
well below that; effects through the populations (more predators, fewer prey) are
not in this arithmetic. H1 could go either way.

**Limits known in advance:** the policies are frozen, so the old do not hunt more
or stay near kin because of the rule; the arms share seeds but diverge after the
first transfer; one checkpoint.

Everything above in this section was committed before the runs (commit 1942c7b3).

### 3.1 Result: screen failed (H1 not met)

| | Reference `AGING` | Main: to descendants | Local: within 200 | Any predator |
|---|---:|---:|---:|---:|
| Predator births per episode | 28.12 | 28.21 | 28.05 | 28.26 |
| Difference from the reference | | +0.10 (+0.3%) | -0.07 (-0.2%) | +0.14 (+0.5%) |
| 95% interval of the difference | | -0.19 to +0.40 | -0.45 to +0.29 | -0.18 to +0.48 |
| Both species last (of 200) | 182 | 184 | 181 | 185 |
| Transfers per episode | | 0.64 | 0.65 | 0.73 |
| Energy received per episode | | 0.36 | 0.21 | 0.85 |
| Received, as share of all food predators took in | | 0.04% | 0.02% | 0.09% |
| Transfers with no recipient | | 51% | 72% | 0% |

- **H1, births: not met.** Births in the main arm were 0.3% above the reference,
  against the required 10%, and the interval of the difference includes 0.
- **H2, coexistence: met** (184 against 182 of 200).
- **Verdict: the screen fails.** As registered, this module does not train on
  giving in this world.

**Why:** with these frozen policies, very little energy was there to give. A
post-fertile predator caught more than
it could use less than once per episode (0.64 times; in 58 of the 200 episodes at
all), and 0.36 energy per episode reached a descendant: about a hundredth of the 35
worked out beforehand. That
estimate assumed the old could catch like the fertile; with the speed rule they
cannot, and they eat less than the fertile do (section 2.1). Even when any predator
could receive, and nothing offered was lost, 0.85 energy per episode changed hands.

**What this suggests, beyond the test:** in the base world all predator deaths are
starvation (section 1.1): predators of every age live close to the edge, with
little food beyond what they burn. Human foragers are different on exactly this
point: adults produce well above what they eat, and that surplus is what flows to
kin (Kaplan et al. 2000). A world in which the old can help would first need
predators that can produce a surplus at all. This is an interpretation; the screen
did not test it.

### 3.2 Limits

- Frozen policies from one checkpoint (BE-01), trained without aging. Policies
  trained with the rule might hunt differently when old; the screen does not rule
  that out.
- The speed and satiation settings are choices (README.md). With a milder slowing,
  or a lower satiation level, the old might have more to give; neither was run.
- 200 episodes per arm; differences in births below about 1% cannot be told from 0.

## 4. Rung 1: dependent children and a surplus (pre-registered 2026-12-05)

**Why:** the screen in section 3 found nothing to give. This rung changes the world
so that giving could matter, without any giving yet: predators' children depend on
their parent for years, and a catch can yield more. It is the first rung of a
ladder agreed with the user; rung 2 (stored food and a learned choice to give) is
built only if this one is met.

**Question:** is there a setting in which (a) both species still last, (b) children
die of shortage often but not always, (c) extra food to a parent turns into more
children raised, and (d) predators without children have food to spare?

**The rules** (SPEC.md, section 11; predators only, prey do not age here):

- A predator's newborn is not an agent. It stays with its parent, as part of it,
  for 1,500 physics steps (15 years) and then becomes an agent of that age beside
  its parent, with the usual initial energy (paid by the parent at the birth).
- Each child costs its parent a fixed amount of energy per physics step. So a
  parent with children reaches the birth threshold later: a breeding pause that
  shortens when the parent is better fed.
- At least 300 physics steps (3 years) between a parent's births, and at most 3
  children at once.
- While the parent's energy is below 3.0 its youngest child goes unfed (no cost);
  a child dies after 100 unfed steps in all. Children die with their parent.
- Founders are adults (ages 1,500 to 4,000). The predator aging rules of `AGING`
  are on (deaths of old age, fertile window, slowing, satiation at 75%).
- The reward is unchanged (at the birth); no policy is trained in this rung.

Settings: `DEPENDENTS` and `DEPENDENTS_GRID` in
[config/config_env.py](config/config_env.py). Frozen BE-01 policies throughout.

**Step 1, pilot (50 episodes per cell, seeds 1000-1049):** six cells, the share of a
caught prey's energy the predator gains (0.75 or 1.0; the base world has 0.5) by
the cost per child per step (0.0025, 0.005 or 0.01; a predator at full speed burns
0.019). A cell passes if

- both species last in at least 38 of the 50 episodes,
- at least 250 children have a known fate, and
- of those, 20% to 80% died (unfed, or with their parent).

Children count if born before physics step 6,500, so that each could have reached
independence within the episode; "known fate" leaves out the few still dependent
when an episode ends early. Among passing cells the one whose share of children
that died is nearest to 40% (about what is reported for foragers: Gurven & Kaplan
2007) goes on; on a tie the first in the grid's order.

**Kill rule:** if no cell passes, the rung is not met and nothing further is run.
The grid is not widened, and floor, hunger limit, spacing and duration are not
tuned, without the user.

**Step 2, confirm (200 episodes per arm, seeds 0-199), with the chosen cell:**

| Arm | Settings |
|---|---|
| Main | `DEPENDENTS_MAIN`: the chosen cell |
| Subsidy | `DEPENDENTS_SUBSIDY`: the same, and a parent with at least one child receives one child's cost in energy per step, from nowhere |

**Tests, set before any registered run**
([analysis/dependency_screen.py](analysis/dependency_screen.py)):

- **H1, viable:** both species last in at least 150 of the 200 main episodes.
- **H2, shortage:** of the main arm's children with a known fate (born before step
  6,500), 20% to 80% died.
- **H3, food becomes children:** children reaching independence, summed over the
  200 episodes, are at least 10% more in the subsidy arm than in the main arm
  (checked in whole children), and the 95% bootstrap interval of the difference per
  episode (10,000 resamples of seeds, paired by seed) lies above 0.
- **H4, food to spare:** mature predators without children are satiated in at
  least 10% of their physics steps in the main arm. Satiated here: energy at or
  above the satiation level at the end of the step's energy update (after catches,
  the predator's own costs and feeding children, before births), as recorded in
  `carry_exposure`. A predator that was barred from catching at the start of a step
  and dipped just below the level by its end counts as not satiated.

**Verdict:** the rung is met only if H1 to H4 all hold. The bars (three quarters,
20-80%, 10%, 10%) are choices made here, not derived.

**Reported, not tested:** the split of child deaths into unfed and orphaned; time
satiated by life stage, with and without children; mean populations (agents only:
children still with a parent are not counted); and, for
setting the giving range of rung 2, how far a parent with children is from its own
parent, from the nearest mature relative without children, and from the nearest
mature predator without children (sampled every 100 physics steps).

**What to expect, worked out beforehand:** with `AGING`, fertile predators eat
about 13 energy per 1,000 steps at a catch share of 0.5 (section 1), which roughly
covers their own costs plus births. A child costs its parent 5 at birth plus
1,500 times the cost per step: 8.75, 12.5 or 20 energy by cell. At a catch share of
0.5 a parent's margin would not raise one child in a fertile life of 3,500 steps,
so that share is not in the grid. At 1.0 the same catches would yield about 26 per
1,000 steps, a margin for roughly 2 to 5 children per fertile life before effects
through the populations (more predators, fewer prey per predator), which this
arithmetic leaves out.

**Seen before registering (disclosed):** to test the code, 12 episodes each of two
cells of a first-draft grid were played on seeds 5000-5011, which are not used
again: catch share 0.5 with cost 0.005 (both species lasted in 2 of 12; 77% of
children died) and catch share 1.0 with cost 0.01 (6 of 12; 74% died; mature
predators without children satiated 8% of the time). After seeing these the grid
was changed: catch share 0.5 dropped, cost 0.0025 added. The bars were not
changed. On this evidence H1 is the test most likely to fail.

**Limits known in advance:** frozen policies trained in a world without children or
aging, so parents do not hunt harder or more carefully because they have children;
one checkpoint; the subsidy is free energy, so H3 shows what extra food could do,
not that anyone has it to give (H4 looks at that, by a proxy: time satiated); the
predators' survival curves of section 1 do not apply here, since children that die
never become agents.

Everything above in this section was committed before the registered runs.

### 4.1 Pilot (run 2026-12-05): one cell passes

50 episodes per cell, seeds 1000-1049
([analysis/results/dependency_pilot.json](analysis/results/dependency_pilot.json)).

| Catch share | Cost per child per step | Both species last (of 50) | Children with a known fate | Died | Passes |
|---:|---:|---:|---:|---:|---|
| 0.75 | 0.0025 | 30 | 2,241 | 42% | no |
| 0.75 | 0.005 | 45 | 1,922 | 57% | **yes** |
| 0.75 | 0.01 | 4 | 621 | 90% | no |
| 1.0 | 0.0025 | 3 | 1,664 | 32% | no |
| 1.0 | 0.005 | 22 | 2,815 | 49% | no |
| 1.0 | 0.01 | 19 | 1,374 | 78% | no |

Five cells fail on coexistence (one of them also on the share that died). The
confirm run uses catch share 0.75 with cost 0.005 (`DEPENDENTS_MAIN`).

### 4.2 Confirm run: rung not met (H4 fails; H1 to H3 hold)

200 episodes per arm, seeds 0-199
([analysis/results/dependency_screen.json](analysis/results/dependency_screen.json)).

| | Main | Subsidy |
|---|---:|---:|
| Both species last (of 200) | 167 | 114 |
| Predators extinct / prey extinct | 30 / 3 | 1 / 85 |
| Predator births per episode | 42.6 | 55.1 |
| Children reaching independence per episode | 15.3 | 26.0 |
| Children with a known fate that died | 55% | 41% |
| of which unfed / with their parent | 43% / 12% | 34% / 7% |
| Mature predators without children: time satiated | 3.6% | 2.3% |
| Mean predators / prey (agents) | 6.4 / 38.6 | 9.7 / 25.5 |

- **H1, viable: met** (167 of 200; bar 150).
- **H2, shortage: met** (55% of 6,865 children died; bar 20-80%).
- **H3, food becomes children: met** (under these frozen policies, with a
  free-energy subsidy). 5,190 children reached independence in the
  subsidy arm against 3,064 in the main arm (+69%; bar +10%); the interval of the
  difference per episode is +9.3 to +12.0.
- **H4, food to spare: not met.** Mature predators without children were satiated
  in 3.6% of their steps (bar 10%).
- **Verdict: rung 1 is not met.** As registered, nothing further is run and rung 2
  is not built without the user.

**Time satiated, by life stage (main arm):**

| Life stage | With children | Without children |
|---|---:|---:|
| Fertile | 2.9% | 0.0% |
| Declining | 3.7% | 1.2% |
| Post-fertile | 7.8% | 11.7% |

**A weakness of H4, seen only after the run:** a fertile predator without children
gives birth at an energy of 12, well below the satiation level of 18, so it can
hardly ever be counted as satiated (0.0% here). That group is 54% of the steps H4
looks at. So the measure is partly blind to spare food by construction. This
does not change the verdict; it limits what the failure says, and the question of
spare food is still open. The post-fertile without
children, who cannot turn food into births, were satiated 11.7% of the time.

**Other things the runs show (not tested):**

- **The old still catch less.** Post-fertile predators ate 12.9 energy per 1,000
  steps against 23.5 for the fertile (the speed rule; section 2.1).
- **The subsidy arm had more prey extinctions.** Prey went extinct in 85 of 200
  episodes (3 in the main arm), with more predators and fewer prey on average.
  This is not an estimate of what learned giving would do.
- **Kin are seldom near.** A parent with children had a living parent of its own
  in 37% of the samples, at a median distance of 320 (a predator sees 200). Share
  of all samples with one within reach:

  | Within | Own parent | A mature relative without children | Any mature predator without children |
  |---:|---:|---:|---:|
  | 50 | 0.4% | 2.3% | 4.2% |
  | 100 | 1.6% | 6.8% | 13.9% |
  | 200 | 6.8% | 20.6% | 43.7% |

  With these policies, which have no reason to stay near kin, a giving range of
  100 or less would leave an own parent in reach under 2% of the time.

### 4.3 Limits

- Frozen policies from one checkpoint, trained without children or aging.
- One pilot cell passed, and it was chosen on 50 episodes; the confirm run used
  other seeds.
- Floor (3.0), hunger limit (100), spacing (300), the cap (3) and the duration
  (1,500) were set once and not varied.
- The subsidy is free energy, and its arm differs from the main arm in its
  populations too (more predators, fewer prey); H3 mixes those effects and does
  not show that givers could supply the energy.

## 5. Rung 2, first step: a best-case screen for giving (pre-registered 2026-12-05)

**Why:** the user decided to go on to rung 2 (stored food and a learned choice to
give) although rung 1's H4 failed, since H4 turned out to be a poor measure
(section 4.2). Before building storage, a give action and a training run, this
screen asks whether giving could matter at all in the rung 1 world, with a
hard-coded rule that is kinder to giving than rung 2 can be.

**The rule (hard-coded, not learned), in the `DEPENDENTS_MAIN` world:** a
post-fertile predator always hunts. From a catch it keeps what brings it up to an
energy of 12 (the birth threshold: what a fertile predator holds before it spends
on a child); the rest goes at once, at any distance, to its nearest living
descendant that is an agent (a grown child, grandchild, ...) and not itself
post-fertile; a recipient's own children gain through its energy. Children still
with a parent are not fed directly. What that one cannot hold goes to the next
nearest; what no descendant can hold is lost. No carrying, no spoiling, no
distance limit: an optimistic version of this one rule. It is not a strict upper
bound on learned giving, which could time gifts and pick recipients better, or
keep in store what is lost here.

**Runs:** 200 episodes each (seeds 0-199), frozen BE-01 policies, one batch:

| Arm | Settings |
|---|---|
| Reference | `DEPENDENTS_MAIN` (played again in this batch) |
| Main | `GIVE` |
| Keeps more (reported only) | `GIVE_KEEP_SATIATION`: keeps up to the satiation level (18) |
| Local (reported only) | `GIVE_LOCAL`: recipients within 100 units |
| Any (reported only) | `GIVE_ANY`: the nearest predator that is not post-fertile, kin or not |

**Tests, set before the runs** ([analysis/giving_screen.py](analysis/giving_screen.py)):

- **H1, children:** children reaching independence in the main arm, summed over
  the 200 episodes, are at least 10% more than in the reference (checked in whole
  children), and the 95% bootstrap interval of the difference per episode (10,000
  resamples of seeds, paired by seed) lies above 0.
- **H2, coexistence:** the main arm has at most 20 fewer coexisting episodes (of
  200) than the reference.

**Verdict:** the screen passes only if H1 and H2 both hold. If it passes, rung 2 is
built (storage, a give action, age and kin in the observation, the reward at a
child's independence) and its training run gets its own plan with a halfway check.
If it fails, there is no training on giving in this world, and the line stops
until the user decides on a change of world. A failure would not prove that
learned giving cannot work here; it says an optimistic fixed rule shows no gain
worth hours of training. The reported arms cannot rescue a
failed main arm.

**What to expect, worked out beforehand from section 4.2:** the post-fertile are
18% of predator time and eat 12.9 energy per 1,000 steps: roughly 110 energy per
episode, of which their own living costs take most (a slowed predator burns about
10 to 12 per 1,000 steps). That leaves in the order of 10 to 25 energy per episode
to pass on. In rung 1, 177 energy per episode of subsidy went with 10.6 more
children per episode, about 17 energy per extra child. So the gain to expect is
about 0.5 to 1.5 children per episode (a rough conversion, not a causal rate),
against the 1.5 needed (10% of 15.3). H1 is
more likely to fail than to pass; the run takes minutes, so it is run anyway.

**Limits known in advance:** frozen policies, so the old do not hunt more or stay
near kin because of the rule; only the post-fertile give; one checkpoint; the bars
(10%, 20 episodes) and the keep level of 12 are choices.

Everything above in this section was committed before the runs.

### 5.1 Result: screen failed (H1 not met)

200 episodes per arm, seeds 0-199 (commit 923c30ad holds the registration;
[analysis/results/giving_screen.json](analysis/results/giving_screen.json)). The
reference replayed rung 1's main arm exactly.

| | Reference | Main: keeps 12 | Keeps 18 | Within 100 | To any predator |
|---|---:|---:|---:|---:|---:|
| Children reaching independence per episode | 15.3 | 16.3 | 15.9 | 14.7 | 18.5 |
| Difference from the reference | | +6.1% | +4.1% | -3.9% | +20.5% |
| 95% interval of the difference per episode | | -0.09 to +1.96 | -0.07 to +1.33 | -1.58 to +0.34 | +2.13 to +4.11 |
| Both species last (of 200) | 167 | 178 | 172 | 168 | 175 |
| Energy offered per episode | | 38.9 | 17.3 | 39.3 | 41.0 |
| Energy received per episode | | 23.1 | 10.1 | 3.2 | 40.4 |
| Transfers with no recipient | | 39% | 40% | 92% | 1% |

- **H1, children: not met.** The main arm had 6.1% more children reach
  independence than the reference, against the required 10%, and the interval of the difference includes
  0.
- **H2, coexistence: met** (178 against 167 of 200).
- **Verdict: the screen fails.** As registered, there is no training on giving in
  this world, and the line stops until the user decides.

**What the arms show (reported, not tested):**

- **There was something to give this time.** The post-fertile offered about 39
  energy per episode, more than the 10 to 25 worked out beforehand, and 23 reached
  a descendant, within that range. In section 3 it was 0.36.
- **Often no descendant was there to receive it.** In 39% of the main arm's
  transfers the giver had no living grown descendant that was not itself
  post-fertile, and that energy was lost.
- **Within 100 units almost nothing arrived** (3.2 energy per episode; 92% of
  transfers found no recipient), in line with the distances of section 4.2.
- **Given to any predator, kin or not, nearly all of it arrived** (40.4 of 41.0
  energy per episode), and 18.5 against 15.3 children per episode reached
  independence (20.5% more, interval above 0). This is a description of one
  reported arm with one frozen checkpoint; it cannot change the verdict, and it
  is not kin-directed giving.

### 5.2 Limits

- Frozen policies from one checkpoint; the old neither hunt more nor stay near kin
  because of the rule.
- One fixed rule. A failure does not show that learned giving cannot work here.
- Only the post-fertile give, and only to grown descendants. In an episode of
  8,000 steps that starts with 6 unrelated adults, a child is grown after 1,500
  steps, so few old predators have grown descendants for long.
- The keep level (12) and the bars are choices.

## 6. Fostering by grandparents: a best-case screen (pre-registered 2026-12-05)

**Why:** the user chose to let the old feed dependent grandchildren directly. In
this model a dependent child is part of its parent, so food for a grandchild can
only reach it through its parent (section 5's rule already did that) or by the
grandparent taking the child over. A replay of 60 episodes of section 5's main arm
(seeds 0-59, description only) showed why that screen fell short: in 93% of the
gifts that found no recipient, the giver had never had a grown descendant. A
replay of 60 reference episodes showed that at 24% of child deaths (304 of 1,241)
a living post-fertile ancestor of the child with room and energy existed. So the
rule screened here is taking over, not passing food.

**The rule (hard-coded, not learned), in the `DEPENDENTS_MAIN` world:** when a
parent is short (energy below 3.0) and its youngest child would go unfed, or when
a parent dies, the child moves to the nearest living post-fertile ancestor of the
child (grandparent, great-grandparent, ...) that has fewer than 3 children with it
and energy of at least 3.0, at any distance. From then on that carer pays the
child's cost, and the child comes of age beside it. If there is no such ancestor
the child goes unfed or dies as before. One child per parent per step moves for
shortage. The child keeps its age and the unfed steps it already has. Details
that fix the order of things: a carer does not pay for a child in the step it
arrives; moves for shortage come before that step's deaths, so a dying parent's
youngest may take a carer's last place before its older siblings are orphaned;
orphans are placed oldest first; a child's own parent counts among its ancestors,
so a fostered child can later return to its parent once that parent is
post-fertile. The runs report moves, and a child can move more than once. No choice
and no distance limit: an optimistic version of this one rule, not a strict upper
bound on what learned behaviour could do.

**Runs:** 200 episodes each (seeds 0-199), frozen BE-01 policies, one batch:

| Arm | Settings |
|---|---|
| Reference | `DEPENDENTS_MAIN` (played again in this batch) |
| Main | `FOSTER` |
| Local (reported only) | `FOSTER_LOCAL`: carers within 100 units of the parent |
| Any (reported only) | `FOSTER_ANY`: the nearest post-fertile predator, kin or not |
| With giving (reported only) | `FOSTER_GIVE`: `FOSTER` plus section 5's rule |

**Tests, set before the runs**
([analysis/fostering_screen.py](analysis/fostering_screen.py)), the same as in
section 5:

- **H1, children:** children reaching independence in the main arm, summed over
  the 200 episodes, are at least 10% more than in the reference (in whole
  children), and the 95% bootstrap interval of the difference per episode (10,000
  resamples of seeds, paired by seed) lies above 0.
- **H2, coexistence:** the main arm has at most 20 fewer coexisting episodes (of
  200) than the reference.

**Verdict:** the screen passes only if both hold; the reported arms cannot rescue
a failed main arm. If it passes, the next step is a plan, to be agreed, for what
is learned (taking a child in or not, and staying near kin), with its own halfway
check. **Hard stop:** if it fails, no further rule for help from the old is
screened in this world; the remaining choices (families at the start of an
episode, sharing with non-kin) are changes of world for the user to decide.

**What to expect, worked out beforehand:** about 5 children per episode are at
stake (304 per 60 episodes), against 1.5 more needed; so roughly a third of the
children taken over must reach independence. The post-fertile eat about 12.9
energy per 1,000 steps and a slowed predator burns about 10 to 12, while one child
costs 5 per 1,000 steps: a carer can hardly afford one child for long, and not
three. H1 could go either way.

**Limits known in advance:** frozen policies; one checkpoint; the replays that
shaped this rule used seeds 0-59, which are also among the test's seeds (the
bars were set before, in section 5, and the replays did not include this rule);
the bars are choices.

Everything above in this section was committed before the runs.

### 6.1 Result: screen failed (H1 not met); hard stop

200 episodes per arm, seeds 0-199 (commit 712e1814 holds the registration;
[analysis/results/fostering_screen.json](analysis/results/fostering_screen.json)).
The reference replayed rung 1's main arm exactly.

| | Reference | Main: grandparents | Within 100 | Any post-fertile predator | With giving |
|---|---:|---:|---:|---:|---:|
| Children reaching independence per episode | 15.3 | 16.4 | 15.7 | 21.1 | 16.4 |
| Difference from the reference | | +6.9% | +2.2% | +37.6% | +6.9% |
| 95% interval of the difference per episode | | +0.40 to +1.68 | +0.04 to +0.64 | +4.61 to +6.88 | 0.00 to +2.11 |
| Both species last (of 200) | 167 | 172 | 166 | 175 | 179 |
| Moves per episode, for shortage / at a parent's death | | 5.9 / 0.2 | 0.9 / 0.0 | 21.2 / 1.6 | 5.6 / 0.2 |
| Mean predators / prey (agents) | 6.4 / 38.6 | 6.6 / 37.6 | 6.4 / 38.3 | 7.5 / 33.0 | 6.5 / 37.5 |

- **H1, children: not met.** The main arm had 6.9% more children reach
  independence than the reference. The interval of the difference lies above 0,
  but the gain is below the required 10% (3,274 against 3,064 children; 3,371 were
  needed).
- **H2, coexistence: met** (172 against 167 of 200).
- **Verdict: the screen fails.** As registered, this is a hard stop: no further
  rule for help from the old is screened in this world without the user.

**What the arms show (reported, not tested):**

- **Grandparents took in about 6 children per episode**, nearly all because the
  parent was short, and about 1 more child per episode came of age.
- **With any post-fertile predator as carer, kin or not, about 23 children per
  episode moved** and 37.6% more children reached independence than in the
  reference, with an interval above 0. As in
  section 5, the arm without the kin restriction shows the larger difference. It
  is a reported arm with one frozen checkpoint and cannot change the verdict.
- **Within 100 units little happened** (0.9 moves per episode).
- **Adding section 5's giving rule to fostering added nothing visible** (+6.9%
  with it, +6.9% without).

**Across sections 5 and 6:** against their same-batch references the kin-directed
arms were +6.1% and +6.9%, the arms without the kin restriction +20.5% and +37.6%,
and the arms with a range of 100 units -3.9% and +2.2%. In these frozen-policy
runs, with episodes that start from 6 unrelated adults, the pattern fits limited
access to kin better than a lack of food. The arms also differ in their
populations, and none of this identifies a cause.

### 6.2 Limits

- Frozen policies from one checkpoint; nobody stays near kin because of the rule.
- One fixed rule; a failure does not show that learned behaviour cannot do better.
- Episodes start with 6 unrelated adults and last 8,000 steps, a child is grown
  after 1,500: grandparents with living grandchildren are scarce by construction.
- The replays that shaped the rule used seeds 0-59 of the test's own seeds.

## 7. Founding families: the two kin rules again (pre-registered 2026-12-05)

**Why:** sections 5 and 6 fit a shortage of kin better than a shortage of food:
episodes started with 6 unrelated adults. The user chose to start episodes with
families and to run the two existing kin rules again in that world. No new rule.

**The world (`FAMILIES`):** `DEPENDENTS_MAIN`, but the founders are 3 families:
one post-fertile parent (age 5,000 to 6,000) and 2 grown children of it (age 1,500
to 3,000) that start beside it. That is 9 predators, 6 of them able to breed, as
the 6 founders before. No founder has dependent children at the start. Prey and
grass start as before.

**Runs:** 200 episodes each (seeds 0-199), frozen BE-01 policies, one batch:

| Arm | Settings | Rule |
|---|---|---|
| Reference | `FAMILIES` | none |
| Tested: giving | `FAMILIES_GIVE` | section 5's rule (keeps 12, to grown descendants, any distance) |
| Tested: fostering | `FAMILIES_FOSTER` | section 6's rule (to a post-fertile ancestor, any distance) |
| Reported | `FAMILIES_GIVE_LOCAL`, `FAMILIES_FOSTER_LOCAL` | the same within 100 units |
| Reported | `FAMILIES_GIVE_ANY`, `FAMILIES_FOSTER_ANY` | the same without the kin restriction |

**Tests, set before the runs** ([analysis/families_screen.py](analysis/families_screen.py)):

- **H0, the world is viable:** both species last in at least 150 of the 200
  reference episodes.
- **H1, children (per tested arm):** children reaching independence, summed over
  the 200 episodes, are at least 10% more than in the reference (in whole
  children), and the 97.5% bootstrap interval of the difference per episode (10,000
  resamples of seeds, paired by seed) lies above 0. The interval is 97.5% instead
  of 95% because two arms are tested. If the reference raised no children at all,
  H1 is not met.
- **H2, coexistence (per tested arm):** at most 20 fewer coexisting episodes (of
  200) than the reference.

**Verdict:** the screen passes if H0 holds and at least one tested arm meets both
H1 and H2. Two tested arms make passing somewhat easier than in sections 5 and 6;
the wider interval offsets that only for the interval part of H1, not for the 10%
bar. The reported arms cannot rescue anything. If it passes, the next step is a
plan, to be agreed, for a training run in which staying near kin and helping have
to be learned, with its own halfway check. **Hard stop:** if it fails, the line of
help from the old to kin stops in this module; founder ages, family sizes and
episode length are not tuned.

**What to expect, worked out beforehand:** the founding grandparents are 50 to 60
and most die around 72, so they are there for roughly the first 1,500 to 2,500 of
8,000 steps; after that the world is as before, except that every later predator
belongs to one of three lineages. The kin arms gave +6.1% and +6.9% before, the
arms without the kin restriction +20.5% and +37.6%; with families the kin arms
should land somewhere in between. Whether that reaches 10% cannot be worked out
from the earlier runs. The 3 extra founders also hunt, so the reference itself
may be less viable than before (H0).

**Limits known in advance:** frozen policies, so families drift apart after the
start; one checkpoint; founder ages and family size are choices, not varied; the
world differs from rung 1's in the number of founders too, so its numbers are not
comparable with sections 4 to 6, only within this section.

Everything above in this section was committed before the runs.

### 7.1 Result: screen passed (the giving arm met H1 and H2)

200 episodes per arm, seeds 0-199 (commit 3d1310ff holds the registration;
[analysis/results/families_screen.json](analysis/results/families_screen.json)).
Intervals are 97.5%.

| | Reference | Tested: giving | Tested: fostering | Giving within 100 | Fostering within 100 | Giving to any | Fostering by any |
|---|---:|---:|---:|---:|---:|---:|---:|
| Children reaching independence per episode | 18.7 | 20.8 | 19.9 | 18.8 | 18.8 | 20.9 | 23.4 |
| Difference from the reference | | +11.5% | +6.7% | +0.5% | +0.6% | +11.8% | +25.2% |
| Interval of the difference per episode | | +1.00 to +3.30 | +0.04 to +2.44 | -1.12 to +1.34 | -0.37 to +0.58 | +1.02 to +3.39 | +3.38 to +6.04 |
| Both species last (of 200) | 186 | 184 | 185 | 187 | 180 | 189 | 182 |
| Energy received per episode | | 35.9 | | 5.3 | | 46.3 | |
| Gifts with no recipient | | 20% | | 89% | | 0.3% | |
| Children taken in per episode | | | 10.7 | | 1.3 | | 28.1 |
| Mean predators / prey (agents) | 7.7 / 31.6 | 8.3 / 28.1 | 8.1 / 29.6 | 7.7 / 30.9 | 7.7 / 31.5 | 8.5 / 27.2 | 8.7 / 27.2 |

- **H0, the world is viable: met** (186 of 200; bar 150).
- **Giving to kin: H1 met** (4,164 against 3,735 children reached independence,
  +11.5%; 4,109 were needed; interval above 0) **and H2 met** (184 against 186).
- **Fostering by kin: H1 not met** (+6.7%; interval above 0 but below the 10%
  bar); H2 met (185 against 186).
- **Verdict: the screen passes**, through the giving arm. It is the first of the
  four screens in this module to pass.

**What the arms show (reported, not tested):**

- **With families, gifts found a recipient far more often:** 20% had none, against
  39% with unrelated founders (section 5.1), and 35.9 energy per episode arrived
  against 23.1. The two worlds differ in the number of founders too, so this is
  not a clean comparison.
- **Giving to kin and giving to anyone showed similar changes** here (+11.5% and
  +11.8%). For fostering the arm without the kin restriction showed a larger
  change (+25.2% against +6.7%).
- **Within 100 units both rules did next to nothing** (+0.5%, +0.6%; 89% of gifts
  found no recipient), although families start side by side. With these frozen
  policies, relatives do not stay together.

### 7.2 Limits

- The pass is modest: 11.5% against a bar of 10%, with two tested arms. One
  checkpoint, frozen policies, 200 episodes; not replicated on other seeds.
- The rule is hard-coded and works at any distance. Nothing here shows that
  giving, or staying near kin, would be learned; in the 100-unit arms no
  gain was seen.
- The giving arm has more predators and fewer prey than the reference (8.3 / 28.1
  against 7.7 / 31.6); the difference in children includes those effects.
- Founder ages and family size were set once. The world is not comparable with
  sections 4 to 6 in absolute numbers.
- This is help from post-fertile predators to descendants under imposed rules. It is not evidence of kin selection: nothing evolved or was learned.

## 8. Replication of the giving result on new seeds (pre-registered 2026-12-05)

**Why:** section 7's pass was narrow (11.5% against a bar of 10%) and came from
one set of seeds with two tested arms. Before any training plan, the giving arm
is run once more on seeds that no run in this module has used.

**Runs:** 200 episodes each, seeds 2000-2199, frozen BE-01 policies, one batch:
the reference `FAMILIES` and the giving arm `FAMILIES_GIVE`, unchanged.

**Tests, set before the runs**
([analysis/families_replication.py](analysis/families_replication.py)), those of
section 7 for the one arm, with a 95% interval since one arm is tested:

- **H0:** both species last in at least 150 of the 200 reference episodes.
- **H1:** children reaching independence in the giving arm, summed over the 200
  episodes, are at least 10% more than in the reference (in whole children; not
  met if the reference raised none), and the 95% bootstrap interval of the
  difference per episode (10,000 resamples of seeds, paired by seed) lies above 0.
- **H2:** at most 20 fewer coexisting episodes (of 200) than in the reference.

**Verdict:** replicated only if all three hold. If so, a training plan is written
for the user to approve. If not, section 7's pass stands as not replicated, no
training plan is written, and the line stops until the user decides. No third set
of seeds is run to settle a split result.

**What to expect:** section 7's interval was +1.00 to +3.30 children per episode
around a gain of 2.1; the bar needs about 1.9. A true gain near the estimate
would clear the 10% bar only about half the time, so a failure of H1 here would
not mean the effect is absent, only that it is not reliably above 10%.

Everything above in this section was committed before the runs.

### 8.1 Result: not replicated (H1 not met)

200 episodes per arm, seeds 2000-2199 (commit babbb260 holds the registration;
[analysis/results/families_replication.json](analysis/results/families_replication.json)).

| | Reference | Giving to kin |
|---|---:|---:|
| Children reaching independence per episode | 18.9 | 19.9 |
| Difference from the reference | | +5.6% |
| 95% interval of the difference per episode | | -0.09 to +2.18 |
| Both species last (of 200) | 181 | 186 |
| Energy received per episode | | 33.4 |
| Gifts with no recipient | | 23% |

- **H0: met** (181 of 200).
- **H1: not met.** 3,983 against 3,772 children reached independence (+5.6%;
  4,150 were needed), and the interval includes 0.
- **H2: met** (186 against 181).
- **Verdict: not replicated.** As registered, section 7's pass stands as not
  replicated, no training plan is written, and the line stops until the user
  decides.

**Both sets of seeds together (a description, not a registered test):** 8,147
against 7,507 children over 400 episodes per arm, +8.5%. The amount of energy that
arrived was similar in both sets (35.9 and 33.4 per episode). The pooled estimate
is positive but below 10%; as a description it does not establish a true gain.
Section 7's 11.5% may have been inflated by sampling variation. With frozen
policies and one checkpoint, that is as far as the runs go.

## 9. Training: do the old learn to stay near kin? (pre-registered 2026-12-05)

**Why:** the user chose to train although section 8 did not replicate section 7:
a fixed giving rule gave about 6 to 11% more children at any distance, and nothing
within 100 units, where relatives do not stay together under frozen policies. This
is the first training in this module. It asks one thing: when giving works only at
close range, do predators learn to stay near kin?

**The world (`TRAIN_KIN`):** the family world of section 7 with giving within 100
units (`FAMILIES_GIVE_LOCAL`: a post-fertile predator always hunts, keeps energy
up to 12, and the rest of a catch goes to its nearest grown descendant that is not
post-fertile and within 100 units; what that one cannot hold goes to the next
nearest within 100 units, and what none can hold, or finds nobody, is lost), plus:

- **Kin sense:** five more inputs for predators (zeros for prey): own fertility,
  whether a kin target is alive, and its direction and distance, at any distance.
  The target of a post-fertile predator is its nearest living grown descendant
  that is not post-fertile; of any other predator, its nearest living post-fertile
  ancestor.
- **Reward:** as before 10 at a birth, and now also 10 to the parent and 5 to the
  grandparent, if alive, when a child comes of age. Giving is not rewarded itself.
- Giving is automatic; no give action. Both species are trained from scratch with
  the module's PPO settings (config/config_ppo.py), 3,000 iterations, 14
  simulation workers per run, one policy per species. The check script refuses
  runs with other PPO settings.

**A change from the plan agreed with the user:** the plan said the reward would
move from births to children coming of age. The reward at birth is kept and the
reward at coming of age is added, because a reward that arrives only 1,500 physics
steps (188 decisions) after a birth would be discounted to about 15% and might
leave predators unable to learn to hunt at all, which would say nothing about kin.

**Control (`TRAIN_KIN_CONTROL`):** the same in everything, but what a provider
passes on is lost instead of received. Givers lose the same food, see the same
inputs and get the same rewards; only the arrival of the gift differs.

**Runs:** in pairs of one treatment and one control run, side by side. Pair 1
first; pair 2 only if pair 1 meets both end tests. Launcher:
[train_kin.py](train_kin.py).

**Measures** (checkpoints played by measure_lifespans.py with the run's own
settings; [analysis/kin_training_check.py](analysis/kin_training_check.py)):

- **Near kin:** of the samples (every 100 physics steps) of post-fertile predators
  that have a kin target alive, the share with it within 100 units.
- **Food arrives:** energy received per episode in the treatment run.

**Halfway check (pair 1, checkpoint of iteration 1,500, 100 episodes, seeds
3000-3099):** the pair is stopped, and nothing further is run, if both hold: under
8 energy per episode is received in the treatment run, and its near-kin share is
not above the control's (or cannot be measured).

**End tests per pair (final checkpoints, 200 episodes, seeds 4000-4199):**

- **T1, nearer to kin:** the treatment's near-kin share is above the control's,
  with the 95% bootstrap interval of the difference (10,000 resamples of episodes
  within each arm) above 0. Not met if either run has fewer than 200 samples with
  a kin target alive; a resample that leaves a run without such samples counts as
  the worst case (a difference of -1).
- **T2, food arrives:** at least 15 energy per episode is received in the
  treatment run. (Frozen policies: 5.3 at this range, about 34 without a range.)

**Verdict:** met only if both pairs meet T1 and T2. If pair 1 fails either, pair 2
is not run and the result is not met. **Hard stop** either way: no retuning of
range, rewards, inputs or training length without the user.

**Reported, not tested:** children coming of age, coexistence and populations per
run. With one run per arm in a pair these cannot be tested.

**What to expect:** more likely not met. The reward for staying near kin comes
through children coming of age hundreds of decisions later, and the gain from
giving in sections 7 and 8 was small even without a range. The control's near-kin
share can also rise by itself: kin sense plus shared hunting grounds may keep
relatives together whether or not gifts arrive, in which case T1 fails although
predators are near kin.

**Limits known in advance:** one run per arm in a pair, and training randomness is
not seeded, so a pair's difference can come from the two runs having learned
different ways to hunt; that is why two pairs are required. Trained policies may
make the world non-viable (predators or prey dying out early); few samples then.
The halfway thresholds (8), the end threshold (15) and the range (100) are
choices.

**Seen before registering (disclosed):** a trial of 2 iterations of the control
arm, to test the code path (training, saving, replaying a checkpoint).

Everything above in this section was committed before the runs were started.

### 9.1 Halfway check of pair 1 (2026-12-05, 23:52): runs continue

Iteration 1,500 of each run, 100 episodes per arm, seeds 3000 to 3099
(`analysis/results/kin_training_halfway_pair1.json`).

| | Treatment (gift arrives) | Control (gift lost) |
|---|---:|---:|
| Energy received per episode | 4.1 | 0 |
| Energy offered per episode | 35.9 | 27.9 |
| Share of samples with the old within 100 units of kin | 15.2% | 13.6% |
| Samples of the old with living kin | 10,218 | 9,761 |
| Children coming of age per episode | 24.3 | 24.6 |
| Predator births per episode | 66.4 | 67.4 |
| Episodes with both species at the end | 99 | 96 |

**Kill rule:** not triggered. Too little food arrives (4.1, below 8), but the
treatment's near-kin share is above the control's as a point estimate, and the
rule needs both. The runs continue to 3,000 iterations.

This is an interim reading, not a test. The halfway rule compares point estimates
only; the 1.7-point difference in near-kin share has no interval here and comes
from one run per arm. About 11% of the offered energy arrives. Received energy
would have to rise from 4.1 to 15 for T2 to be met at the end.

**Looks outside the registration (disclosed):** during training, on the user's
questions about ages and coexistence, the iteration-500 checkpoints (20 episodes
per arm) and the iteration-1,040 checkpoints (40 episodes per arm) were replayed
on seeds from 5000. Only ages, causes of death, children's fates, populations and
coexistence were read from them; kin distance and gifts were not. Nothing in the
runs or the tests was changed.

### 9.2 End tests of pair 1 (2026-12-06): not met (T2 fails); pair 2 not run

Final checkpoints (3,000 iterations), 200 episodes per arm, seeds 4000 to 4199
(`analysis/results/kin_training_final_pair1.json`).

| | Treatment (gift arrives) | Control (gift lost) |
|---|---:|---:|
| Share of samples with the old within 100 units of kin | 15.3% | 13.9% |
| Samples of the old with living kin | 20,425 | 19,528 |
| Energy received per episode | 4.4 | 0 |
| Energy offered per episode | 32.1 | 32.1 |
| Children coming of age per episode | 24.3 | 23.5 |
| Predator births per episode | 65.4 | 63.9 |
| Episodes with both species at the end (of 200) | 194 | 196 |

- **T1: met.** The near-kin share is 1.3 points higher in the treatment (95%
  interval +0.4 to +2.2 points; more than 200 samples per arm).
- **T2: not met.** 4.4 energy per episode is received; 15 was needed.
- **Pair 1: not met. Verdict of section 9: not met.** As registered, pair 2 is
  not run, and nothing is retuned without the user.

**Reading (description):**

- The summaries at iteration 1,500 and 3,000 are similar: received energy 4.1
  and 4.4, near-kin share 15.2% and 15.3% (different seeds at the two stages).
- About 14% of the energy the old offer arrives; the rest is not received.
- T1's difference is small and comes from one run per arm. Training randomness
  was not seeded, so it can come from the two runs having learned different ways
  to hunt and is not evidence that the old learned to seek their kin; pair 2,
  which would have addressed this, is not run.
- Children coming of age and births are not tested and differ little.

## 10. Surplus screen: is there enough to give if the old stay good hunters? (pre-registered 2026-12-06)

**Why:** in sections 5 to 9 the old offered 28 to 46 energy per episode, about 3%
of what predators eat (about 1,260 per episode in section 7's reference), and
delivering all of it to kin at any distance raised children coming of age by 6 to
12%. In `AGING` the old lose top speed from 40 (to 60% at 70); human foragers
stay productive into their sixties. Before any further training, this screen
asks whether a best-case giving rule yields a clear gain when the old keep their
speed. It runs while pair 1 of section 9 trains; it uses no file those runs use
and does not touch section 9's tests.

**Worlds** (speed settings passed with `--set` on top of the named settings):

- **vigor (tested):** `FAMILIES`, but predator top speed falls from 60 (step
  6,000) to 60% at 70 (step 7,000), in place of from 40.
- **no decline (reported, a ceiling):** `FAMILIES`, predator top speed never falls.

In each world two arms: the reference (`FAMILIES`, no giving) and giving to kin
(`FAMILIES_GIVE`: the post-fertile keep energy 12 and pass the rest of each catch
to their nearest living grown descendants at any distance, as in sections 7 and
8). A giving arm is compared only with the reference of its own world.

**Runs:** 200 episodes per arm, seeds 6000-6199 (not used before in this module),
frozen BE-01 policies, one batch of four arms.

**Tests, set before the runs** ([analysis/surplus_screen.py](analysis/surplus_screen.py)),
on the vigor world only:

- **H0:** both species last in at least 150 of the 200 reference episodes.
- **H1:** children reaching independence in the giving arm, summed over the 200
  episodes, are at least 20% more than in the reference (in whole children; not
  met if the reference raised none), and the 95% bootstrap interval of the
  difference per episode (10,000 resamples of seeds, paired by seed) lies above 0.
- **H2:** at most 20 fewer coexisting episodes (of 200) than in the reference.

**Verdict:** passed only if all three hold. If passed, a training plan (the old
keep their speed to 60, reward at the end of infancy) is written for the user to
approve; nothing is trained before that. If not passed, no further training on
giving by the old is planned in this world, and the line goes back to the user.
**Hard stop** either way: no second speed setting, bar or seed set is tried to
change the verdict.

**Reported, not tested:** the no-decline world's same three numbers; energy
offered, received and eaten per episode; the share of predator time that is
post-fertile.

**What to expect:** more likely not passed. In sections 7 and 8 about 35 energy
received per episode went with 1 to 2 more children per episode; 20% of about 19
is about 4 children, so the old would have to deliver roughly 70 to 130 energy,
two to four times what they offered there. Keeping speed may also make the old
compete for the same prey as their kin, which would lower the reference less than
it raises gifts, or the reverse.

**Limits known in advance:** the policies were trained without aging, dependents
or giving, so they do not hunt for others; the rule is hard-coded and nothing is
learned; one checkpoint; a pass here is a ceiling for what a learned rule could
reach in this world, not evidence that it would be learned. The bar of 20% and
the age of 60 are choices. The frozen-policy world differs from the trained world
of section 9 (kin sense, other rewards).

Everything above in this section was written before the runs.

### 10.1 Result: screen not passed (H1 not met: +16.3%, bar 20%)

200 episodes per arm, seeds 6000-6199, run 2026-12-06 (commit 4b976516 holds the
registration; [analysis/results/surplus_screen.json](analysis/results/surplus_screen.json)).

| | Vigor: reference | Vigor: giving | No decline: reference | No decline: giving |
|---|---:|---:|---:|---:|
| Children reaching independence per episode | 18.7 | 21.8 | 18.2 | 21.5 |
| Difference from its reference | | +16.3% | | +18.4% |
| 95% interval of the difference per episode | | +2.01 to +4.08 | | +2.33 to +4.34 |
| Both species last (of 200) | 187 | 186 | 190 | 182 |
| Energy offered per episode | | 96.6 | | 128.6 |
| Energy received per episode | | 76.8 | | 106.6 |
| Energy eaten per episode | 1,313 | 1,324 | 1,320 | 1,306 |
| Gifts with no recipient | | 19% | | 16% |

- **H0: met** (187 of 200).
- **H1: not met.** 4,359 against 3,749 children reached independence (+16.3%;
  4,499 were needed). The interval lies above 0.
- **H2: met** (186 against 187).
- **Verdict: not passed.** As registered: no further training on giving by the
  old is planned in this world, the line goes back to the user, and no other
  speed setting, bar or seed set is tried.

**Reading (description, not tested beyond H1):**

- When the old keep full top speed until step 6,000 (age 60) they offer about twice as much as in
  sections 7 and 8 (97 against 44 to 46 energy per episode), about 6% of predator
  intake arrives, and the gain in children is larger than there (+16.3% against
  +5.6% and +11.5%). The interval is clearly above 0, so in this sample a gain is
  present; it is below the registered bar.
- The ceiling world, where speed never falls, gives +18.4% with 107 energy
  received: also below 20% in this reported, untested comparison.
- The comparison across sections is between different seed sets and worlds and
  is not a test of the speed setting.

**Limits:** as registered in advance (frozen policies trained without aging,
hard-coded rule, one checkpoint, bar and age are choices). That a learned rule within 100 units
would deliver less than this any-distance rule is an expectation, not a result.

## 11. Fathers who provision: a best-case screen with two sexes (design agreed 2026-12-06)

**Status:** the design below was agreed with the user on 2026-12-06 and written
down before any code for it existed. The code is built after pair 1 of section 9
has finished (it changes files those runs use). Anything the build or its review
changes is listed in an "amendments" paragraph here before the first run.

**Why:** the old have little to give (section 10: at best +16 to +18% children).
Fertile predators eat about three times as much per unit of time as post-fertile
ones, and in section 4 covering the children's cost gave 69% more children. This
screen asks whether a fixed rule in which fathers pass their surplus to the
mothers of their dependent children yields clearly more children. No training.

**World:** `DEPENDENTS_MAIN` (catch share 0.75, child cost 0.005, aging on,
predators only) plus three rules, all off by default:

- **Two sexes.** A predator is male or female by a fair draw at birth. 8 founders:
  4 males, 4 females.
- **Only females bear.** A fertile female conceives as before (energy 12, spacing
  300, at most 3 children). The father is the nearest fertile male at any
  distance; with no fertile male alive there is no conception. Being near a male
  is not required: that is a later loosening.
- **A carrying mother is slower.** With at least one dependent child her top speed
  is multiplied by a handicap (0.7 or 0.85, chosen by the pilot).

**Arms** (frozen BE-01 policies, 200 episodes each, seeds 8000-8199, one batch):

| Arm | Giving rule | Role |
|---|---|---|
| reference | none | baseline |
| father gives | a male with living dependent children keeps energy 12 and passes the rest of each catch to the mother of his youngest dependent child, at any distance | tested |
| any male gives | every male passes that surplus to the nearest carrying mother | reported |
| father gives, within 100 | the tested rule, only within 100 units | reported |
| father gives, no handicap | the tested rule and its own reference in a world with handicap 1.0 | reported |

**Pilot, before the main runs:** 50 episodes of the reference per handicap, seeds
7000-7049. A handicap is viable if both species last in at least 38 of 50.
Chosen: 0.7 if viable, else 0.85 if viable, else stop (the two-sex world is not
viable under the frozen policies; nothing more is tried).

**Tests, set before the runs:**

- **H0:** both species last in at least 150 of the 200 reference episodes.
- **H1:** children reaching independence in the father-gives arm, summed over the
  200 episodes, are at least 20% more than in the reference (in whole children;
  not met if the reference raised none), and the 95% bootstrap interval of the
  difference per episode (10,000 resamples of seeds, paired by seed) lies above 0.
- **H2:** at most 20 fewer coexisting episodes (of 200) than in the reference.

**Verdict:** passed only if all three hold. If passed, a training plan (giving
within a short range, mate and children in the kin sense, reward at the end of
infancy to both parents) is written for the user to approve; nothing is trained
before that. If not passed, provisioning by fathers stops in this world and goes
back to the user. **Hard stop** either way: no second handicap, bar, keep level or
seed set is tried to change the verdict.

**What to expect:** uncertain; more likely passed than sections 5 to 10. Against
it: only half the adults bear children, so the reference may be thin or not
viable, and with about 8 predators one sex can die out by chance.

**Limits known in advance:** the policies were trained without sexes, aging,
children or giving; a pass is a ceiling, not evidence that fathers would learn to
give or to return to the mother; males that never give stop eating when satiated;
the handicap values, the keep level 12 and the bar of 20% are choices.

**Amendments after the build, before any run (2026-12-06).** The design above is
unchanged; these are the details it left open, as built
([environment.py](environment.py), [analysis/fathers_screen.py](analysis/fathers_screen.py),
[tests/test_sexes.py](tests/test_sexes.py)):

- Founders are female and male in turn; a child's sex is drawn at conception from
  its own random stream.
- A "fertile male" is a living male that is mature and not post-fertile (the same
  age window as for females, the declining years included). His energy plays no
  part, and he pays nothing at a conception.
- The handicap applies from the first move after a conception until the first
  move after the last child has left (come of age, died or been fostered), to
  whoever carries a child, and multiplies the decline of speed with age.
- A giving male catches prey even when satiated, as the old did in sections 5 to
  10: in the father arms while he has a living dependent child, in the any-male
  arm while any other predator carries a child. What the mother cannot hold (the
  energy cap) is lost; in the range arm, all of it when she is beyond 100 units.
  A dead father's children receive nothing.
- Descent lines (ancestors) stay maternal; nothing in this screen uses them.
- The no-handicap world has its own reference, so the batch is six arms. The arms
  are made with `--settings SEXES` plus `--set` per key.
- The viability bars use the rule of section 4 (at least three quarters of the
  episodes): 38 of 50 in the pilot, 150 of 200 in H0. H1 and H2 use section 10's
  code unchanged.
- Seen before the runs (disclosed): two episodes of the tested arm at handicap
  0.7 on seeds 9000 and 9001, to test the command path; both coexisted.

Everything above in this section was committed before the pilot and the runs.

### 11.1 Pilot (2026-12-06): no handicap is viable; the screen stops before the main runs

50 episodes of the reference per handicap, seeds 7000-7049 (commit d606aaf3 holds
the registration and the code; [analysis/results/fathers_pilot.json](analysis/results/fathers_pilot.json)).

| | Handicap 0.7 | Handicap 0.85 |
|---|---:|---:|
| Both species last (of 50; 38 needed) | 21 | 24 |
| Predators die out (of 50) | 29 | 26 |
| Mean predators alive | 4.4 | 4.9 |
| Mean prey alive | 53.6 | 50.8 |
| Predator births | 381 | 493 |
| Children reaching independence | 83 | 142 |
| Share of children that died (cohort) | 78% | 70% |

- **Neither handicap is viable** (21 and 24 of 50; 38 were needed).
- **Verdict: stopped at the pilot.** As registered, the main runs are not made,
  no other handicap, founder number or setting is tried, and provisioning by
  fathers goes back to the user. H0 to H2 were not tested.

**Reading (description):** under the frozen policies the two-sex world with slowed
mothers loses its predators in more than half the episodes, and 70 to 78% of
children die (55% in section 4's world without sexes). The pilot had no arm
without a handicap and none without sexes, so it cannot say how much of this
comes from only half the adults bearing children, from the slowed mothers, or
from one sex dying out by chance. Whether a father's gifts would have rescued the
population was not run: the registration required a viable reference first.

### 11.2 Diagnostic: what breaks viability, the sexes or the handicap? (registered 2026-12-06, before the runs)

Chosen by the user after the pilot. A description, not a test of provisioning:
no verdict of section 11 changes, and H0 to H2 stay untested.

Two runs of 50 episodes, frozen policies (BE-01), the pilot's seeds 7000-7049,
no giving:

| Run | World |
|---|---|
| `fathers_diag_sexes` | `SEXES` (8 founders, two sexes), carrying mothers at full speed |
| `fathers_diag_nosexes` | `DEPENDENTS_MAIN` with 8 founders, no sexes (same-batch reference) |

Viable means, as in the pilot, both species last in at least 38 of 50 episodes.

Reading, fixed in advance:

- Sexes without handicap viable: the handicap (already at 0.85) is what breaks
  the pilot's world.
- Sexes without handicap not viable, no-sexes run viable: two sexes alone break
  it (only half the adults bear, or a sex is lost by chance; the runs do not
  separate these two).
- Neither viable: the cause lies outside sexes and handicap (8 founders or these
  seeds), which would be unexpected.

Hard stop: these two runs only. No further setting is tried and no run with
giving is made without the user.

**Result (2026-12-06):** the world with two sexes met the viability bar in this
run of 50 episodes when carrying mothers keep full speed. Same seeds (7000-7049) as the pilot; the two pilot columns are
repeated for comparison.

| | No sexes, 8 founders | Sexes, no handicap | Sexes, handicap 0.85 | Sexes, handicap 0.7 |
|---|---:|---:|---:|---:|
| Both species last (of 50; 38 needed) | 47 | 41 | 24 | 21 |
| Predators die out (of 50) | 3 | 9 | 26 | 29 |
| Mean predators alive | 8.0 | 6.9 | 4.9 | 4.4 |
| Mean prey alive | 28.7 | 38.5 | 50.8 | 53.6 |
| Predator births | 2,793 | 1,102 | 493 | 381 |
| Children reaching independence | 970 | 488 | 142 | 83 |
| Share of children that died (cohort) | 57% | 49% | 70% | 78% |

- **Reading as registered (first case):** sexes without a handicap met the bar
  (41 of 50). That is consistent with the handicap, already at 0.85, being what
  takes the pilot's world below the bar; with one run per column it is not
  established.
- With two sexes alone the numbers were lower: 41 against 47 episodes, and about
  half the children reaching independence (488 against 970), as expected when
  half the adults bear. The share of children that died was not higher (49%
  against 57%).
- A carrying mother at 85% speed goes with 17 fewer viable episodes (24 against
  41) and less than a third of the children (142 against 488). The frozen
  policies were trained without a handicap, so this says how they fare when
  slowed, not what a mother who had learned under the handicap would do.
- One run of 50 episodes per column, no intervals: a description. Nothing here
  tests whether a father's gifts help.

As registered, nothing further is run without the user.

## 12. Fathers who provision, tested directly: does giving make the slowed-mother world viable? (pre-registered 2026-12-06)

**Why:** section 11 required a viable world without giving before testing the
giving rule, and stopped there. Section 11.2 suggests the handicap is what takes
that world below the bar. A world in which mothers alone do not manage is the
case in which a father's food could matter, so this section tests the rule in
that world without the viability gate. Chosen by the user after 11.2. It is a
new test with its own bars, not a second verdict of section 11, which stays
"stopped at the pilot".

**World:** `SEXES` (8 founders, two sexes, only females bear) with carrying
mothers at 85% speed. Of the pilot's two handicaps this is the milder one; it is
fixed here and 0.7 is not run. Frozen BE-01 policies, no training.

**Arms** (200 episodes each, seeds 8000-8199, never used before; one batch):

| Arm | Giving rule | Role |
|---|---|---|
| reference | none | baseline |
| father gives | a male with living dependent children keeps energy 12 and passes the rest of each catch to the mother of his youngest dependent child, at any distance | tested |
| any male gives | every male passes that surplus to the nearest carrying mother | reported |
| father gives, within 100 | the tested rule, only within 100 units | reported |

The rules are those of section 11 as built and amended there; the code of the
environment is unchanged since commit d606aaf3.

**Tests, set before the runs** (viable: both species last in at least 150 of 200
episodes, the rule of section 4):

- **D0 (premise):** the reference is not viable (fewer than 150).
- **D1:** the father-gives arm is viable (at least 150).
- **D2:** the father-gives arm has more lasting episodes than the reference: the
  95% bootstrap interval of the difference in the share of lasting episodes
  (10,000 resamples of seeds, paired by seed; percentile method, random seed 0)
  lies above 0.

**Verdict:** met only if all three hold. If D0 fails (the reference is viable on
these seeds), the question is not answered as posed and the verdict is "not
met"; the numbers are reported as a description. Children reaching independence,
energy received and the two reported arms are described, not tested.

**After the verdict, hard stop either way.** If met: a training plan (giving
within a short range, mate and children in the kin sense, reward at the end of
infancy to both parents) is written for the user to approve; nothing is trained
before that. If not met: provisioning by fathers stops under the frozen policies
and goes back to the user. No other handicap, keep level, bar or seed set is
tried to change the verdict.

**What to expect:** uncertain. For it: fertile males eat well and the rule has
no distance limit. Against it: in the pilot the population averaged about 5
predators, so a child's father is often dead (his children then receive
nothing), and what a mother cannot hold is lost.

**Limits known in advance:** the reference failing is partly known already
(24 of 50 on other seeds); a pass shows a ceiling under a fixed rule with
unlimited range, not that fathers would learn to give; a giving male also hunts
when satiated (section 11's amendments), so a pass is about hunting more and
passing it on together, not about the transfer alone; the policies were trained
without sexes, aging, children, handicap or giving; the handicap 0.85, the keep
level 12 and the bars are choices; one batch, no replication.

### 12.1 Result (2026-12-06): met (D0, D1 and D2 hold)

200 episodes per arm, seeds 8000-8199, registration and code in commit 62c5afe1
([analysis/results/fathers_direct.json](analysis/results/fathers_direct.json)).

| | Reference | Father gives (tested) | Any male gives | Father gives, within 100 |
|---|---:|---:|---:|---:|
| Both species last (of 200; 150 needed) | 112 | 185 | 178 | 104 |
| Predators die out | 88 | 11 | 7 | 96 |
| Prey die out | 0 | 4 | 15 | 0 |
| Children reaching independence per episode | 3.7 | 15.0 | 18.7 | 3.2 |
| Share of children that died (cohort) | 65% | 34% | 31% | 67% |
| Mean predators alive | 5.1 | 8.2 | 9.3 | 4.9 |
| Mean prey alive | 49.4 | 32.5 | 26.9 | 48.2 |
| Energy offered per episode | 0 | 223 | 314 | 87 |
| Energy received per episode | 0 | 200 | 276 | 5 |

- **D0: holds.** The reference is not viable (112 of 200).
- **D1: holds.** With the father rule both species last in 185 of 200 episodes.
- **D2: holds.** The share of lasting episodes is 36.5 points higher (95%
  interval +29.0 to +44.5 points, paired by seed).
- **Verdict: met.** Under the frozen policies, the slowed-mother world did not
  meet the viability bar without giving and met it with the fixed father rule.

**Reading (description, not tested):**

- Children reaching independence are about four times the reference (15.0
  against 3.7 per episode), and the share of children that die falls from 65% to
  34%.
- The reported comparison shows no additional benefit of paternity: when every
  male gives to the nearest carrying mother the numbers are similar or higher (178 episodes, 18.7
  children), with more episodes in which the prey die out (15 against 4). The
  screen therefore does not show a benefit of giving to one's own children over
  giving to any child.
- Distance appears to matter greatly in this comparison: with the same rule
  limited to 100 units, 5 of 87 energy offered arrives (94% of gifts had no
  recipient) and the arm looks like the reference (104 episodes, 3.2 children).
  This suggests that under these policies fathers are rarely within 100 units
  of the mothers of their children.

**Limits:** a fixed rule with unlimited range, so a ceiling and not evidence
that fathers would learn to give or to return; a giving male also hunts when
satiated, so the tested arm combines more hunting with the transfer and does not
separate them; one
batch, no replication; the handicap 0.85, keep level 12 and the bars are
choices; the policies were trained without sexes, aging, children, handicap or
giving.

**Next, as registered:** a training plan is written for the user to approve.
Nothing is trained and no further arm is run before that.

## 13. Bringing it home: does the father rule still work when he must walk to her? (pre-registered 2026-12-06)

**Why:** in section 12 the father rule made the slowed-mother world viable only
with giving at any distance; limited to 100 units almost nothing arrived. Before
any training, this screen asks whether a father who carries his surplus to the
mother, paying for the walk in time and energy, can do the same. If so, what
training would have to produce is concrete: return to her. Chosen by the user
after 12.1. No training.

**World:** as in section 12 (`SEXES`, carrying mothers at 85% speed, frozen
BE-01 policies).

**The tested rule (new code, off by default):** a male with a living dependent
child takes from a catch only what lifts his own energy to 12; the rest becomes a
load he carries (at most
24, the energy maximum; more is lost). While he has a load his own action is
overridden: he heads for the carrier of his youngest dependent child at top
speed, still catching the prey he touches. Once within 100 units he hands over
the whole load; what she cannot hold is lost. If no such carrier lives any more,
the load is lost. A load costs him nothing beyond the movement itself and does
not feed him.

**Arms** (200 episodes each, seeds 10000-10199, never used before; one batch):

| Arm | Rule | Role |
|---|---|---|
| reference | no giving | baseline |
| brings it home | the rule above | tested |
| father gives, within 100 | section 12's rule with the range, no carrying | reported (lower comparison) |
| father gives, any distance | section 12's tested rule | reported (ceiling) |

**Tests, set before the runs** (those of section 12, with the brings-it-home arm
as the tested one; same code):

- **D0 (premise):** the reference is not viable (fewer than 150 of 200).
- **D1:** the brings-it-home arm is viable (at least 150 of 200).
- **D2:** the 95% bootstrap interval of the difference in the share of lasting
  episodes, brings-it-home minus reference (10,000 resamples of seeds, paired by
  seed; percentile method, random seed 0), lies above 0.

**Verdict:** met only if all three hold; if D0 fails the verdict is "not met"
and the numbers are a description. Children reaching independence, energy
offered and received, and the two reported arms are described, not tested.

**After the verdict, hard stop either way.** If met: the training plan (males
sense the mother of their youngest child, giving only within 100 units, reward
to both parents at the end of infancy, against a control in which the gift is
lost) is written for the user to approve; nothing is trained before that. If not
met: provisioning by fathers stops at section 12's ceiling and goes back to the
user. No other range, load limit, keep level, handicap or seed set is tried to
change the verdict.

**What to expect:** more likely met than not. The arena is 800 by 800 and wraps,
so she is at most about 570 units away and he is faster than a carrying mother;
against it, a walking father does not hunt by his policy, and the load limit
caps what one trip brings.

**Limits known in advance:** the father finds the mother wherever she is,
without having to sense or remember her, and the walk is a hard-coded override,
so a pass is again a ceiling and not evidence that fathers would learn to
return; a giving male hunts when satiated, so the arm combines more hunting with
the transfer; the range 100, the load limit and the bars are choices; one batch.

**Details as built (Codex review, before any run):** he turns towards her from
the move after the catch; delivery is checked every physics step after the
moves and before the costs of that step, so a father can hand over and die in
the same step; his heading uses her position at the moment he moves, which with
simultaneous movement can be her position after her own move in that step (a
difference of one move, left as it is).

### 13.1 Result (2026-12-06): met (D0, D1 and D2 hold)

200 episodes per arm, seeds 10000-10199, registration and code in commit 031212a5
([analysis/results/fathers_home.json](analysis/results/fathers_home.json)).

| | Reference | Brings it home (tested) | Father gives, within 100 | Father gives, any distance |
|---|---:|---:|---:|---:|
| Both species last (of 200; 150 needed) | 109 | 171 | 112 | 189 |
| Predators die out | 91 | 29 | 88 | 9 |
| Prey die out | 0 | 0 | 0 | 2 |
| Children reaching independence per episode | 3.2 | 10.6 | 3.3 | 15.0 |
| Share of children that died (cohort) | 67% | 40% | 66% | 33% |
| Mean predators alive | 5.0 | 7.0 | 4.9 | 8.3 |
| Mean prey alive | 50.1 | 39.6 | 48.6 | 32.4 |
| Energy offered per episode | 0 | 127 | 85 | 226 |
| Energy received per episode | 0 | 120 | 6 | 202 |

- **D0: holds.** The reference is not viable (109 of 200).
- **D1: holds.** With fathers who carry their surplus home both species last in
  171 of 200 episodes.
- **D2: holds.** The share of lasting episodes is 31.0 points higher (95%
  interval +22.0 to +40.0 points, paired by seed).
- **Verdict: met.** Under the frozen policies and a hard-coded walk to the
  mother, the slowed-mother world met the viability bar although food is handed
  over only within 100 units.

**Reading (description, not tested):**

- Walking home lies between the two reported arms: 171 lasting episodes and 10.6
  children per episode, against 112 and 3.3 without the walk and 189 and 15.0
  with giving at any distance. About 94% of what is carried arrives (120 of
  127), where without the walk about 6% did (6 of 85).
- Less is offered than with giving at any distance (127 against 226 per
  episode). A walking father is not hunting by his policy; the walking arm also
  has fewer predators alive.
- The three arms shared with section 12 give similar numbers on these new seeds
  (reference 109 and 112, within 100: 112 and 104, any distance: 189 and 185).
  Both batches use the same frozen policies and code, so this is a repetition on
  other seeds and not an independent replication.

**Limits:** as registered. The walk is a hard-coded override and the father
finds the mother without sensing or remembering her, so this is a ceiling and
not evidence that fathers would learn to return; the arm combines more hunting
with the transfer; there is no arm in which the load is carried home and then
lost, so the screen does not separate the food from the father's presence near
the mother; one batch.

**Next, as registered:** the training plan is written for the user to approve.
Nothing is trained before that.

## 14. Training: does food from fathers reach mothers under learned policies? (pre-registered 2026-12-06)

**Why:** section 13 showed that a hard-coded walk to the mother, with the food
handed over within 100 units, makes the slowed-mother world viable (171 of 200
against 109). The walk was an override. This training removes the override and
asks whether, under learned policies, fathers and the mothers of their children
come together often enough for the food to arrive and to raise more children.
Approved by the user after 13.1.

**The world (`TRAIN_FATHERS`):** `SEXES` (8 founders, two sexes, only females
bear, the father of a child is the nearest fertile male at its conception),
carrying mothers at 85% speed, and:

- **Carrying without steering:** a male with a living dependent child takes from
  a catch only what lifts his energy to 12; the rest is a load (at most 24). He
  moves by his own policy. Whenever he is within 100 units of the carrier of his
  youngest dependent child the whole load is handed over automatically; there is
  no give action. A load does not feed him and is lost if no such carrier lives.
  As before he catches prey also when satiated.
- **Mate sense:** six more inputs for predators (zeros for prey): whether it is
  male, its load, whether it has a mate target alive, and the target's direction
  (two inputs) and distance, at any distance. A male's target is the carrier of
  his youngest dependent child; the target of a predator with dependent children
  is the father of the youngest of them.
- **Rewards (as amended below, before the restart):** to the mother and to the
  father alike, 10 at a conception, 1 each time a dependent child completes a
  year (years 1 to 14) and 10 when it comes of age: 34 each for a child that is
  raised. Nobody else is rewarded for a child. Handing over is not rewarded
  itself.
- Both species are trained from scratch with the module's PPO settings, 3,000
  iterations, 14 simulation workers per run, one policy per species (males and
  females share the predator policy). The check script refuses other settings.

**Control (`TRAIN_FATHERS_CONTROL`):** the same in everything, but what is handed
over is lost instead of received. Fathers lose the same food, both see the same
inputs and get the same rewards; only the arrival of the food differs. The
control's hand-overs measure how much is handed over without it helping anyone.

**Runs:** in pairs of one treatment and one control run, side by side. Pair 1
first; pair 2 only if pair 1 meets all end tests. Launcher:
[train_kin.py](train_kin.py) (arms `fathers_treatment`, `fathers_control`).

**Measures** (checkpoints played by measure_lifespans.py with the run's own
settings; [analysis/fathers_training_check.py](analysis/fathers_training_check.py)):
per episode, the energy handed over (the loads given to a mother within range,
arriving or not), the energy received, and the children coming of age.

**Early check (pair 1, checkpoint of iteration 1,000, 100 episodes, seeds
11000-11099):** the pair is stopped, and nothing further is run, if both hold:
under 15 energy per episode is received in the treatment run, and the treatment
does not hand over more than the control. (In section 9 nothing changed between
iteration 1,500 and 3,000, so this check comes earlier.)

**End tests per pair (final checkpoints, 200 episodes, seeds 12000-12199):**

- **F1, food arrives:** at least 40 energy per episode is received in the
  treatment run. (Section 13, frozen policies: about 6 without the walk, 120 with
  the hard-coded walk.)
- **F2, more is handed over than without a benefit:** energy handed over per
  episode, treatment minus control, with the 95% bootstrap interval (10,000
  resamples of seeds, paired by seed; percentile method, random seed 0) above 0.
- **F3, more children:** children coming of age per episode, treatment minus
  control, same interval above 0.

**Verdict:** met only if both pairs meet F1, F2 and F3. If pair 1 fails any,
pair 2 is not run and the result is not met. **Hard stop** either way: no
retuning of range, rewards, inputs, handicap or training length without the user.

**Reported, not tested:** coexistence, populations and births per run.

**What to expect:** uncertain; more likely met than section 9, more likely not
met than met. For it: the food matters much more here (section 13), the father
is told where the mother is, and what he has to learn is one thing, to go to her
when loaded. Against it: his own reward for it comes only when the child comes
of age, up to 188 decisions later; the father is whoever was nearest at the
conception, so the reward for the birth itself goes to males for being near
females, in both arms, which can raise hand-overs in the control too and make F2
fail although fathers are near; and trained mothers may manage alone, making F3
fail.

**Limits known in advance:** one run per arm in a pair and training randomness
is not seeded, so a pair's difference can come from the two runs having learned
different ways to hunt; that is why two pairs are required. The bootstrap pairs
episodes by seed although the two arms play different policies; it covers
episode-to-episode variation only, not run-to-run variation. Trained policies
may make the world non-viable. The hand-over is automatic and the mate's
position is given, so a pass shows food arriving under learned movement, not
learned giving or recognition. Mothers sense the father too and can go to him,
and more surviving families or better hunting also raise hand-overs: the tests
do not tell who closes the distance, so a pass is not evidence that fathers in
particular learned to return. A son who comes of age and is the father of a
conception in that same step is not paid the birth reward for it (he has not
acted yet). The bars (15, 40), the range, the load limit and the rewards are
choices.

**Seen before registering (disclosed):** a trial of 2 iterations of the control
arm and 4 replayed episodes of it, to test the code path.

**Amendment (2026-12-06, 20:25), by the user's decision: yearly rewards, and the
runs restarted.** The runs of pair 1 started at 19:17 under the first version of
the rewards (10 at a conception and 10 at a coming of age to both parents, 5 to
the mother's mother; commit bd8f7666). The user then asked why a father is not
rewarded more often, and chose to restart with a reward of 1 to each parent for
every year a dependent child completes, and without the 5 to the mother's
mother. Reason: under the first version a father's own reward for a child's
survival came only at its coming of age, up to 188 decisions later.

- The first runs were stopped at iterations 80 and 81 of 3,000. No checkpoint of
  them was played and no measure of this section was computed; all that was seen
  was the training log's mean return per policy, which rose in both arms. Their
  folders (`runs/aging_continuous_2026-12-06_19-17-23_754090` and
  `..._19-17-29_220480`) are kept and not used.
- Changed: the two reward settings (`reproduction_predator_yearly_reward` 1.0,
  `reproduction_predator_independence_reward_grandparent` off). The yearly reward
  goes to the predator carrying the child and to its father if alive; a child
  that dies pays nothing further.
- Unchanged: the world, the inputs, the control (same rewards, food lost), the
  early check, F1 to F3, the verdict rule, the seeds and the hard stop.
- An added expectation: the yearly reward pays for a living child whether or not
  the father helped, in both arms; only the difference his food makes to a
  child's survival can teach him to return.

The restarted runs are pair 1 of this section.

**Amendment (2026-12-08, 18:25), by the user's decision: pair 2 is decided at
iteration 1,000.** Pair 2 was started at 12:17 as registered (14.2). At 18:22 it
stood at iterations 469 (treatment) and 545 (control), with the full 3,000 some
29 to 34 hours away. The user asked whether so much training is worth it when
the curves show no progress after iteration 100, and chose to decide pair 2 at
iteration 1,000.

- **Changed:** for pair 2 only, F1, F2 and F3 are computed on the checkpoints of
  iteration 1,000 instead of the final ones (check stage `final_at_1000`). Both
  runs are stopped once those checkpoints are played.
- **Unchanged:** the three tests and their bars, 200 episodes, seeds
  12000-12199, the bootstrap, the settings of both arms, and the hard stop.
- **How the verdict is worded:** if pair 2 meets F1 to F3 at iteration 1,000 the
  section is "met under the amended rule", not "met": the two pairs are then
  judged at different lengths of training (3,000 and 1,000 iterations). If pair
  2 fails any, the section is not met.
- **What was known when this was chosen (so the choice is not blind):** all of
  pair 1's results (14.1 to 14.3), including that pair 1's early check at
  iteration 1,000 already had 130 energy received, 69 more handed over than the
  control (56 to 82) and 4.5 more children (2.8 to 6.2; the two intervals
  computed after the fact for the user, same bootstrap, 100 episodes). The
  shortening was therefore chosen knowing that pair 1's sample at that point
  (100 episodes, other seeds than the end tests) met the three numerical bars;
  that is not the registered end test and does not establish that it would
  have been passed there. Of pair 2, the training log's returns were seen, and its hand-over
  curves (20 episodes per point, seeds 13000-13019) had been shown in
  TensorBoard from 18:06 on, up to iterations 400 and 500; their values were not
  read when the amendment was written and were not part of the reasons.
- **What is lost:** whether pair 2 would differ later in training. In pair 1 the
  control's hand-overs and children still fell after iteration 1,000, which
  widened the gap; in pair 2 the shortening could change the outcome in either
  direction.

### 14.1 Early check of pair 1 (2026-12-07): the pair continues

Checkpoints of iteration 1,000, 100 episodes each, seeds 11000-11099
([results/fathers_training_early_pair1.json](analysis/results/fathers_training_early_pair1.json)).

| Per episode | Treatment (food arrives) | Control (food is lost) |
|---|---:|---:|
| Energy received | 130.4 | 0 |
| Energy handed over | 150.6 | 81.7 |
| Energy carried to a hand-over or lost | 169.4 | 117.5 |
| Children coming of age | 22.9 | 18.4 |
| Predator births | 45.0 | 37.5 |
| Mean predators alive | 10.2 | 8.8 |
| Mean prey alive | 48.8 | 57.0 |
| Episodes in which both species last | 93 of 100 | 96 of 100 |

**Kill rule:** not triggered. The treatment receives 130.4 energy per episode
(the line is 15) and hands over more than the control (150.6 against 81.7).
Either one alone would have kept the pair running. Both runs continue to
iteration 3,000.

**What this does and does not say.** The early check has no test other than the
kill rule; the differences above carry no interval and are one run per arm. The
control hands over 81.7 per episode although nothing arrives there, so a large
part of the hand-overs happens without any benefit teaching it. The treatment
also has more predators alive, which could contribute to more hand-overs, and the
numbers do not tell whether fathers go to mothers or mothers to fathers. Whether
F1 to F3 are met is decided at the final checkpoints only.

**Seen outside the registration (disclosed).** Asked by the user whether food
was already handed over, the checkpoints of iterations 230 and 700 of both runs
were played for 20 episodes each (seeds 13000-13019, not the registered seeds;
results not kept in the repository). Energy handed over per episode, treatment
against control: 201 against 135 at iteration 230, and 171 against 93 at
iteration 700; received in the treatment: 166 and 141. Nothing was changed after
these looks, and they decide nothing.

### 14.2 End tests of pair 1 (2026-12-08): F1, F2 and F3 met; pair 2 follows

Final checkpoints (iteration 3,000), 200 episodes each, seeds 12000-12199
([results/fathers_training_final_pair1.json](analysis/results/fathers_training_final_pair1.json)).

| Per episode | Treatment (food arrives) | Control (food is lost) |
|---|---:|---:|
| Energy received | 112.9 | 0 |
| Energy handed over | 129.3 | 64.2 |
| Energy carried to a hand-over or lost | 144.9 | 91.9 |
| Children coming of age | 21.0 | 14.3 |
| Predator births | 42.4 | 30.6 |
| Mean predators alive | 9.4 | 7.4 |
| Mean prey alive | 52.0 | 66.0 |
| Episodes in which both species last | 193 of 200 | 180 of 200 |

| Test | Bar | Result | |
|---|---|---|---|
| F1, food arrives | at least 40 energy received per episode | 112.9 | met |
| F2, more handed over than without a benefit | difference above 0 | +65.1 (57.0 to 73.1) | met |
| F3, more children | difference above 0 | +6.7 (5.4 to 8.0) | met |

**Pair 1 meets all three end tests.** By the registered rule the section's
verdict is still open: it is met only if pair 2 meets them too. Pair 2 is run
next, with nothing changed.

**Reported, not tested.** Both worlds are viable (193 and 180 of 200 episodes
with both species lasting; the bar of earlier sections is 150). In every episode
that did not last, the predators died out: 7 in the treatment, 20 in the
control. The share of dependent children that die is 41% in the treatment and
45% in the control; the larger part of the difference in children raised goes
with more births (42.4 against 30.6).

**What this does and does not say.** In this pair, under learned movement, food
from fathers reaches mothers, more is handed over where it arrives than where it
is lost, and more children are raised there. It is one run per arm: the
intervals cover episode-to-episode variation only, and the difference can come
from the two runs having learned different ways to hunt. The treatment has more
predators alive, which could contribute to more hand-overs. As registered, a
pass shows food arriving under learned movement, not learned giving or
recognition. Whether loaded fathers move toward the mother was measured
separately (14.3).

**Level over training.** In the looks disclosed below, the treatment's energy
handed over per episode was about as high at iteration 100 (184) as later (110
to 190 throughout); the control's fell from about 115 to 135 early to about 50
to 65 from iteration 2,100 on. The gap between the arms grew mainly because the
control fell, not because the treatment rose.

**Seen outside the registration (disclosed).** Besides the looks named in 14.1:
from 2026-12-07 on, at the user's request to see handing over in TensorBoard,
every 100th checkpoint of both runs was played for 20 episodes (seeds
13000-13019; [analysis/handover_tensorboard.py](analysis/handover_tensorboard.py))
and the means were shown as curves and reported to the user during training,
including the treatment's final checkpoint before the end tests ran. Section
14.3 was registered and its treatment half played before the end tests ran.
Nothing of the registered tests, seeds or settings was changed after any of
these looks.

### 14.3 Measurement: do loaded fathers head for the mother? (registered 2026-12-08, before it is run)

**Why:** the tests of this section cannot tell whether fathers go to the mother
or are simply near her (limits above). The curves seen during training (14.1 and
the looks disclosed there and in 14.2) were level from iteration 100 on, which
fits fathers being near by chance. This measurement asks directly whether a
father's movement differs when he carries a load. It needs no training and
changes no test or verdict of this section. Proposed to the user as the step
before choosing what to change next.

**What is played:** the final checkpoints of pair 1, treatment and control, each
with its own settings, 50 episodes, seeds 14000-14049
([analysis/fathers_return.py](analysis/fathers_return.py)).

**What is measured:** at every decision, for each male whose mate target (the
living carrier of his youngest dependent child) is more than 100 units away:
over that decision, his displacement along the direction to where she was, per
physics step, as a share of the predators' top speed (1: straight at her at full
speed, as the override of section 13 did; 0: no net approach; below 0: away).
The same for her toward him. Decisions are split by whether he carried a load at
their start, and by the distance at their start (100 to 200, 200 to 400, over
400). Decisions in which either dies are left out.

**Reading, fixed in advance:**

- **Loaded fathers head for the mother** only if both hold in the treatment,
  each with its 95% bootstrap interval above 0 (10,000 resamples of episodes,
  percentile method, random seed 0): (a) the loaded fathers' mean speed toward
  her, over all their decisions; and (b) that speed minus the unloaded fathers',
  per distance band, the bands weighted by the loaded decisions in them. A band
  without loaded or without unloaded decisions cannot be compared and is left
  out of (b); the loaded decisions left out are reported, as are resamples in
  which a number is undefined. Otherwise this is not shown.
- **Reported beside it, not tested:** how near to 1 the loaded fathers' speed
  toward her is, the same two numbers in the control,
  the mothers' speed toward the father, and the share of decisions with a load.

**Limits known in advance:** one run per arm. A loaded father has just caught
prey and an unloaded one may have just left the mother, so the two differ in
more than the load; the distance bands take out only part of that. A difference
in the treatment that is also there in the control does not by itself show
learning from the food arriving (the control's fathers get the same rewards and
inputs), and the two runs may reach similar numbers in different ways. The measure is
net approach over one decision of 8 steps, not whether he arrives. The first
version of the script (before a review by Codex changed the reading rule to the
one above) was tried on 2 episodes of the treatment's checkpoint of
iteration 100 (seeds 1 and 2) to test the code path.

**No decision is tied to it.** It informs the choice of a next step, which is
the user's.

**Result (2026-12-08): shown, and small.** Both parts of the reading hold in the
treatment ([results/fathers_return_pair1.json](analysis/results/fathers_return_pair1.json);
50 episodes per arm, no decisions left out, no undefined resamples).

| Father's speed toward the mother (share of top speed) | Treatment | Control |
|---|---:|---:|
| Loaded, all decisions over 100 units away | 0.094 (0.088 to 0.100) | 0.041 (0.036 to 0.045) |
| Loaded minus unloaded, same distances | 0.036 (0.029 to 0.043) | 0.013 (0.007 to 0.020) |
| Share of his decisions with a load | 24% | 45% |

| By distance at the start | Treatment, loaded | Treatment, unloaded | Control, loaded | Control, unloaded |
|---|---:|---:|---:|---:|
| 100 to 200 | 0.084 | 0.036 | 0.034 | 0.000 |
| 200 to 400 | 0.101 | 0.070 | 0.041 | 0.032 |
| Over 400 | 0.101 | 0.095 | 0.048 | 0.039 |
| Decisions (the three bands) | 16,662 / 25,181 / 1,871 | 53,856 / 47,052 / 2,469 | 10,467 / 35,812 / 8,755 | 19,206 / 34,770 / 6,178 |

- **(a) Loaded fathers approach her:** 0.094 of top speed in the treatment, the
  interval above 0. That is about a tenth of the straight walk at full speed
  that section 13 imposed.
- **(b) More than unloaded fathers:** by 0.036, the interval above 0. The
  difference is largest near her (100 to 200 units: 0.084 against 0.036) and
  almost gone beyond 400 units.
- **Control:** the same two numbers are also above 0 there, at less than half
  the size (0.041 and 0.013), although nothing arrives in the control. The
  control's fathers carry a load in 45% of their decisions against 24% in the
  treatment, which is consistent with, but does not establish, loads being
  handed over sooner in the treatment.
- **Mothers:** in most cells the mother's speed toward the father is slightly
  below 0 (between -0.07 and 0.03) in both arms; the numbers give no sign that
  mothers close the distance.

**What this does and does not say.** In this one treatment run, fathers that
carry a load move toward the mother of their youngest child more than fathers
without a load, and more than loaded fathers do in the control run. The movement
is weak: about 9% of a direct walk. Unloaded fathers also approach her on
average, in both arms, so part of the approach is not tied to the load. With one
run per arm, the difference between the arms can come from the two runs having
learned different ways to move and hunt, and is not evidence that the arriving
food taught it. The measure is net approach over single decisions; it does not
show how often a loaded father reaches her.

### 14.4 Pair 2 at iteration 1,000, and the verdict (2026-12-09): met under the amended rule

Pair 2, checkpoints of iteration 1,000 (amendment of 2026-12-08), 200 episodes
each, seeds 12000-12199
([results/fathers_training_final_at_1000_pair2.json](analysis/results/fathers_training_final_at_1000_pair2.json)).
Both runs were stopped after the check, at about iteration 1,010.

| Per episode | Treatment (food arrives) | Control (food is lost) |
|---|---:|---:|
| Energy received | 121.9 | 0 |
| Energy handed over | 141.2 | 87.7 |
| Energy carried to a hand-over or lost | 161.3 | 124.7 |
| Children coming of age | 23.2 | 19.7 |
| Predator births | 45.8 | 40.5 |
| Mean predators alive | 10.0 | 9.1 |
| Mean prey alive | 50.5 | 52.8 |
| Episodes in which both species last | 192 of 200 | 194 of 200 |

| Test | Bar | Pair 1 (iteration 3,000) | Pair 2 (iteration 1,000) |
|---|---|---|---|
| F1, food arrives | at least 40 energy received per episode | 112.9, met | 121.9, met |
| F2, more handed over than without a benefit | difference above 0 | +65.1 (57.0 to 73.1), met | +53.5 (44.7 to 62.3), met |
| F3, more children | difference above 0 | +6.7 (5.4 to 8.0), met | +3.5 (2.4 to 4.8), met |

**Verdict of section 14: met under the amended rule.** Both pairs meet F1, F2
and F3; pair 2 was judged at iteration 1,000 instead of 3,000, by a choice made
with pair 1's results known. It is not the verdict "met" as first registered.

**Reported, not tested.** Pair 2's two worlds last about equally often (192 and
194 of 200), unlike pair 1 at iteration 3,000 (193 and 180). The share of
dependent children that die is 40% in the treatment and 43% in the control.
Pair 2's differences are close to pair 1's at the same iteration (14.1: 151
against 82 handed over, 22.9 against 18.4 children; 100 episodes, other seeds)
and smaller than pair 1's at iteration 3,000.

**What the section shows, and what it does not.**

- In two pairs of runs, with fathers moving by a learned policy and no steering
  rule, food from fathers reached mothers (113 and 122 energy per episode), more
  was handed over where the food arrives than where it is lost, and more
  children were raised there.
- The worlds were viable under trained policies in all four runs (180 to 194 of
  200 episodes), with carrying mothers slowed to 85%.
- It does not show that the arriving food taught fathers to return. In pair 1
  the treatment's hand-overs were as high at iteration 100 as later, and the gap
  grew because the control fell. Loaded fathers moved toward the mother only
  weakly (14.3: 9% of a direct walk; measured in pair 1 only).
- The control hands over 64 to 88 energy per episode with no benefit, so much of
  the handing over happens without being useful to anyone; fathers are within
  100 units of the mother often enough for it.
- The hand-over is automatic, the mate's position is given, the father is
  whoever was nearest at the conception, and children are carried by the mother
  for 15 years: the result is about food arriving in this pre-arranged setting,
  not about giving, recognition or pairing being learned.
- Two pairs, judged at different lengths of training; intervals cover
  episode-to-episode variation within a pair only.

**Seen outside the registration (disclosed).** At the user's request pair 2's
hand-over curves were shown in TensorBoard from 2026-12-08 18:06 on (every 100th
checkpoint, 20 episodes, seeds 13000-13019), up to iteration 1,000. Their values
were not read by the assistant before the check ran, and nothing was changed
after the amendment.

**Hard stop.** Nothing further is run in this section. Options raised with the
user for a next step, none chosen: a reward at the hand-over, separate policies
for males and females, a smaller hand-over range, a home base where the child
stays, a lasting pair, a stronger handicap.

## 15. Pair bonding, step 2: do providers father more children when mothers return to them? (pre-registered 2026-12-08; passed 2026-12-09)

**Status: agreed with the user on 2026-12-08 (about 20:40 CET), before any code for it existed and before any
run** (commits 99ea89c9 draft, 762a5550 agreed; the text stood in `PREREG_PAIR_BONDING_SCREEN.md` until the
build and is moved here unchanged, without its build notes). The user also decided: the code is built after
the training runs of section 14 (pair 2) have finished, and courtship feeding (giving before a female's first
child) is left for a later step. The draft was revised once after a Codex review (gpt-6.1-sol, medium), before
the agreement: the father rule, the counts, the statistic and its handling of zero counts, the founders' kinds
and the wording of the verdicts were made exact. Step 1 of this line is in the sibling repository
(`EvolvedCooperation/pair_bonding/gavrilets2012`).

#### Why

Sections 12 to 14 showed that food from fathers raises the number of children that grow up, and that under
training some of it arrives. They did not ask which males gain by it. In this world the father of a child is
the nearest fertile male when the mother conceives. A male that keeps all his food can be that male as
easily as one that brings food home, so nothing ties a male's giving to his own number of children. The
first module on this question (`predator_sexual_reproduction`) had the same gap.

Step 1 rebuilt the model of Gavrilets (2012) in the sibling repository
(`EvolvedCooperation/pair_bonding/gavrilets2012`, RESULTS.md there). Three of the four runs in the paper's
Figure 1 were reproduced and the fourth was unfinished, so the replication was not met in full; the user
chose to go on. (Wording corrected 2026-12-17: the paper's supplement shows 162 runs, and the rebuild is slower
than the paper; see section 4 there.) What step 1 showed in that abstract model: weak males switch to provisioning even without
female choice, and provisioning spreads to most males only when females end up with, and stay faithful to,
the males that provision them.

This screen asks the matching question here, without training: **in a population with both kinds of male,
does a provider father more children that grow up than a keeper, and is his lead larger when the male who
fed a mother fathers her next child?** The screen tests a rule that assigns the father; it does not make
mothers move or choose among males. If providers do not come out ahead under these fixed rules, step 3 is
not built. That would be the agreed stop, not proof that no other policies or rules could give providers a
lead.

#### World

`SEXES` with carrying mothers at 85% speed, frozen BE-01 policies, as in sections 12 and 13. Two rules are
added, both off by default.

**Two kinds of male.** Every male is a provider or a keeper for life.

- A **provider** follows section 13's tested rule unchanged ("brings it home"): while he has a living
  dependent child he also hunts when satiated, takes from a catch only what lifts his own energy to 12,
  carries the rest (at most 24) to the carrier of his youngest dependent child at top speed, and hands it
  over within 100 units.
- A **keeper** never gives: he behaves as every male does in section 13's reference.
- The kind is not inherited. Two of the four founding males, drawn at random from a random stream of its
  own, are providers; the draw depends on the seed only, so it is the same in both arms. A son's kind is a
  fair draw at conception from that stream. The kinds are balanced among founders and half and half in
  expectation among sons; the numbers that count (below) are reported.

**Who the father is.** One rule per arm:

- **Nearest** (as in sections 11 to 14): the nearest fertile male when she conceives.
- **Returns:** the male who most recently handed her food that she received (more than 0), if he is alive
  and fertile at that moment, at any distance. Otherwise the nearest fertile male, as above.

Details of the returns rule:

- Each female remembers one male: the last one from whom she received more than 0. A hand-over of which she
  could hold nothing does not count. The memory does not expire and is not used up by a conception. If that
  male is dead or no longer fertile when she conceives, the nearest fertile male is the father; earlier
  givers are not looked up.
- Fostering is off in this world, so the carrier of a child is its mother, and only a male with a dependent
  child of his own with her can hand her food. A female's first child therefore has the nearest male as
  father in both arms.
- A provider keeps feeding only the mother of his youngest dependent child, whatever the memories say. He
  can thus stay remembered by a mother he no longer feeds.
- A hand-over earlier in the same step counts at a conception later in that step. If two males hand over to
  her in one step, the later in the environment's order is remembered.

Nothing else differs between the arms.

#### Arms

300 episodes each, one batch, new seeds (20000-20299; confirmed unused at build time, otherwise the next
free block of 300 and stated in the amendments).

| Arm | Males | Father of a child | Role |
|---|---|---|---|
| nearest | providers and keepers | nearest fertile male | comparison |
| returns | providers and keepers | the male who last fed her, else nearest | tested |

#### What is measured

The outcome is what is observed within an episode, not lifetime success: a child that is still dependent
when the episode ends is counted as unresolved, apart from the children that died, and not as grown up.

- A male **counts** once, from the first step in which he could be a father under the environment's rule
  (alive, mature, not post-fertile). Founders count; a male that never fathers a child counts; a son that
  dies before maturity does not.
- For each arm and kind, summed over all episodes of the arm: C, the children fathered by males of that
  kind that reach independence within their episode (also when the father has died by then), and M, the
  males of that kind that count.
- The **provider lead** of an arm: R = (C of providers / M of providers) / (C of keepers / M of keepers),
  from the summed counts, not an average of ratios per episode.
- The **gain from returning**: Q = R of the returns arm / R of the nearest arm.

Intervals: 95% bootstrap, percentile method, 10,000 resamples, random seed 0. One resample draws 300 seeds
with replacement, uses the same seeds in both arms, and recomputes every sum and ratio. If R or Q cannot be
computed (a zero count) in the data or in any resample, the test it belongs to is "not answered"; no
resample is dropped and nothing is added to the counts.

#### Tests, set before the runs

- **P0 (enough to measure):** in each arm, each kind of male fathers at least 100 children that reach
  independence, summed over the 300 episodes. This is a floor on the number of events, not a guarantee of
  power. If P0 fails the verdict is "not answered" and the numbers are a description.
- **P1 (providers lead under the returns rule):** R of the returns arm is at least 1.20 and its interval
  lies above 1.
- **P2 (the returns rule adds to the lead):** the interval of Q lies above 1.

**Verdict: passed only if P0, P1 and P2 hold; "not answered" if P0 fails or a test cannot be computed; "not
passed" otherwise.** If P1 holds and P2 does not, the report reads: providers lead under the returns rule;
an added lead over the nearest rule was not established. That is not evidence that returning has no effect,
and it does not show why providers lead (the provider kind also hunts and moves differently). It does not
support building choice into step 3.

Reported and not tested:

- R of the nearest arm with its interval;
- the same measures for founders and for later-born males separately, and per step in which a male could be
  a father instead of per male;
- how many episodes contribute children of each kind, and the largest share of C that comes from one
  episode and from one father;
- children unresolved at the end of the episode, by the father's kind;
- episodes in which both species last; children reaching independence per episode; energy handed over and
  received;
- the share of conceptions decided by the memory; the share of second and later children with the same
  father as the child before;
- mean lifespan and mean number of conceptions per male, by kind.

#### After the verdict: hard stop either way

- **Passed:** a design for step 3 (the kind of male and the mother's rule become heritable, learning only
  for movement) is written for the user to approve. Nothing is built or run before that.
- **Not passed or not answered:** the line goes back to the user. No other range, keep level, handicap,
  bar, seed set or rule for the father is tried to change the verdict. A failure is the agreed stop for
  this world and these policies; it does not show that providers could not lead under other policies or
  under evolution.

#### What to expect

Uncertain, and P2 is the harder test.

- For providers: their children are fed more, and in section 13 feeding cut the share of children that died
  from 67% to 40%.
- Against providers: they give away what a keeper eats, and they walk instead of hunting by their policy.
  With about 5 to 8 predators alive, a count of children per male is noisy.
- Against P2: the nearest rule may already favour providers. A provider hands his food over within 100
  units, and that food can lift her to the energy at which she conceives while he is still the nearest
  male. If so, the lead is there in both arms and returning adds little.

#### Limits known in advance

- **This is a rule that makes the male who fed her the father of her next child, not courtship and not a
  behaviour.** The rule works at any distance; nobody has to find anybody. P2 measures the whole effect of
  that rule, including what it changes in births, in whom providers feed, and in the numbers of predators
  and prey. Food received earlier plays no part before a female's first child. Whether giving before any
  child (courtship feeding) can work as a sign of later provisioning is left for a later step.
- **Paternity is certain here.** Each child has one father and no other male can father part of a litter.
  In Gavrilets' model the male's problem is that others father the offspring he feeds; here the cost of
  providing is food and time. A pass or a failure says nothing about that model.
- **Males differ only in kind.** Gavrilets' result needs males of unequal strength; here all males hunt
  with the same policy and ability.
- The kind is drawn at random and not inherited, so the screen measures the lead at about equal numbers of
  both kinds, not whether providers would spread from being rare.
- The count is per male that reaches the age at which he can be a father, within one episode: sons that die
  young are left out, a male that matures late in an episode counts as much as a founder, and children
  conceived late cannot grow up in time. The two arms can differ in how long episodes last, so they can
  differ in this as well.
- Fixed rules under policies trained without sexes, children, handicap or giving: a ceiling, not evidence
  that giving or returning would be learned. The walk to the mother is a hard-coded override.
- A provider with a dependent child hunts when satiated and a keeper does not, so the provider kind
  combines more hunting with the transfer.
- The range 100, the keep level 12, the handicap 0.85, the bar 1.20 and the 100 children of P0 are choices.
  One batch, no replication.

### 15.1 Build and amendments (2026-12-09, before the registered run)

Built after section 14.4's verdict, when no training run used the code any more. Nothing in the registered
design, arms, seeds, measures, tests or bars was changed. What the build fixed where the text left a choice,
and what else has to be disclosed:

- **Settings, both off by default:** `predator_male_kinds` (needs the "father" rule) and
  `predator_father_choice` ("nearest" or "last_giver"). With both off the environment plays as before (all
  earlier tests pass unchanged; the only addition without them is two records per episode).
- **The kinds' random stream** is seeded with the episode seed + 4. The founders' draw is the first use, so it
  is the same in both arms; a son's kind is drawn at his conception (daughters draw nothing). After the first
  conception that differs between the arms, the stream is used in a different order in each arm.
- **"Could be a father"** is checked once per physics step, at the moment births are decided, with the rule
  the environment itself uses for a father (male, alive, mature, not post-fertile). A male counts from the
  first such step; the number of such steps is the "per step" measure.
- **The father's kind of a child** is the kind of the male recorded as father at the conception. A child's
  fate is joined to its conception by mother and step of birth (unique: fostering is off).
- **Zero counts:** R cannot be computed when an arm has no counted male of a kind or no independent child of
  keepers; Q cannot be computed when either R cannot, or when R of the nearest arm is 0. R of 0 (no child of
  providers) is a number.
- **Memory share:** two numbers are reported: the share of conceptions in which the father is the male the
  mother remembered, and the share in which he is not the nearest fertile male (only then did the rule change
  the father).
- **Lifespan by kind** is reported as the mean age at death of counted males that died within the episode,
  with their number, and the mean number of steps as a possible father per counted male.
- **Seeds 20000-20299** were unused in this module at build time.
- **Seen before the registered run (disclosed):** to test the run script, 4 episodes per arm were played with
  seeds 20000-20003, which are part of the registered block. Printed per episode: length, outcome, numbers of
  counted males, conceptions, conceptions by memory and transfers, and the founders' kinds. No count of
  children by kind and no ratio was computed or looked at. The registered run plays all 300 seeds anew; with
  frozen policies and fixed seeds those 4 episodes come out the same.
- **Commands:** per arm `measure_lifespans --settings SEXES --set dependency_carry_speed=0.85
  --set predator_father_provisioning="father" --set predator_father_provisioning_keep=12.0
  --set predator_father_provisioning_range=100 --set predator_father_provisioning_carry=true
  --set predator_male_kinds=true --set predator_father_choice="nearest"` (or `"last_giver"`)
  `--episodes 300 --seed 20000 --out analysis/results/pair_bonding_<arm>.json`, then
  `python -m ...aging_family_provisioning.analysis.pair_bonding_screen` (refuses summaries with other settings,
  checkpoint or seeds). Tests: `tests/test_pair_bonding.py`.
- **Review:** Codex (gpt-6.1-sol, medium) reviewed the code, the tests and this section before the run and
  found no defect that could change a verdict; it compared the environment with both settings off against
  the previous commit (nine episodes, identical). Of the test gaps it listed, one was closed before the run:
  the analysis now checks for every episode that conceptions, fathers, kinds and children's fates fit
  together, and refuses the data otherwise. Not added: tests of the exact boundaries of the bars, and a
  comparison of the full provider behaviour with section 13's rule beyond the shared code path.

### 15.2 Result (2026-12-09): passed (P0, P1 and P2 hold)

Code: commit of 15.1 (the build). Run on 2026-12-09, 00:29 to 00:36 CET, both arms in one batch, 300 episodes
each, seeds 20000-20299. Summaries: `analysis/results/pair_bonding_nearest.json`,
`pair_bonding_returns.json`; verdict and reported measures: `analysis/results/pair_bonding_screen.json`. The
analysis's check of every episode's records (15.1) raised nothing.

| | nearest (comparison) | returns (tested) |
|---|---|---|
| Counted males: providers, keepers (M) | 1,169, 1,148 | 1,130, 1,123 |
| Children reaching independence: of providers, of keepers (C) | 1,347, 787 | 1,376, 634 |
| Per counted male: providers, keepers | 1.15, 0.69 | 1.22, 0.56 |
| **Provider lead R** (95% interval) | 1.68 (1.51 to 1.87) | **2.16 (1.91 to 2.45)** |
| **Gain from returning Q** = R returns / R nearest | | **1.28 (1.18 to 1.40)** |

- **P0 (at least 100 children per kind and arm): holds** (the smallest count is 634).
- **P1 (R of the returns arm at least 1.20, interval above 1): holds** (2.16, interval 1.91 to 2.45).
- **P2 (interval of Q above 1): holds** (1.28, interval 1.18 to 1.40).

**Verdict: passed.** In this world, with these fixed rules and frozen policies, providers fathered about
twice as many children that grew up per counted male as keepers in the returns arm (the male who last fed a
mother fathers her next child), and their lead was larger there than in the nearest arm.

Reported, not tested:

| | nearest | returns |
|---|---|---|
| Episodes in which both species last (of 300; the others: predators extinct) | 238 | 230 |
| Children reaching independence per episode | 7.11 | 6.70 |
| Conceptions | 4,877 | 4,607 |
| Energy handed over, received (per episode) | 56.1, 53.6 | 51.7, 49.9 |
| Conceptions in which the father is the remembered male | none (rule off) | 26.2% |
| Conceptions in which the father is not the nearest fertile male | 0% | 10.9% |
| Second and later children of a mother with the same father as the one before | 41.8% (of 3,046) | 59.9% (of 2,848) |
| Conceptions per counted male: providers, keepers | 2.23, 1.97 | 2.46, 1.63 |
| Children of providers: independent, hungry, orphaned, unresolved | 1,347, 758, 263, 242 | 1,376, 876, 295, 234 |
| Children of keepers: independent, hungry, orphaned, unresolved | 787, 1,058, 242, 180 | 634, 862, 182, 148 |
| Of children with a known fate, share that reached independence: providers, keepers | 56.9%, 37.7% | 54.0%, 37.8% |
| Steps as a possible father per counted male: providers, keepers | 2,278, 2,313 | 2,274, 2,304 |
| Counted males that died, mean age at death: providers, keepers | 831 at 5,884; 794 at 5,952 | 819 at 5,857; 791 at 5,973 |
| Episodes with independent children: of providers, of keepers | 262, 240 | 264, 222 |
| Largest share of C from one episode: providers, keepers | 1.5%, 1.8% | 1.4%, 1.7% |
| Largest share of C from one father: providers, keepers | 0.7%, 1.1% | 0.6%, 1.1% |

| Other ways of counting | R nearest | R returns | Q |
|---|---|---|---|
| Founders only (600 of each kind per arm) | 1.71 (1.50 to 1.96) | 2.10 (1.82 to 2.43) | 1.22 (1.13 to 1.33) |
| Later-born males only | 1.65 (1.39 to 1.95) | 2.24 (1.80 to 2.81) | 1.36 (1.17 to 1.61) |
| Per step as a possible father instead of per male | 1.71 (1.55 to 1.88) | 2.19 (1.95 to 2.46) | 1.28 (1.18 to 1.39) |

#### What the numbers show (looked at after the verdict, not registered)

- **Providers lead under the nearest rule already** (R 1.68, interval above 1), as the registration expected
  might happen. Under that rule providers and keepers have a similar number of conceptions per male (2.23 and
  1.97, a ratio of 1.13); the larger part of the lead goes with the fate of the children: 57% of providers'
  children with a known fate grew up, against 38% of keepers'.
- **The larger lead in the returns arm coincided with a change in who fathered, not with more children
  growing up.** From the nearest to
  the returns arm, conceptions per provider rose (2.23 to 2.46) and per keeper fell (1.97 to 1.63), while the
  share of children that grew up stayed about the same for both kinds (57% to 54%, and 38% to 38%). The
  number of providers' children that grew up hardly changed (1,347 to 1,376); that of keepers fell (787 to
  634). In total fewer children grew up per episode under the returns rule (6.70 against 7.11), and less
  energy was handed over. These differences between the arms were not tested.
- **The rule changed the father in about one conception in nine** (10.9%); in the other conceptions decided
  by the memory the remembered male was also the nearest.

#### Limits

Those stated in advance hold (see "Limits known in advance"). In short, and with what the data add:

- **A rule, not a behaviour.** The returns rule hands the next conception to the male who fed her, at any
  distance. Nobody chooses, searches or returns by a policy. In this screen the arm with that rule had the
  larger provider lead (P2); that does not show that mothers or males would learn or evolve such a rule, or
  that the lead would hold in another setting.
- **Why providers lead is not separated.** The provider kind combines the transfer with more hunting (he
  catches when satiated) and with walking to the mother, which also keeps him near her. The share of the lead
  that comes from the food itself was not measured (no arm in which providers' food is lost).
- **The lead is a share, not a gain for the population.** Under the returns rule keepers lost more children
  that grew up than providers gained (153 fewer against 29 more), and the total fell.
- **Equal numbers of both kinds, not inherited.** Whether providers would spread from being rare, and what
  happens when most males provide, is not shown; with the kind drawn at random each generation, nothing
  evolved here.
- Counts are per male within one episode of at most 8,000 steps; children still dependent at the end are not
  counted. One batch, no replication. The bars (1.20; 100 children) were choices.
- Four of the 300 seeds per arm had been played once before in a test of the run script (15.1); nothing was
  changed afterwards.

**Hard stop.** As registered, nothing further is built or run. The next step is a design for step 3 (the kind
of male and the mother's rule become heritable, learning only for movement), to be written for the user and
approved before any code.


## 16. Training with a reward at the hand-over: does more food arrive? (pre-registered 2026-12-09)

**Why:** section 14 found food from fathers arriving under learned movement,
but with a weak learned return: loaded fathers moved toward the mother at about
9% of a direct walk (14.3), and the food handed over did not rise during
training. A father's only payment for bringing food was indirect (more of his
children living to their yearly rewards). This section pays him directly at the
hand-over, as a pre-arranged step, and asks whether more food then arrives and
more children are raised. Chosen by the user on 2026-12-09 from the options
listed in 14.4. It is separate from the pair-bonding line of section 15, whose
settings stay off here.

**The world (`TRAIN_FATHERS_REWARD`):** section 14's `TRAIN_FATHERS` in
everything (two sexes, carrying mothers at 85% speed, fathers carry their
surplus above 12 energy without a steering rule, automatic hand-over within 100
units, mate sense, 10 at a conception, 1 per completed year and 10 at the coming
of age to both parents), and one addition:

- **The hand-over reward:** the father is rewarded 1 for each unit of energy
  that the mother receives from a load he hands over
  (`predator_father_handover_reward` 1.0). Nothing for what she cannot hold
  (her energy is capped at 24) and nothing for a load that is lost. For scale: a
  hand-over was about 4 energy on average in section 14, so about 4 reward,
  against 10 for a conception. The mother is not rewarded for receiving.

**Reference (`TRAIN_FATHERS`):** the same world without that reward, trained
beside it in the same batch (not the runs of section 14). The food arrives in
both arms; only the father's reward differs. There is no arm in which the food
is lost: with the reward, such an arm would be paid for the same behaviour.

**Runs:** one pair first (reward, reference), both species from scratch, the
module's PPO settings, 14 simulation workers per run, **1,000 iterations** (in
section 14 the measures had settled well before that). Launcher:
[train_kin.py](train_kin.py), arms `reward_treatment` and `reward_reference`.
The check script ([analysis/fathers_reward_check.py](analysis/fathers_reward_check.py))
refuses other settings.

**Measures:** per episode, the energy the mothers receive and the children
coming of age (measure_lifespans.py, the run's own settings); and the movement
measure of 14.3 ([analysis/fathers_return.py](analysis/fathers_return.py)): the
loaded fathers' speed toward the mother, over all their decisions more than 100
units from her, as a share of top speed.

**Early check (checkpoints of iteration 300; 100 episodes, seeds 15000-15099,
and for the movement 50 episodes, seeds 15100-15149):** the pair is stopped, and
nothing further is run, if both hold: the reward arm's mothers do not receive
more energy per episode than the reference's, and the reward arm's loaded
fathers move toward her at under 0.12 of top speed (section 14's level was
0.094). If the reward arm has no loaded decision beyond 100 units, that speed is
undefined and the pair is not stopped.

**End tests (final checkpoints; 200 episodes, seeds 16000-16199):**

- **D0, the reward world is viable:** both species last in at least 150 of the
  200 episodes of the reward arm.
- **T1, more food arrives:** energy received per episode, reward arm minus
  reference, with the 95% bootstrap interval above 0 (10,000 resamples of seeds,
  paired by seed; percentile method, random seed 0), and the reward arm's mean
  at least 1.25 times the reference's.
- **T2, more children:** children coming of age per episode, reward arm minus
  reference, same interval above 0.

**Verdict:** met if D0, T1 and T2 hold in this pair, and then a second pair is
run with nothing changed, and the section is met only if that pair meets them
too. If any fails in the first pair, the section is not met and no second pair
is run. **Hard stop** either way: no retuning of the reward's size, the range,
the inputs or the training length without the user.

**Read beside the verdict, fixed in advance, not part of it (movement; final
checkpoints, 100 episodes, seeds 16200-16299):** "loaded fathers head for her
more than in the reference" if the loaded fathers' speed toward the mother,
reward arm minus reference, has its 95% bootstrap interval above 0 (resamples of
episodes, paired by seed). Reported with it: that speed in each arm, the share
of a father's decisions spent within 100 units of her, and the share with a
load. A father can also earn the reward by staying near her, so that every
catch is handed over at once; then few loaded decisions are far from her, and
the nearness share is the number to read.

**Reported, not tested:** coexistence and populations in both arms, births,
energy eaten, energy handed over, the share of dependent children that die.

**What to expect:** T1 more likely met than not: the reward is direct, frequent
and large beside the other rewards, and the father is told where she is. T2 is
less sure: in section 14 mothers hunted most of their food themselves, the
mother's energy is capped, and a father who hunts for the reward keeps catching
when satiated, which could thin out the prey. D0 could fail for that reason.

**Limits known in advance:** one run per arm in a pair and training randomness
is not seeded, so a pair's difference can come from the two runs having learned
different ways to hunt; hence the second pair. The bootstrap pairs episodes by
seed although the arms play different policies; it covers episode-to-episode
variation only. The reward is imposed: a pass shows that under the rewarded
policies more food is received and more children are raised than under the
reference's. Rewarded training can also change hunting, nearness, births and
the prey's policy, so the tests do not isolate what the delivered food itself
contributes, and they do not show giving that pays for itself. The hand-over stays automatic, the mate's position
is given, the father is the nearest male at the conception. A father is paid
for food to the mother of his youngest dependent child only. The bars (0.12,
1.25, 150 of 200), the reward's size and the 1,000 iterations are choices.

**Seen before registering (disclosed):** all of sections 14 and 15. Of this
section, nothing was run: the code was tested with the unit tests only
([tests/test_fathers_reward.py](tests/test_fathers_reward.py)).

### 16.1 Early check of pair 1 (2026-12-09): the pair continues

Checkpoints of iteration 300, 100 episodes each, seeds 15000-15099, and for the
movement 50 episodes each, seeds 15100-15149
([results/fathers_reward_early_pair1.json](analysis/results/fathers_reward_early_pair1.json)).

| Per episode | Reward | Reference |
|---|---:|---:|
| Energy received by mothers | 192.4 | 150.4 |
| Energy handed over | 228.9 | 185.5 |
| Energy eaten | 1,237 | 1,279 |
| Children coming of age | 22.1 | 22.5 |
| Predator births | 43.2 | 44.5 |
| Mean predators alive | 10.0 | 10.0 |
| Mean prey alive | 55.4 | 56.5 |
| Episodes in which both species last | 97 of 100 | 96 of 100 |

| Movement (share of top speed) | Reward | Reference |
|---|---:|---:|
| Loaded fathers' speed toward the mother | 0.118 | 0.102 |
| The same, loaded minus unloaded | 0.083 | 0.040 |
| Share of a father's decisions within 100 units of her | 32% | 22% |
| Share of a father's decisions with a load | 20% | 28% |

**Kill rule:** not triggered. It needs both conditions. The second holds: the
reward arm's loaded fathers move toward her at 0.118 of top speed, under the
line of 0.12. The first does not: the reward arm's mothers receive more energy
per episode than the reference's (192.4 against 150.4). Both runs continue to
iteration 1,000.

**What this does and does not say.** The early check has no test other than the
kill rule; the numbers above carry no interval, are one run per arm, and come
from iteration 300 of 1,000. The reward arm's mothers receive about 28% more
than the reference's here, while the children coming of age are similar (22.1
against 22.5). Fathers in the reward arm spend more of their decisions near her
and fewer with a load, which fits handing over sooner after a catch; the
registration named staying near her as one way to earn the reward. Their speed
toward her when loaded and far is only a little above the reference's. Whether
D0, T1 and T2 are met is decided at the final checkpoints only.

### 16.2 End tests of pair 1, and the verdict (2026-12-09): not met (T2 fails); no second pair

Final checkpoints (iteration 1,000), 200 episodes each, seeds 16000-16199, and
for the movement 100 episodes each, seeds 16200-16299
([results/fathers_reward_final_pair1.json](analysis/results/fathers_reward_final_pair1.json)).

| Per episode | Reward | Reference |
|---|---:|---:|
| Energy received by mothers | 212.4 | 121.8 |
| Energy handed over | 252.5 | 144.7 |
| Energy eaten | 1,317 | 1,384 |
| Children coming of age | 23.7 | 23.7 |
| Predator births | 45.9 | 46.3 |
| Share of dependent children that die | 39.0% | 39.5% |
| Mean predators alive | 10.4 | 10.4 |
| Mean prey alive | 47.4 | 48.8 |
| Episodes in which both species last | 197 of 200 | 195 of 200 |

| Test | Bar | Result | |
|---|---|---|---|
| D0, the reward world is viable | at least 150 of 200 | 197 | met |
| T1, more food arrives | difference above 0, and at least 1.25 times the reference | +90.6 (82.0 to 99.2); 1.74 times | met |
| T2, more children | difference above 0 | 0.0 (-1.1 to +1.1) | **not met** |

**Verdict: not met.** With the reward, mothers receive about three quarters more
energy from fathers than in the reference, and the world stays viable, but no
more children come of age. By the registered rule no second pair is run. **Hard
stop:** no retuning of the reward's size, the range, the inputs or the training
length without the user.

The children's totals are the same in both arms (4,737 over the 200 episodes).
That is a coincidence of the totals: the episodes differ one by one (the first
seed has 21 in the reward arm and 23 in the reference).

**Read beside the verdict, as registered (movement).** "Loaded fathers head for
her more than in the reference" holds: +0.040 of top speed (0.033 to 0.046).

| Movement (share of top speed) | Reward | Reference |
|---|---:|---:|
| Loaded fathers' speed toward the mother | 0.132 | 0.093 |
| The same, loaded minus unloaded | 0.096 | 0.033 |
| Share of a father's decisions within 100 units of her | 28% | 15% |
| Share of a father's decisions with a load | 23% | 32% |

Fathers in the reward arm spend almost twice as large a share of their
decisions within reach of her, and less of it loaded. Their speed toward her
when loaded and far is higher than the reference's, but still about 13% of a
direct walk.

**What this does and does not say.** It is one run per arm: the intervals cover
episode-to-episode variation only, and the differences can come from the two
runs having learned different ways to hunt. Within that limit, the rewarded
fathers' policy goes with more food reaching mothers and with fathers staying
nearer to her. It does not go with more children: births, the share of
dependent children that die and the children coming of age are all about the
same in both arms. The predators in the reward arm eat a little less in total
(1,317 against 1,384 per episode) while handing over more. That fits food being
shared out differently more than more food being caught, but the total catch
was not measured. The result is consistent with what section 14 suggested, that mothers get most of their food
by hunting themselves, and with food from fathers not being what limits
child-raising in this world; the tests here do not establish either. The reward
is imposed, so nothing here shows giving that pays for itself.

**Compared with section 14 (not a test).** In section 14 the arm where food
arrived raised more children than the arm where it was lost (F3). That
comparison was against a world in which fathers' surplus vanished. Here both
arms deliver the food, and the arm with 212 energy received per episode had
the same number of children as the arm with 122. The two results fit together
if the first units of delivered food matter and further ones do not, but no run
here varies the amount alone, and the two sections are different training
runs.

**Seen outside the registration (disclosed).** None: no checkpoint of either run
was played other than for the early check (16.1) and these end tests.

## 17. Pair bonding, step 3: does returning to a nearby provider pay a mother, and do both traits spread when inherited? (pre-registered 2026-12-09; part 3a stopped by the futility rule 2026-12-09)

**Status: agreed with the user on 2026-12-09 ("agreed, build and run 3a"), before any code for it existed and
before any run** (draft: commit 87b4bb6e, where the text stood in `PREREG_PAIR_BONDING_HERITABLE.md`; it is
moved here unchanged, without its build notes, except that "section 16" became section 17 because another
registration took that number). Decided by the user beforehand: the mother has to be near the male who fed
her. Agreed is part 3a; part 3b needs the user's confirmation after 3a. The draft had been revised once after
a Codex review (gpt-6.1-sol, medium): the calculation was marked as an illustration, the measures and the
rules of part 3b were made exact, and the wording of the verdicts was narrowed.

#### Why two parts

Step 2 (section 15) passed: with providers and keepers mixed, providers fathered more children that grew up,
and more so when the male who last fed a mother fathered her next child. Two things in it were imposed and
are changed here.

1. **The rule worked at any distance.** Now the remembered male must be near her when she conceives. That is
   a new ingredient, and it is tested on its own first.
2. **The rule held for every female of an arm.** For a rule to spread by inheritance, a female that follows
   it must do better than a female in the same population that does not. Step 2 could not measure that.

A calculation from step 2's data says the second point is in doubt, and the draft is built around it.

**An illustrative calculation from step 2's numbers (2026-12-09, no new run).** It is not an estimate of
the mothers' advantage: it compares two arms and uses differences between kinds of father that were
observed, not tested.

- *The male trait.* Providers led under the nearest rule as well (1.68 times the children per male), and at
  equal numbers of both kinds they had no fewer conceptions per male than keepers (2.23 against 1.97). Each
  child has one certain father, so a provider feeds his own children. This suggests, and does not show, that
  a heritable provider trait spreads without any rule of the mothers: step 2 measured the lead at an equal
  mix only, not when providers are rare or nearly all. If it does spread in every arm, that is the evolution
  of paternal care, and it does not show that pair bonding is needed for it.
- *The female trait.* What a mother can gain by returning is a larger share of provider fathers for her
  later children, whose children are fed. Under the any-distance rule the share of conceptions with a
  provider father was 60.4% against 53.5% under the nearest rule (among second and later children: 66.3%
  against 55.9%), and 54% of providers' children with a known fate grew up against 38% of keepers'. Holding
  the number of conceptions and those two rates fixed, that is about 0.069 x 0.16 = 0.011 more children that
  grow up per conception, on about 0.46: **an advantage of 2 to 3%**. Against it: per conception, children
  with unresolved fates included, 43.6% grew up in the returns arm and 43.8% in the nearest arm, so across
  the arms no gain was seen. The nearness requirement can only reduce how often the rule changes the father.
  The advantage needs both kinds of male to be present.

So the working expectation, which may be wrong, is: providers spread in every arm, and the mothers' rule
stays close to neutral. Part 3a measures the mothers' advantage directly and cheaply before any heredity is
built. A failure of 3a would mean that no advantage of the rule to a mother was found in this world, and the
line goes back to the user (see "If 3a fails" for what could be changed).

#### Part 3a: a screen without heredity

##### World

As in section 15: `SEXES`, carrying mothers at 85% speed, frozen BE-01 policies, providers and keepers among
the males exactly as there (not inherited; two of four founding males, sons a fair draw). Two additions,
both off by default.

**Two kinds of female**, for life, not inherited: a **returner** or a **non-returner**. Two of the four
founding females, drawn at random from a random stream of its own, are returners; a daughter's kind is a
fair draw at conception from that stream.

**Who the father is.**

- For a non-returner: the nearest fertile male when she conceives, as in sections 11 to 14.
- For a returner: the male who most recently handed her food that she received (more than 0), if he is
  alive, fertile and **within 100 units of her** at that moment (the hand-over range; distance as the
  environment measures it). Otherwise the nearest fertile male. All other details as in section 15: one
  remembered male, no expiry, not used up, no lookup of earlier givers, a hand-over earlier in the same
  step counts, the later giver in the environment's order is remembered.

Nobody moves differently: the override that sends a loaded provider to the mother is section 13's, and
mothers move by their frozen policy. "Near" is therefore decided by where the policies and that override
happen to put them.

##### Run

One arm, 6,000 episodes, new seeds 30000-35999, one batch. There is no second arm: the comparison is between
the two kinds of female, and of male, within the same episodes.

##### What is measured

Within an episode, as in section 15: a child still dependent when the episode ends is unresolved, not grown
up.

- A female **counts** once, from the first step in which she could conceive by age (alive, mature, not
  post-fertile); a male as in section 15.
- **The mothers' lead:** F = (children of returners that reach independence / returners that count) /
  (the same for non-returners), from sums over all episodes.
- **The provider lead:** R as in section 15, over all mothers.
- **The mechanism:** D = the share of provider fathers among second and later conceptions of returners,
  minus the same share for non-returners. A conception is second or later when the same mother conceived
  before in that episode. Each share is provider-fathered conceptions over all such conceptions of that kind
  of female, summed over episodes, whatever the child's fate. D is weighted by conception, so it can also
  move with which mothers have many children.

Intervals: 95% bootstrap, percentile method, 10,000 resamples, random seed 0. The unit is the episode: one
resample draws 6,000 episodes with replacement and recomputes every sum for both kinds from them. A
measure that cannot be computed in the data or in any resample makes its test "not answered"; nothing is
dropped or added.

##### Tests, set before the run

- **A0 (enough to measure):** each kind of female and each kind of male has at least 1,000 children that
  reach independence, and each kind of female at least 1,000 second and later conceptions. A floor on the
  number of events, not a guarantee of power.
- **A1 (returners conceive more often with providers):** the interval of D lies above 0.
- **A2 (returning pays the mother):** F is at least 1.02 and its interval lies above 1.
- **A3 (providers still lead):** R is at least 1.20 and its interval lies above 1.

**Verdict of 3a: passed only if A0, A1, A2 and A3 hold; "not answered" if A0 fails or a test cannot be
computed; "not passed" otherwise.** If A1 holds and A2 does not, the report reads: returners conceive more
often with providers; a gain in children was not established. The bar of 1.02 is low on purpose: it is
about the size of the illustrative calculation. With about 20,000 children that grow up per kind of female,
a rough count-based guess puts the interval of F near 0.02 on each side (not verified; episodes vary), so
an advantage of 2% may well go undetected. That is accepted as the agreed stop; it would not show that so
small an advantage could not move a trait over many generations.

F is the output of a female within an episode. It can differ between the kinds through the number of
conceptions, through the share of children that grow up, and through how long a female is fertile within
the episode, not only through the fathers she ends up with. The kinds are assigned at random, so the
comparison is fair, but A2 alone does not say by which of these routes.

Reported and not tested, as explanation and not as further gates: per kind of female, and for founders and
later-born females separately, the conceptions per counted female, the children that grow up per
conception, the steps in which she could conceive, and the unresolved children. Also: the share of returners' conceptions in which the remembered male was alive and
fertile but farther than 100 units; the share in which the father was not the nearest male; children per
episode; episodes in which both species last; everything
reported in section 15.2.

##### After the verdict of 3a: hard stop either way

- **Passed:** part 3b is built as written below, after the user confirms.
- **Not passed or not answered:** part 3b is not built. No other range, share of kinds, bar or seed set is
  tried.

##### If 3a fails: what could be changed (the user's choice, nothing here is planned)

The theory screen points at the reason: providing costs a male no matings here, so providers win without
any help from mothers, and mothers have little to choose. Ways to make the choice matter, each a new step
with its own registration:

- a male's dilemma as in Gavrilets (2012): children of one litter can have other fathers than the provider;
- a cost of providing in matings: a male that walks food home is not available as nearest male elsewhere
  (this is already in the world, and step 2 showed it does not outweigh the gain);
- courtship feeding: giving before a first child, so that a mother can choose before she has conceived.

#### Part 3b: heritable traits (only after 3a passes and the user confirms)

##### Genes

Every predator carries three genes, each with two forms: **male kind** (provider or keeper, expressed in
males), **mother's rule** (returner or non-returner, expressed in females) and a **marker** (expressed in
nobody). A child takes each gene from its mother or its father with probability 1/2, each gene on its own,
and each gene then changes to its other form with probability 0.01 (at conception only; a founder takes
genes over unchanged). Behaviour is as in 3a; policies stay
frozen, so nothing is learned.

##### Rounds

An episode holds only a few generations, so the population is carried over rounds.

- A round is 60 episodes of 8 founders (4 females, 4 males), as in 3a.
- Round 1: each founder's genes are drawn independently: provider with probability 0.10, returner with
  probability 0.10, the marker's first form with probability 0.50.
- Round n + 1: each of the 480 founders takes the genes of one child, of its own sex, drawn at random with
  replacement from all children that reached independence in the episodes of round n, whether or not they
  were still alive at the end of their episode and whether or not they had children themselves. Ages and
  places of founders are drawn as the environment does it.
- 30 rounds. A run stops early, as failed, if a round yields no independent child of one sex.
- Seeds: run k (0 to 4) plays episode e (0 to 59) of round n (1 to 30) with seed 40000 + 10000 k + 100 (n - 1)
  + e, the same in both arms. The draws of founders' genes use a random stream of their own, seeded with
  (k, n), also the same in both arms.
- **Frequency of a gene at round n:** its share among the 480 founders of round n, females and males
  together (every founder carries every gene).

This is one particular way of joining episodes into generations, and it is itself a form of selection: a
child counts as soon as it is independent, so early births count for more, and a mother and her grown
daughter can both be drawn from. Drawing founders adds drift; it does not shift a frequency on average.

##### Arms

Five runs per arm, the same seeds in both arms.

| Arm | Mother's rule gene | Role |
|---|---|---|
| tie | expressed: returners use the near-return rule | tested |
| no tie | carried and inherited, not expressed: every female takes the nearest male | unexpressed control |

##### Tests, set before the runs

Frequencies are those of round 31 (founders drawn after round 30; they are drawn and not played). A run
that failed (no child of one sex) does not meet B1, and its seed pair counts against B2 and B3; with any
failed run B2 is not met.

- **B1 (providers spread from rare):** the provider frequency is at least 0.80 in at least 4 of 5 runs of
  the tie arm.
- **B2 (the mothers' rule spreads):** the returner frequency in the tie arm is higher than in the no-tie
  arm in 5 of 5 seed pairs, and by at least 0.15 on average. In the no-tie arm the gene is not expressed;
  it still drifts, is pushed toward 0.5 by mutation, and can rise or fall along with families that do well
  for other reasons. The comparison removes what the two arms share of that, not all of it.
- **B3 (the tie helps providers):** the round in which the provider frequency first reaches 0.50 is earlier
  in the tie arm than in the no-tie arm in at least 4 of 5 seed pairs. A run that never reaches 0.50 counts
  as later than any run that does; equal rounds, or two runs that never reach it, count as not earlier.

**Verdict of 3b: "met: both inherited traits rose under these rules" only if B1 and B2 hold.** That would
support, and not prove, selection on the mothers' rule; it would not show a lasting tie between one male
and one female, which is not measured here. B1 alone reads: the provider trait spread; the mothers' rule
did not. B3 is reported with the verdict and does not decide it. The marker's
frequency is reported per run as a check on drift.

**Check at round 10, with a kill rule.** All runs stop, and the verdict is "stopped by the futility rule",
if in the frequencies of round 11 (founders drawn after round 10) either
(a) the provider frequency is below 0.10 in all five runs of the tie arm, or (b) it is above 0.95 in all ten
runs and the mean returner frequency of the tie arm is less than 0.05 above that of the no-tie arm. Under
(b) few keepers are left for mothers to avoid. The rule is a decision about compute made in advance, not a
claim that the traits could not have moved later.

Compute: about 3.5 hours for the ten runs, if they are run one after another on this machine.

##### After the verdict of 3b: hard stop either way

No other starting frequencies, mutation rate, round size or number of rounds is tried to change a verdict.

#### Limits known in advance

- **Still a rule, not a behaviour.** Nearness is required, but nobody steers toward anybody except the
  loaded provider by section 13's override. Whether mothers and males would learn to stay together is not
  asked.
- **Paternity is certain,** so this is not Gavrilets' problem (see the theory screen). A pass would be
  about a mother choosing providers, not about a male securing paternity.
- **In 3a the kinds are random and equally common;** F is measured at that mix only.
- **In 3b selection is on children that grow up within one episode,** carried over rounds by drawing
  founders from them. That is one way of joining episodes into generations; it leaves out children still
  dependent at the end, and it mixes the whole population each round, so no local structure survives.
- **The marker and the no-tie arm show drift only for this round size.** Five runs per arm is few.
- Fixed policies trained without sexes, children, handicap or giving. The ranges (100), the handicap
  (0.85), the bars and the starting frequencies are choices. 3a is one batch.
- Step 1 (the Gavrilets rebuild) was not met in full, and step 2 was one batch that has not been repeated;
  3a repeats its provider lead on new seeds in a changed world (A3), which is not an exact replication.

### 17.1 Build of part 3a, and amendments (2026-12-09, before the registered run)

Built in a separate checkout of the repository (branch `pair-bonding-3a`), because training runs of section
16 were using the code of the main checkout; the registered run is played from that checkout. Nothing in the
registered world, seeds, measures, tests or bars was changed. One rule was added (the first point). What the
build fixed where the text left a choice, and what has to be disclosed:

- **Amendment, not agreed separately: a futility check after the first 1,000 episodes** (seeds 30000 to
  30999). The run takes about two hours on this machine next to the training runs, not the half hour
  estimated for the user, and the user's standing rule asks for an early check with a kill rule on runs of
  hours. The rule: if in those 1,000 episodes the father is not the nearest fertile male in fewer than 2% of
  the returners' conceptions, the run stops and the verdict is "stopped by the futility rule" (reported as
  not passed; A0 to A3 are then not computed on the full sample). Reason for the bar: the rule can only help
  a mother through conceptions in which it changes the father; by the illustrative calculation each such
  conception is worth at most about 0.16 / 0.46 = 0.35 of a child that grows up, so the bar of A2 (1.02)
  needs the father to change in roughly 6% of her conceptions. Below 2% it is out of reach by that reasoning.
  The check looks at no count of children and can only stop the run; it cannot produce a pass. It was
  written after the smoke test below, whose printed share (0.6% in 168 conceptions) prompted it. The stop
  can be undone: the remaining 5,000 episodes have fixed seeds and can be played later if the user wants the
  full sample.
- **Settings, both off by default:** `predator_female_kinds` (needs the "last_giver" rule) and
  `predator_father_choice_range`. With both off the environment plays as before: all earlier tests pass, and
  six episodes of section 15's returns arm (seeds 20000 to 20005) were replayed with the new code and gave
  the same conceptions, fathers, fates, counted males and energy as stored.
- **The females' random stream** is seeded with the episode seed + 5; the males' stream (seed + 4) is used
  as in section 15, so the founding males' kinds are those of section 15 for a given seed.
- **"Could conceive by age"** is checked once per physics step when births are decided (female, alive,
  mature, not post-fertile); a female counts from the first such step.
- **Distance** is the environment's own (on the torus), between the positions at the moment of conception;
  "within 100" includes 100.
- **Second and later conceptions** are ordered by step of birth within the episode; a founder's first
  conception in the episode is her first.
- **D, F and R** cannot be computed with a zero in a denominator (no counted animal of a kind, no child of
  the kind in the denominator of a lead, no later conception of a kind); F or R of 0 is a number.
- **The bootstrap** draws 6,000 episodes with replacement per resample (as counts per episode) and recomputes
  every sum from them; 10,000 resamples, random seed 0.
- **Files.** The run's two summaries (about 40 MB) are not put in the repository. The analysis writes the
  counts per episode (`analysis/results/pair_bonding_mothers_table.json`), from which the verdict can be
  recomputed, and the verdict with the reported measures (`pair_bonding_mothers_screen.json`).
- **Seeds 30000-35999** were unused in this module at build time.
- **Seen before the registered run (disclosed):** to test the run script, 20 episodes were played with seeds
  0 to 19, which are not part of the registered block. Printed: outcomes, the summed counts of the analysis
  table (children that grew up: 70 of returners, 71 of non-returners, 93 of providers, 48 of keepers) and
  the shares of the remembered male: he could be a father in 31% of the returners' 168 conceptions, was
  farther than 100 units in 71% of those, and the father was not the nearest male in 0.6%. No registered
  seed was played.
- **Commands:** `measure_lifespans --settings SEXES --set dependency_carry_speed=0.85
  --set predator_father_provisioning="father" --set predator_father_provisioning_keep=12.0
  --set predator_father_provisioning_range=100 --set predator_father_provisioning_carry=true
  --set predator_male_kinds=true --set predator_father_choice="last_giver"
  --set predator_father_choice_range=100 --set predator_female_kinds=true`, with `--episodes 1000 --seed
  30000` and `--episodes 5000 --seed 31000`; then `analysis.pair_bonding_mothers interim` after the first
  part and `analysis.pair_bonding_mothers` at the end. Tests: `tests/test_pair_bonding_mothers.py`.
- **Review:** Codex (gpt-6.1-sol, medium) reviewed the code, the tests and this section before the run. It
  confirmed the rules, the counts, the statistics and the verdict logic, and found three defects, all fixed
  before the run: the final analysis did not enforce the futility check (it now gives no verdict on the full
  sample without the check's go-ahead); the record "the rule named him as father" had changed meaning for
  the nearest rule and for non-returners (restored: true only when the rule named him); and a report could
  fail without any conception of a returner. A targeted re-review of the fixes found no remaining defect.
  Not added: a test that plays an episode through `measure_lifespans` end to end (the replay of section
  15's episodes above covers that path once).

### 17.2 Result of part 3a (2026-12-09): stopped by the futility rule; part 3b is not built

Code: commit 5f95684e (branch `pair-bonding-3a`). Run on 2026-12-09, 11:14 to 11:30 CET: the first 1,000
episodes (seeds 30000 to 30999), then the futility check of 17.1. Files: `analysis/results/
pair_bonding_mothers_part1.json` (the summary), `pair_bonding_mothers_interim.json` (the check),
`pair_bonding_mothers_screen.json` (the verdict). The check of every episode's records raised nothing.

**The check:** in 69 of the returners' 7,796 conceptions (0.9%) the father was not the nearest fertile male.
The bar was 2%, so the run stopped. **Verdict of 3a: stopped by the futility rule (not passed).** The tests
A0 to A3 were not applied; the remaining 5,000 episodes were not played.

Where the rule acted and where it did not (a description of the 1,000 episodes):

| Of the returners' 7,796 conceptions | Number | Share |
|---|---|---|
| She remembered a male who was alive and could be a father | 2,038 | 26.1% |
| ... and he was within 100 units (so the rule named him) | 515 | 6.6% |
| ... and he was not the nearest male anyway (the rule changed the father) | 69 | 0.9% |

In three quarters of the conceptions at which she remembered a male who could be a father, he was farther
than 100 units away (median distance 207). When he was near, he was nearly always the nearest male as well.

**Description of the 1,000 episodes, not a test** (the registered tests were set for 6,000 episodes; these
numbers were looked at after the stop):

| | Returners | Non-returners |
|---|---|---|
| Counted females | 3,693 | 3,661 |
| Conceptions per counted female | 2.11 | 2.10 |
| Children that grew up per counted female | 0.926 | 0.924 |
| Children that grew up per conception | 43.9% | 44.0% |
| Share of provider fathers among second and later conceptions | 56.6% (of 4,813) | 56.7% (of 4,720) |

- F (the mothers' lead) 1.002, interval 0.94 to 1.07; D (the mechanism) -0.001, interval -0.024 to 0.022.
  The estimates show little apparent difference between the two kinds of female, in children or in fathers. The intervals are
  wide: an advantage of a few percent is not excluded by 1,000 episodes. The interval of F is also much
  wider than the count-based guess in the registration; with 6,000 episodes it would have been about 0.03
  on each side, so the bar of 1.02 would have been at the edge of what the full run could detect.
- The provider lead R was 1.71 (1.61 to 1.82) on these new seeds and in this changed world (4,265 children
  of 3,690 providers against 2,537 of 3,758 keepers). That is close to section 15's nearest arm (1.68), as
  expected when the rule hardly changes a father; it is a description, not the registered test A3.
- Both species lasted in 766 of the 1,000 episodes.

#### Reading, with its limits

- **In this world a mother is seldom near the male who fed her when she conceives next.** The policies were
  trained without sexes or children; a provider walks to her only while he carries food, hands it over from
  up to 100 units, and leaves. Nothing keeps the two together between a hand-over and her next conception.
  So in these episodes a rule that requires nearness had few occasions to act. This says something about these frozen
  policies and this override, not about whether a tie could pay if males and females stayed together.
- **The contrast with section 15 is consistent with its larger lead arising because the rule worked at any
  distance.** With
  nearness required, the father changed in 0.9% of conceptions instead of 10.9%.
- The futility rule was an amendment written after a smoke test and not agreed separately (17.1). It stopped
  the run on a measure of how often the rule acts, not on children. The stop can be undone by playing the
  remaining 5,000 episodes; with the father changed in under 1% of conceptions, the registered bar of A2
  may by the reasoning of 17.1 stay out of reach, which was not tested.
- One world, one range (100), one batch of 1,000 episodes.

**Hard stop.** Part 3b (heritable traits) is not built. No other range, share of kinds or bar is tried. What
could be changed is listed under "If 3a fails"; the data add one more option to that list: a male that stays
near the mother of his dependent child (by a rule or by training), so that "near" can happen at all. Each
would be a new step with its own registration, for the user to choose.

## 18. Pair bonding, step 4: does a male that stays near the mother of his child father her next child, and does it pay him? (pre-registered 2026-12-09)

**Status: agreed with the user on 2026-12-09 ("Do it"), before any code for it existed and before any run**
(draft: commit 3fbe4e01, where the text stood in `PREREG_PAIR_BONDING_STAYS.md`; it is moved here unchanged,
without its status line and build notes). Chosen by the user after step 3a: a male that stays near the mother
of his dependent child. The draft had been revised once after a Codex review (gpt-6.1-sol, medium): a test
that giving adds to staying was added (T3 compares with both kinds of keeper), the bond measure was named for
what it is (how often the same father recurs), the claims from earlier steps and the verdict's wording were
narrowed, and the futility check was made exact. A screen without training and without heredity, with a hard
stop either way.

#### Why

Step 2 (section 15) tied fathering to feeding by a rule that worked at any distance, and providers gained
by it. Step 3a (section 17) required the male to be near, and the rule then hardly ever acted: at the
conceptions where she remembered a male who was alive and fertile, he was more than 100 units away in three
quarters of the cases, and when he was near he was the nearest male anyway in 446 of 515. Under these
policies the two are seldom together when she conceives.

This step adds a male that stays, and takes the special rule for the father away again. **A
male stays near the mother of his dependent child; the father of a child is simply the nearest fertile
male, as in sections 11 to 14.** If staying works, he is often the nearest male when she conceives again, and
the same father recurs because of where the two are, without any rule that names him.

Staying can be worth something to a male for two reasons that must be kept apart: he guards (he is there
when she conceives, whatever he gives), and he provides (his children are fed). The screen therefore has
males that stay and give, stay and keep, leave and give, leave and keep, in the same population.

**What the earlier data suggest (an illustration, not a prediction).** Under the nearest rule a mother's
next child had the same father as the one before in 42% of the cases (section 15.2). A new count on that
arm's stored data (2026-12-09; the 3,046 second and later conceptions of section 15's nearest arm): nine in
ten came within 1,075 steps of the mother's conception before, less than the 1,500 steps a child is
dependent. So a male that stays while his child is dependent could often still be there, provided the child
and he are alive, he is fertile, and she still carries his youngest child. When the any-distance rule
changed the father in 11% of conceptions, providers had about 10% more conceptions per male; that gives a
possible scale for conceptions and does not predict children that grow up (in section 15 the total number
that grew up was lower under that rule). What staying costs cannot be read from the old runs: a male that
stays hunts only around her, where she hunts too. The outcome is open.

#### World

As in section 15: `SEXES`, carrying mothers at 85% speed, frozen BE-01 policies. The father of every child
is the nearest fertile male at conception (no memory, no returners). One addition, off by default.

**Four kinds of male**, for life, not inherited: every male gives or keeps, and stays or leaves.

| Kind | Food | Place |
|---|---|---|
| leaving keeper | never gives (section 15's keeper) | moves by his policy |
| leaving provider | brings it home (section 13's rule, section 15's provider) | moves by his policy, except while he carries food |
| staying keeper | never gives | stays |
| staying provider | brings it home | stays |

- **Stays:** while a male of a staying kind has a living dependent child, and he is farther than 100 units
  from the animal that carries his youngest dependent child, his action is overridden: he heads for her at
  top speed, as a father with a load does in section 13, still catching what he touches. Within 100 units
  he moves by his own policy. When he has no living dependent child he moves as every male does.
- **Hunting when satiated** stays as it is: a provider with a dependent child also hunts when satiated; a
  keeper does not. Staying changes nothing in that.
- **The kinds:** the four founding males are one of each kind, in an order drawn at random from the males'
  random stream; a son's kind is drawn from the four with equal chance at conception, from that stream.

#### Run

One arm, 4,000 episodes, new seeds 50000-53999, in two parts with a futility check between them (below).
The comparisons are between kinds of male within the same episodes.

#### What is measured

Within an episode, as in section 15. M is the number of males of a kind that count: a male counts once,
from the first step in which he could be a father (alive, mature, not post-fertile, when births are
decided). C is the number of children fathered by males of a kind that reach independence within their
episode. A child still dependent at the end is unresolved.

- **Children per male** of a kind: C / M, from sums over all episodes.
- **S, what staying is worth to a provider:** children per staying provider / children per leaving
  provider.
- **K, the lead over males that neither give nor stay:** children per staying provider / children per
  leaving keeper.
- **G, what giving is worth to a male that stays:** children per staying provider / children per staying
  keeper.
- **B, how much more often the same father recurs:** take every second or later conception of a mother
  within an episode (ordered by step) and the father of her conception before it. B = the share with the
  same father again when that earlier father was a staying provider, minus that share when he was a leaving
  provider. All such conceptions count, whatever has become of the earlier father or his child, and every
  conception counts once, so mothers with many children weigh more.

What these measures are: S, K and G are a male's output within an episode at this mix of kinds. They can
differ through conceptions with the mother he stays with, through conceptions with other females he
happens to be near, through his children's survival, through how long he lives and is fertile within the
episode, and through what his presence takes from other males (each child has one father). B is a rate of
recurrence; it is not the effect of staying on one otherwise equal pair, because staying also changes which
mothers a male has children with, when they conceive again, and who survives.

Intervals: 95% bootstrap, percentile method (the 2.5th and 97.5th percentiles as numpy computes them),
10,000 resamples, numpy's default generator with seed 0, as in section 17. The unit is the episode: a
resample draws 4,000 episodes with replacement and recomputes every sum from them. A measure that cannot be
computed in the data or in any resample (a zero in a denominator) makes its test "not answered"; nothing is
dropped or added.

#### Tests, set before the run

- **T0 (enough to measure):** each of the four kinds has at least 1,000 children that reach independence,
  and at least 1,000 second or later conceptions follow a conception by a staying provider, and as many
  one by a leaving provider. A floor on events, not a guarantee of power.
- **T1 (the same father recurs more often when he stays):** B is at least 0.10 and its interval lies above 0.
- **T2 (a staying provider has more children than a leaving provider):** S is at least 1.10 and its
  interval lies above 1.
- **T3 (and more than both kinds of keeper):** K and G are each at least 1.20 and their intervals lie above
  1. G is the test that giving adds to staying: without it a pass could be guarding alone.

**Verdict: passed only if T0, T1, T2 and T3 hold; "not answered" if T0 fails or a test cannot be computed;
"not passed" otherwise.** A pass reads: at this mix of kinds, a male that both gives and stays recurs as
father more often and has more children that grow up within an episode than a male of each other kind. If
T1 holds and T2 does not, the report reads: a staying provider fathers her next child more often; a gain in
children that grow up was not established. If T2 holds and G fails: staying paid; that giving adds to it
was not established.

**Futility check, part of this registration.** The run is played in two parts: seeds 50000-50499 first. If
in those 500 episodes B is below 0.05 or cannot be computed, the run stops and the verdict is "stopped by
the futility rule" (reported as not passed); the tests are then not applied. The check looks at B only. The
final analysis refuses to give a verdict unless the check was made on exactly those 500 seeds and allowed
the run to go on, so the check can stop the run and cannot produce a pass. It is a decision about compute:
half of T1's bar, on an eighth of the sample, and it can wrongly stop a run whose B would have met the bar
(with roughly 1,000 conceptions per group in 500 episodes, B is expected to be known to about 0.04 either
way, a guess).

Reported and not tested, as explanation:

- **Guarding without giving:** children per staying keeper / per leaving keeper, with its interval, and the
  recurrence measure for keepers. This says whether staying pays a male who gives nothing. Also the ratio
  of S to that ratio (does staying pay more together with giving).
- Per kind: conceptions with the mother he was staying with or would have stayed with (the carrier of his
  youngest dependent child at that moment) and with other females.
- B again, split by whether the earlier father was alive and fertile at the later conception, whether he
  still had a living dependent child with her, and whether she carried his youngest dependent child.
- Children per leaving provider / per leaving keeper (section 15's lead under the nearest rule, on new
  seeds, with four kinds present).
- Per kind: conceptions per male; the share of children with a known fate that grew up; unresolved
  children; energy eaten per step alive; energy handed over; steps as a possible father; number that died
  and their mean age at death; the share of his steps with a dependent child in which the override moved
  him.
- Per kind of father: his distance to the mother at the conception.
- The share of second and later conceptions at which the earlier father still had a living dependent child
  with her.
- Per mother: children that grow up per conception, by the kind of the father.
- Episodes in which both species last; children that grow up per episode; S, K and B for founders and for
  later-born males separately; S, K and G per step as a possible father instead of per male.

#### After the verdict: hard stop either way

- **Passed:** the next step would be to ask whether staying can be inherited and spread, or learned; a
  design is written for the user. Nothing is built before that.
- **Not passed, not answered or stopped:** the line goes back to the user. No other distance, mix of kinds,
  bar or seed set is tried.

#### What to expect

Open. For a pass: the male is where she is when she conceives, and the gap between her conceptions is
mostly shorter than a child's dependency. Against it: he hunts in a small area that he shares with her, so
he may catch less, give less, and she may catch less; a child that dies ends his staying; and several
males can stay near the same mother. T2 is the harder test.

#### Limits known in advance

- **Staying is a hard-coded override, not a behaviour.** A pass shows what this way of staying is worth to
  a male under these policies. It does not show that staying would be learned or would evolve, and another
  way of staying could be worth more or less.
- **A tie by place, not by choice.** No female chooses; the father is whoever is nearest. A staying keeper
  is held near her by the same override as a staying provider, which is why both are in the screen.
- **A pass is about output at this mix,** not about one pair: see "What these measures are".
- **He stays only while he has a living dependent child.** The tie can end between two children. A tie that
  lasts beyond that is a different rule and is not tested.
- **Paternity is certain,** as in all steps in this world; this is not Gavrilets' problem of offspring
  fathered by others.
- **The kinds are drawn at random with equal chance (one of each among the founding males) and not
  inherited;** the numbers that count can differ by kind and are reported. The leads are measured at that mix;
  whether a kind would spread from being rare is not shown.
- Counts are per male within one episode; children still dependent at the end are left out; a male that
  matures late counts as much as a founder.
- Policies trained without sexes, children, handicap, giving or staying. The distance (100), the handicap
  (0.85), the keep level (12) and the bars are choices. One batch. The size of 4,000 episodes is a guess from section 17.2 (the provider
  lead there was known to about 6% either way after 1,000 episodes with two kinds); with four kinds an
  interval of S of about 5% either way is hoped for, not assured.
- Steps 2 and 3a were one batch each; step 2's pass has not been repeated as such.

### 18.1 Build (2026-12-09, before the registered run)

Built in the separate checkout of section 17 (branch `pair-bonding-3a`, with main merged in), because the
training runs of section 16 use the code of the main checkout; the registered run is played from that
checkout. Nothing in the registered world, seeds, measures, tests or bars was changed. What the build fixed
where the text left a choice, and what has to be disclosed:

- **The setting:** `predator_male_stay_range` (100; None: off), which needs `predator_male_kinds`. The four
  kinds are `STAY_KINDS` in [environment.py](environment.py). The founding males get the four kinds in an
  order shuffled by the kinds' own random stream; a son's kind is drawn from the four by that stream at
  conception. The other draws are unchanged, so with the same seed the founders' positions, ages and sexes
  are those of step 2's world (tested). Providers fall under the "bring it home" rule of section 13, keepers
  do not.
- **The override** is decided at the start of a male's move, from the positions at that moment. "Farther
  than 100" is strict. "A living dependent child" is a dependent child carried by a living predator, as for
  the hand-over; the target is the carrier of his youngest one. A provider with a load already heads for the
  same carrier by section 13's rule; staying changes nothing there. The override also acts for a staying
  male past his fertile age if he still has a living dependent child, as the text reads.
- **Counts of the override** (`stay_log`): for every male, the physics steps in which he moved while he had a
  living dependent child, and of those the steps in which he was farther than 100 from its carrier. For a
  staying male these are the steps the override moved him; for a leaving male, the steps it would have.
- **Energy eaten per male** is counted in his steps as a possible father (meals in those steps over those
  steps), not over all his steps alive as the draft's list says: the records count a male's steps only from
  when he could be a father. Reported only.
- **The earlier father** of a conception is taken from the episode's conception records (the mother's
  conception before, by step); the analysis checks it against the environment's own record of the mother's
  last father. Each conception now also records the carrier of the father's youngest dependent child before
  it, the distance between mother and father, and the three flags of the split of B.
- **The bootstrap** draws the 4,000 episodes with replacement as counts from a multinomial, as in section 17
  (the same distribution as drawing episode by episode), numpy's default generator with seed 0.
- **The futility gate:** the script's `interim` step computes B on seeds 50000 to 50499 and writes the
  decision. The final analysis gives no verdict unless that file says the run goes on and was made on 500
  episodes with the bar 0.05; it then recomputes B from the first 500 rows of the stored table (which keeps
  each row's seed and must hold seeds 50000 to 53999 in order) and stops with an error unless that B equals
  the file's and is at least 0.05. The run script deletes every earlier output of this section before it
  starts and stops at the first command that fails.
- **Code:** [analysis/pair_bonding_stays.py](analysis/pair_bonding_stays.py), the run script
  `runs/pair_bonding_stays.sh` (not tracked, as for section 17), tests
  [tests/test_pair_bonding_stays.py](tests/test_pair_bonding_stays.py). Two lines of section 17's tests
  were changed to the longer conception records.
- **Codex review of the build** (gpt-6.1-sol, medium), before the run: it found that the final analysis
  checked the futility decision only when the raw summaries were present, so a table with a stale go-ahead
  could have given a verdict; that the run script went on after a failed command and could have announced an
  old result; and that the per-mother measure of the reported list was missing. All three were fixed as
  described above. It confirmed the kinds, the override, the father rule, S, K, G, B, T0 to T3 and the
  bootstrap against the text, and that with staying off the earlier steps' episodes play exactly as before
  (seeds 0 to 2 of both arms of section 15). All 265 tests of the module pass.
- **Smoke test, disclosed:** 20 episodes on seeds 0 to 19 (outside the registered block), 27 seconds. The
  numbers were looked at: 30 males of each kind; S 0.67, K 0.55, G 1.00, B 0.22; staying males were farther
  than 100 from her in 33% to 36% of their steps with a child, leaving males in 84% to 95%. Nothing was
  changed after seeing them. The full run is expected to take about an hour and a half next to the training
  runs.

### 18.2 Result (2026-12-09): not passed; hard stop

The futility check let the run go on: B was 0.074 in the first 500 episodes (bar 0.05;
[results/pair_bonding_stays_interim.json](analysis/results/pair_bonding_stays_interim.json)). All 4,000
episodes were played (seeds 50000 to 53999, about an hour). Verdict and measures:
[results/pair_bonding_stays_screen.json](analysis/results/pair_bonding_stays_screen.json); counts per
episode: [results/pair_bonding_stays_table.json](analysis/results/pair_bonding_stays_table.json); the
records: `pair_bonding_stays_part1.json` and `pair_bonding_stays_part2.json.gz` (gzipped, 27 MB unpacked).

| Kind of male | Males | Children that grew up, per male | Same father again after him | Steps with a child farther than 100 from her | Energy handed over, per male | Mean age at death | Children that grew up, of known fates |
|---|---:|---:|---:|---:|---:|---:|---:|
| staying provider | 6,089 | 0.634 | 57.3% of 6,224 | 36% | 4.3 | 5,194 | 35.5% |
| leaving provider | 6,094 | 1.136 | 51.7% of 8,859 | 86% | 13.4 | 6,003 | 54.9% |
| staying keeper | 6,192 | 0.438 | 52.3% of 5,224 | 36% | 0 | 5,324 | 26.6% |
| leaving keeper | 6,111 | 0.612 | 41.1% of 6,232 | 95% | 0 | 5,993 | 35.4% |

**Tests:**
- **T0 met.** Every kind had at least 2,710 children that grew up; 6,224 and 8,859 later conceptions
  followed a staying and a leaving provider.
- **T1 not met.** B = 0.056 [0.039, 0.072]: the same father recurred more often after a staying provider,
  but by less than the bar of 0.10.
- **T2 not met.** S = 0.56 [0.53, 0.59]: a staying provider had about half the children that grew up of a
  leaving provider.
- **T3 not met.** K = 1.04 [0.98, 1.10] fails; G = 1.45 [1.36, 1.54] would have met its bar.

**Verdict: not passed.** None of the registered partial readings applies (both T1 and T2 failed).

#### Reading, with its limits (reported, not tested)

- **Staying, as this rule makes it, went with fewer children that grew up for both kinds.** A staying keeper
  had 0.72 [0.67, 0.76] of a leaving keeper's children that grew up; a staying provider 0.56 of a leaving
  provider's (S / that ratio 0.78 [0.72, 0.85], so the shortfall was larger for providers). Staying males
  died younger (mean age at death 809 steps lower for providers, 669 for keepers), spent fewer steps as a possible father (about 1,960
  against 2,250), ate less per step (0.015 against 0.017 for providers, 0.017 against 0.020 for keepers),
  and a staying provider handed over about a third of what a leaving provider did (4.3 against 13.4 per
  male). Fewer of their children grew up. Which of these drives which is not separated here. Two candidate
  reasons, neither tested: the override may cost him energy by sending him at top speed; and he hunts where she
  hunts.
- **Where the pair were still together, the same father recurred more often after a staying provider.** When the earlier father was alive and fertile at
  her next conception and she carried his youngest dependent child, he fathered it again in 82% of the cases
  after a staying provider and 57% after a leaving provider. But the earlier father could no longer father
  in 27% of the cases after a staying provider (1,669 of 6,224), against 16% after a leaving provider (1,416
  of 8,859), which pulls the overall difference down. These groups are selected by who survived, so the
  split describes, it does not isolate an effect of staying.
- **Giving went with more children that grew up among staying and among leaving males:** G = 1.45 among staying males, and a
  leaving provider had 1.86 [1.76, 1.95] of a leaving keeper's (section 15's nearest arm: 1.68, on other
  seeds and with two kinds).
- Both species lasted in 2,450 of the 4,000 episodes; 4.31 children grew up per episode.

**What this does and does not say.** Within this world and at this mix of kinds, males held near the mother
of their child by a hard-coded rule were followed by the same father somewhat more often at her next
conception, but had fewer children that grew up than males that did not stay, whether they gave or not. It does not show that staying cannot pay: a
different way of staying (not at top speed, or one that keeps hunting on the way) was not tested, the
policies were trained without staying, and one batch was played.

**Hard stop.** No other distance, speed, mix of kinds, bar or seed set is tried. The line goes back to the
user.


## 19. Does food from fathers raise more children under trained policies? A delivery screen (pre-registered 2026-12-09)

**Status: agreed with the user on 2026-12-09 ("agreed, build and run it"), before any code for it
existed and before any run** (draft: commit c25dcbf7, where the text stood in
`PREREG_PROVISIONING_DOSE.md`). It was revised once after a Codex review of the draft (gpt-6.1-sol,
medium) and checked again by a targeted re-review. No training.

**Why.**

Under frozen base policies, more food from fathers went with more children: in section 13, 0, 120 and 202
energy received per episode went with 3.2, 10.6 and 15.0 children coming of age. Those arms also differed
in imposed movement and in who hunted, so they are motivation, not a measured dose response. Under trained
policies, in section 16, mothers received 212 against 122 energy per episode, and 23.7 children came of
age in both arms. Those two arms played different policies, so section 16 does not say whether delivering
more food would have raised more children under one and the same policy.

This screen keeps one trained checkpoint for every arm and changes the rule by which fathers' food reaches
mothers, in today's world and in two worlds in which a child is harder to raise. The target is **total
children coming of age per episode**, not the survival of a single child. If no world passes, the user is
asked whether the line of making fathers bring more food (the hand-over reward, staying near the mother,
choice of providers) stops; the screen itself shows only that these delivery rules failed the chosen bars
under this checkpoint in these three worlds. If a world passes, it is the candidate world for a further
step, and a plan is written for the user to approve.

**Policies.**

The final checkpoint of section 16's reference run (`TRAIN_FATHERS`, trained 1,000 iterations;
`runs/aging_continuous_2026-12-09_10-13-23_749675/checkpoint`), for both species and in every arm. It was
trained where food from fathers arrives, without a reward for handing it over. Its saved settings, read
with `checkpoints.checkpoint_env_config`, are the base of every arm (checked when drafting: dependency
cost 0.005, carry speed 0.85, father range 100, carry on).

**The three delivery rules (arms within each world).**

Every arm keeps the checkpoint's settings: two sexes, mate sense, a father with a living dependent child
takes from a catch only what lifts his energy to 12 (as section 13), the rest is surplus, he moves by his
policy (no steering), and he keeps hunting when satiated while he has a living dependent child. On top of
that:

| Rule | Settings added | Role |
|---|---|---|
| L0, lost | `predator_father_provisioning_void` true: what is handed over is lost | lower reference, reported |
| L1, as trained | none: the surplus is a load (at most 24; more is lost) handed over within 100 units of the carrier of his youngest dependent child | the comparison |
| L2, at once | `predator_father_provisioning_range` null and `predator_father_provisioning_carry` false: the surplus of each catch goes at once to the carrier of his youngest dependent child, wherever she is (section 12's rule) | tested |

Where L1 loses surplus, as the code has it: load beyond 24; the load of a father who dies; the load of a
living father when no carrier of any of his dependent children is left (for example when his last
dependent child dies or comes of age); what the carrier cannot hold at the hand-over; and load still
carried at the end. A load is not lost when the child it was meant for dies or comes of age while
another of his dependent children is still carried: it goes to that child's carrier instead. In L2 only what she cannot hold at the moment of the catch is lost. L2 therefore
changes the timing and size of transfers as well as their range; on a given trajectory it need not
deliver more.

L2 is not the same behaviour with more food. The policy sees its own load as an input (mate sense), and
in L2 that input is always 0. With the same weights, fathers may then move and hunt differently, and
different food for mothers changes births, children, populations and so every animal's observations.
The screen compares whole worlds under three delivery rules, with these feedbacks included.

**The three worlds.**

| World | Change from the checkpoint's settings | What it changes in the code |
|---|---|---|
| W1, today | none | |
| W2, costly children | `dependency_cost` 0.01 (twice 0.005) | twice the energy taken from the carrier per dependent child per step |
| W3, slower mothers | `dependency_carry_speed` 0.70 (instead of 0.85) | a lower top speed while she carries a child (also lower movement costs; whether she then catches less is not known in advance) |

Nine arms in all. Each arm plays 200 episodes on seeds 70000-70199, the same seeds in every arm (not used
before in this module), with `measure_lifespans.py --settings base --checkpoint <the checkpoint>` and the
arm's settings as `--set` values (JSON: `true`, `false`, `null`); `--set` values override the checkpoint's
settings. One batch, the code of the commit that holds the agreed registration.

**Measures.**

Per episode `i` of the output's `per_episode` list, all 200 episodes included (also those ended by an
extinction):

- children coming of age: `children["cohort"]["independent"]` (children born early enough to finish
  infancy before the horizon, counted when they come of age, also if they die later);
- energy received by mothers: `energy_received`;
- both species last: `outcome == "coexist"`.

Bootstrap: 10,000 resamples of the 200 seeds, paired by seed, of the mean difference; percentile method;
random seed 0. Because three worlds are tested and one is enough to pass, the interval for C is a central
98⅓% interval (quantiles 1/120 and 119/120; 95% split over three, Bonferroni). Bars are applied to
unrounded values.

**Tests, per world.**

- **V (viable):** in L2 both species last in at least 150 of the 200 episodes (an observed bar).
- **M (more food arrives):** energy received per episode, L2 minus L1, is above 0, and L2's mean is at
  least 1.25 times L1's (if L1's mean is 0, the first part alone decides). Observed bars, no interval.
- **C (more children):** children coming of age per episode, L2 minus L1: the lower end of the 98⅓%
  interval is above 0 (strictly), and L2's mean is at least 1.10 times L1's (an observed bar: the true
  increase is not shown to be 10%).

A world **passes** if V, M and C all hold.

**Verdict:** passed if at least one world passes; the passing worlds are named. Not passed if none does.
If M fails in a world, the registered food-increase bar was not met there; C is then reported for that
world but cannot make it pass.

**Hard stop, either way.** No other cost, speed, rule, checkpoint, bar or seed set is tried to change the
verdict. If passed: a plan is written for the user to approve (which world, and which of the stopped steps
to retry there); nothing is trained or run before that. If not passed: the result goes back to the user
with the question whether to stop the line of making fathers bring more food.

**Reported beside the verdict, not tested.**

For every arm: episodes in which both species last and which species died out; children coming of age;
predator births; the share of dependent children that die (of known fates); children coming of age per
birth; energy received; energy handed over; handed-over energy not received (in L0 this includes all that
is voided); surplus discarded without a recipient; mean predators and prey; energy eaten; mean episode
length. Per world: L1 minus L0 and L2 minus L0 for children, with 95% intervals (an ordered response
L0 < L1 < L2 is described, not tested).

A pass can come with more births and a higher share of dying children, or with fewer lasting episodes
than L1. These are read beside the verdict: a pass with more births but no better survival per child is
reported as such and not as "a child is easier to raise".

**What to expect.**

- W1: C more likely not met than met. Section 16 suggests mothers raise their children mostly by their own
  hunting at today's cost; against that, section 16 compared two different policies, which this screen
  does not.
- W2 and W3: C more likely than in W1, because the mothers' own food then covers less of a child's need.
  But either world may fail V. In section 4.1 (one sex, no fathers, frozen base policies) cost 0.01 left
  both species lasting in 4 of 50 episodes, with 90% of children dying. The policies were not trained in W2
  or W3.
- M likely holds in all three worlds: L2 removes the walk and most losses on the way. It is not certain:
  an immediate transfer can arrive when she is fuller than a later one would.

**Limits known in advance.**

- L2 is a rule, not a behaviour: the food arrives at once wherever she is. A pass shows that under this
  checkpoint the immediate-delivery rule raised total children coming of age while meeting the food and
  viability bars in that world; it does not show that fathers would learn to bring the food, nor isolate
  the food from the behavioural and ecological changes the rule brings.
- One checkpoint, one batch. The policies were trained in W1; their behaviour in W2 and W3 is whatever the
  same weights do there.
- The target counts children, not survival: more births alone can raise it.
- The bars (150 of 200, 1.25, 1.10), the cost 0.01, the speed 0.70 and the choice of checkpoint are
  choices.

**Seen before writing (disclosed).**

Sections 1 to 18 of this module. Nothing of this screen was run: no arm, world or seed of it was played.
When drafting, the nine arms' settings were only checked to be accepted by the environment (constructed,
no episode played).

### 19.1 Build (2026-12-09, before the registered run)

Code: [analysis/delivery_screen.py](analysis/delivery_screen.py) (`play <world> <level>` runs
`measure_lifespans.py` for one arm with the arm's settings as `--set` values; `check` reads the nine files
and writes `analysis/results/delivery_screen.json`), tests in
[tests/test_delivery_screen.py](tests/test_delivery_screen.py). Before playing, the script checks that the
checkpoint's settings, with the environment's defaults for those it did not save, are the reference
world's (cost 0.005, carry speed 0.85, father keeps 12, range 100, carry on, no steering, food not lost,
mate sense, no hand-over reward). The check refuses an arm file with another checkpoint, settings or seed
list. The bootstrap uses one random generator (seed 0) for the worlds in the order W1, W2, W3. No change
to the environment.

Codex review of the code (gpt-6.1-sol, medium), before any run: the bar of C could reject an exact 10%
rise through floating-point rounding (1.10 × 50 is not exactly 55). Fixed: both ratio bars are applied to
the arms' totals as fractions (4 × L2 ≥ 5 × L1 for energy, 10 × L2 ≥ 11 × L1 for children, which are
integers). The paired bootstrap now resamples the per-seed differences, the same quantity without the
rounding of a difference of two means. Tests added for the exact bars and just below them, the strict
lower end, the pairing and the checkpoint check; a targeted re-review found no further defect. The
registration is unchanged.

### 19.2 Result (2026-12-10): passed (W2 and W3 pass; W1 does not)

Code: commit e3d624e9. Run on 2026-12-09 23:33 to 2026-12-10 00:11 CET, nine arms of 200 episodes, seeds
70000-70199, one batch (`runs/delivery_screen.sh`, unit `delivery-screen`). Arms:
`analysis/results/delivery_<world>_<rule>.json`; verdict:
[results/delivery_screen.json](analysis/results/delivery_screen.json).

| World | Rule | Both species last (of 200) | Energy received per episode | Children coming of age per episode | Predator births per episode | Of children with a known fate, share that died |
|---|---|---:|---:|---:|---:|---:|
| W1, today | L0, lost | 193 | 0 | 18.5 | 39.1 | 41.1% |
| | L1, as trained | 196 | 122.2 | 24.4 | 47.4 | 35.4% |
| | L2, at once | 199 | 178.9 | 26.6 | 50.4 | 34.9% |
| W2, costly children | L0, lost | 141 | 0 | 5.2 | 16.6 | 64.3% |
| | L1, as trained | 175 | 78.3 | 9.5 | 24.7 | 53.7% |
| | L2, at once | 184 | 155.1 | 13.0 | 31.7 | 48.5% |
| W3, slower mothers | L0, lost | 183 | 0 | 11.7 | 27.3 | 47.5% |
| | L1, as trained | 189 | 121.5 | 18.7 | 38.8 | 38.3% |
| | L2, at once | 195 | 200.2 | 22.1 | 44.9 | 36.5% |

| World | V: L2 lasting (bar 150) | M: food L2 / L1 (bar 1.25) | C: children L2 − L1 (98⅓% interval) | C: L2 / L1 (bar 1.10) | Passes |
|---|---:|---:|---:|---:|---|
| W1 | 199, met | 1.46, met | +2.17 (+1.00 to +3.24) | 1.089, **not met** | no |
| W2 | 184, met | 1.98, met | +3.52 (+2.32 to +4.71) | 1.37, met | **yes** |
| W3 | 195, met | 1.65, met | +3.45 (+1.94 to +4.94) | 1.18, met | **yes** |

**Verdict: passed** (W2 and W3 pass). In both, under the same trained checkpoint, the rule that delivers a
father's surplus at once went with more food reaching mothers and more children coming of age than the rule
the policies were trained with. In W1 the children's interval lies above 0, but the rise (8.9%) is below the
registered bar of 10%, so W1 does not pass.

**Reported, not tested:**

- **Children with food as trained against food lost (L1 − L0, 95% intervals):** +5.9 children per episode (+5.0 to +6.9)
  in W1, +4.2 (+3.3 to +5.1) in W2, +7.0 (+5.9 to +8.1) in W3. Under this checkpoint, the food that
  arrives as trained goes with more children in every world, today's included.
- **Births and survival.** In every world the rise in children goes with more births. The share of children
  that died also falls from L1 to L2: clearly in W2 (53.7% to 48.5%; children per birth 0.383 to 0.409),
  slightly in W3 (38.3% to 36.5%; 0.482 to 0.493) and W1 (35.4% to 34.9%). So in W3 and W1 the gain comes
  mostly with more births, in W2 also with better survival per child.
- **Populations.** More food to mothers goes with more predators and fewer prey in every world (W2: 6.3 to
  7.2 predators, 69 to 64 prey). Predators died out in 25 of 200 W2 episodes under L1 and 16 under L2.
- **Losses.** With L2 nothing is discarded without a recipient (L1: 29 to 32 energy per episode), and 16 to
  29 per episode are handed over but not held, about as under L1.

**What this does and does not say.** One checkpoint, one batch, and a rule rather than a behaviour: in L2
the food arrives at once wherever the mother is, and the fathers' behaviour may differ from L1 because their
load input stays 0. Within those limits, in worlds where a child costs more or a carrying mother is slower,
more food from fathers went with more children coming of age, by 18 to 37% over the rule the policies
were trained with. In today's world the rise was smaller (9%) and did not reach the bar. The comparison with
section 16 shows the difference between the two sections' designs: there, two runs trained to different
policies received 122 and 212 and raised the same number of children; here, the same checkpoint under a
different delivery rule went with more food and more children. Section 16's flat result is therefore
compatible with the comparison of two different policies; section 16 did not isolate food delivery, and
its result does not show that food from fathers stops mattering. The policies were not trained in W2 or W3.

**Next, as registered:** a plan is written for the user to approve (which world, and which of the stopped
steps to retry there). Nothing is trained or run before that.

**Seen outside the registration (disclosed):** none. No arm file was opened before the check ran.


## 20. Helpers at the nest: does food from relatives other than the parents raise more children? (pre-registered 2026-12-09)

(Moved here unchanged on 2026-12-10 from `PREREG_FAMILY_HELPERS.md`, commits 64ebb193 and 5ec350bb, when this line was handed to the session that also wrote section 19; only the headings changed.)

**Status: agreed with the user on 2026-12-09, with the three proposals below (males only as helpers, the 8 unrelated founders, a bar of 10%). Step 0 is built ([analysis/helpers_step0.py](analysis/helpers_step0.py)) and not yet run; the helper rule is not built.** The draft was revised once after a Codex review
of the draft (gpt-6.1-sol, medium): relations defined exactly, target and load rules made exact, the
food-lost arm made a test, the open choices locked before step 0, and three claims narrowed. Chosen by the
user on 2026-12-08 ("option 2, after pair 2"): carry the family-reward idea of
[family_reward_continuous](../family_reward_continuous/) into the one world where giving raised children.
The three choices marked **open** below were settled by the user on 2026-12-09 as proposed, before step 0
was run, and none is changed after seeing its result. The text stays in this file while another session
edits RESULTS.md; it moves there as its own section, unchanged, when that is safe.

**Why.**

In [family_reward_continuous](../family_reward_continuous/RESULTS.md), food moved between adult relatives
did not pay, on total predator births nor on a giving family's share (two screens, 2026-12-08, both not
passed; the second screen's intervals still allow a small gain or loss). In this module, with food
brought by fathers to the mothers of dependent children, more children came of age: under fixed rules
(sections 12 and 13), and after training in both pairs of section 14 (met under the amended rule: pair 2
was judged at iteration 1,000, chosen with pair 1's results known). A child that depends on
food is the case in which a gift can decide whether it lives.

This step asks whether relatives other than the two parents can add to that. If even a fixed rule of help
from them raises no more children, a reward shared with those relatives (the family reward) is not worth
training here. If it does, a training plan is written for the user to approve.

Section 16 (2026-12-09) is a warning: a reward for the hand-over made 74% more food reach mothers, with
the same number of children. More food arriving is therefore not enough; the measure here is children.

**The world.**

The world of section 13: `SEXES` (8 founders, 4 of each sex, only females bear, the father is the nearest
fertile male), dependent children for 1,500 physics steps, carrying mothers at 85% speed, frozen BE-01
policies, and fathers that carry their surplus home by the hard-coded walk (they keep energy 12, carry the
rest, hand it over within 100 units of the carrier of their youngest dependent child). Section 13's
reference was not viable (109 of 200); with the walk it was (171 of 200). This section's reference is the
world with the walk.

A fixed rule with the walk makes this an optimistic feasibility screen, chosen on purpose: can help from
relatives raise children at all under these policies. It is not a strict upper bound: another rule of
timing or targeting could do better.

**The helper rule (new, off by default).**

- **Who helps (open; agreed: mature males, post-fertile ones included, without a living dependent child of their own).** Fertile
  females give birth at energy 12 and have little surplus; post-fertile predators had little to give in
  sections 5 to 10. The alternative adds post-fertile females (grandmothers).
- **Relatives (exact):** a dependent child is the helper's relative if it is (a) his maternal sibling:
  its mother is his mother; (b) his maternal sister's child: its mother is a female whose mother is his
  mother; or (c) his daughter's child: its mother is a female whose father is the helper. Mothers are read
  from the maternal descent lines (`ancestors`; the immediate mother is the latest ancestor, as the
  existing code reads it). Fathers of grown animals are not stored on the animal: the build keeps a map
  from each independent animal to the father recorded at its conception (the dependent record's father,
  carried over at independence). Paternal half-siblings and paternal sisters are not relatives here.
  Fostering is off, so a dependent child's carrier is its mother.
- **Target:** recomputed every physics step, as the father rule does: the carrier of the youngest living
  dependent child that is his relative (ties: the lower carrier ID). He walks towards her and hands over
  the whole load when within 100 units of her. If no such carrier lives at that step, the load is lost.
- **Load:** as the father rule: he keeps energy 12, the rest of a catch becomes a load (at most 24, more
  is lost); what the carrier cannot hold is lost. A helper catches prey also when satiated, as fathers
  do. A load does not feed him.
- **Who is a father:** a male with a living dependent child of his own is a father, not a helper, and
  follows the father rule. If a helper becomes a father while carrying a load, the load becomes his
  father load and goes to the carrier of his own youngest dependent child.

**Step 0, before the rule is built: is there anyone to help?.**

Founders are 8 unrelated adults, so relatives appear only after the first children come of age. The
pattern of sections 5 and 6 fit a shortage of kin, without showing it was the cause; this step measures
the supply of kin first. It needs a measuring script only, no
change to the environment.

- **Run:** the reference world, 100 episodes, seeds 14000-14099.
- **Measure:** counted at the end of every physics step. Helper-steps: one per living male who is
  mature (post-fertile males included), has no living
  dependent child of his own, and has at least one living target as defined above, counted once however
  many targets he has. Father-steps: one per living male with a living dependent child of his own. Both
  summed over the 100 episodes. If there are no father-steps, step 0 is not passed.
- **Bar:** helper-steps at least 25% of father-steps. Reasoning (an estimate, not a prediction): fathers
  brought about 120 energy per episode for about 7 more children (section 13), so 10% more children needs
  roughly 15% of that flow; 25% leaves room for helpers being further away.
- **Command:** `python -m predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis.helpers_step0 --episodes 100 --seed 14000`,
  writing `analysis/results/helpers_step0.json`.
- **Seen before registering (disclosed):** a trial of 2 episodes on seeds 0 and 1 to test the script and
  time it: helper-steps were 32% of father-steps (7,944 against 24,453), all in one of the two episodes.
  Two episodes say nothing, but they were seen.
- **Below the bar: stop.** The rule is not built, this registration ends, and the result goes back to
  the user. A world with other founders (for example families, as in section 7) would be a new
  registration, not a second try of this one.

**Founders (open; agreed: the 8 unrelated founders of section 13).**

The alternative starts from families, as section 7 did: a new world with its own viability check. Chosen
before step 0 and not changed after it.

**The screen (only if step 0 passes).**

**Arms** (200 episodes each, seeds 15000-15199, one batch):

| Arm | Rule | Role |
|---|---|---|
| reference | fathers bring it home | baseline |
| helpers, kin | plus the helper rule | tested |
| helpers, food lost | the helper rule, but what helpers hand over is lost (fathers' deliveries arrive as usual) | tested (control) |
| helpers, any mother | every mature male without a dependent child of his own helps, carrying to the nearest carrying mother | reported |

The food-lost arm keeps what the rule changes for the helper (hunting when satiated, walking away from his
hunting ground, no food for himself from a load) and removes only the arrival of helpers' food; only helper
deliveries are voided, not those of fathers. It keeps the rule, not the paths: once mothers' energy and
births differ, the episodes diverge.

**Tests:**

- **H0:** the reference is viable: both species last in at least 150 of 200 episodes.
- **H1 (bar open; agreed 10%):** children coming of age in the tested arm, summed over the 200 episodes,
  are at least 10% more than in the reference, and the 95% bootstrap interval of the difference per episode
  (10,000 resamples of seeds, paired by seed, percentile method, generator seed 0) lies above 0. Section 7
  used 10%, section 11 used 20%.
- **H2:** at most 20 fewer episodes in which both species last than in the reference.
- **H3, the food matters:** children coming of age in the tested arm are more than in the food-lost arm:
  the 95% bootstrap interval of the difference per episode (as in H1) lies above 0.

**Verdict:** passed only if H0, H1, H2 and H3 hold. Without H3 a pass could come from the helpers'
extra hunting and walking rather than from their food. **Hard stop either way.** If passed: a training plan (the
child rewards of section 14 also paid to helping relatives, against a control in which their food is
lost) is written for the user; nothing is trained before that. If not passed: help from non-parent
relatives stops in this world. No other range, keep level, bar, relation set or seed set is tried to
change the verdict.

**Reported, not tested:** energy carried, handed over and received by helpers; the energy lost, split by
cause (above the load limit, more than the carrier can hold, no target left, helper died, load left at the
end of the episode); the share of children born in the episode that died (children still dependent at the
end are left out); mean predators and prey; the any-mother arm.

**What to expect.**

Uncertain. For it: in section 12, every male giving to the nearest carrying mother at any distance raised
18.7 children against 15.0 with fathers only. Against it: the kin restriction and the walk cut that; few
relatives early in an episode; more hunting raised prey die-outs there (15 against 4 episodes); and
section 16 showed that more food can arrive without more children.

**Limits known in advance.**

A fixed rule with a hard-coded walk: an optimistic screen, not evidence that relatives would learn to help or that
help would evolve. The measure is children raised in the whole population; it does not show that families
with helpers outgrow families without them, which was the point of the second screen in
family_reward_continuous. The policies were trained without sexes, aging, children or giving. The
relations, keep level 12, range 100, bars and seeds are choices. The 25% bar of step 0 assumes that
children rise in proportion to food received, which earlier sections do not establish (section 16 is a
case where they did not).

### 20.1 Step 0 result (2026-12-09): passed

100 episodes of the reference world, seeds 14000-14099
([analysis/results/helpers_step0.json](analysis/results/helpers_step0.json)): helper-steps were 36.0% of
father-steps (470,324 against 1,306,332; bar 25%). By relation (a male can count in more than one):
maternal sibling 165,202, maternal sister's child 209,526, daughter's child 152,653. 80 of the 100
episodes had helper-steps; both species lasted to the end in 83.

As registered, the helper rule is built next and the screen follows. Step 0 measures how often a male has
a relative's dependent child alive, not how near he is to it or how much food he could bring; the bar's
reasoning assumed that children rise in proportion to food received.

## 21. The hand-over reward where children cost more: does more food arrive, and are more children raised? (pre-registered 2026-12-10)

**Why:** section 16 paid fathers for the food they hand over, in today's world: more food reached mothers
(212 against 122 energy per episode) but the children coming of age were the same. Section 19 then found,
under one checkpoint, that more food from fathers went with clearly more children where a child costs
twice as much (W2: +37%), and with less in today's world (+9%, below its bar). W2 had the largest observed
proportional increase in section 19 (in absolute terms W2 and W3 were alike: +3.52 and +3.45 children per
episode) and is chosen as the next candidate. This section repeats section 16 in W2. Chosen by the user on 2026-12-10 ("do as
you recommend": the costly-children world, and section 16 redone there). No change to the environment.

**The world:** section 16's in everything, with `dependency_cost` 0.01 instead of 0.005: each dependent child
takes twice as much energy from its carrier per step.

- **Reward arm (`TRAIN_FATHERS_COSTLY_REWARD`):** `TRAIN_FATHERS` with `dependency_cost` 0.01 and
  `predator_father_handover_reward` 1.0 (the father is rewarded 1 for each unit of energy the mother receives
  from a load he hands over).
- **Reference (`TRAIN_FATHERS_COSTLY`):** the same without the hand-over reward, trained beside it in the
  same batch.

Everything else as section 16: two sexes, carrying mothers at 85% speed, fathers carry their surplus above
12 energy without a steering rule, automatic hand-over within 100 units, mate sense, 10 at a conception, 1
per completed year and 10 at the coming of age to both parents.

**Runs:** one pair first (reward, reference), both species from scratch, the module's PPO settings, 14
simulation workers per run, 1,000 iterations. Launcher: [train_kin.py](train_kin.py), arms
`costly_reward` and `costly_reference`. The check script
([analysis/fathers_reward_costly_check.py](analysis/fathers_reward_costly_check.py)) refuses other settings.

**Measures:** per episode, from `measure_lifespans.py` with the run's own settings: energy received by
mothers (`energy_received`), children coming of age (`children["cohort"]["independent"]`, as in section 19;
section 16 used all children coming of age, `children["all"]["independent"]`, which is reported too), and
whether both species last (`outcome == "coexist"`). All episodes are included. Movement as in sections 14.3
and 16 ([analysis/fathers_return.py](analysis/fathers_return.py)): the loaded fathers' speed toward the
mother over all their decisions more than 100 units from her, as a share of top speed.

**Early check (checkpoints of iteration 300; 100 episodes, seeds 71000-71099, and for the movement 50
episodes, seeds 71100-71149):** the pair is stopped, and nothing further is run, if either holds:

- (a) as in section 16: the reward arm's mothers do not receive more energy per episode than the
  reference's, and the reward arm's loaded fathers move toward her at under 0.12 of top speed (undefined
  speed: this part does not hold);
- (b) poor coexistence at iteration 300: in both arms, both species last in fewer than 50 of the 100
  episodes.

A stop by either rule ends the section with the verdict **"stopped by the early rule"** (not met), and no
second pair is run. It does not show that the world cannot be learned or that the reward does not work
later in training: both rules can stop slow learning.

**Procedure (as in section 16):** the two runs are systemd units. A watcher unit plays the two iteration-300
checkpoints while training goes on, runs the check, and stops both runs and the end-test unit if it says
"kill". A second watcher waits for both runs to end, plays the final checkpoints and runs the end tests. A
second pair, if any, is two new training runs from scratch, launched by hand after the first pair's verdict
is written.

**End tests (final checkpoints; 200 episodes, seeds 72000-72199):**

- **D0, the reward world is viable:** both species last in at least 150 of the 200 episodes of the reward
  arm.
- **T1, more food arrives:** energy received per episode, reward arm minus reference, with the 95% bootstrap
  interval above 0, and the reward arm's mean at least 1.25 times the reference's (if the reference's mean
  is 0, the interval alone decides).
- **T2, more children:** children coming of age per episode (cohort), reward arm minus reference, with the
  95% bootstrap interval above 0.

Bootstrap: 10,000 resamples of the paired per-seed differences, percentile method, random seed 0; bars on
unrounded values; the 1.25 bar applied to the totals as 4 × reward ≥ 5 × reference.

**Verdict:** met if D0, T1 and T2 hold in this pair; then a second pair is run with nothing changed (new
training runs; seeds fixed now: early 73000-73099, movement 73100-73149; end 74000-74199, movement
74200-74299), and the section is met only if that pair meets them
too. If any fails in the first pair, the section is not met and no second pair is run. **Hard stop** either
way: no retuning of the reward's size, the cost, the range, the inputs or the training length without the
user.

**Read beside the verdict, fixed in advance, not part of it (final checkpoints, 100 episodes, seeds
72200-72299):** "loaded fathers head for her more than in the reference" if the loaded fathers' speed toward
the mother, reward minus reference, has its 95% bootstrap interval above 0 (resamples of episodes, paired by
seed); with that speed, the share of a father's decisions within 100 units of her and the share with a load,
in each arm.

**Reported, not tested:** coexistence and which species died out, births, cohort children coming of age per
birth (all births in the denominator, also those too late for the cohort; not a survival probability), the share of
dependent children that die, energy eaten and handed over, handed-over energy not received, mean
populations, both arms; and all children coming of age (the measure of section 16).

**What to expect:** T1 likely met, as in section 16. T2 is the open question. Section 19 supports trying
this, but does not make a pass likely: section 19 varied the delivery rule under one checkpoint trained in
today's world, and here both species are trained afresh in W2, which can remove the shortage of food for
children, change the prey, or take longer to learn; and the reward changes what both species learn. D0 may fail: under the trained policies of today's world,
W2 lasted in 175 to 184 of 200 episodes, and policies trained in W2 from scratch may do worse or better.
Criterion (b) of the early check stops a pair whose populations mostly die out by iteration 300.

**Limits known in advance:** as in section 16. One run per arm in a pair, training not seeded, so a pair's
difference can come from the two runs having learned different ways to hunt; hence the second pair. The
bootstrap covers episode-to-episode variation only. The reward is imposed: a pass shows that under the
rewarded policies more food is received and more children are raised than under the reference's, not that
giving pays for itself, nor what the delivered food alone contributes. T2 counts children coming of age in
total: a pass can come with more births and no better survival per child, and D0 concerns the reward arm
only, so the reference may last less often. These are read beside the verdict. T2 has no bar on the size of
the increase (section 19 had 10%). The hand-over stays automatic, the
mate's position is given, the father is the nearest male at the conception. The cost 0.01 was chosen
after seeing section 19, where it had the largest observed proportional increase; fresh seeds do not make
it the best world. The bars
and the 1,000 iterations are choices.

**Seen before registering (disclosed):** all of sections 1 to 20, including section 19's result in W2. Of this
section, nothing was run.

### 21.1 Build and review (2026-12-10, before the runs)

Settings `TRAIN_FATHERS_COSTLY` and `TRAIN_FATHERS_COSTLY_REWARD` in
[config/config_env.py](config/config_env.py); arms `costly_reward` and `costly_reference` in
[train_kin.py](train_kin.py); check script
[analysis/fathers_reward_costly_check.py](analysis/fathers_reward_costly_check.py), which reuses section 16's
movement measure and interval; tests in [tests/test_fathers_reward_costly.py](tests/test_fathers_reward_costly.py).
No change to the environment. Codex review (gpt-6.1-sol, medium) of the registration and code, before any
run: the decision rules were implemented as registered; it asked to state what an early stop means, to
specify the stopping procedure, to label children per birth correctly, to narrow the reason for choosing
W2, to weaken the prediction, to state what a pass can come with, and to test the input checks and the
boundaries. All were applied above, and a targeted re-review found no further defect.

### 21.2 Early check of pair 1 (2026-12-10): continue

Checkpoints of iteration 300 of both runs (`runs/aging_family_provisioning_2026-12-10_05-25-54_568590`,
reward; `..._05-26-19_627734`, reference), 100 episodes each (seeds 71000-71099) and 50 for the movement
(seeds 71100-71149). Result: [analysis/results/fathers_reward_costly_early_pair1.json](analysis/results/fathers_reward_costly_early_pair1.json).

| Iteration 300 | Reward arm | Reference |
|---|---|---|
| Both species last (of 100) | 95 | 95 |
| Energy received by mothers per episode | 191.1 | 147.6 |
| Energy handed over per episode | 238.9 | 181.5 |
| Loaded fathers' speed toward the mother (share of top speed, >100 units away) | 0.116 | 0.090 |
| Births per episode | 31.2 | 34.8 |
| Children coming of age per episode (cohort) | 13.4 | 14.9 |
| Cohort children coming of age per birth | 0.429 | 0.428 |

- Rule (a): more food arrives in the reward arm (191.1 against 147.6), so (a) does not hold, although the
  loaded fathers' speed toward her (0.116) is under 0.12.
- Rule (b): both species last in 95 of 100 episodes in each arm, so (b) does not hold.

**Verdict of the check: continue.** Training goes on to iteration 1,000. This is an interim reading, not a
test: the numbers are point estimates without intervals, at under a third of training. At this point the
reward arm has fewer births and fewer children coming of age than the reference, with nearly the same share per
birth (0.429 against 0.428); the end tests (T1, T2) decide.

The check came about two hours later than expected: both runs train at about 47 s per iteration, not the
26 s assumed when launching. Nothing in the procedure changed.

### 21.3 Result of pair 1 (2026-12-10): not met; hard stop

Final checkpoints (iteration 1,000) of both runs, 200 episodes each (seeds 72000-72199) and 100 for the
movement (seeds 72200-72299); intervals are 95% paired percentile bootstrap (10,000 resamples, seed 0). Result:
[analysis/results/fathers_reward_costly_final_pair1.json](analysis/results/fathers_reward_costly_final_pair1.json).

| Iteration 1,000 | Reward arm | Reference | Reward minus reference (95% interval) |
|---|---|---|---|
| Both species last (of 200) | 185 | 185 | |
| Energy received by mothers per episode | 191.3 | 115.3 | +76.0 [+63.8, +88.4], 1.66x |
| Children coming of age per episode (cohort) | 12.14 | 13.65 | −1.51 [−2.49, −0.50] |
| All children coming of age per episode | 12.14 | 13.65 | −1.51 [−2.53, −0.52] |
| Births per episode | 30.3 | 32.8 | |
| Cohort children coming of age per birth | 0.400 | 0.416 | |
| Share of dependent children that die (known fates) | 0.503 | 0.473 | |
| Energy handed over per episode | 231.2 | 140.7 | |
| Energy eaten per episode | 989.6 | 1125.9 | |
| Mean predators / prey | 7.1 / 66.4 | 7.4 / 66.2 | |

- **D0 met:** both species last in 185 of 200 episodes of the reward arm (bar 150).
- **T1 met:** mothers receive 76.0 more energy per episode, interval above 0, 1.66 times the reference.
- **T2 not met:** the reward arm has 1.51 fewer cohort children coming of age per episode, with the interval
  wholly below 0.

**Verdict: not met.** No second pair is run. **Hard stop:** no retuning of the reward's size, the cost, the
range, the inputs or the training length without the user.

**Read beside the verdict:** loaded fathers head for her more than in the reference (0.152 against 0.122 of
top speed; +0.030 [+0.022, +0.038]). Within 100 units of her: 28% of the reward fathers' decisions against
16%. With a load: 30% against 38%.

**What this does and does not say.** In this pair, as in section 16 in today's world, the rewarded fathers
bring more food to the mothers. Here, where a child costs twice as much, the rewarded policies also go with
fewer children coming of age, not more. The run-to-run difference is not covered by the interval: with one
run per arm, the lower count can come from the two runs having learned different ways to hunt, not from the
reward. Reported, not tested: the reward arm eats about 12% less energy, has fewer births and a slightly
lower share of children coming of age per birth. One possible reading is that fathers paid to deliver spend
time near the mother instead of hunting, so the family's total intake falls. This pair does not show that.
Section 19's W2 increase (L2 against L1, under one fixed checkpoint) was not observed in this separate
reward-against-reference comparison, where both species were trained afresh in W2.


## 22. Pair bonding, step 5: does a staying male recover when the way back costs him less? (pre-registered 2026-12-10)

**Registered 2026-12-10, before any run of the registered seeds.** Agreed by the user on 2026-12-10 ("agreed,
build and run it"). Drafted 2026-12-09 after step 4 (section 18), when the user chose gentler staying, with
step 4's rule as an arm beside it, to see whether the rush back or the nearness itself is what costs a
staying male; revised twice after Codex reviews (gpt-6.1-sol, medium), which found that halving the speed
saves no energy on the way back (below), so a third arm takes the energy cost of the way back away. Updated
2026-12-10 after sections 19 to 21 with the reason below, a stopping rule for the fathers line (a project
decision that changes what follows each verdict, not the verdicts) and two limits; design, tests and seeds
unchanged. A screen without training and without heredity, with a hard stop either way.

**Why.**

In step 4 (section 18.2) a male held near the mother of his dependent child, by a rule that steered him back
at top speed whenever he was farther than 100 units from her, had about half the children that grew up of a
male that did not stay (S = 0.56 [0.53, 0.59]); a staying keeper had 0.72 [0.67, 0.76] of a leaving
keeper's. Staying males had a lower mean age at death, ate less per step, and staying providers handed over
about a third as much food. Two candidate reasons were named and not separated: **the way back** (the energy
of running back to her) and **the nearness** (a male near her hunts where she hunts, and is steered instead
of hunting while he returns).

**Why now (2026-12-10).** Sections 16 and 21 paid fathers for the food they hand over: more food reached
mothers both times, and the children coming of age were the same (section 16) or fewer (section 21, where a
child costs twice as much). Section 19 found more children from more delivered food only under one fixed
checkpoint, under an imposed change of the delivery rule. The added hand-over reward did not increase the
children coming of age in either trained pair, and a reward added from outside says nothing about whether
giving pays the giver. Toward the goal of the
project (cooperation that emerges because it pays), the open question for fathers is whether a male who stays
near the mother of his child gets more of his own children through to independence than one who leaves. This
screen asks that, without training, for the cheapest change that step 4 left open: the way back. T3 is that
question.

**What the earlier data and the rules suggest (an illustration, not a prediction).**

- **Halving the speed saves no movement energy on the same path.** Moving costs 0.0028125 energy units per
  step per unit of speed, so a given distance costs the same at any speed; at half speed it takes twice as
  many steps. Halving the speed of staying therefore mainly changes time: he is steered for more steps and
  is far from her for longer. The carrier moves too, so how much longer cannot be read off; it has to be
  measured.
- **What the way back cost in step 4, roughly.** A staying provider was farther than 100 units from her in
  about 343 steps while he had a living dependent child (a staying keeper 315). These counts include steps
  in which a provider carried a load (he then heads for her anyway) and steps after his fertile age. If all
  343 were run at top speed (5), they cost about 343 x 5 x 0.0028 = 4.8 energy units in movement; a leaving
  male also moves in those steps by his own policy, so the extra cost is less. Over his steps as a possible
  father a staying provider ate about 30 energy units, a leaving provider about 39. This is a simplified
  calculation; energy is charged on the actual velocity, after acceleration and collisions, and how energy
  translates into survival and children need not be proportional.
- **So, open.** Taking the cost of the way back away (arm F) could recover part of the deficit, or little.
  Halving the speed (arm H) is expected to help little or to make things worse; it is kept because the user
  chose it, and because it measures the net effect of a gentler rule.

**World.**

As in section 18 (step 4): `SEXES`, carrying mothers at 85% speed, frozen BE-01 policies, the "bring it
home" rule for providers (keep 12, range 100), the father of every child is the nearest fertile male, four
kinds of male (staying provider, leaving provider, staying keeper, leaving keeper; one of each among the
founders in a random order, a son's kind drawn with equal chance; not inherited), staying distance 100.

**A staying step** is a physics step in which the staying override moves a male (he is of a staying kind,
has a living dependent child, is farther than 100 units from the carrier of his youngest one, and carries
no load). A provider with a load heads for her at top speed by section 13's rule, in every arm, and such a
step is not a staying step. Two new settings, off by default:

- **The speed of staying:** the fraction of the male's current top speed that the override asks for in a
  staying step (the desired velocity; acceleration, collisions and the speed cap work as for any move).
- **Free staying:** in a staying step the male pays the resting cost but not the cost of movement.

**Arms and run.**

- **Arm R:** speed 1.0, movement paid (section 18's rule, on new seeds).
- **Arm H (gentler):** speed 0.5, movement paid.
- **Arm F (diagnostic):** speed 1.0, movement not paid in staying steps. Not a realistic rule: it asks what
  staying would be worth if the way back cost no energy.

2,000 episodes per arm on the same seeds, 60000-61999, so the arms are paired by seed. About an hour and a
half of compute. Played in two parts with one futility check between them (below).

**What is measured.**

Per arm, as in section 18: C (children that reach independence within the episode), M (males that count), E
(steps as a possible father) per kind; S, K, G and B. New:

- **W_F = S in arm F / S in arm R** and **W_H = S in arm H / S in arm R**: the change in a staying provider's
  output relative to a leaving provider's. Each is a ratio of ratios computed from pooled sums.

All ratios are computed from sums over the episodes, not averaged over episodes. Intervals: 95% bootstrap,
percentile method (numpy's `percentile`, linear method, 2.5 and 97.5), 10,000 resamples, numpy's default
generator with seed 0. The unit is the seed: the episodes of the three arms are joined by seed (each arm
must hold exactly seeds 60000-61999), a resample draws 2,000 seeds with replacement and recomputes the sums
of all three arms from the same draw. "Interval above 1" means its lower end is greater than 1. A measure
used by a test that cannot be computed in the data or in any resample makes that test "not answered";
nothing is dropped. A reported measure that cannot be computed does not affect any test. Every episode is
played to its end; there are no failed or partial episodes to treat (an episode that raises an error stops
the run, which is then not answered).

**Tests, set before the run.**

- **T0 (enough to measure):** in each arm each kind has at least 500 children that reach independence.
- **T1 (the way back's energy):** W_F is at least 1.20 and its interval lies above 1. Met means: with the
  energy of the way back not charged, a staying provider recovered at least a fifth of his output relative
  to a leaving provider, at this mix of kinds.
- **T2 (gentler staying):** W_H is at least 1.20 and its interval lies above 1. Met means the same for
  staying at half speed.
- **T3 (gentler staying pays):** in arm H, S is at least 1.10 and its interval lies above 1. If arm R
  reproduces step 4's S of about 0.56, this needs W_H of about 2: a reversal of the staying disadvantage,
  not a partial recovery.

Each test has its own verdict: met, not met, or not answered (T0 failing makes all three not answered). There
is no pass of the step as a whole. "Not met" does not show that the way back or the speed has no effect: a
smaller recovery, or a clear worsening, both read "not met" and are reported with their values.

**Futility check, part of this registration; the only look before the end.** Seeds 60000-60499 are played
first in all three arms. The run stops if and only if, on those 500 paired seeds, W_F is below 1.05 or
cannot be computed, and W_H is below 1.05 or cannot be computed; it then stops, and T1 to T3 read "stopped early; not evaluated". A value of exactly 1.05
continues. A continued run includes those 500 seeds. T3 is abandoned with the others, although it concerns
S in arm H and not the ratios; this is a decision about compute and can abandon a T3 or T1 that would have
been met. The final analysis gives no verdict unless the check was made on exactly those seeds in all three
arms and let the run go on, and recomputes the check from the stored data. Intervals of a continued run are
not adjusted for the check.

**Precision, a planning guess.** Scaling step 4's interval, S in one arm is known to about 7-8% either way
with 2,000 episodes, and W to about 11% if the arms were uncorrelated (pairing may narrow it). At a true W of
1.20 the futility check would stop about 1 in 10 runs, and T1 or T2 would be met about half the time, since
the estimate itself must reach 1.20.

Reported and not tested: C/M per kind in each arm and its ratio to arm R (so that a change in W can be read
as a change in staying males or in leaving males); S, K, G and B per arm with intervals; G_F and G_H over G in
arm R; per kind and arm the items of section 18's list (energy eaten per step as a possible father, energy
handed over, mean age at death, share of children with a known fate that grew up); per arm the number of
staying steps per staying male, the share of his steps with a living dependent child in which he was
farther than 100 units from her, and the movement energy he paid; arm R next to section 18 (descriptive
only, no criterion).

**After the verdicts: hard stop either way.**

Staying as a fixed rule is closed after this step whatever the outcome. A next step would be of another kind
(learned staying, courtship feeding or shared paternity) and needs a new decision by the user.

**Stopping rule for the fathers line (a project decision, added 2026-12-10).** If T3 is "not met", "not
answered" or "stopped early; not evaluated", the fathers line closes. Only "not met" evaluates T3 against its
registered bar; the other outcomes leave it unanswered, and none of them excludes a smaller benefit, or a
favourable reading in another arm. In each case the registered T3 criterion for half-speed staying was not
established; giving under a fixed rule went with more children per male (sections 15 and 18), but the added
hand-over reward did not increase the children coming of age (sections 16 and 21). The fathers line in this module then ends: no further fixed rules, rewards or settings for fathers' giving or
staying are proposed, and the project's next step for cooperation is looked for elsewhere, with the user. If
T3 is met, the only proposed follow-up is learned staying (staying left to the male's policy, with children
that grew up as the only reward for it), registered separately and agreed by the user first.

**Limits known in advance.**

- **Arm F is a diagnostic, not a behaviour.** It removes one cost by fiat. T1 met means only that removing
  the charge raised a staying provider's output relative to a leaving provider's by the registered amount
  (which can also come about through a change in leaving providers); T1 not met means that this was not
  established, not that the cost lies elsewhere. What else costs a staying male (time steered, hunting near
  her, survival of the children) is not separated further.
- **W is relative output at a changed population.** All kinds share each arm's world; changing the rule for
  staying males also changes what leaving males meet. Hence C/M per kind and arm is reported.
- **Staying is still a hard-coded override.** Two speeds and one diagnostic only; a male that keeps hunting
  on the way back is not tested; no other distance, mix of kinds or bar is tried.
- **Today's world, not the costly-children world.** Under one checkpoint, section 19's changed delivery rule
  went with a larger proportional increase in children in W2 (a child costs twice as much) than in today's
  world; whether staying would benefit there is untested. Today's world is kept so that arm R
  can be read next to section 18; W2 is not tried here, and a fail here does not cover W2.
- **Frozen policies.** Like section 19, this is a screen under fixed policies. Section 19's W2 gain under a
  fixed checkpoint was not reproduced in section 21's separate reward-against-reference training comparison.
  T3 met is a reason to try learning, not evidence that it will work.
- Paternity is certain; kinds random and not inherited; policies trained without sexes, children, giving or
  staying; one batch; children still dependent at the end are left out.

### 22.1 Build (2026-12-10, before the registered run)

Settings `predator_male_stay_speed` (fraction of top speed asked for in a staying step, in (0, 1], default
1.0) and `predator_male_stay_free` (default False), both refused without `predator_male_stay_range`, in
[environment.py](environment.py). A staying step is marked in the move (a staying male too far from the
carrier of his youngest dependent child, whom no load already sends to her); in the energy update such a male
pays the resting cost and, unless staying is free, the movement cost on his actual velocity. Per staying male,
the staying steps and the movement energy paid in them (`stay_cost` in the episode records of
[measure_lifespans.py](measure_lifespans.py)). Analysis:
[analysis/pair_bonding_gentle.py](analysis/pair_bonding_gentle.py) (section 18's tally and checks, the paired
bootstrap over seeds with one draw for all three arms, W_F, W_H, S_H, the futility gate, recomputed from the
stored table at the end); tests: [tests/test_pair_bonding_gentle.py](tests/test_pair_bonding_gentle.py); run
script `runs/pair_bonding_gentle.sh` (untracked; three arms of a part at the same time, 8 workers each).

Checks before the run, not on registered seeds: with arm R's settings, seeds 50000 and 50001 replay section
18's records exactly (every field equal; the new `stay_cost` added). A smoke test of all three arms on seeds
900000-900003 (4 episodes each) ran and passed the record checks; movement energy per staying step was about
0.0096 in R, 0.0064 in H and 0 in F, with more staying steps per staying provider in H (862 against 246 in
R, on 5 and 7 males). These four episodes are not used.

Codex review (gpt-6.1-sol, medium) of the build, before the run: no blocker; the arms, the staying step, the
measures, the verdicts, the paired bootstrap and the futility gate match this section. Two minor findings,
both fixed: an invalid interim record was labelled "stopped early" instead of "not answered" (fixed, with its
test); with the delivery steering off (not in these arms) a loaded male could be treated as staying (the
staying step now requires no load explicitly; arm R still replays seeds 50000-50001 exactly). Tests added
for consecutive staying and non-staying steps and for leaving males. 309 module tests pass.

### 22.2 Result (2026-12-10): T1, T2 and T3 not met; the fathers line closes

The futility check let the run go on: on seeds 60000-60499, W_F was 1.208 and W_H 0.934 (bar 1.05 for
either; [results/pair_bonding_gentle_interim.json](analysis/results/pair_bonding_gentle_interim.json)). All
2,000 seeds were played in each arm (about 1.5 hours). Verdicts and measures:
[results/pair_bonding_gentle_screen.json](analysis/results/pair_bonding_gentle_screen.json); counts per episode
and arm: [results/pair_bonding_gentle_table.json](analysis/results/pair_bonding_gentle_table.json); the records:
`pair_bonding_gentle_{R,H,F}_part1.json` and `pair_bonding_gentle_{R,H,F}_part2.json.gz` (gzipped). Intervals:
95% paired percentile bootstrap over seeds (10,000 resamples, seed 0).

| Arm | S (staying / leaving provider) | K | G | B | Children that grew up, per male: SP / LP / SK / LK |
|---|---|---|---|---|---|
| R (top speed, paid) | 0.570 [0.531, 0.611] | 1.01 | 1.38 | 0.043 | 0.636 / 1.116 / 0.460 / 0.632 |
| H (half speed, paid) | 0.536 [0.498, 0.576] | 0.91 | 1.26 | 0.025 | 0.608 / 1.134 / 0.484 / 0.667 |
| F (top speed, free) | 0.673 [0.626, 0.724] | 1.13 | 1.46 | 0.114 | 0.694 / 1.030 / 0.475 / 0.613 |

- **T0 met.** The fewest children that grew up for one kind in one arm was 1,424 (staying keepers, arm R;
  bar 500).
- **T1 not met.** W_F = 1.18 [1.08, 1.29]: the interval lies above 1, but the value is below the bar of 1.20.
- **T2 not met.** W_H = 0.94 [0.86, 1.03].
- **T3 not met.** S_H = 0.54 [0.50, 0.58]: at half speed a staying provider had about half the children that
  grew up of a leaving provider (bar 1.10).

**Reported, not tested:**

- **Arm F against R, per male:** staying providers had 1.09 times the children that grew up, leaving providers
  0.92 times. So part of W_F comes from leaving providers doing worse when staying males pay nothing on the way
  back (they share the world), not only from staying providers doing better. Staying providers in F lived
  longer (mean age at death 5,631 against 5,179 in R) and handed over more (5.7 against 4.3 per male); B rose
  to 0.114 [0.092, 0.137].
- **Arm H against R:** a staying male was farther than 100 units from her in 58% of his steps with a
  dependent child, against 36%. He paid about the same movement energy in staying steps (3.3 against 3.1 per
  staying provider), spread over more steps (523 against 331). Staying providers had 0.96 times their
  children that grew up in R.
- **Arm R next to section 18** (other seeds, same rule): S 0.57 against 0.56; children that grew up per male
  0.636 / 1.116 / 0.460 / 0.632 against 0.634 / 1.136 / 0.438 / 0.612.
- Both species lasted in 1,247 (R), 1,279 (H) and 1,242 (F) of 2,000 episodes; 4.42, 4.56 and 4.34 children
  grew up per episode.

**What this does and does not say.** Under this hard-coded rule, at this mix of kinds and with frozen
policies, staying near the mother of his child cost a male about half his children that grew up, at top
speed or at half speed. Taking away the energy cost of the way back (a diagnostic, not a behaviour)
raised the staying/leaving-provider ratio by about 18% relative to arm R (W_F 1.18, interval above 1, below
T1's bar of 1.20). The ratio was still only 0.67, so a staying provider remained about a third behind a
leaving one. Removing the movement charge raised his relative output, but T1 was not met, and this
diagnostic does not establish how much of the shortfall is due to that charge; other candidates named in
section 18 (time steered instead of hunting, hunting where she hunts) are not separated here. It does not show that staying cannot
pay in another form, in another world (for example where a child costs twice as much), or under learned
policies.

**Stopping rule applied: the fathers line in this module closes.** T3 is not met. As registered, no further
fixed rules, rewards or settings for fathers' giving or staying are proposed; the project's next step for
cooperation is looked for elsewhere, with the user.
