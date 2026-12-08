# family_reward_continuous: results

Section 1, a screen without training, was not passed (2026-12-08): no fixed rule
of giving raised predator births. Section 2, the training experiment, was
registered to run only if the screen passed, so it is not run.

## 1. Screen: can giving raise predator births at all? (pre-registered 2026-12-08)

**Why:** the first kin rules in aging_continuous (giving and fostering by old
predators, as fixed rules) gave small or unreplicated gains. Before any training
here, this asks whether the give action can help at all: a gift moves energy and
makes none, so it raises births only if the receiver makes more of the energy
than the giver would. If no fixed rule of giving raises predator births with
frozen policies, training predators to give is not worth its compute.

**The world:** the base world with 9 founding predators in 3 families of 3 that
start together, and the give action (0.25 energy per physics step to the nearest
family member within 50 units that is not full, never below energy 5). No kin
inputs, so that run BE-01 of base_environment_continuous (33 inputs) plays in it.
BE-01's policies choose every move; the script
([analysis/give_screen.py](analysis/give_screen.py)) adds the give part of each
predator's action by a fixed rule, decided anew at every decision from the state
at that moment. The choice then holds for the physics steps of that decision (8
at most), while the environment picks the receiver anew in every physics step. So
within a decision a gift can go to a member for which the rule's condition no
longer holds. Actions are sampled from the policies, as in training.

**Arms** (the same seeds in each):

- **never:** the reference. Nobody gives.
- **always:** every predator gives all the time.
- **hungrier:** a predator gives if its receiver has less energy than itself.
- **rescue:** a predator gives if its receiver has less than 2.5 energy (half of
  what a newborn starts with).

**Runs:** 200 episodes per arm, seeds 5000 to 5199. Then, for every rule that
passes, and only for those, 200 more episodes of that rule and of the reference
on seeds 6000 to 6199.

**Tests per rule, on each set of seeds:**

- **H1, more births:** mean predator births per episode are at least 10% above
  the reference's, with the 95% bootstrap interval of the relative difference
  above 0. The interval: 10,000 resamples of the episodes, drawn independently
  within each arm (not paired by seed); per resample the rule's mean divided by
  the reference's mean, minus 1; the 2.5th and 97.5th percentiles; generator
  seed 0 for each rule. A resample in which the reference has no births at all
  counts as a difference of 0.
- **H2, the world holds:** the number of episodes in which both species last to
  the end is at most 20 below the reference's.

**Verdict:** a rule passes a set of seeds if it meets H1 and H2 there. The screen
is passed if at least one rule passes both sets (the same rule in both). If no
rule passes the first set, the second is not run. The script judges one set of
seeds at a time; the second set is started by hand for the rules that passed. **Hard stop** if the screen is not passed: no
training (section 2), and no new rules, amounts, ranges or keep levels without
the user.

**Reported, not tested:** predators starved, mean number of predators, episode
length, prey births, energy given per episode.

**What to expect:** uncertain. "always" is the least likely: two members that
both give only pass energy back and forth, and a giver near its own birth loses
it. "rescue" gives where energy should be worth most, to a member about to
starve, but such moments may be too rare to move births by 10%.

**Limits known in advance:** BE-01's predators were trained without families or
giving, from 6 unrelated founders; they do not adapt to gifts, so this is what
giving does to their unchanged hunting, not what predators would learn. Three
rules are tested, so one may pass the first set by chance; the second set is
there for that. Births per episode depend on how long episodes last. The
thresholds (10%, 20 episodes), the rules and the level 2.5 are choices.

**Seen before registering (disclosed):** 8 episodes with random actions in the
family world without the give action (seeds 0 to 7), to test the measuring
script. A trial of 2 training iterations of `GIVE_SHARE_ALL` on 2 workers, and 4
episodes played from its checkpoint (1.7 energy given per episode), to test
training with the give action. A trial of this screen on 2 episodes per arm
(seeds 0 and 1) to test the script and time it: predator births per episode were
25.0 (never), 17.0 (always), 26.5 (hungrier) and 29.5 (rescue). Two episodes say
nothing, but they were seen.

Everything above in this section was committed before the runs were started.

### 1.1 Result (2026-12-08): not passed

No rule raised predator births; all three lowered them. As registered, the second
set of seeds was not run, and there is no training (section 2).

200 episodes per arm, seeds 5000 to 5199
([analysis/results/give_screen.json](analysis/results/give_screen.json)):

| Arm | Predator births per episode | Difference from never (95% interval) | Both species to the end | H1 | H2 |
|---|---|---|---|---|---|
| never | 32.1 | | 163 | | |
| always | 24.6 | -23.4% (-27.4 to -19.3) | 143 | not met | met |
| hungrier | 23.5 | -26.6% (-30.4 to -22.7) | 139 | not met | not met |
| rescue | 29.0 | -9.6% (-13.9 to -5.3) | 152 | not met | met |

Reported, not tested:

| Arm | Energy given per episode | Predators starved per episode | Mean predators | Episode length (physics steps) | Episodes ended by prey dying out |
|---|---|---|---|---|---|
| never | 0 | 28.4 | 12.0 | 7,390 | 37 |
| always | 980 | 20.7 | 12.1 | 6,829 | 57 |
| hungrier | 419 | 19.9 | 12.0 | 6,814 | 61 |
| rescue | 18 | 25.3 | 12.1 | 7,125 | 48 |

Predators never died out in any arm.

**Looked at afterwards (not registered):** per 1,000 physics steps lived by
predators, births were 0.36 (never), 0.30 (always), 0.29 (hungrier) and 0.34
(rescue), and deaths by starvation 0.32, 0.25, 0.24 and 0.29. So with giving,
fewer predators starved and fewer were born, the mean number of predators stayed
at 12, and more episodes ended early because the prey died out. This is
consistent with gifts reducing starvation while births are lower, with the
number of predators set by the prey available. The screen cannot tell this
explanation from others.

**What this says and does not say.** With these frozen policies, these three
rules and these give settings, moving food between family members did not raise
births; even giving only to a member about to starve lowered them. It does not
say that no way of giving could help, nor what predators would learn if trained
with the give action and a family share: BE-01's predators did not adapt to
gifts. But the registered condition for spending training on it is not met.

**Hard stop.** No training, and no new rules, amounts, ranges or keep levels
without the user.

## 2. Training: do predators learn to give when the family is paid? (pre-registered 2026-12-08; not run: section 1 was not passed)

**Why:** as an upper bound on what a reward through relatives can do here: if
every family member is paid equally for every birth in the family, do predators
learn to give food to family, which costs them their own births? If not even
then, weaker forms (a smaller share, a share by degree of relatedness) need not
be tried in this world.

**The world:** `GIVE`: the family world of section 1 with kin inputs. All arms
have these, so they differ in the reward only.

**Arms:**

- **Control (`GIVE`):** share 0. The parent gets 10 per birth. Giving is
  possible but pays the giver nothing.
- **Shared (`GIVE_SHARE_ALL`):** share 1. Every living family member gets
  10 / n per birth in the family.

The share 0.5 (`GIVE_SHARE_HALF`) is run only after a met result, as a separate
registration.

**Runs:** both species trained from scratch, 3,000 iterations, in pairs of one
control and one shared run side by side
([train_family.py](train_family.py)). Pair 1 first; pair 2 only if pair 1 meets
the tests. Training randomness is not seeded, so one pair's difference can come
from the two runs having learned different ways to hunt; that is why two pairs
are required.

**Measures:** final checkpoints, 200 episodes each, seeds 4000 to 4199
([measure_families.py](measure_families.py)).

- **Energy given** per 1,000 physics steps lived by predators (the main measure;
  per predator time, so that an arm with more predators does not count as giving
  more): 1,000 times all energy given in the run's episodes, divided by all
  physics steps lived by predators in them (one ratio over the episodes together,
  not the mean of the episodes' ratios).
- **Predator births per episode.**
- Reported, not tested: how often both species last to the end, mean number of
  predators, prey births, and, of the samples of predators that have a living
  family member, the share with one within 100 units.

**Halfway check (pair 1, checkpoints of iteration 1,500, 100 episodes, seeds
3000 to 3099):** the pair is stopped, and nothing further is run, if the shared
run gives no more energy per 1,000 predator steps than the control run.

**Tests per pair:**

- **T1, more is given:** energy given per 1,000 predator steps in the shared run
  is at least twice the control's, with the 95% bootstrap interval of the
  difference (shared minus control) above 0. The interval: 10,000 resamples of
  whole episodes, independently within each arm, the ratio above recomputed per
  resample, 2.5th and 97.5th percentiles, generator seed 0.
- **T2, not at the cost of births:** predator births per episode in the shared
  run are not more than 10% below the control's.

**Verdict:** met only if both pairs meet T1 and T2. If pair 1 fails either, pair 2
is not run and the result is not met. A met result says that predators give more
when the family is paid; it does not say that giving raises births (that would
need a further arm in which gifts are lost). **Hard stop** either way: no
retuning of share, give settings, inputs or training length without the user.

**What to expect:** uncertain. A gift moves energy and makes none, so it pays the
family only when the receiver makes more of it than the giver. With share 1 a
predator's own births earn it a third of what they did, or less as the family
grows, which may slow learning to hunt. And the control may keep giving at a low
rate for a long time: giving costs it little at any one moment, so the pressure
to unlearn it is weak, which makes "twice the control's" a real hurdle.

**Limits known in advance:** one run per arm in a pair. Trained policies may make
the world non-viable (predators or prey dying out early). The thresholds (twice,
10%), the give settings and the number of iterations are choices.

**Not written yet:** the script that computes the halfway check and T1 and T2
from measure_families.py's output. It is written and tested before the first
training run, to the definitions above.

**Start:** not before section 1 is passed, and not without the user's go: the
runs need the GPU, which other training is using.

The user approved the thresholds of this section on 2026-12-08. Everything above
in this section was committed before any training run.
