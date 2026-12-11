# family_reward_continuous: results

Section 1, a screen without training, was not passed (2026-12-08): no fixed rule
of giving raised predator births. Section 2, the training experiment, was
registered to run only if the screen passed, so it is not run.
Section 3, a second screen with one giving family among two that do not give,
was not passed either (2026-12-08): the giving family's share of the predators
showed no gain. Giving food among adult relatives is closed in this world, for
these frozen policies and fixed rules of giving.
Section 4 (pre-registered 2026-12-09) trained share 0 against share 1 without
the give action and asked whether predators then use kin information
differently. It was stopped at the halfway check of pair 1 (2026-12-10): not
met; a second pair run outside the registration did not reach the threshold
either (section 4.5). **The line was closed on 2026-12-11 (section 5).**

## 1. Screen: can giving raise predator births at all? (pre-registered 2026-12-08)

**Why:** the first kin rules in aging_family_provisioning (giving and fostering by old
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

## 3. Mixed-family screen: does a giving family grow at the expense of the others? (pre-registered 2026-12-08)

The user reopened the line on 2026-12-08 for this one screen, after the hard
stop of section 1.

**Why:** section 1 gave every predator the same rule and counted all predator
births. That total is limited by the prey, so it measures whether giving makes
the whole population more productive. A reward or a trait that works through
relatives is about something else: whether a family that gives does better than
families that do not, in the same world. Section 1 could not show that. If a
giving family gains no share either, giving food among adult relatives is closed
in this world on both measures.

**The world:** as in section 1 (9 founding predators in 3 families of 3, the
give action with the same settings, no kin inputs, run BE-01's frozen policies
choosing every move). The script is
[analysis/give_mixed.py](analysis/give_mixed.py).

**The marked family:** in every episode one family is marked: family number
(seed modulo 3). Only its members, the founders and all their descendants, give
by the rule; the other two families never give. In the reference arm nobody
gives, and the same family is marked, so that the two arms of a seed play the
same episode until the first gift.

**Arms** (the same seeds in each):

- **never:** the reference.
- **rescue:** a marked predator gives if its receiver has less than 2.5 energy.
- **hungrier:** a marked predator gives if its receiver has less energy than
  itself.

"always" is left out: in section 1 it mostly passed energy back and forth.

**Runs:** 400 episodes per arm, seeds 7000 to 7399. Then, for every rule that
passes, and only for those, 400 more episodes of that rule and of the reference
on seeds 8000 to 8399.

**Measure:** the marked family's share of the predators alive at the end of the
episode (whenever it ends). An episode without any predator left counts as a
share of one third.

**Tests per rule, on each set of seeds:**

- **H1, a larger share:** the mean share of the marked family is at least 10%
  above the reference's (from about 0.33 to about 0.37), with the 95% bootstrap
  interval of the relative difference above 0. The interval: 10,000 resamples of
  the seeds, the two arms paired by seed (the same seeds drawn in both); per
  resample the rule's mean share divided by the reference's mean share, minus 1;
  the 2.5th and 97.5th percentiles; generator seed 0 for each rule. A resample in
  which the reference's mean share is 0 counts as a difference of 0. If the
  reference's mean share over all episodes is 0, there is no difference to
  report and H1 is not met.
- **H2, the world holds:** the number of episodes in which both species last to
  the end is at most 40 below the reference's (10% of the episodes).

**Verdict:** a rule passes a set of seeds if it meets H1 and H2 there. The screen
is passed if at least one rule passes both sets (the same rule in both). If no
rule passes the first set, the second is not run. The script judges one set of
seeds at a time; the commands are `give_mixed --name mixed --seed 7000
--episodes 400` and, for the rules that passed only, `give_mixed --name
mixed_2 --seed 8000 --episodes 400 --rules <those rules>`. **Hard stop** if the screen is
not passed: giving among adult relatives is closed in this world; no new rules,
amounts, ranges, keep levels or measures without the user. If it is passed,
nothing is started either: the next step (the tendency to give as a heritable
trait, in an evolutionary module) is a new decision for the user.

**Reported, not tested:** per arm, for the marked family and per other family:
predators alive at the end, births and deaths by starvation per episode; the
number of episodes in which the marked family died out; energy given; episode
length.

**What to expect:** uncertain, and a small effect is the most likely. A gift
within the family leaves the family's energy the same, so the family gains only
if its members make more of the energy after it is moved. In section 1, with
everybody giving, births and deaths by starvation both fell by about the same
amount (looked at afterwards there). With one family of three giving, far less
energy is given than in section 1 (rescue: 18 per episode there with everybody
giving). The share at the end of an episode varies a lot from episode to
episode, since a family is a few animals; 400 episodes may be too few to see a
difference near the threshold.

**Limits known in advance:** as in section 1: the policies are frozen and were
trained without families or giving, so this is what giving does to their
unchanged hunting. A passed screen would show that a family with a fixed rule of
giving gains share against families without it; it would not show that giving
can evolve from rare, nor that predators learn it. Two rules are tested, so one
may pass the first set by chance; the second set is there for that. Episodes end
at different moments (the prey may die out), so "the end" is not the same moment
in every episode. The thresholds (10%, 40 episodes), the rules and the measure
are choices.

**Seen before registering (disclosed):** a trial on 2 episodes per arm (never and
rescue, seeds 0 and 1) to test the script and time it: the marked family's mean
share was 0.27 (never) and 0.63 (rescue). Two episodes say nothing, but they
were seen.

Everything above in this section was committed before the runs were started.

### 3.1 Result (2026-12-08): not passed

Neither rule raised the marked family's share. As registered, the second set of
seeds was not run.

400 episodes per arm, seeds 7000 to 7399
([analysis/results/give_mixed.json](analysis/results/give_mixed.json)):

| Arm | Marked family's share at the end | Difference from never (95% interval) | Both species to the end | H1 | H2 |
|---|---|---|---|---|---|
| never | 0.340 | | 294 | | |
| rescue | 0.336 | -1.3% (-9.7 to +8.3) | 286 | not met | met |
| hungrier | 0.334 | -1.6% (-12.2 to +10.6) | 298 | not met | met |

Reported, not tested (per episode; "others" is per other family):

| Arm | Energy given | Alive at the end, marked / others | Births, marked / others | Starved, marked / others | Episodes in which the marked family died out |
|---|---|---|---|---|---|
| never | 0 | 4.29 / 4.17 | 10.1 / 10.1 | 8.8 / 8.9 | 93 |
| rescue | 5 | 4.26 / 4.19 | 9.3 / 9.8 | 8.1 / 8.6 | 97 |
| hungrier | 140 | 4.24 / 4.21 | 7.9 / 10.3 | 6.7 / 9.1 | 93 |

Predators never died out in any arm. Episodes lasted 7,081 (never), 6,951
(rescue) and 7,078 (hungrier) physics steps on average.

**What this says and does not say.** With these frozen policies, a family that
gave by either rule ended with a similar share of the predators as a family that
did not: the observed differences are near 0, and neither rule gave the
registered gain. The intervals are wide (about 10% either
way), so a gain or a loss of a few percent is not excluded; a gain of 10% as the
point estimate was not found. In the hungrier arm the giving family had fewer
births (7.9 against 10.3 per other family) and fewer deaths by starvation (6.7
against 9.1), with a similar number alive at the end. That is a description, not
a test. It is compatible with its members living longer and breeding less;
how long they lived was not measured. This matches what section 1 showed for the whole
population. As in section 1, the policies did not adapt to gifts, and only fixed
rules were tried.

**Hard stop.** Giving among adult relatives is closed in this world, for these
frozen policies and fixed rules, on total
births (section 1) and on a giving family's share (this section). No new rules,
amounts, ranges, keep levels or measures without the user.

## 4. Training without giving: does a family share change how predators treat relatives? (pre-registered 2026-12-09)

The user reopened the line on 2026-12-09 for this question, after the hard stops
of sections 1 and 3.

**Why:** sections 1 to 3 asked one narrow question: whether moving food between
relatives helps. A gift moves energy and makes none, so with predator numbers
set by the prey a small or negative effect was likely from the start. A family
reward can change other things. Under the base reward a predator loses nothing
when it takes a prey a relative was about to catch, or hunts out the area where
its relatives hunt; with a family share it may lose reward, if this costs
relatives births. So the reward may change
how predators act towards relatives (keeping away from them, or staying with
them) and how hard they hunt, with no transfer of food at all. This section
trains the two ends of the share and asks whether predators then use the
information of who is family differently. There is no give action.

This is still not kin selection: the share is set by hand and costs nothing to
carry. A met result says what predators learn when relatives' births are paid,
not that such a reward could evolve.

**The world:** `FAMILIES`: 9 founding predators in 3 families of 3, kin inputs on
(one input per observation slot: whether the animal seen there is family), no
give action. All arms have these, so they differ in the reward only.

**Arms:**

- **Control (`FAMILIES`):** share 0. The parent gets 10 per birth, as in the
  base.
- **Shared (`FAMILIES_SHARE_ALL`):** share 1. Each birth's 10 is split equally
  over the members of the parent's family that are alive and acting after that
  physics step's deaths, the parent included and animals born in that step not
  (SPEC section 11).

**Runs:** both species trained from scratch for 3,000 iterations, 14
simulation workers each, as pairs of one control and one shared run trained
side by side (about 9 hours per pair, as for BE-01 and BE-02). Pair 1 first;
pair 2 only if pair 1 meets the tests. Training randomness is not seeded, so one
pair's difference can come from two runs that learned different ways to hunt;
that is why two pairs are required. The bootstrap intervals below cover the
evaluation episodes of a trained run, not the randomness of training; that is
covered only by the two pairs.

*Why 3,000 iterations and from scratch:* BE-01 and BE-02, the base runs, were
trained for 3,000 iterations; their arms race levels off after about 2,000 to
2,200 (base README), so 3,000 leaves a margin and makes the runs comparable to
the base. Starting from BE-01's weights is not possible: the kin inputs make the
observation 37 numbers instead of 33, and the checkpoint loader refuses networks
of another shape. Without kin inputs a predator could not tell a relative from
another predator, which this question needs.

**The kin-label intervention.** Where predators stand relative to their family
depends on more than behaviour towards family: newborns start beside their
parent, and family sizes, births and deaths differ between arms. A measure of
position alone can therefore differ between the arms with no predator treating
relatives differently. So every trained run is played twice on the same seeds:

- **true labels:** the kin inputs as in training;
- **fake labels:** the kin inputs come from fake families. At reset the 9
  founders are put into 3 fake families of 3, each with one founder of every
  true family (founder `i` of true family `f` goes to fake family `(f + i) mod
  3`); a newborn takes its parent's fake family. Everything else, the reward
  included, is as with true labels. A predator then still sees "family" inputs
  at about the same rate, but they no longer mark its relatives.

Only the inputs differ, so whatever the difference between the two plays shows
comes from the policy reacting to who is family. Behaviour then also changes the
demography, so the two plays drift apart over an episode; that is part of the
effect being measured.

**Measures** (final checkpoints, 200 seeds per play, seeds 4000 to 4199, both
plays on the same seeds; [measure_families.py](measure_families.py), positions
sampled every 100 physics steps as now):

- **Kin index** of a play, always computed with the true families: over all
  eligible samples, the mean of `[nearest other predator is a true relative] -
  k / m`, where `k` is the predator's number of living true relatives and `m`
  the number of other living predators. A sample is eligible if `1 <= k < m`
  (at least one relative and one non-relative alive). Computed as one sum over
  all eligible samples of the play divided by their number. The per-episode sum
  and number of eligible samples are recorded.
- **Kin effect** of a run (the main measure): kin index with true labels minus
  kin index with fake labels.
- **Difference** (the tested quantity): the shared run's kin effect minus the
  control run's.
- **Predator births per episode**, with true labels.
- Reported, not tested, per run and play: eligible samples, episodes in which
  both species last to the end, mean number of predators, prey births per
  episode, mean episode length, number of families alive at the end, share of
  samples with a relative within 100 units, and the kin index per third of the
  episode (physics steps 0-2,666, 2,667-5,333, 5,334-8,000).

**Step 0, before any training (a check of the code, not of the thresholds):**
BE-01's frozen policies in `FAMILIES` with the kin inputs off (BE-01 cannot read
them), played with true and with fake labels on seeds 4000 to 4199. The
policies do not see the labels, so the two plays must be the same episodes and
the kin effect exactly 0. Training is not started until this holds. No policy
that reads the kin inputs exists before training, so the evaluation noise of the
difference cannot be measured in advance; the 95% interval of the halfway check
is reported, and T1's interval guards against noise at the end.

**Halfway check (pair 1, checkpoints of iteration 1,500, 100 seeds per play,
seeds 3000 to 3099):** pair 1 is stopped, and nothing further is run, if any of
- the difference is smaller than 0.015 in absolute value (half the threshold);
- the shared run has fewer than 50 of 100 episodes in which both species last
  to the end;
- the control run has fewer than 50 of 100 such episodes.

**Tests per pair (final checkpoints):**

- **T1, the share changes how predators use kin information:** the difference
  is at least 0.03 in absolute value, with its 95% bootstrap interval not
  containing 0. The interval: 10,000 resamples; per resample the 200 seeds are
  drawn with replacement independently for each run, the same drawn seeds for
  the true and the fake play of that run (paired by seed); the four kin indexes
  are recomputed from the drawn episodes' sums; 2.5th and 97.5th percentiles;
  generator seed 0. A resample in which a play has no eligible sample counts as
  a difference of 0. If a play has fewer than 1,000 eligible samples over its
  200 episodes, T1 is not met.
- **T2, the world holds:** with true labels the shared run has at least 100 of
  200 episodes in which both species last to the end, and at most 20 fewer than
  the control run; the control run also has at least 100.

**Verdict:** met only if both pairs meet T1 and T2 and the difference has the
same sign in both pairs. If pair 1 fails either test, pair 2 is not run and the
result is not met. **What a met result says:** the family share changed how the
trained predators' behaviour depends on the kin inputs, as seen in where
relatives stand. The sign is reported as a description (positive: with true
labels relatives end up nearer each other than with fake ones, by more in the
shared run), not as proof that individuals approach or avoid relatives: the
same aggregate can come from changes in births, deaths or which samples are
eligible that follow from the behaviour. Nor does it say why (competition for
prey, sharing an area, or something else), nor that it raises births. Saying
that predators approach or avoid relatives would need further evidence, such
as individual tracks, registered separately. **Hard stop** either way: no
change of share, inputs, world or training length without the user.

**Secondary, tested but not part of the verdict:** predator births per episode
with true labels in the shared run are at least 10% above the control's, with
the bootstrap interval of the relative difference (resampling as in T1, per
resample the shared mean divided by the control mean, minus 1) above 0, in both
pairs. A resample with a control mean of 0 counts as a difference of 0; if the
control mean over all episodes is 0, the test is not met. This is the restraint
idea: a family that pays for over-hunting its own area might leave prey to
breed.

**What to expect:** uncertain, with a real chance of no difference. With share 1
a predator's own births pay it 10 / n instead of 10 (a third or less once the
family has three or more members), so its signal for learning to hunt is
weaker and noisier; the shared run may simply learn to hunt worse, and T2 is
there for that. The control has no reason to treat relatives differently, but
relatives are not like other predators (they start and are born nearby), so a
control kin effect different from 0 is possible; the test is against it. Which
direction is not predicted.

**Limits known in advance:** two pairs, one run per arm in each. The kin index
looks at the nearest predator only, not at who catches which prey. The fake
labels are a different input pattern from the one seen in training, and a
policy may react to the pattern itself; that is why the test is the difference
between the arms, both played the same way. All predators play one policy, so
the shared reward rewards it for family births as a whole; this is an imposed
reward, not a trait that differs between families. The thresholds (0.03,
0.015, 1,000 samples, 100 and 20 episodes, 10%), the number of iterations and
the families of three are choices, not calibrated: no policy that reads the kin
inputs exists before training. The fake labels are a pattern neither arm saw
in training, and the two arms may react to that pattern differently; the
difference between the arms does not cancel that.

**Not written yet:** the fake-label setting in the environment (off by default,
with a test that the world replays unchanged when off and that labels follow
the rule above), the kin index in measure_families.py (with a test on a
hand-placed world in which the answer is known), and the script that computes
step 0, the halfway check, T1, T2 and the secondary test. All are written and
tested before step 0, to the definitions above.

**Start:** not before the user agrees this section and its thresholds. The GPU
was free when this was written (2026-12-09); it is checked again before the
start, and the pair runs under `systemd-run --user`, with the halfway check
run on its own when iteration 1,500 is saved.

The user agreed this section and its thresholds on 2026-12-09. Everything above
in this section was committed before any of the code it needs was run, and
before any training run.

### 4.1 Built (2026-12-10), nothing measured yet

The parts listed under "Not written yet" are written and tested (123 tests
pass): `family_fake_labels` in [environment.py](environment.py) (SPEC section
11; off, a family world with kin inputs replays the code before it, digest
recorded from commit b26d56d6), the kin index in
[measure_families.py](measure_families.py), and
[analysis/kin_training.py](analysis/kin_training.py) for step 0, the halfway
check, T1, T2, the secondary test and the verdict. The script refuses plays not
on the registered seeds, true and fake plays of different checkpoints, and the
same run in two pairs. `train_family.py families` and `families_all` launch the
two arms; a trial of 2 iterations of `families_all` ran and saved checkpoints.

### 4.2 Step 0 (2026-12-10): passed

BE-01 in the family world without kin inputs, 200 episodes, seeds 4000 to 4199,
with true and with fake labels
([analysis/results/kin_step0_true.json](analysis/results/kin_step0_true.json),
[kin_step0_fake.json](analysis/results/kin_step0_fake.json)): the two plays are
the same episodes and the kin effect is exactly 0. Kin index 0.039 from 162,294
eligible samples (BE-01 does not see families: this is how far birth beside the
parent alone puts relatives nearest). Pair 1 is started; the halfway check runs
on its own ([analysis/kin_halfway_watch.sh](analysis/kin_halfway_watch.sh)) and
stops both runs if it says stop.

### 4.3 Halfway check, pair 1 (2026-12-10): stop, not met

Checkpoints of iteration 1,500, 100 episodes per play, seeds 3000 to 3099
([analysis/results/kin_pair1/halfway.json](analysis/results/kin_pair1/halfway.json)).
The difference between the arms was below the 0.015 the halfway check asks, so
pair 1 was stopped (05:26, by the watcher, as registered), pair 2 is not run,
and the result of section 4 is **not met**.

| Run | Kin index, true labels | Kin index, fake labels | Kin effect | Both species to the end (of 100) |
|---|---|---|---|---|
| control (share 0) | 0.027 | 0.034 | -0.008 | 53 |
| shared (share 1) | 0.020 | 0.032 | -0.012 | 61 |

Difference (shared minus control): **-0.004** (95% interval -0.015 to +0.007).
Eligible samples per play: 70,605 to 87,953. Neither survival floor (50 of 100)
was reached.

**Looked at afterwards (not registered):** predator births per episode with
true labels were 26.9 (control) and 30.3 (shared), mean predators 11.9 and 13.5;
one run per arm at iteration 1,500, so this is no evidence that the share raises
births. Both runs have a kin effect slightly below 0, i.e. with their own kin
inputs relatives end up nearest a little less often than with fake ones; this is
in both arms alike, so it is not an effect of the share, and the halfway check
does not test it.

**What this says and does not say.** In this pair, halfway through training,
paying the whole family for every birth did not change how the trained
predators' behaviour depends on knowing who is family, as seen in where
relatives stand, by the amount the halfway check asks. It is one pair, at
iteration 1,500, on one measure (the nearest predator); it does not exclude a
smaller effect, a later one, or one in where predators hunt or which prey they
take.

**Hard stop.** No change of share, inputs, world, measure or training length
without the user.

### 4.4 Pair 2, run at the user's request (2026-12-10; outside the registration)

The user asked on 2026-12-10 to run pair 2 anyway. This is outside the
registration, which runs pair 2 only if pair 1 meets the tests. **The verdict of
section 4 stays not met**: pair 1 was stopped at iteration about 1,680 and has no
final checkpoint, so the registered verdict (both pairs meet T1 and T2) cannot be
reached. Pair 2 is reported on its own, as a description, with the tests and
seeds registered for a pair, and nothing about the world, share, inputs,
measure or training length is changed.

**How it runs** ([analysis/kin_pair2_run.sh](analysis/kin_pair2_run.sh), one
`systemd-run --user` unit): it waits until the aging_family_provisioning training
runs that hold the GPU have exited, then starts `train_family.py families`
(share 0) and `families_all` (share 1) side by side, 3,000 iterations, 14 env
runners each, from scratch. At iteration 1,500 it plays true and fake labels
(100 episodes, seeds 3000-3099) and runs the halfway check; its decision is
recorded but **does not stop the runs**. After both runs finish it plays the
final checkpoints (200 episodes, seeds 4000-4199, true and fake labels) and runs
T1, T2 and the secondary test. Results go to analysis/results/kin_pair2/.
Nothing in this subsection was run when it was written.

### 4.5 Pair 2 result (2026-12-11): T1 not met, T2 met; outside the registration

Run with [analysis/kin_pair2_run.sh](analysis/kin_pair2_run.sh) at commit
53b1d3cf, started 2026-12-10 21:58, final plays done 2026-12-11 08:15. Runs:
`runs/family_reward_continuous_2026-12-10_21-58-16_812379` (control, share 0) and
`..._813400` (shared, share 1); both reached iteration 3,000. Raw output:
[analysis/results/kin_pair2/](analysis/results/kin_pair2/) (`halfway.json`,
`final.json` and the eight plays).

**Halfway (iteration 1,500, seeds 3000-3099), recorded and not acted on:**
difference -0.009 (95% interval -0.021 to +0.003). Under the registered rule
this pair would have been stopped (difference below 0.015 in absolute value).
Episodes in which both species lasted to the end: control 65, shared 87 of 100.

**Final (iteration 3,000, seeds 4000-4199):**

| Run | Kin index, true labels | Kin index, fake labels | Kin effect | Both species to the end (of 200) | Predator births per episode |
|---|---|---|---|---|---|
| Control (share 0) | 0.038 | 0.037 | +0.001 | 176 | 32.7 |
| Shared (share 1) | 0.044 | 0.038 | +0.006 | 175 | 33.4 |

| Test | Registered bar | Result | Met |
|---|---|---|---|
| T1 | difference at least 0.03 in absolute value, interval excluding 0 | +0.004 (95% interval -0.003 to +0.012) | no |
| T2 | shared at least 100 of 200 and at most 20 fewer than control; control at least 100 | 175 and 176 | yes |
| Secondary | births at least 10% higher, interval above 0 | +2.1% (95% interval -1.8% to +6.1%) | no |

Every play had more than 160,000 eligible samples (the floor is 1,000).

**Reading.** The verdict of section 4 stays **not met**, as already fixed in 4.4.
In this pair, too, paying the whole family for every birth did not change how
the trained predators' behaviour depends on knowing who is family, by the
registered amount, as seen in which predator stands nearest. The pair-2 kin
effects are near 0 in both arms, and the sign of the difference changed between
halfway (-0.009) and the end (+0.004); both intervals contain 0. The world held in
both arms at the end (T2), so the shared reward did not visibly reduce
coexistence; births, a secondary test, were not detectably higher. This is one pair run outside the
registration, one measure, and it does not exclude an effect smaller than about
0.012 (the upper end of the interval).

**Prediction vs outcome.** The registration expected "a real chance of no
difference", with no number given; neither pair reached the registered threshold
(pair 1 failed the halfway check and was not tested at the end; pair 2 failed
T1).

**Hard stop** as registered: no change of share, inputs, world, measure or
training length without the user.

## 5. Closing decision (2026-12-11): line closed, not met

The user closed this line on 2026-12-11. Nothing further is run here; reopening
it needs the user's approval.

**What was tested and found.**

| Section | Question | Result |
|---|---|---|
| 1 (screen, frozen policies) | Can a fixed rule of giving food to family raise predator births? | Not passed: births 10 to 27% lower (bar: 10% higher) |
| 2 (training with giving) | Do predators learn to give when the family is paid? | Not run, as registered, because section 1 was not passed |
| 3 (screen, frozen policies) | Does one giving family grow at the expense of two that do not give? | Not passed: share of predators -1 to -2% (bar: 10% higher) |
| 4 (training without giving) | Does a shared birth reward (share 1 against 0) change how predators use knowing who is family? | Not met: pair 1 stopped at halfway (-0.004); pair 2, outside the registration, +0.004 at the end (bar 0.03) |

**Why the line closes.**

1. *No registered criterion was met.* Both screens missed their bars, so the
   giving training was not run; the training without giving failed its
   registered halfway check in pair 1, and pair 2, run outside the
   registration, also failed T1.
2. *Even a pass would not have reached a target level.* The project's targets
   (CLAUDE.md section 1, levels 1 and 2 since dfe21b3c) ask that cooperation
   starts rare or is common and holds against defectors that arise. This design
   had none of that: the measure in section 4 was whether the nearest predator
   was a relative; it did not test a costly cooperative act or include
   defectors or a within-group dilemma; and the share
   was set by hand and written into every predator's reward, not selected.
   Section 4 could at most have shown that a reward counting family births
   changes how kin information is used.
3. *It fits the wider pattern, though this line did not test that pattern.* In
   this world a birth follows when stored energy crosses a threshold, so energy
   may be worth about as much to the giver as to the receiver. That is one
   plausible reason why giving among adults lowered births here, as in the
   sharing screens of other lines.

**What it does not exclude.** Shares between 0 and 1 in training (share 0.5 was
built but not trained); measures other than the nearest predator (where
predators hunt, which prey they take); training with the give action (never run);
a share that evolves instead of being set; a world where surplus energy is worth
little to its holder.

**Prediction vs outcome.** The registrations gave no numeric chances (that rule
came later). Section 4 expected "a real chance of no difference"; that is what
both pairs showed.
