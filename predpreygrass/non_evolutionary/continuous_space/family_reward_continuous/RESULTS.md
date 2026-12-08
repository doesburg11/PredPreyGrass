# family_reward_continuous: results

Nothing has been run. Section 1 is a draft of the first experiment.

## 1. Draft: do predators learn to give when the family is paid? (NOT registered)

**This is a draft for the user to change and approve. Nothing below is fixed, and
no run may start from it. Once approved it is committed as registered, before the
runs.**

**Why:** the first kin rules in aging_continuous (giving and fostering by old
predators, as fixed rules) gave small or unreplicated gains. This asks a simpler
thing, as an upper bound: if every
family member is paid equally for every birth in the family, do predators learn
to give food to family, which costs them their own births? If not even then,
weaker forms (a smaller share, a share by degree of relatedness) need not be
tried in this world.

**The world:** `GIVE`: the base world with 9 founding predators in 3 families of
3 that start together, kin inputs, and the give action (0.25 energy per physics
step to the nearest family member within 50 units that is not full, never below
energy 5). All arms have these, so they differ in the reward only.

**Arms:**

- **Control (`GIVE`):** share 0. The parent gets 10 per birth. Giving is
  possible but pays the giver nothing.
- **Shared (`GIVE_SHARE_ALL`):** share 1. Every living family member gets
  10 / n per birth in the family.

The share 0.5 (`GIVE_SHARE_HALF`) is run only after a met result, as a separate
registration.

**Step 0, before any training (proposal):** a screen with frozen policies, as in
aging_continuous. The base module's run BE-01 plays in the family world without
kin inputs (its 33 inputs), with a fixed rule added by a script: always give, or
give only to a member below some energy. It asks whether giving can raise
predator births in this world at all. If the best fixed rule does not raise
predator births by 10% (interval above 0, 200 episodes per arm), no training.
This screen needs its own registration and a small script that is not written.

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
  more).
- **Predator births per episode.**
- Reported, not tested: how often both species last to the end, mean number of
  predators, prey births, the share of predators with a family member within 100
  units.

**Halfway check (pair 1, checkpoints of iteration 1,500, 100 episodes, seeds
3000 to 3099):** the pair is stopped, and nothing further is run, if the shared
run gives no more energy per 1,000 predator steps than the control run.

**Tests per pair (proposal):**

- **T1, more is given:** energy given per 1,000 predator steps in the shared run
  is at least twice the control's, with the 95% bootstrap interval of the
  difference (10,000 resamples of episodes within each arm) above 0.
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

**Seen before drafting (disclosed):** 8 episodes with random actions in the
family world without the give action (seeds 0 to 7), to test the measuring
script. A trial of 2 training iterations of `GIVE_SHARE_ALL` on 2 workers, and 4
episodes played from its checkpoint, to test the code path (training with 96
predator actions, saving, replaying, measuring); those 4 episodes showed 1.7
energy given per episode by the hardly trained predators.
