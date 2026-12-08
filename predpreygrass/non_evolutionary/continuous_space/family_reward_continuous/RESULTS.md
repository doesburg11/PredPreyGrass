# family_reward_continuous: results

Nothing has been run. Section 1 is a draft of the first experiment.

## 1. Draft: does a family share change what predators learn? (NOT registered)

**This is a draft for the user to change and approve. Nothing below is fixed, and
no run may start from it. Once approved it is committed as registered, before the
runs.**

**Why:** the kin rules in aging_continuous (giving and fostering by old
predators) gave small or unreplicated gains. This asks a simpler thing first, as
an upper bound: if every family member is paid equally for every birth in the
family, do predators learn anything different from predators paid for their own
births only? If not, weaker forms (a smaller share, a share by degree of
relatedness) need not be tried in this world.

**To decide first:** whether predators get a give action (README, "Open design
question"). Without it the experiment below can show a difference only through
where predators hunt. With it, the measures would change (energy given per
episode becomes the main one) and this draft must be rewritten.

**The world:** `FAMILIES`: the base world with 9 founding predators in 3 families
of 3 that start together, and kin inputs on. Both arms have these, so they differ
in the reward only.

**Arms:**

- **Control (`FAMILIES`):** share 0. The parent gets 10 per birth.
- **Shared (`FAMILIES_SHARE_ALL`):** share 1. Every living family member gets
  10 / n per birth in the family.

The share 0.5 (`FAMILIES_SHARE_HALF`) is run only after a met result, as a
separate registration.

**Runs:** both species trained from scratch, 3,000 iterations, in pairs of one
control and one shared run side by side
([train_family.py](train_family.py)). Pair 1 first; pair 2 only if pair 1 meets
the test. Training randomness is not seeded, so one pair's difference can come
from the two runs having learned different ways to hunt; that is why two pairs
are required.

**Measures:** final checkpoints, 200 episodes each, seeds 4000 to 4199
([measure_families.py](measure_families.py)).

- **Predator births per episode** (the main measure).
- **Near kin:** of the samples (every 100 physics steps) of predators with a
  living family member, the share with one within 100 units.
- Reported, not tested: how often both species last to the end, mean number of
  predators, prey births, reward received for others' births.

**Test per pair (proposal):** predator births per episode in the shared run are at
least 10% above the control's, with the 95% bootstrap interval of the difference
(10,000 resamples of episodes within each arm) above 0.

**Verdict:** met only if both pairs meet the test. If pair 1 fails, pair 2 is not
run and the result is not met. Near kin is reported for both arms with its
interval, without a threshold, because the direction cannot be said in advance:
sharing may pay by staying together or by spreading out. **Hard stop** either
way: no retuning of share, inputs, families or training length without the user.

**What to expect:** more likely not met. Predators have no means of helping
directly; one predator slot shows only the nearest predator; and with share 1 a
predator's own births earn it a third of what they did, or less as the family
grows, which may slow learning to hunt at all. A lower number of births in the
shared arm is therefore possible and would be reported as such.

**Limits known in advance:** one run per arm in a pair. Trained policies may make
the world non-viable (predators or prey dying out early). More births need not
mean cooperation: a different way of hunting learned by chance gives the same
number, which is what the second pair guards against, in part. The threshold
(10%), the range (100) and the number of iterations are choices.

**Seen before drafting (disclosed):** 8 episodes with random actions in each arm
(seeds 0 to 7), to test the measuring script. As it must be, the two arms were
the same in everything but the reward received for others' births (0 against 14
per episode).
