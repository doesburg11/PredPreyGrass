# Helpers at the nest: does food from relatives other than the parents raise more children? (pre-registered 2026-12-09)

**Status: agreed with the user on 2026-12-09, with the three proposals below (males only as helpers, the 8 unrelated founders, a bar of 10%). Step 0 is built ([analysis/helpers_step0.py](analysis/helpers_step0.py)) and not yet run; the helper rule is not built.** The draft was revised once after a Codex review
of the draft (gpt-6.1-sol, medium): relations defined exactly, target and load rules made exact, the
food-lost arm made a test, the open choices locked before step 0, and three claims narrowed. Chosen by the
user on 2026-12-08 ("option 2, after pair 2"): carry the family-reward idea of
[family_reward_continuous](../family_reward_continuous/) into the one world where giving raised children.
The three choices marked **open** below were settled by the user on 2026-12-09 as proposed, before step 0
was run, and none is changed after seeing its result. The text stays in this file while another session
edits RESULTS.md; it moves there as its own section, unchanged, when that is safe.

## Why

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

## The world

The world of section 13: `SEXES` (8 founders, 4 of each sex, only females bear, the father is the nearest
fertile male), dependent children for 1,500 physics steps, carrying mothers at 85% speed, frozen BE-01
policies, and fathers that carry their surplus home by the hard-coded walk (they keep energy 12, carry the
rest, hand it over within 100 units of the carrier of their youngest dependent child). Section 13's
reference was not viable (109 of 200); with the walk it was (171 of 200). This section's reference is the
world with the walk.

A fixed rule with the walk makes this an optimistic feasibility screen, chosen on purpose: can help from
relatives raise children at all under these policies. It is not a strict upper bound: another rule of
timing or targeting could do better.

## The helper rule (new, off by default)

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

## Step 0, before the rule is built: is there anyone to help?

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

## Founders (open; agreed: the 8 unrelated founders of section 13)

The alternative starts from families, as section 7 did: a new world with its own viability check. Chosen
before step 0 and not changed after it.

## The screen (only if step 0 passes)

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

## What to expect

Uncertain. For it: in section 12, every male giving to the nearest carrying mother at any distance raised
18.7 children against 15.0 with fathers only. Against it: the kin restriction and the walk cut that; few
relatives early in an episode; more hunting raised prey die-outs there (15 against 4 episodes); and
section 16 showed that more food can arrive without more children.

## Limits known in advance

A fixed rule with a hard-coded walk: an optimistic screen, not evidence that relatives would learn to help or that
help would evolve. The measure is children raised in the whole population; it does not show that families
with helpers outgrow families without them, which was the point of the second screen in
family_reward_continuous. The policies were trained without sexes, aging, children or giving. The
relations, keep level 12, range 100, bars and seeds are choices. The 25% bar of step 0 assumes that
children rise in proportion to food received, which earlier sections do not establish (section 16 is a
case where they did not).

## Step 0 result (2026-12-09): passed

100 episodes of the reference world, seeds 14000-14099
([analysis/results/helpers_step0.json](analysis/results/helpers_step0.json)): helper-steps were 36.0% of
father-steps (470,324 against 1,306,332; bar 25%). By relation (a male can count in more than one):
maternal sibling 165,202, maternal sister's child 209,526, daughter's child 152,653. 80 of the 100
episodes had helper-steps; both species lasted to the end in 83.

As registered, the helper rule is built next and the screen follows. Step 0 measures how often a male has
a relative's dependent child alive, not how near he is to it or how much food he could bring; the bar's
reasoning assumed that children rise in proportion to food received.
