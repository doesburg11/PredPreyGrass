# Does food from fathers raise more children under trained policies? A delivery screen (draft 2026-12-09)

**Status: draft for the user, not agreed. Nothing is built or run.** Chosen by the user on 2026-12-09 ("go
with your recommendation: write the pre-registration") after section 16. Revised once after a Codex
review of the draft (gpt-6.1-sol, medium): the arms described as delivery rules with behavioural feedback,
the losses of L1 stated as the code has them, a zero case closed in test M, exact interval quantiles, the
measures named literally, and several claims narrowed. When agreed, the text moves into
[RESULTS.md](RESULTS.md) as its own section, numbered then. No training.

## Why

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

## Policies

The final checkpoint of section 16's reference run (`TRAIN_FATHERS`, trained 1,000 iterations;
`runs/aging_continuous_2026-12-09_10-13-23_749675/checkpoint`), for both species and in every arm. It was
trained where food from fathers arrives, without a reward for handing it over. Its saved settings, read
with `checkpoints.checkpoint_env_config`, are the base of every arm (checked when drafting: dependency
cost 0.005, carry speed 0.85, father range 100, carry on).

## The three delivery rules (arms within each world)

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

## The three worlds

| World | Change from the checkpoint's settings | What it changes in the code |
|---|---|---|
| W1, today | none | |
| W2, costly children | `dependency_cost` 0.01 (twice 0.005) | twice the energy taken from the carrier per dependent child per step |
| W3, slower mothers | `dependency_carry_speed` 0.70 (instead of 0.85) | a lower top speed while she carries a child (also lower movement costs; whether she then catches less is not known in advance) |

Nine arms in all. Each arm plays 200 episodes on seeds 70000-70199, the same seeds in every arm (not used
before in this module), with `measure_lifespans.py --settings base --checkpoint <the checkpoint>` and the
arm's settings as `--set` values (JSON: `true`, `false`, `null`); `--set` values override the checkpoint's
settings. One batch, the code of the commit that holds the agreed registration.

## Measures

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

## Tests, per world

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

## Reported beside the verdict, not tested

For every arm: episodes in which both species last and which species died out; children coming of age;
predator births; the share of dependent children that die (of known fates); children coming of age per
birth; energy received; energy handed over; handed-over energy not received (in L0 this includes all that
is voided); surplus discarded without a recipient; mean predators and prey; energy eaten; mean episode
length. Per world: L1 minus L0 and L2 minus L0 for children, with 95% intervals (an ordered response
L0 < L1 < L2 is described, not tested).

A pass can come with more births and a higher share of dying children, or with fewer lasting episodes
than L1. These are read beside the verdict: a pass with more births but no better survival per child is
reported as such and not as "a child is easier to raise".

## What to expect

- W1: C more likely not met than met. Section 16 suggests mothers raise their children mostly by their own
  hunting at today's cost; against that, section 16 compared two different policies, which this screen
  does not.
- W2 and W3: C more likely than in W1, because the mothers' own food then covers less of a child's need.
  But either world may fail V. In section 4.1 (one sex, no fathers, frozen base policies) cost 0.01 left
  both species lasting in 4 of 50 episodes, with 90% of children dying. The policies were not trained in W2
  or W3.
- M likely holds in all three worlds: L2 removes the walk and most losses on the way. It is not certain:
  an immediate transfer can arrive when she is fuller than a later one would.

## Limits known in advance

- L2 is a rule, not a behaviour: the food arrives at once wherever she is. A pass shows that under this
  checkpoint the immediate-delivery rule raised total children coming of age while meeting the food and
  viability bars in that world; it does not show that fathers would learn to bring the food, nor isolate
  the food from the behavioural and ecological changes the rule brings.
- One checkpoint, one batch. The policies were trained in W1; their behaviour in W2 and W3 is whatever the
  same weights do there.
- The target counts children, not survival: more births alone can raise it.
- The bars (150 of 200, 1.25, 1.10), the cost 0.01, the speed 0.70 and the choice of checkpoint are
  choices.

## Seen before writing (disclosed)

Sections 1 to 18 of this module. Nothing of this screen was run: no arm, world or seed of it was played.
When drafting, the nine arms' settings were only checked to be accepted by the environment (constructed,
no episode played).
