# Pair bonding, step 5: does a staying male recover when the way back costs him less? (draft 2026-12-09)

**Status: draft for the user, not agreed. Nothing is built or run.** Updated 2026-12-10 after sections 19 to
21 (the user: "write the step 5 screen", after it was proposed as the last test of whether staying can pay
the father); the design, the tests and the seeds are unchanged from the reviewed draft of 2026-12-09; added
are the reason below, a stopping rule for the fathers line (a project decision, which changes what follows
each verdict, not the verdicts), and two limits. Chosen by the user on 2026-12-09 after
step 4 (section 18): gentler staying, with step 4's rule as an arm beside it, to see whether the rush back or
the nearness itself is what costs a staying male. Revised twice after Codex reviews of the draft
(gpt-6.1-sol, medium), which found that halving the speed saves no energy on the way back (below); a third
arm was therefore added that takes the energy cost of the way back away. The rest is a proposal. A screen
without training and without heredity, with a hard stop either way. When agreed, the text moves into
[RESULTS.md](RESULTS.md) as its own section.

## Why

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

## What the earlier data and the rules suggest (an illustration, not a prediction)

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

## World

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

## Arms and run

- **Arm R:** speed 1.0, movement paid (section 18's rule, on new seeds).
- **Arm H (gentler):** speed 0.5, movement paid.
- **Arm F (diagnostic):** speed 1.0, movement not paid in staying steps. Not a realistic rule: it asks what
  staying would be worth if the way back cost no energy.

2,000 episodes per arm on the same seeds, 60000-61999, so the arms are paired by seed. About an hour and a
half of compute. Played in two parts with one futility check between them (below).

## What is measured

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

## Tests, set before the run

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

## After the verdicts: hard stop either way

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

## Limits known in advance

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

## Build notes

Planned, off by default: settings `predator_male_stay_speed` (fraction, default 1.0) and
`predator_male_stay_free` (default False), both needing `predator_male_stay_range`; per male, counts of
staying steps and of the movement energy paid in them; an analysis script that reuses section 18's tally and
adds W_F, W_H, the paired bootstrap and the futility gate. Unit tests: the desired speed in a staying step;
a loaded provider unchanged; free staying charges the resting cost only and only in staying steps; arm R
identical to section 18's rule on the same seed; the joining by seed and the paired resampling; the gate. A
Codex review before any run; a smoke test only on seeds outside the registered block.
