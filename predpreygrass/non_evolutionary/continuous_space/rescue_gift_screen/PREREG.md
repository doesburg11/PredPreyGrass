# Rescue gifts: pre-registration

**Status: registered 2026-12-12; nothing run** except unit tests on toy settings and a timing of the energy chain. Approved by
the user on 2026-12-12 ("go ahead with the rescue gift paper check"), which reopens the closed sharing work for this one screen.

## Goal, how, chance, where

- **Goal (CLAUDE.md section 1):** level 2 (once cooperation is common, rare defectors are selected out), later level 1
  (cooperation starting rare spreads and persists while defectors keep arising), through costly food gifts.
- **Why:** the comparison of 2026-12-12 (human-cooperation-site, evidence-so-far, "Why the lines fell short") found one gap in
  every giving line: where the ecology sets the benefit, a gift was worth about 0.9 to 1.7 times its cost, against an assumed 3
  in the models where giving lasted. `time_limited_births_screen` averaged over all hungry receivers (energy below 6). A gift
  that saves a predator close to starving may be worth more.
- **How:** exact values from that module's energy model, which matched the trained predators; a grid of gift rules over
  giver energy, receiver energy, gift size and giver's waiting time.
- **Two changes from that screen, and why:** (1) opportunity is counted from the receiver's side (is a giver at hand when
  somebody is about to starve?), not as the share of time somebody has surplus; (2) a limit on births lowers the number of
  predators until each finds more food, which that screen left out: the catch rate is raised until a newborn has as many births as
  today.
- **Seen before registering:** that screen's results (b/c 1.67 at T, 3.43 at 2T, givers above energy 18 only 1.3% and 3.0% of
  steps; at twice the food b/c 155 but nearly free gifts).
- **Chance (estimate record):** PASSED ~15%: world A ~2%, B ~8%, B2 ~14%. If PASSED, level 2 in a simulation ~20%. The likeliest
  way to fail: gifts worth 4 times their cost exist, but too seldom to matter.
- **Revised before the run** after a Codex review: an unreachable food correction is unresolved, not a fail; the same rule must
  pass on both grids; a generous variant added; the reading of a fail and of the 2% bar narrowed.
- **Where:** new module `non_evolutionary/continuous_space/rescue_gift_screen`; imports the energy chain and calibration of
  `time_limited_births_screen` unchanged.

## Model

One predator's energy, step by step, as in `time_limited_births_screen/RESULTS.md` section 1. A life is a newborn's first 4,000
steps; value is expected own births in the next 4,000 steps.

| World | Births | Food |
| --- | --- | --- |
| A | today's rule: at energy 12 | as measured |
| B | at most one per T = 1,120 steps | raised until births per newborn equal world A's |
| B2 | at most one per 2T = 2,240 steps | the same |

**Gift rule:** when a predator's energy falls below `rescue` (0.5, 1, 2, 3, 4, 5), a predator within reach that has at least
`keep` (3 to 24 in steps of 1, more than the gift) and at least `wait` (0, 1/4, 1/2, 3/4) of the birth limit still to run gives
1, 2 or 4 energy.

- **Benefit:** mean rise in the receiver's value, over the states in which predators fall below the level.
- **Cost:** mean fall in the giver's value, over the states that meet the rule.
- **Giver at hand:** 1 − (1 − q·s)², with s the share of living steps spent in a giver state and 2 others within reach. q
  corrects for hunger striking together: in the recorded plays, the share of others alive with energy of at least 8 when
  somebody falls below 1, relative to that share at all times, at most 1.
- **Effect:** falls below the level per life × giver at hand × benefit, as a share of births per newborn.

**Food correction:** a factor of 1 to 8 on the catch rate, found by bisection; births must come within 2% of world A's, else the
world is unresolved.

## Criteria

A world passes if some rule has, together:

- **ratio** of benefit to cost at least **4**. Help to relatives needed about 3.7 at the relatedness measured while helping was
  at work (0.27), and the reciprocity models assumed 3;
- **cost** at least **0.01** births per gift, so that it is a real cost;
- **effect** at least **2%** of births per newborn. This is gross: the receivers' gain, without the givers' loss. It is a
  practical bar (about 1 in 50, the population limit), not a selection coefficient.

Also needed: the same rule meets all three bars on energy grids of 0.05 and 0.025, and the candidate (the largest effect on
the fine grid among such rules) meets them in at least 95 of 100 resamples of the recorded episodes, on the 0.05 grid with the
food correction held fixed.

- **PASSED:** at least one world passes. Then a simulation may be proposed, which needs the user.
- **INCONCLUSIVE:** no world passes and some world is unresolved (no food correction found, or rules meet the bars on one grid
  but none on both).
- **NOT PASSED:** otherwise. Decision: no more screens of food gifts in this world without a new reason; no retuning of bars or
  grids. The conclusion is limited to: no tested gift rule met these bars under these assumptions. **Generous variant**, to show
  how far that reaches: the same bars with ten others within reach and no correction for shared hunger. If that fails too, too
  few others within reach is not the reason.

The best of many rules is taken on purpose. The resampling shows whether that rule is stable against the recorded episodes; it
is not a guarantee against a lucky choice among many rules.

## Reported, not judged

Best rules at ratios 1.5, 2, 3 and 5; with 1, 5 or 10 others within reach; the highest ratio among rules with enough cost
and effect; B and B2 without the food correction; a horizon of 8,000 steps.

## What it cannot show

Several assumptions favour a pass: a giver always notices the starving predator, a saved predator takes no food from others
(in `family_reward_continuous`, food given among adult relatives lowered births by 10 to 27%), and gifts do not change how often
predators starve or hold surplus. Others may work against it: two others within reach, one correction for shared hunger
measured at fixed energies, costs averaged over all giver states, simple threshold rules, and leaving out gifts that cost less
than 0.01 births. Other kinds of help (care, protection, information) are not covered.

## Run

```
.conda/bin/python -m predpreygrass.non_evolutionary.continuous_space.rescue_gift_screen.screen --out predpreygrass/non_evolutionary/continuous_space/rescue_gift_screen/data/screen --workers 5
```

Expected 1 to 2 hours, plus up to 2 hours per world that passes on both grids; run through `systemd-run` with
`RuntimeMaxSec=36000`: killed at 10 hours, then no verdict.
