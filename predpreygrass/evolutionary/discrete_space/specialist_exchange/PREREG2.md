# Hunters and gatherers that wait between births: second pre-registration

**Status: registered 2026-12-14, before any registered run.** The user reopened the line for this one test on 2026-12-14 ("yes, reopen it for specialists with a waiting period"). Budget: one screen, one waiting time.
**Hard stop after it, whatever the verdict.** The general stop on cooperation lines (CLAUDE.md section 6) stays in force for everything else.

## Goal, why, where

- **Goal (CLAUDE.md section 1):** level 2 (once cooperation is common, rare defectors are selected out). This tests only a condition for it: is a gift worth enough to repay its cost?
- **Why:** in the [first screen](RESULTS.md) a gift between specialists was worth more compared with its cost than between equal predators, and the difference was mostly a lower cost to the giver. Repayment stayed undecided, just above zero. A
  predator that must wait before its next birth cannot turn spare food into a child at once, so giving may cost it still less. An earlier model
  (`PredPreyGrass/predpreygrass/non_evolutionary/continuous_space/time_limited_births_screen`) found benefit / cost rising from about 0.9 to 1.7 when births were limited by time.
- **Where:** this module, the specialists' world of [PREREG.md](PREREG.md), unchanged except for the wait.

## What changes

**After a birth a parent cannot breed again for 200 steps.** Newborns need not wait; food needs, stores and everything else are the same. Set by hand, as a stand-in for the time a birth and a young child take.

Why 200: of the waits tried without giving (50, 100, 200, 400, 800, 1,600) it is the longest at which predators with spare of their own food and short of the other were still at least half as common as without a wait (17% of predators at any moment,
against 26%; at 400 steps 13%, just below half near the parent).

**Comparison, "none":** the same specialists without a wait, run in the same batch.

## Steps and marks

Newborns next to the parent and on a random cell. Limits are one-sided 95% (populations resampled). B, C and w as in PREREG.md: extra births of the receiver, births the giver loses, share of requests later followed by one the other way; pairs
are now followed for at most 8,000 steps.

**Step 1, does the world last without giving?** As in PREREG.md (20 runs per cell; never below 50 predators after step 4,000, mean at least 150), with and without the wait.

**Step 2, what is a gift worth?** With the wait 200 populations per cell (twice as many as before, because that answer was undecided), without it 100; 400 requests each. With the wait, in both placements:

1. Giving costs: C > 0, where everybody and where nobody gives.
2. Repaid often enough, as a rough guide: w x B - C > 0, where everybody gives.
3. At least 95% of the populations yield all 400 requests.

**PASSED** if step 1 and marks 1 to 3 hold. **Halfway stop:** the worlds where everybody gives run first; if the arm with the wait misses a mark there, the run stops, NOT PASSED. The arm without a wait is not run where nobody gives.

**Second question, judged separately:** does the wait help? Yes if w x B - C is higher with the wait than without it in both placements, where everybody gives, with complete populations in both arms. Differences in B and in C are reported, to show which one moved.

## How each outcome is read

- **Passed:** the condition is met in this extreme, hand-set world. It is not level 2; cheaters need a new registration and the user's approval. If the second question is not also answered yes, the pass is not ascribed to the wait.
- **Mark 1 missed, C near zero:** giving is not shown to cost anything, so there is no dilemma shown either (the easy case).
- **Mark 2 missed:** the wait does not solve the problem here. The first screen's data are not added to these to reach a verdict.

As before, w counts requests the other way, not gifts returned, and where everybody gives C already includes what the giver later gets back.

## The eight points of CLAUDE.md section 3

1 (cheating pays at the level really reached) and 2 (benefit clearly above cost, rare and common): measured here. 3 (more food, not moved food): unknown; catch and fruit reported. 4 (protection acts many times per life): likely in part; lives are
longer with the wait. 5 to 8 (strict against lenient, evolving traits, recovery, control): **not tested here**; only after a pass.

## Chance (estimate record)

Passes ~30%; the wait helps ~40%. If passed, level 2 later ~12%. Basis: without the wait w x B - C was +0.01 (standard error 0.02); a lower C would lift it, but a longer wait also makes shortage rarer and may lower B, since a rescued predator breeds more slowly too.

## Seen before registering

The first screen's results. Trial runs without giving (2 seeds per wait and placement): numbers, length of life (159 steps without a wait, 287 with 200), share of predators waiting (64%) and who had spare of what. A timing run that printed only time
and the share of pairs still alive at the end (0). B, C and w were not looked at with any wait. With the wait switched off the changed code gave exactly the stored rows of the first screen, for every row tried (20 of 20).

## Second opinion

Codex (gpt-6.1-sol, medium) reviewed this registration, the code and the tests, without runs, and had no material findings.

## Run

```text
.conda/bin/python -m predpreygrass.evolutionary.discrete_space.specialist_exchange.wait --out predpreygrass/evolutionary/discrete_space/specialist_exchange/data/wait
```

About 5 hours to the halfway check and 4 more after it, on 28 workers, through `systemd-run` with `RuntimeMaxSec=57600`.
