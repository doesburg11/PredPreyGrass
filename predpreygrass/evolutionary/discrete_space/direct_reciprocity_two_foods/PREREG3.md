# Direct reciprocity with two necessary foods: third pre-registration, a call for help

**Status: registered 2026-12-14, before any registered run.** The user reopened the line for this one test on 2026-12-14 ("yes, reopen it for the call for help test"); the idea is the user's (2026-12-13).
Budget: one screen, two sets of limits. **Hard stop after it, whatever the verdict.** The general stop on cooperation lines (CLAUDE.md) stays in force for everything else.

## Goal, why, where

- **Goal (CLAUDE.md section 1):** level 2 (once cooperation is common, rare defectors are selected out). This screen tests only a condition for it: does answering a partner pay, as a rough guide?
- **Why:** in the [second run](RESULTS.md) a gift was worth more than it costs, but favours were not shown to come back often enough. A predator could ask only within 3 cells, and a giver could be left with little (3 units).
  Hearing calls from afar may let more favours come back; giving only from a larger store may lower the cost.
- **Where:** this module; the world of the [second registration](PREREG2.md) (200 x 200 cells), in the setting its stage 1 chose (prey notice 0.95, 4 prey arriving per step, 3,200 fruit plants).

## What changes in the world

- **The call.** A predator short of its scarcest food calls its partner when that one is within **15 cells** (before: 3) and holds enough to give. This is as far as partners can be apart without losing each other.
- **The answer.** The partner decides once, at the call, by its inherited traits, as before (5% of intended gifts fail and count as refused). A refusal is known at once. If it agrees and is more than 3 cells away, it walks to the caller, one
  cell per step, and does not look for food on the way; it gives 2 units once within 3 cells. That walk is part of the cost of giving.
- **When help does not come.** After 30 steps the helper gives up; the caller counts that as a refusal. If the caller has found food and is no longer short, the call is withdrawn and leaves no record. Death or loss of the partner ends it. While
  help is on its way the caller does not call again.
- Everything else is as in [PREREG.md](PREREG.md): a predator asks only for the food it has least of, and one partner at a time.

**Two sets of limits**, each in worlds where nobody and where everybody gives, with newborns next to the parent and on a random cell (8 cells, 100 populations each, 400 calls each):

| Set | Calls below | Gives from | Compared with | What differs |
| --- | --- | --- | --- | --- |
| today | 3 | 5 | second run | only the call |
| surplus | 6 | 8 | set "today" | only the limits |

Measured as in stage 2 of PREREG.md: the same call once granted and once refused; **B**, extra births of the receiver; **C**, births the giver loses, both until the two are dead (at most 1,500 steps); **w**, share of calls
after which the asked one later calls the other way.

## Marks

A set passes if all hold in both placements. Limits are one-sided **97.5%** (populations resampled), because either of two sets can pass.

1. Giving costs: C > 0, where nobody and where everybody gives.
2. Returned often enough: w × B − C > 0, where everybody gives.
3. At least 95 of 100 populations yield all 400 calls, in all cells.

**PASSED** if at least one set passes. No other limits are tried.

**"Worth three times its cost" is no longer a mark, only reported.** The user asked whether it was too strict, and it was: mark 2 already holds the benefit needed, given how often favours can come back. This makes the screen easier than stage 2 of the
second run, and was decided after that result. It would not have changed that verdict: mark 2 was missed there in both placements.

Also reported (for the worlds that ran): B / C and the limits of B − 3C, calls per life, share of calls from beyond 3 cells, helpers that arrived and calls withdrawn, share between relatives, number of predators.

## What a pass would and would not mean

A pass means only that this rough guide is met: what agreeing to a call is worth, times the chance of a later call the other way, is more than it costs. It does not show that reciprocity pays. B and C are those of **agreeing** to help; some
helpers never arrive or are no longer needed. Nothing evolves here: it does not show that cheaters are kept out (stage 3, which then needs a new registration and the user's approval), and it is not level 2.
w counts calls the other way, not gifts returned, so mark 2 is a rough guide. Further limits: a partner without enough to give is not asked, so "cannot" is never taken for "will not", although a call from afar would hide that; calls cost
the caller nothing and attract nobody else; the range and the 30 steps were set by hand.

## Chance (estimate record)

Set "today" passes ~12%; set "surplus" ~18%; **at least one ~25%**. If so, level 2 in stage 3 ~10%. Basis: in the second run w × B / C was about 0.6 and 0.76 where everybody gives (more than 1 needed). The call may raise w, but walking adds to the cost and
help that comes more easily may make each gift worth less.

## Seen before registering

The results of the first two runs, and counts of requests with both sets of limits without the call (RESULTS.md: with the limits of "surplus" fewer were asked and returned). Of this version only tests, small constructed cases of two predators and a
timing run with another seed that printed only times. With the call switched off, the changed code gave exactly the stored results for 12 of 12 runs of the first and 32 of 32 of the second run.

## Second opinion

Codex (gpt-6.1-sol, medium) reviewed this registration and the code, without runs. It found no error in how the call works. Changed because of it: the share of calls from afar now includes refused ones; the halfway check was added; the
meaning of a pass is stated more carefully; and tests were added for the paired measurement, the log and a partner that dies.

## Run

```text
D=predpreygrass/evolutionary/discrete_space/direct_reciprocity_two_foods
.conda/bin/python -m predpreygrass.evolutionary.discrete_space.direct_reciprocity_two_foods.call --out $D/data/call
```

About 26 core-hours, an hour on 28 workers. Through `systemd-run` with `RuntimeMaxSec=21600`. 

**Halfway check with a stop rule:** the worlds where everybody gives run first. If by then no set meets all marks that belong to them (C > 0, mark 2, mark 3, in both placements), no set can pass any more: the run stops, NOT PASSED, and the
worlds where nobody gives are not run. Nothing else is looked at before the end.
