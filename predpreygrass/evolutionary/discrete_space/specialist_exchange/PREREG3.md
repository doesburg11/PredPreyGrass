# Equal predators that also wait: third pre-registration, a comparison group

**Status: registered 2026-12-14, while the run of [PREREG2.md](PREREG2.md) was going on and before any of its results on gifts were looked at.** Approved by the user on 2026-12-14 ("yes, register it now and run it after the current one").
Budget: this one group. **Hard stop after it.** It does not change the marks or the verdict of PREREG2.md.

## Goal, why, where

- **Goal (CLAUDE.md section 1):** level 2 (once cooperation is common, rare defectors are selected out). This shows whether a later test with cheaters would need specialists at all.
- **Why:** the user pointed out that a waiting period after a birth is part of reality, so the comparison group should have it too. PREREG2.md compares specialists with and without a wait; that shows what the wait does, not what specialization does in a
  world where everybody waits.
- **Where:** this module; new script [equal_wait.py](equal_wait.py).

## Design

The same world and measurement as the main group of PREREG2.md (a wait of 200 steps, everybody gives, newborns next to the parent and on a random cell, 200 populations each, 400 requests each, followed for at most 8,000 steps). **The only
difference: every attempt succeeds with chance 0.5, instead of 0.975 for the own food and 0.025 for the other.** Labels and the rule that partners are one of each stay.

It is compared with the main group of PREREG2.md, run just before with the same code of the world and other seeds. First the check whether equal predators last without giving (20 runs per placement, marks as in PREREG.md); if not, there is no answer.

## Question and rule

**Do specialists do better than equal predators when both wait?** Yes if w x B - C is higher for specialists in both placements (one-sided 95% limits, populations of each group resampled), with at least 95% of the populations complete in all four
cells. Anything else is "not shown". Differences in B and C, and w x B - C of the equal predators themselves, are reported.

It runs whatever the outcome of PREREG2.md, as long as its main group is complete where everybody gives.

## How each outcome is read

- **Yes:** consistent with specialization making exchange pay better also in a world with waiting. It does not make up for a missed mark in PREREG2.md.
- **Not shown, and equal predators repay the cost too:** the wait may be enough without specialists.
- **Not shown otherwise:** no conclusion about specialization in this world.

## Chance (estimate record)

Specialists better: ~75%. Basis: without a wait they were, by 0.065 and 0.081 (standard errors about 0.024 and 0.030); with twice the populations the errors are smaller, but the wait may lower the cost of giving for equal predators too and so close part
of the gap.

## Seen before registering

The results of the first screen, and of PREREG2.md only step 1 (without giving). No trial run of equal predators with a wait was made.

## Second opinion

Codex (gpt-6.1-sol, medium) reviewed this registration, the code and the tests, without runs and without opening the other run's output, and had no material findings.

## Run

```text
D=predpreygrass/evolutionary/discrete_space/specialist_exchange/data
.conda/bin/python -m predpreygrass.evolutionary.discrete_space.specialist_exchange.equal_wait --specialists $D/wait/rows.jsonl --out $D/equal_wait
```

About 2 to 3 hours on 28 workers. Queued through `systemd-run` to start when the run of PREREG2.md ends; it does not start if that run failed.
