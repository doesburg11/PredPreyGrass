# Direct reciprocity with two necessary foods: second pre-registration, a world four times as large

**Status: registered 2026-12-14, before any registered run.** The user approved this step on 2026-12-14 ("yes", to "repair the world, then run the same three stages").
Budget: this one screen of three stages. A failed stage ends it; hard stop after it. The general stop on new cooperation lines (CLAUDE.md, 2026-12-14) stays in force for everything else.

## Why, and what changes

The [first registration](PREREG.md) ended at stage 1 ([RESULTS.md](RESULTS.md)): without giving, 229 of 240 populations with newborns on a random cell fell below 50 predators at some point. None
died out, and giving was never tested. The swings last. A larger world should keep the lowest numbers further from zero.

**One change: the grid is 200 x 200 cells instead of 100 x 100.** Everything counted per world grows four times with it, so densities are equal: fruit plants (3,200 or 4,800), grass plants
(6,400), prey arriving (4, 8 or 16 per step), and animals at the start (600 predators, 4,000 prey). All rules of behaviour, all distances in cells, stores, gifts and traits stay as they were.

Everything else in [PREREG.md](PREREG.md) holds unchanged: the three stages, the 12 settings (per 100 x 100 cells), all bars, arms, invaders, controls, numbers of runs, what is only reported, the verdict
rules, and the limits of what can be claimed. All random seeds are new.

## What the change does to the bars (chosen after seeing the first result)

- **The minimum of 50 and the mean of 150 predators are kept as numbers, so they are easier to meet:** per area they are four times lower. The minimum is there to keep populations away from
  dying out by chance, which depends on the number of animals, not on density. A pass therefore does not mean that the swings are gone. Reported: lowest number divided by the mean, next to the first run.
- Chance plays a smaller part in larger populations. The comparisons of stage 3 are therefore expected to become more precise (not certain: populations
  can still differ from one another), in both directions and in the control too.
- Partners, the distance at which help can be asked, and the density of predators do not change. How often a predator is asked should stay about the same: about 1 to 2 times in its life.

## Goal and chance (estimate record)

- **Goal (CLAUDE.md section 1):** level 2 (once cooperation is common, rare defectors are selected out), then level 1 (cooperation starting rare spreads and persists while defectors keep arising).
- **Stage 1 ~85%.** Basis: typical lows of 15 to 45 times four, if the world scales evenly; large worlds can also swing less evenly. The first estimate was also 85% and was wrong.
- **Stage 2, if 1 passes, ~35%; stage 3, if 2 passes, ~15%; all three ~4%; spread if all pass ~40%.** As in the first registration: nothing about giving has been learned since.
- Run although far below 20%: stage 2 answers by itself what a gift is worth when neither food replaces the other, and that decides whether the follow-ups make sense.

## Seen before registering

The first run and the check after it (only worlds without giving, 100 x 100). Counts of requests where all give (RESULTS.md). On the larger grid only a timing run, with another seed, that printed times and no outcomes.
Check of the code: with the old size the changed code gave exactly the stored results for 12 of 12 stage 1 runs, and tests check the density and the edges of the larger grid.

## Second opinion

Codex (gpt-6.1-sol, medium) reviewed this registration and the code changes, without runs. It found no other change of rules. Changed because of it: the log of requests has four times the room and stops the
screen if it is ever full (before, requests would have been dropped silently); tests for moving, giving, birth and fleeing across the edge of the larger grid; and the wording on precision.

## Run

```text
D=predpreygrass/evolutionary/discrete_space/direct_reciprocity_two_foods
.conda/bin/python -m predpreygrass.evolutionary.discrete_space.direct_reciprocity_two_foods.screen --out $D/data/screen_200
```

About 93 core-hours if all stages run (2.5, 16 and 74): about 3.5 hours on 28 cores. Through `systemd-run` with `RuntimeMaxSec=43200`: killed after 12 hours, then no verdict. No interim look: the stages are the stopping rule.
