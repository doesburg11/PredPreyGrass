# Direct reciprocity with two necessary foods: pre-registration

**Status: registered 2026-12-13, before any registered run.** Asked for and approved by the user on 2026-12-13 ("yes, start step 1 on the grid with 50/50 diet").
Budget: this one screen of three stages. A failed stage ends the line; after stage 3 a hard stop, whatever the verdict. Anything further needs the user.

## Goal, how, chance, where

- **Goal (CLAUDE.md section 1):** level 2 (once cooperation is common, rare defectors are selected out), then level 1 (cooperation starting rare spreads and
  persists while defectors keep arising).
- **Why:** the direct-reciprocity ladder in EvolvedCooperation held cooperation up to rung 13d, but with the worth of a gift assumed (3 times its cost); gifts that
  only moved food failed. In PredPreyGrass a unit of energy was worth about as much to the giver as to the receiver. A predator that needs two foods may hold much of
  one and little of the other, so the world itself could supply the difference in worth.
- **How:** first check that the population lasts without giving, then measure what a gift is worth, then let giving evolve against cheaters.
- **Chance (estimate record):** stage 1 ~85%; stage 2 if 1 passes ~35%; stage 3 if 2 passes ~15%; all three ~5%; spread if all pass ~40%. The proposal said 65%, 45% and 40%,
  together 12%. Changed after building the world: it lasts in trial runs, but a predator asks its partner only 1 to 3 times in its life, few chances to answer a
  cheater; and stage 3 asks for eight things in each of two placements. Run although below 20%: it takes about an hour, and each stage answers a question by itself.
- **Where:** new module `PredPreyGrass/predpreygrass/evolutionary/discrete_space/direct_reciprocity_two_foods`. Food rules from
  `PredPreyGrass/predpreygrass/non_evolutionary/discrete_space/predator_bands`, rewritten small and compiled.

## The eight entry checks (CLAUDE.md section 3)

| Check | Status |
| --- | --- |
| 1. Cheating pays at the level of cooperation reached | Tested: cost of a gift where nobody and where everybody gives (stage 2); never-givers must gain in the control (stage 3) |
| 2. The ecology produces the benefit, rare and common | Tested in stage 2, in both worlds |
| 3. More food, not moved | Partly: number of predators when all give against none (stage 3) |
| 4. Protection acts many times per life | **Weak**: 1 to 3 requests per life in trial runs. Reason to go on: about half of the gifts can be returned, which is what reciprocity needs |
| 5. Strict do as well as lenient | Tested indirectly: forgiveness (PD) evolves, gifts fail by error |
| 6. Evolving traits and mutation in the first screen | Yes, in stage 3: giving by degrees, every part of the answer, half-hearted cheaters |
| 7. Protection can recover | Yes: one gift restores the record |
| 8. Control loses cooperation; tests can finish | Tested with newborns next to the parent and on a random cell. Invasions are judged after a fixed time, not at takeover |

## World

Grid of 100 x 100 cells without edges. One step: plants grow, prey move, predators move and eat, partners, gifts, upkeep and deaths, births, arrivals.

- **Two stores** of at most 12, meat and fruit. Each loses 0.045 per step. A predator dies when either is empty. With at least 6 of both it has one child,
  alone, and pays 2.5 of each, which the child gets.
- **Food:** a fruit plant gives 3, then ripens again in 200 steps. A caught prey gives its energy, all as meat; an attack succeeds with chance 0.9.
- **Search (a fixed rule):** a predator sees 3 cells far and goes for the food it has least of, or the other if only that is in sight; it ignores a food of which it holds more than 9
  (a prey worth more than the room left is partly wasted). With nothing in sight it returns to its partner if that is more than 3 cells away, else wanders. Several predators can share a cell.
- **Prey (a fixed rule):** graze; flee a predator within 2 cells if they notice it. Birth at 8, child 3, cost 0.07 per step. Some arrive from outside.
- **Partners (the "earmarked" predator):** two unattached predators within 3 cells become partners, whatever their traits, until one dies or they are more than 15 cells apart. No choice
  of partner and no leaving. A predator knows where its partner is.
- **Asking:** a predator with less than 3 of its scarcest food asks its partner, if that one is within 3 cells and holds at least 5 of it; at most once per 5 steps.
  It sees the partner's stores. A gift is 2 units; nothing is created. An intended gift fails with chance 0.05 and counts as refused.
- **Traits of giving, inherited:** chance to give when the partner was never asked (P0), gave last time (PC) or refused last time (PD), and KEEP: gives only when holding at least
  this much (5 to 12). Refusals because of KEEP look like any other.
- **Placement:** newborns next to the parent ("near") or on a random cell ("random"). Everything is judged in both. With "random" partners are almost never relatives.
- **Control (mechanism off):** a giver sees not its own record of its partner, but that of a random other predator that has a partner, "never asked" included.

Against `predator_bands`: no sexes, bands, marriage, learning or sharing by rule; no edges; upkeep half as high and equal for both foods (there 10% meat); fruit in fixed portions;
no death in a failed hunt; prey do not always notice; prey arrive from outside.

## Seen before registering

Trial runs of the world without evolution, one seed per setting, to make it work: population sizes, deaths by food, length of life, time short of each food, requests per life, and the
share of requests that could be returned. These led to five changes: upkeep halved (predators had died out or stayed few), prey warier, prey arriving, partners (when predators asked whoever was
near, only 1 to 9% of the requests were followed by one the other way; with partners 16 to 50%), and the levels of the stage 1 grid. Also seen: about equal numbers of predators with and without giving (within
a few percent). **Not seen:** what a gift is worth in births, any competition between types, any evolution. The tests and a timing run use other seeds; timing printed only time.

Types: **reciprocator** (P0, PC, PD = 1, 1, 0), **never** (0, 0, 0), **always** (1, 1, 1), **half** (0.5 each), **taker** (1, 0, 0: gives only before it has asked),
**hoarder** (as reciprocator, but only when it holds at least 9). KEEP is 5 for the others.

## Stage 1: does the world last without giving?

All never-givers. 12 settings: chance that a prey notices 0.90 or 0.95; arrivals 1, 2 or 4 per step; 800 or 1,200 fruit plants. Per setting and placement 20 runs of
20,000 steps, judged from step 4,000.

A setting lasts if in all 40 runs there are never fewer than 50 predators, the mean per placement is at least 150, and the rarer cause of death (no meat or no fruit) makes up at least 20% of deaths.
**PASSED** if any setting lasts. The one with the most equal causes of death goes on; no other is tried later.

## Stage 2: is a gift worth it?

In a world where nobody gives and one where everybody gives; 100 populations each per placement, 400 requests each. The same request is once granted and once refused, all else equal (same random numbers until the
worlds drift apart). **B:** extra births of the receiver; **C:** births the giver loses; both until the two are dead (at most 1,500 steps). **w:** share of
requests after which the asked one later asks the other way.

All must hold in both placements, and at least 95 of the 100 populations must yield all 400 requests (one-sided 95% limits, populations resampled):

1. giving costs: C > 0, in both worlds;
2. worth three times its cost: B − 3C > 0, in both worlds;
3. returned often enough: w × B − C > 0, in the world where everybody gives. This is the classic condition for reciprocity, w > C / B, here as a rough guide.

## Stage 3: does giving last, and does it spread?

- **Invasions:** a settled population of reciprocators; a random 10% is marked and gets other traits. Change of the marked share after 3,000 steps (about 20 lives), 400 populations per arm, compared with marked predators that are
  no different (neutral).
- **Evolution:** 20 runs of 1,000,000 steps (thousands of lives) per arm. Each of the four traits mutates at 2% of births, half of the time to a random value, else by a small step.
  Start: all reciprocators or all never-givers, each with true and control information.
- **Group:** number of predators with all reciprocators against all never-givers, 100 populations of 10,000 steps each.

**Level 2, all eight, in both placements** (one-sided 95% limits; at most 1% of the populations in any invasion or group arm may die out, else not met):

1. to 4. never-givers, half-givers, takers and hoarders among reciprocators each do worse than neutral;
5. control: never-givers do better than neutral. This is also the test that there is a dilemma;
6. giving lasts: in at least 16 of 20 runs at least 60% of the requests are granted in 9 of the last 10 stretches of 50,000 steps, the last one included;
7. control: giving is lost: in at least 16 of 20 runs at most 40% are granted over the second half. Mutation alone would give about 45% or less;
8. there are more predators when all give than when none do.

Level 2 here is about **giving**, not about the reciprocator as a type. Always-givers also give and may drift in or do better; whether they then let cheaters back in is judged by 6, where they arise by
mutation, and the invasion of always-givers alone is reported.

**Spread (towards level 1, not level 1 itself):** level 2, and in both placements: reciprocators, 10% among never-givers, do better than neutral; and giving lasts as in 6 when the runs start with
never-givers. Whether a single giver takes over more often than a neutral one, and than a cheater among givers, is **not** tested, so level 1 cannot be claimed from this screen.

**PASSED** if level 2 holds in both placements. A level that holds only with "near" is reported as such and is not a pass: relatives may explain it.

## Specialization (reported, not judged)

One more evolution arm in which a fifth trait also mutates: a taste for meat or for fruit (it goes for meat when meat < fruit + taste; 0 = the food it has least of). Reported: the spread of this trait and whether partners have opposite
tastes. There is no arm without giving in which it evolves, so this only describes. Expected: little specialization (~5%), because nothing makes a
specialist better at its food.

Also reported: gifts asked and granted, share between relatives, always-givers as invaders, runs from never-givers in the control, traits.

## What it cannot show

- Movement and partners follow fixed rules; nobody learns. Partners cannot be chosen or left. With one partner at a time the control mixes information between pairs.
- Stores are visible and a refusal is always recognised, so cheating by hiding food is not tested.
- Only the five listed types invade, all against one reciprocator; evolution covers mixtures but not other strategies.
- Many traits were set by hand, and prey partly come from outside. One setting goes through stages 2 and 3.
- A gift that comes back later is part of B and C only where everybody gives whatever happened; there it does not depend on this gift.

## Second opinion

Codex (gpt-6.1-sol, medium) reviewed design and code before registration, without runs. Changed because of it: the control now hides the whole record (it had kept "never asked"), level 1 is no longer claimed, populations must be
complete and must last (re-review: also in the group runs), and the text on prey that do not fit. Not changed: always-givers stay out of the bars, for the reason given under level 2.

## Run

```text
D=predpreygrass/evolutionary/discrete_space/direct_reciprocity_two_foods
.conda/bin/python -m predpreygrass.evolutionary.discrete_space.direct_reciprocity_two_foods.screen --out $D/data/screen
```

About 13 core-hours if all stages run: about an hour on 28 cores, started when the screens now running have finished. Through `systemd-run` with `RuntimeMaxSec=28800`: killed after 8
hours, then no verdict. No interim look: the stages are the stopping rule.
