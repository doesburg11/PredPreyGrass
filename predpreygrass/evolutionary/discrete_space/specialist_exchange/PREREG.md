# Hunters and gatherers: is a gift worth more between specialists? Pre-registration

**Status: registered 2026-12-14, before any registered run.** The user lifted the general stop on cooperation lines (CLAUDE.md section 6) for this one test on 2026-12-14 ("yes, reopen it for the specialists test").
Budget: one screen. **Hard stop after it, whatever the verdict.**

## Goal, why, where

- **Goal (CLAUDE.md section 1):** level 2 (once cooperation is common, rare defectors are selected out). This screen tests only a condition for it: is a gift worth enough to repay its cost, given how often the partner later asks the other way?
- **Why:** in [direct_reciprocity_two_foods](../direct_reciprocity_two_foods/RESULTS.md) a gift was worth too little (0.9 to 2.6 times its cost). All predators were alike there, so who had spare food was mostly luck. Between a hunter and a
  gatherer each regularly has spare of what the other lacks.
- **Where:** this module, cloned from `PredPreyGrass/predpreygrass/evolutionary/discrete_space/direct_reciprocity_two_foods`, whose world and paired measurement already work.

## The world

As in that module's [second run](../direct_reciprocity_two_foods/PREREG2.md), in the setting it chose (200 x 200 cells; prey notice 0.95; 4 prey arriving per step; 3,200 fruit plants; a predator asks below 3 units, gives from 5, gives 2, within
3 cells; no call for help). New:

- **Two kinds.** Every newborn is a hunter or a gatherer with equal chance, whatever its parent is. An attempt at the own food succeeds with chance 0.975, at the other food with 0.025. A failed attempt leaves the food where it was.
- **Partners are always one of each kind.**
- **Comparison, "equal":** the same labels and the same rule for partners, but every attempt succeeds with chance 0.5. Only the difference in skill differs; the mean chance is the same.

Predators still look for the food they have least of. Nobody learns and nothing evolves; kinds are set by hand.

## Steps and marks

Both with newborns next to the parent and on a random cell. Limits are one-sided 95% (populations resampled).

**Step 1, does the world last without giving?** 20 runs of 20,000 steps per cell, specialists and equal. Pass: never fewer than 50 predators after step 4,000, mean at least 150, in all four cells. If not: stop, NOT PASSED.

**Step 2, what is a gift worth?** 100 populations per cell, 400 requests each. The same request is once granted and once refused, and both predators are followed until death (at most 4,000 steps). **B**: extra births of the receiver. **C**: births
the giver loses. **w**: share of requests after which the asked one later asks the other way. For specialists, in both placements:

1. Giving costs: C > 0, where everybody and where nobody gives.
2. Repaid often enough, as a rough guide: w x B - C > 0, where everybody gives.
3. At least 95 of 100 populations yield all 400 requests, in all cells with specialists.

**PASSED** if step 1 and marks 1 to 3 hold. **Halfway stop:** the worlds where everybody gives run first; if the specialists miss a mark there, the run stops, NOT PASSED.

**Second question, judged separately and not part of the pass:** do specialists do better than equal predators? Yes if w x B - C is higher for specialists in both placements, where everybody gives, and at least 95 of 100 populations of both groups are
complete there. This keeps "a pass" apart from "a pass because of
specialization". Differences in B - C are reported too.

Also reported: B / C, requests per life, share of requests for the giver's own food, share between relatives, number of predators, prey caught and fruit picked.

## How each outcome is read

- **Passed, and better than equal:** consistent with specialization making exchange worthwhile. Cheaters remain untested; that needs a new registration and the user's approval. It is not level 2.
- **Passed, but not better than equal:** the condition is met, but not shown to be because of specialization.
- **Mark 1 missed with C near or below zero where everybody gives:** giving is not shown to cost the giver anything there, for example because a living partner gives back. That would fit mutual benefit (the easy case), not a dilemma.
- **Mark 2 missed:** specialists do not solve the problem in this world.

w counts requests the other way, not gifts returned, and where everybody gives C already includes what the giver later gets back; so mark 2 is a rough guide, not proof that reciprocity pays.

## The eight points of CLAUDE.md section 3

1. Cheating pays at the level really reached: measured here (C). 2. Benefit clearly above cost, rare and common: measured here. 3. More food instead of moved food: unknown; catch and fruit are reported. 4. Protection acts many times per life: in part
(several requests per life before). 5. Strict at least as good as lenient, 6. evolving traits and half-hearted cheaters, 7. protection can recover, 8. the control loses cooperation: **not tested here**; they belong to a later step that exists only
after a pass. Reason to go on without them: this is the cheapest measurement that can end the idea.

## Chance (estimate record)

Passes ~30%; better than equal ~50%. If passed, level 2 later ~12%. Basis: w x B / C was 0.5 to 0.84 before (more than 1 needed); specialists should raise both w and B, but nothing like it has been tested here.

## Seen before registering

Trial runs without giving (2 seeds each, other seeds than registered), looking only at numbers of predators, causes of death and who had spare of what. With skill differences up to 0.9 / 0.1 needs hardly differed between the kinds, since searching
takes more time than catching; at 0.98 / 0.02 populations shrank, in one run to zero. At 0.975 / 0.025 they lasted (about 700 to 800 predators) with deaths split about evenly between the foods, and a predator with spare of one food and short of the other had
spare of its own in about 9 of 10 cases. **The setting is therefore extreme and chosen by hand from a narrow range**; a pass would say nothing about milder skills. Also seen: running times, and the share of pairs still alive after 1,500 steps (up to 2.5%), after which the follow-up was set
to 4,000. B, C and w were not looked at. With kinds switched off the code gives exactly the results of the old world (a test).

## Second opinion

Codex (gpt-6.1-sol, medium) reviewed this registration and the code, without runs. One finding: the text asked for complete populations in all cells, the code only for specialists. Settled before any run: the pass needs complete
specialist cells, the second question complete cells of both groups.

## Run

```text
.conda/bin/python -m predpreygrass.evolutionary.discrete_space.specialist_exchange.screen --out predpreygrass/evolutionary/discrete_space/specialist_exchange/data/screen
```

About 30 core-hours per world, in all 2 to 4 hours on 28 workers, through `systemd-run` with `RuntimeMaxSec=36000`.
