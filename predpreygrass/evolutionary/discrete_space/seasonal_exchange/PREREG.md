# Hunters and gatherers with seasons and stored fruit: pre-registration

**Status: registered 2026-12-14, before any registered run.** Asked for by the user on 2026-12-14: seasons in meat and fruit "if this does not work out" (the wait between births), in the comparison group too; fruit stored by gatherers for harsher
times; a wait half as long. It runs only if the [screen with a wait of 200 steps](../specialist_exchange/PREREG2.md) does not pass. Budget: one screen, one setting. **Hard stop after it, whatever the verdict.** The general stop on cooperation
lines (CLAUDE.md section 6) stays in force for everything else.

## Goal, why, where

- **Goal (CLAUDE.md section 1):** level 2 (once cooperation is common, rare defectors are selected out). This tests only a condition for it: is a gift worth enough to repay its cost?
- **Why:** between specialists a gift was worth more compared with its cost than between equal predators, but repayment stayed undecided. With a wait of 200 steps both the cost and the benefit looked lower (partial results, below). Seasons may bring
  shortages that a partner's reserve can bridge.
- **Where:** new module `PredPreyGrass/predpreygrass/evolutionary/discrete_space/seasonal_exchange`, cloned from `PredPreyGrass/predpreygrass/evolutionary/discrete_space/specialist_exchange`, whose world and measurements already work. With the new
  options off it gives exactly the same results (tests).

## The world

As in specialist_exchange (200 x 200 cells, hunters and gatherers, partners one of each, gifts of 2 units asked below 3 and given from 5), with:

- **Seasons.** A year of 800 steps. Fruit ripens between 0.5 and 1.5 times its mean speed, as a sine wave; grass growth and the arrival of prey go the opposite way. Yearly means do not change.
- **Stored fruit.** The fruit store holds 36 units instead of 12; the meat store stays 12, since meat does not keep. A predator with at least 5 units of meat goes for fruit as long as it fits in its store.
- **More fruit.** 6,400 plants instead of 3,200, so that there is something to store.
- **A wait of 100 steps** after a birth before the parent can breed again (half of the earlier 200).

| Group | Skills (own / other food) | Seasons | Populations per placement |
| --- | --- | --- | --- |
| **main** | 97.5% / 2.5% | yes | 200 |
| equal | 50% / 50% | yes | 100 |
| steady | 97.5% / 2.5% | no | 100 |

Store, fruit, wait and foraging rule are the same in all three. Each comparison changes one thing.

## Steps and marks

Newborns next to the parent and on a random cell; one-sided 95% limits (populations resampled). B: extra births of the receiver; C: births the giver loses; w: share of requests later followed by one the other way.

**Step 1, does the world last without giving?** 20 runs of 20,000 steps per cell; never below 50 predators after step 4,000, mean at least 150, in all three groups. If not: stop, NOT PASSED.

**Step 2, what is a gift worth?** 400 requests per population, each once granted and once refused, both predators followed until death (at most 8,000 steps). Requests come from all seasons (10 years; w from 8 years),
and each gift weighs as many as there were requests in its step, so that B, C and w are all means over requests. For the main group, in both placements:

1. Giving costs: C > 0, where everybody and where nobody gives.
2. Repaid often enough, as a rough guide: w x B - C > 0, where everybody gives.
3. At least 95% of the populations yield all 400 requests.

**PASSED** if step 1 and marks 1 to 3 hold. **Halfway stop:** the worlds where everybody gives run first, for all three groups; if the main group misses a mark there, the run stops, NOT PASSED.

**Two further questions, judged separately, where everybody gives.** Each is yes if w x B - C of the main group is higher in both placements, with complete populations in both groups:

- **Specialization:** main against equal.
- **Seasons:** main against steady.

Also reported: B and C of requests for fruit in the half-year in which little fruit ripens, B / C, requests per life, share of requests for fruit and for the giver's own food, number of predators.

## How each outcome is read

- **Passed:** the condition is met in this hand-set world. Not level 2; cheaters need a new registration and the user's approval. It is ascribed to specialization or seasons only as far as the separate questions say so.
- **Mark 1 missed, C near zero:** giving is not shown to cost anything, so no dilemma is shown (the easy case). A giver with a large store may hardly notice a gift.
- **Mark 2 missed:** seasons with stored fruit do not solve the problem here.

The main group differs from the earlier screens in several things at once (store, fruit, foraging rule, wait, seasons); differences with those screens are not ascribed to any one of them.

## Limits known beforehand

A season (400 steps) lasts longer than an average life (about 210 steps without giving), so many predators never meet both. Skills, seasons, store and the rule to gather ahead are set by hand; nobody learns and nothing evolves. Predators do not
know the season. w counts requests the other way, not gifts returned; where everybody gives C already includes what the giver later gets back.

## The eight points of CLAUDE.md section 3

1 (cheating pays at the level really reached) and 2 (benefit clearly above cost, rare and common): measured here. 3 (more food, not moved food): in part possible, since fruit is moved from good to bad times; catch and fruit reported. 4 (protection acts
many times per life): likely in part. 5 to 8 (strict against lenient, evolving traits, recovery, control): **not tested here**; only after a pass.

## Chance (estimate record)

Passes ~12%; specialization helps ~55%; seasons help ~30%. If passed, level 2 later ~8%. Basis: a full store makes giving cheap, which endangers mark 1, and nothing yet shows that the receiver gains more. **This is below the ~20% at which CLAUDE.md
advises against a run; the user chose to run it.**

## Seen before registering

Of the wait screen, at the user's request, B, C and w of the first 195 of 600 populations (20:51): with the wait C about 0.01 and B about 0.10, without it about 0.04 and 0.18. Its final result was not known.
Of this world only trial runs **without giving** (one seed per setting, about 130 runs: with and without stores, waits of 0, 100 and 200, years of 200 to 800 steps, growth varying by up to 100%), looking at numbers, length of life, fruit held and how often a
hungry predator's partner had spare. Harsh seasons let populations die out. In the registered setting gatherers among specialists held 24 units of fruit in the good and 19 in the bad season, and in the bad season 46% of the specialists short of
fruit had a partner with spare, against 27% of equal predators (near the parent). The setting was chosen for that. A timing run printed only times and the share of pairs still alive at the end (0). B, C and w were not looked at in this world.

## Second opinion

Codex (gpt-6.1-sol, medium) reviewed this registration and the code, without runs. Fixed because of it: B and C were averaged over time and w over requests, which can differ between seasons; now all are averaged over requests. Accepted as it is: after a
crash, tasks already running still finish, but no new ones start.

## Run

```text
.conda/bin/python -m predpreygrass.evolutionary.discrete_space.seasonal_exchange.screen --out predpreygrass/evolutionary/discrete_space/seasonal_exchange/data/screen
```

About 6 to 7 hours to the halfway check and 3 to 4 more after it, on 28 workers. Queued through `systemd-run` behind the two runs of specialist_exchange; it starts only if the screen with the wait ended as NOT PASSED.
