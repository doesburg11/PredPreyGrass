# Rescue gifts when a saved predator competes for food: pre-registration

**Status: registered 2026-12-13; nothing run except the pilots below.** Approved by the user on 2026-12-13 ("go ahead with the
rescue gift first check"). Only this first check is approved; letting givers and non-givers compete is not.

## Goal, how, chance, where

- **Goal (CLAUDE.md section 1):** level 2 (once giving is common, rare non-givers are selected out), later level 1 (giving
  starting rare spreads and persists while non-givers keep arising). This check cannot show either; it tests a condition.
- **Why:** `rescue_gift_screen` was not passed as registered, but afterwards 492 of 1,536 gift rules met its bars stably when
  births are at least 2,240 steps apart. It looked at one predator at a time: food did not get scarcer when a predator was saved.
- **How:** the same energy rules, with predators sharing food. First half: what one gift does to births of the receiver, the giver
  and the others. Second half: do gifts let the same food support more predators?
- **Chance (estimate record):** proposed to the user as ~35% before the world was designed. **Now ~1%**, because of the
  energy balance below, seen while designing it and consistent with the pilot. Half one (single gifts) alone: ~50%.
- **Why run it anyway:** it costs under two hours, tests that balance rather than trusting it, and shows whether gifts keep their value
  under competition, which decides what a next step would have to change.
- **Where:** this module. Layout of the runner and paired copies follow `restrained_grazing_screen`; the world is new and simpler.

## The energy balance

In PredPreyGrass a birth costs the parent 5 and the child starts with 5, and a starved predator has nothing left. So neither
births nor deaths use up energy. In a steady population, therefore:

> predators × cost per step = food eaten − food wasted at the energy cap (24)

(up to two small terms: a newborn pays no cost in its first step, and a starving predator loses the last bit, less than one step's
cost).

A saved life can raise the number of predators only by less waste or more food eaten. The food here arrives at a fixed rate and
nearly all is eaten. The same balance holds in any world with these energy rules; what can differ there is how much is eaten.

**Why not births, as proposed to the user:** in a steady population births equal deaths, so gifts that save lives lower births even
if they help (longer lives, fewer replacements). The population's measure is the number of predators; births are used for single gifts and reported for
populations.

## World

A square of 1,600 × 1,600 without edges (four PredPreyGrass arenas).

- **Food** arrives at random places, 0.231 items per step (Poisson); an item's energy is drawn from the recorded catches (mean 2.34).
  This rate feeds exactly 50 predators if nothing is wasted: about the recorded density. Food stays until eaten.
- **Predators** walk at 5 per step to the nearest food within 200 (PredPreyGrass's view), or wander. Food within 32 is
  eaten by the nearest predator. Cost 0.0108 per step (measured), energy at most 24, starvation at 0.
- **Births** at energy 12: the parent pays 5, the child starts with 5, 32 away; then no birth for 2,240 steps (world B2).
- **Gift:** when a predator's energy falls below `rescue`, the nearest other within 200 with at least `keep` gives `gift`, once per
  fall. About two others are within 200 on average, as the paper model assumed.

**Three rules** from the 492 stable ones, the largest effect at paper ratios of at least 4, 6 and 10: give 4 below 5 keep 17 (paper ratio 4.6);
give 4 below 5 keep 19 (6.0); give 2 below 3 keep 19 (10.2).

## Measures and criteria

Each interval at 1 − 0.05/3, resampling populations. Each criterion reads YES (interval at or above the bar), NO (below) or UNRESOLVED.

**Single gifts.** 60 populations × 2,500 gift moments per rule: the world is copied, once with and once without that gift, both
with the same food arriving afterwards, and births in the next 4,000 steps are compared. Done where nobody else gives ("rare") and where
everybody does ("common").

1. **Ratio:** receiver's extra births at least **4** times the giver's lost births (judged as benefit − 4 × cost ≥ 0).
2. **Cost:** the giver loses at least **0.01** births.

Both must hold in both backgrounds. An arm with fewer than 45 populations or 75% of its moments is UNRESOLVED.

**Populations.** 100 populations in which all give, per rule, against 100 in which none give; 40,000 steps to settle, then 500,000.

3. **Number of predators** at least **2%** higher with gifts.

A rule is YES if all are YES, NO if any is NO. **PASSED:** some rule YES. **NOT PASSED:** every rule NO. **INCONCLUSIVE:** otherwise.

**What each outcome decides**

- **PASSED:** I propose a test of givers against non-givers, which needs the user.
- **NOT PASSED on the number of predators, single gifts YES:** a gift is worth much more to the receiver than to the giver, but the same food
  does not support at least 2% more predators. Rescue gifts stop here, as agreed. Whether the others pay for it is read from
  their measured births. A small gain below 2% stays possible and is reported as such. It does not exclude that givers who
  pick their receivers could outcompete non-givers; the number of predators is this check's stand-in for the first half of the core test
  (CLAUDE.md section 6: predators do better with cooperation than without).
- **NOT PASSED on single gifts:** the paper value does not survive competition. Stop.
- **INCONCLUSIVE:** stop and report; no larger run without the user.

## Reported, not judged

Change in the others' births and in everybody's; births within 8,000 steps; births, length of life, waste, food eaten and gifts in the
populations; today's birth rule with "give 4 below 5 keep 10" (the paper model gives a ratio of about 1 for today's births); and how
many neutral labels are still undecided after 2,000,000 steps (20 populations × 50), because the last two screens failed on that.

## What it cannot show

Food arrives whatever the predators do, so saving predators cannot overuse it; with breeding prey it could, or
the share eaten could rise. Food that stays until eaten leaves almost no room for a higher catch. Gifts always reach the
receiver. Newborns start at 5, so rules with rescue 5 also cover newborns, whose
parent is near: many gifts may go to own children. The birth wait is set by hand. No evolution, no non-givers.

## Pilots (disclosed)

(1) No gifts, 3 populations (seeds 900100 to 900102) per birth rule, 100,000 steps: 49 to 50.5 predators under all three birth
rules; waste 0%, 0.3 to 0.4% and 1.4 to 1.8% for waits of 0, 1,120 and 2,240; with the longest wait 8 to 9% of predators held 17 or more and a giver was
near in 19 to 22% of falls below 5. (2) Run time of the gift arms (seeds 900200, 900201): only times and event counts printed. No
outcome of a gift was seen.

## Run

One batch, no retuning, no interim look (about 1 to 2 hours). Started through `systemd-run` with `RuntimeMaxSec=21600`: killed
after 6 hours, then no verdict. **Hard stop** afterwards.

```
D=predpreygrass/evolutionary/continuous_space/rescue_gift_simulation
.conda/bin/python -m predpreygrass.evolutionary.continuous_space.rescue_gift_simulation.screen --out $D/data/check
```
