# Gifts in the two-food world: pre-registration

**Status: registered 2026-12-13; amended once on 2026-12-13 before the run (one reported count added, see
[Amendment 1](#amendment-1-before-the-run-2026-12-13)); no gift has been simulated.** Approved by the user on 2026-12-13 ("proceed with your
suggestions"); CLAUDE.md section 6 lists this screen (commit 021d4664). Budget: this one screen. Hard stop after it, whatever the
verdict; anything further needs the user.

## Goal, how, chance, where

- **Goal (CLAUDE.md section 1):** level 2 (once cooperation is common, rare defectors are selected out), later level 1
  (cooperation starting rare spreads and persists while defectors keep arising), through costly food gifts.
- **Why:** with births as today, a unit of energy was worth about as much to the giver as to the receiver in the earlier gift
  screens (0.9 to 1.7 times, 3 needed). With a wait between births set by hand, gifts were worth more but were too rare or not
  stable, and with shared, fixed food they mostly moved births instead of adding them. In `predator_bands` a predator needs
  meat and fruit, and neither replaces the other. Spare meat might then be worth little to its holder and much to a predator
  short of meat. Sharing there is a fixed rule of the environment; what a gift is worth was never measured.
- **How:** in the trained world, hand 2 units of one food from a predator with spare to a neighbour that is short, and compare
  what follows with the same world without the gift. Count how often a predator could give.
- **Chance (estimate record):** PASSED ~20%: meat to a predator about to run out ~10%, meat to one that is short ~7%, fruit ~3%
  each. The proposal said ~35%; lowered after reading the code: total meat income is close to the meat drain in the viable
  setting, so spare meat may be seldom, and a simulated estimate needs a clear margin. If PASSED, level 2 in a simulation with
  evolving giving ~10%. Likeliest ways to fail: spare next to need too seldom; a gift to a predator that is only short worth
  about its cost; a cost too small to tell from zero.
- **Where:** new module `PredPreyGrass/predpreygrass/non_evolutionary/discrete_space/complementary_gift_screen`. Bars from
  `PredPreyGrass/predpreygrass/non_evolutionary/continuous_space/rescue_gift_screen` and `time_limited_births_screen`. World and
  trained models from `PredPreyGrass/predpreygrass/non_evolutionary/discrete_space/predator_bands`, imported unchanged.

## The eight entry checks (CLAUDE.md section 3)

| Check | Status |
| --- | --- |
| 1. Cheating pays at the level of cooperation reached | Unknown: the cost to the giver is measured here |
| 2. The ecology produces the benefit, rare and common | Unknown: measured here with sharing as trained (common); the world without sharing (rare) is reported only |
| 3. More food, not moved | Unknown: births of all predators with and without the gift, and food left unused at death, are reported |
| 4. Protection acts many times per life | Unknown: no protection is designed yet; how often a gift is possible is measured |
| 5. Strict do as well as lenient | Unknown: refusing a non-giver would save food, not tested |
| 6. Evolving traits and mutation in the first screen | **Missing**: this is a payoff measurement on trained predators with fixed rules. Reason to go on: it is the cheap check of the benefit, as in `rescue_gift_screen`; evolving traits come only after a pass |
| 7. Protection can recover | Unknown: not designed yet |
| 8. Control loses cooperation; tests can finish | Unknown. Newborns start next to their parent: the share of gifts between parent and child and within a band is reported |

## Seen before registering

The saved models load under today's numpy and ray. One rollout per world for timing, of which two outcomes were seen: with
sharing as trained the episode ran its 1,000 steps and ended with 29 males and 7 females; without sharing the females died out
at step 602. A restored state continues exactly as the original episode; a faster position comparison gives identical
episodes (7 ms per step instead of 16). Also the `predator_bands` write-up (README, RESULTS), which reports sharing, deaths
and viability of these runs. No stores, births per predator or gifts were looked at.

## Worlds

| World | Model | Sharing by rule | Episodes | Role |
| --- | --- | --- | --- | --- |
| Shared | `PPO_PREDATOR_BANDS_CALIB_F008_MEAT060_SEED42` and `_SEED43`, checkpoint 19, each in its own saved configuration | meat 0.6, fruit 0.3 of every forage to band-mates within 5 cells; 0.2 to own children | 400 per model | judged |
| Unshared | `PPO_PREDATOR_BANDS_CALIB_F008_NOSHARE_SEED42`, checkpoint 19, its own configuration | none to band-mates; 0.2 to own children | 100 | reported only: this world dies out, so it shows gifts where nobody shares. It cannot change the verdict |

Actions are drawn from the policies' probabilities, as in training. An episode is played until its own end: step 1,000, or
earlier when the prey or one predator sex has died out (the rule of that world). If a model could not be loaded, a retrain
with the same configuration would be allowed; it is not needed.

**Random numbers,** so that nothing depends on which worker plays which episode: the environment of episode e is seeded with
1,000,000 + e (Shared, seed 42), 2,000,000 + e (Shared, seed 43) or 3,000,000 + e (Unshared). The action of a predator at a
step is drawn with one number from `SeedSequence([episode seed, step, sex, predator number])`. Givers and receivers are drawn
with `default_rng([episode seed, step, cell number])`. Neither touches the environment's own random stream.

## A gift

At steps 150, 300, 450 and 600 of an episode (Unshared: 100, 200, 300), if the episode is still running, the state is saved.
A **giver** holds at least 5 of food X and has at least one **receiver** within 3 cells (the module's gift range): a predator
that holds less of X than the cell below says. Both are alive with both stores above zero; sex and band play no part. The gift
moves 2 units of X, so the giver keeps at least 3, the floor each store must reach for breeding (a mother needs 4.05 of fruit).

| Cell | Food | Receiver's store of that food | What the level means |
| --- | --- | --- | --- |
| meat, running out | meat | below 1 | at most 55 to 100 steps of meat left |
| meat, short | meat | 1 to below 3 | cannot breed for lack of meat |
| fruit, running out | fruit | below 1 | at most 6 to 11 steps of fruit left |
| fruit, short | fruit | 1 to below 3 | cannot breed for lack of fruit |

The rule that is measured: *a predator that can be a giver of the cell gives to one of its receivers, chosen at random.* Per
saved state and cell, up to 3 givers are drawn at random from all givers of that cell, and for each one of its receivers. For
each such pair the episode is continued from the saved state with only that gift made. The episode without any gift is the
comparison (a restored state continues exactly as the original, tested). Both use the same random numbers; after the first
difference they drift apart, so one pair is a noisy measurement.

- **Births** are counted from the environment's record of each newborn's parents, which is saved and restored with the state;
  the environment's own counters are not used. Each of the two episodes (with and without the gift) is followed for 300 steps
  or until its own end, whichever comes first; after its end it has no births. A gift that brings the end forward or puts it
  off counts in this way.
- **Benefit B:** the receiver's births (as mother or father) in those 300 steps, with the gift minus without.
- **Cost C:** the giver's births in those 300 steps, without the gift minus with.
- **Mean over givers:** a drawn pair stands for all givers of its cell at that saved state: its weight is their number divided
  by the number drawn. B and C are weighted means over the drawn pairs, so they estimate the mean over all givers at the saved
  steps. The plain mean is reported next to it.
- **How often:** of all predator-steps (alive, both stores above zero) from step 150 to 899 of the episodes without gifts,
  the share in which the predator is a giver of that cell. The saved steps stand for this window.

## Criteria

Everything is computed on the Shared world with the two models pooled: all drawn pairs and all predator-steps of both models
together, not the mean of two model values. A cell meets the bars if:

- **ratio:** B is at least **3** times C, and B is above 0 (the bar of `time_limited_births_screen`; `rescue_gift_screen` asked
  4 with another measure of how often);
- **cost:** C is at least **0.01** births per gift, so that giving is not free (as in `rescue_gift_screen`). A gift without a
  cost would be mutual benefit, the easy case;
- **how often:** at least **5%** of predator-steps (as in `time_limited_births_screen`).

A cell **passes** if (a) it meets the three bars; (b) for each model alone B is at least 3 times C, B and C are above 0 and
the 5% is met; (c) the three pooled bars are met in at least 95 of 100 resamples of whole episodes (drawn with replacement
within each model, `default_rng(0)`; a resample without pairs in the cell does not meet them); and (d) it has at least 1,000
drawn pairs in the two models together.

- **PASSED:** at least one cell passes. Then a simulation with evolving giving may be proposed, which needs the user.
- **INCONCLUSIVE:** no cell passes, and either fewer than 90% of the 400 episodes of a Shared model were played to their end
  with all their gifts, or a cell meets (a) to (c) but not (d).
- **NOT PASSED:** otherwise. Decision: no further gift screens in this world without a new reason; no change of bars, levels
  or cells afterwards. NOT PASSED means that no cell cleared the bars; only the readings below say whether a gift was shown to
  fall short of one.

For each cell that does not pass, the first of these readings that applies is reported (intervals: 5th to 95th percentile of
1,000 resamples of episodes, `default_rng(1)`): *too seldom* (below 5%); *worth less than 3 times its cost* (the interval of
B − 3C lies below 0); *no cost shown* (the interval of C includes 0 or lies below it); *could not tell* (otherwise). "No cost
shown" together with a benefit above 0 would point to the easy case, or to a cost too small for this measurement.

**Halfway check.** After the first 200 episodes of each Shared model, the program computes only how often a predator is a
giver, per cell, with 1,000 resamples of those episodes (within each model, `default_rng(2)`). If in every cell the 99th percentile lies below 4%, the run stops
with NOT PASSED (too seldom). This is a futility rule, not a proof: the second half uses the same models with other seeds, so
a share that far below 5% is not expected to reach it. Benefits and costs are not looked at before the end.

## Reported, not judged

- The Unshared world: the same cells, B, C and how often.
- Births of all predators together in the 300 steps, with the gift minus without: if a gift only moves births, this stays near
  0 while B is above 0.
- Food left at death in the episodes without gifts: meat left when a predator dies for lack of fruit and the reverse, and all
  food left at death as a share of the food predators took in.
- B and C by sex of giver and receiver; the share of pairs in the same band and between parent and child; how often with a
  reach of 5 cells; the share of receivers alive at the end of the 300 steps with and without the gift; how often a predator
  of each cell has a giver within reach.
- Added by Amendment 1: how often two predators could swap meat for fruit.

## What it cannot show

- A benefit of 3 times a real cost is not cooperation: nothing here tests whether givers do better than non-givers, and no
  trait evolves (check 6).
- Four cells are tried and any of them may pass. The resamples show whether a passing cell is stable against the recorded
  episodes; they do not make the chance of a false pass among four cells 5%.
- The predators were trained with sharing by rule; the gift comes on top of it. One gift size, one reach, two need levels and
  one keep level are tested; other rules may do better or worse.
- 300 steps is about one female life and less than one male life; later births are not counted, for giver and receiver alike.
- Two trained models of one configuration, 100 to 300 training iterations each. The comparison shows what a gift changes in
  that world, not why.
- The giver's cost includes whatever his gift brings back to him (for example a mate that lives on).

## Run

```text
.conda/bin/python -m predpreygrass.non_evolutionary.discrete_space.complementary_gift_screen.screen --out predpreygrass/non_evolutionary/discrete_space/complementary_gift_screen/data/screen --workers 10
```

Expected about 3 hours on 10 cores; run through `systemd-run` with `RuntimeMaxSec=28800`: killed at 8 hours, then no verdict.

## Amendment 1, before the run (2026-12-13)

Asked by the user through the main session: is trading possible in the two-food world? One count is added under "Reported, not
judged". Nothing else changes: the cells, bars, verdict rules, readings, seeds and the halfway rule are as registered above, and
this count has no bar and cannot change the verdict or a reading.

**When.** Before any registered episode was played. Since the registration the following was run: the tests (a toy world with
predators that move at random, made-up episodes, and one trained model for the check that a restored state continues exactly),
and one episode per world at index 10,000, outside the registered episodes, for timing only (76 s with sharing, 9 s without);
its results were not opened. No stores, births or gifts of the trained predators have been looked at.

**The count.** Two predators could swap when one holds at least 5 meat and less than 3 fruit, the other holds at least 5 fruit
and less than 3 meat, and they are at most 3 cells apart; both alive with both stores above zero. These are the levels of the
gift: enough to give 2 and keep 3 of one food, and short (below 3) of the other. Counted in the episodes without gifts, in the
same steps as "how often" (150 to 899), in both worlds.

**Reported.** The share of predator-steps in which a predator is part of at least one such pair, on either side: in total, and
by the sex of the two (male with meat and male with fruit; male with meat and female with fruit; female with meat and male with
fruit; these two mixed kinds together; two females). Pooled and for each model, as plain shares without an interval. A predator
that is part of pairs of two kinds counts once in each kind and once in the total, so the kinds can add up to more than the
total.

**What it does not show.** No swap is simulated and no cell is added: the count says how often a swap would be possible by
these levels, not whether it would pay either side, nor whether a predator would agree to it. No prediction is made: the
stores of these predators have not been looked at.
