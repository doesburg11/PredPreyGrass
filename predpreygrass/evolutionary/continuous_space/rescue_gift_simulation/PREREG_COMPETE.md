# Givers against non-givers: pre-registration of the second check

**Status: registered 2026-12-13; nothing run except unit tests and a timing run whose outcomes were not printed.** The first check ended in a hard stop; the user
approved this second one on 2026-12-13 ("Do both"), after being told the chance was about 12%.

## Goal, how, chance, where

- **Goal (CLAUDE.md section 1):** level 2 (once giving is common, rare non-givers are selected out) and level 1 (giving starting rare spreads and persists while
  non-givers keep arising), both with a dilemma and a control in which non-givers take over.
- **Why:** the first check failed because gifts hardly let the same food feed more predators. But where everybody gave, a gift was worth over 4 times its cost, so givers who help only
  other givers might outcompete non-givers. That was not tested.
- **What it cannot give:** a large gain for the population. With all giving there are about 1% more predators ([RESULTS.md](RESULTS.md) section 1). If it passes, it is cooperation that
  lasts, with a small benefit to all.
- **Chance:** level 2 ~20%, level 1 ~5%. From the first check: a predator is asked about 0.3 times per birth, and a gift costs 0.09 births, so a non-giver saves about 3% of
  its births. It loses the help it would get, but only after it has been seen to refuse, and few are ever asked. With family standing its
  children lose help too, so that variant has the better chance. If level 2 passes, ~10% for level 2 in full PredPreyGrass.
- **Where:** `PredPreyGrass/predpreygrass/evolutionary/continuous_space/rescue_gift_simulation` (`compete.py`), on the same world (`world.py`, unchanged).

## Rules

World, food, births and wait as in [PREREG.md](PREREG.md). One gift rule: give 4 when another falls below 5, if the giver has at least 17; chosen because it
led to the most gifts in the first check. The nearest predator in view with enough is asked; if it refuses, nobody else is.

**Types, inherited:**

- **giver:** helps predators in good standing;
- **non-giver:** never helps;
- **always-giver:** helps everybody;
- **half-giver:** as a giver, but only half of the times.

An intended gift fails with chance 0.05.

**Standing:** after being asked by somebody seen in good standing, a predator is in good standing if it gave and in bad standing if not (also when the gift failed). What it does to
somebody in bad standing changes nothing. Everybody sees standing without error, but not type. Two variants:

- **personal:** a newborn starts in good standing;
- **family:** a newborn starts with its parent's standing.

**Control (mechanism off):** the standing a giver sees is that of a random other predator. Types, costs, errors and who is near stay the same; only the link to this receiver is gone.

## Runs (per variant)

1. **Single invaders:** 100 populations × 100 invasions. One random predator of a settled population becomes the invader; followed until its family is gone or everybody (at most
   5,000,000 steps). Invaders among givers: non-giver, half-giver, always-giver, and a neutral one (a giver with a mark). The first two and the neutral one also in the control. Among
   non-givers: a giver and a neutral one.
2. **With mutation:** 40 runs of 10,000,000 steps (about 130,000 births); each newborn has another type with chance 0.01, each of the other three equally likely. Starting
   with all givers (true and shuffled standing) and with all non-givers (true). Judged: the share of non-givers plus half-givers over the second half. Mutation alone would give
   0.5. A population that dies out counts as 1.

## Criteria

Intervals at 1 − 0.05/2 (two variants), populations resampled. Undecided invasions count in the way least favourable to the
conclusion; an arm with more than 1% of them is INVALID.

**Level 2, all six** (giving as such is kept, whether by givers or always-givers; not that the conditional giver itself is an ESS):

1. a non-giver among givers takes over less often than the neutral one (interval of the difference below 0);
2. so does a half-giver;
3. control: with shuffled standing a non-giver takes over more often than the neutral one (interval above 0). This is also the check that refusing pays, so that there is a dilemma;
4. with mutation, giving lasts in at least 32 of 40 runs: in at least 9 of the 10 judged stretches (of 500,000 steps each), and in the last one, non-givers plus half-givers hold a
   share of at most 0.25;
5. control: with shuffled standing they hold at least 0.50 on average in at least 32 of 40 runs;
6. with all givers there are more predators than with all non-givers (interval of the gain above 0; 100 populations each, 500,000 steps): the first half of the core test. The first check
   found about 1% without errors; a gain that small is enough here and will be called small.

**Level 1:** level 2, and all three:

7. a giver among non-givers takes over more often than the neutral one;
8. and more often than a non-giver among givers;
9. with mutation, starting without givers, giving lasts as in 4 in at least 32 of 40 runs.

**PASSED** if either variant meets level 2 (level 1 judged likewise); **INVALID** if no variant does and one has an invalid arm but no failed criterion; otherwise **NOT PASSED**.

**What each outcome decides.** PASSED: I propose a next step towards full PredPreyGrass, which needs the user. Otherwise: rescue gifts are closed, no retuning.

## Reported, not judged

The share of each type, and the always-giver's chance (it may replace givers and so bring non-givers back by drift; the runs with mutation include that), gifts asked, made and refused, mean shares.

## What it cannot show

Standing is seen by all without error, also from afar; family standing is an assumption. No cheating on standing itself, no choice of how strict to be beyond the four types. Food does not depend on what
predators do. The birth wait is set by hand. Receivers are often young and near their parent, so relatives may share the fate of a gift; the control has that too.

## Run

One batch, no interim look, about 40 minutes on 28 cores, through `systemd-run` with `RuntimeMaxSec=21600` (killed after 6 hours, then no verdict). **Hard stop** afterwards.

```
D=predpreygrass/evolutionary/continuous_space/rescue_gift_simulation
.conda/bin/python -m predpreygrass.evolutionary.continuous_space.rescue_gift_simulation.compete --out $D/data/compete
```
