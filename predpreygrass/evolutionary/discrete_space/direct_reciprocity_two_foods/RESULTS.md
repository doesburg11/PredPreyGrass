# Direct reciprocity with two necessary foods: results (2026-12-14)

**Verdict: NOT PASSED, at stage 1 (does the world last without giving?). Giving was never tested.** In none of the 12 settings did all 40 runs stay at 50
predators or more. No population died out. All 229 runs (of 480) that fell below 50 had newborns on a random cell; with newborns next to their parent none did.
The result says nothing about direct reciprocity, about what a gift is worth, or about specialization: stages 2 and 3 did not run.

Registered in [PREREG.md](PREREG.md), commit 425236e6, which also holds the code that ran. 480 runs of 20,000 steps, 2026-12-14, 00:47 to 00:48 (one minute on 28 workers). Output:
[data/screen/stage1.jsonl](data/screen/stage1.jsonl) and [verdict1.json](data/screen/verdict1.json).

## Stage 1 against its three bars

Nobody gives. Judged from step 4,000. A setting needs all three, in both placements.

| Bar | Result |
| --- | --- |
| Never fewer than 50 predators, in all 40 runs | **Missed in all 12 settings.** Newborns next to the parent: 0 of 240 runs below 50 (lowest 54). On a random cell: 229 of 240 (lowest 10) |
| Mean of at least 150 predators per placement | Met in all 12 settings (179 to 351) |
| The rarer cause of death is at least 20% of deaths | Met in 8 of 12 settings |

Per setting (both columns of minima: lowest of 20 runs, with the median of the 20 in brackets):

| Prey notice | Prey arriving | Fruit plants | Mean, near / random | Lowest, near | Lowest, random | Runs below 50, random | Rarer cause of death |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.9 | 1 | 800 | 188 / 179 | 65 (80) | 25 (30) | 20 of 20 | 43% |
| 0.9 | 1 | 1,200 | 205 / 201 | 85 (99) | 36 (44) | 16 of 20 | 16% |
| 0.9 | 2 | 800 | 235 / 222 | 54 (92) | 16 (23) | 20 of 20 | 29% |
| 0.9 | 2 | 1,200 | 271 / 266 | 73 (84) | 29 (39) | 20 of 20 | 37% |
| 0.9 | 4 | 800 | 259 / 249 | 62 (112) | 10 (15) | 20 of 20 | 6% |
| 0.9 | 4 | 1,200 | 344 / 336 | 80 (100) | 30 (36) | 17 of 20 | 35% |
| 0.95 | 1 | 800 | 213 / 198 | 89 (111) | 31 (39) | 20 of 20 | 45% |
| 0.95 | 1 | 1,200 | 226 / 222 | 83 (100) | 35 (43) | 20 of 20 | 22% |
| 0.95 | 2 | 800 | 248 / 236 | 94 (123) | 25 (31) | 20 of 20 | 18% |
| 0.95 | 2 | 1,200 | 287 / 280 | 76 (93) | 28 (42) | 20 of 20 | 42% |
| 0.95 | 4 | 800 | 260 / 251 | 91 (154) | 22 (25) | 20 of 20 | 4% |
| 0.95 | 4 | 1,200 | 351 / 343 | 79 (102) | 33 (43) | 16 of 20 | 32% |

## Prediction and outcome

| Step | Predicted | Outcome |
| --- | --- | --- |
| Stage 1 | ~85% | **Missed** |
| Stage 2, if 1 passes | ~35% | not run |
| Stage 3, if 2 passes | ~15% | not run |
| All three | ~5% | not passed |

Probably too optimistic: the trial runs before registration were one seed per setting, and lasting was judged from averages, not from the lowest point.

## Looks outside the registration

- **After the verdict: when do the dips come?** ([analysis/dips.py](analysis/dips.py), output [dips.txt](analysis/dips.txt), 3 settings, 10 new seeds each, 40,000 steps, no giving.) With newborns on a random cell the dips keep coming back: from about step 20,000
  on, 8 to 10 of 10 runs fell below 50 in every stretch of 4,000 steps, with typical lows of 40 to 50. They did not get deeper by step 40,000. This is consistent with lasting swings in numbers
  rather than leftovers of the start. With newborns next to the parent the typical low was about 90 to 125. No population died out. The bar of 50 was chosen by hand; the swings would not have met it later either. Why random placement
  swings more was not tested; one possible explanation is that scattered newborns make all areas rise and fall together.
- **After registration, before the run: how often is help asked for?** (3 seeds, where all give; only counts of requests, not what a gift is worth.) With the registered limits (ask below 3, give from 5) 1.0 to
  1.8 requests per life, 25 to 49% returned; with ask below 6 and give from 8, 0.7 to 0.9 and 18 to 28%. The registered run was not changed.

## Second opinion

Codex checked this text against the registration and the stored output. Corrected because of it: the cause-of-death bar was met in 8 settings (the draft said 9), and two wordings that claimed too much.

## Decision

Hard stop, as registered: a failed stage ends the screen, and no other setting is tried under this registration. Anything further needs the user and a new pre-registration.
