# Rescue gifts: results

## 1. The registered screen (2026-12-13): NOT PASSED

**Why this round:** in every giving line where the ecology set the benefit, a gift was worth about 0.9 to 1.7 times its cost. This
screen asked whether food for a predator close to starving is worth at least 4 times a real cost, often enough to matter
([PREREG.md](PREREG.md), registered in 84d11abb, run from that code). Run command: see PREREG.md. Raw output:
`data/screen/verdict.json` and `data/screen/rows.json`.

| World | Food factor | Rules meeting all three bars on both grids | Verdict |
| --- | --- | --- | --- |
| A: births as today | 1 | 0 of 222 (no waiting time in A) | not passed |
| B: at most one birth per 1,120 steps | 1.056 | 0 of 1,536 | not passed |
| B2: at most one birth per 2,240 steps | 1.157 | 587 of 1,536 | not passed: the registered candidate held in 63 of 100 resamples (95 needed) |

Bars: benefit at least 4 times the cost, cost at least 0.01 births, effect at least 2% of births per newborn (gross: without
the givers' loss). Numbers below are on the fine grid.

- **World A.** No rule with a real cost and enough effect was worth even 1.5 times its cost; the highest ratio was 1.02. With ten
  others within reach: also none at 4.
- **World B.** Gifts worth 4 times their cost exist, but too seldom: the best (give 2 to a predator below 5, keep at least 21,
  half the wait still to run) has an effect of 0.44%. Among rules with enough effect the highest ratio is 2.63. In the generous
  variant (ten others within reach, no correction for shared hunger) the effect is 2.2%, just above the bar, so here too few others
  within reach may be part of the reason.
- **World B2.** The candidate is, as registered, the rule with the largest effect: give 4 to a predator below 5, keep at least
  16, any wait. Benefit 0.446 births, cost 0.111, ratio 4.03, effect 34%. Its ratio lies at the bar, and it met the bars in
  only 63 of 100 resamples.
- **Shared hunger:** the registered check showed no drop in others' surplus: when a predator fell below energy 1, others alive had
  energy of at least 8 as often as at all times (ratio 1.01 over 4,100 events, 11.4 others alive on average). So the
  correction factor was 1. Other energy levels were not checked.

**What the fail in B2 does and does not say.** The registered candidate is the rule with the largest effect, and here that rule
lies at the ratio bar. Only that rule was tested for stability. Many other rules clear the ratio bar by more: 441 of
the 587 have a ratio of at least 5 (largest effect 23%), 340 at least 6 (19%), 90 at least 10 (7%). Their stability was not part
of the registered test. The verdict stays NOT PASSED. It is not evidence that such gifts are absent when births are far apart.

**Reported, not judged** (energy grid 0.05)

| Variant | A | B | B2 |
| --- | --- | --- | --- |
| Without the food correction: largest effect at ratio 4 or more | (no correction in A) | 0.12% | 6.5% |
| Horizon of 8,000 steps: the same | none | 0.25% | 15% |

**Prediction and outcome**

| | Predicted | Outcome |
| --- | --- | --- |
| PASSED | ~15% (A ~2%, B ~8%, B2 ~14%) | not passed |
| Likeliest reason for a fail | valuable gifts too seldom | right for B; in A gifts were hardly worth more than they cost; in B2 the chosen rule was not stable |

**Limits.** The model looks at one predator at a time: a saved predator takes no food from others, gifts do not change how often
predators starve or hold surplus, and a giver always notices. The wait between births is set by hand, and 2,240 steps is twice the
wait assumed in B. A benefit of 4 times the cost is not by itself cooperation: nothing here tests whether givers do better
than defectors.

**Decision (as registered):** no more screens of food gifts in this world without a new reason, and no change of bars or grids.

## 2. Stability of the other rules in B2 (2026-12-13, not registered, run after the verdict)

**Why this round:** section 1 tested the stability of one rule, which lies at the ratio bar. [explore.py](explore.py) repeats the same 100 resamples
(same seeds, energy grid 0.05, food correction held fixed) and counts for every rule how often it meets the three bars. Raw
output: `data/screen/explore_stability.json`. It does not change the verdict.

**492 of 1,536 rules met the bars in at least 95 of 100 resamples.** Medians over the resamples, with the 2.5 to 97.5% range of
the ratio; all four rules ask no waiting time of the giver (wait 0):

| Rule | Held | Benefit / cost | Cost (births) | Effect |
| --- | --- | --- | --- | --- |
| Registered candidate: give 4 below 5, keep 16 | 63 of 100 | 4.02 (3.91 to 4.25) | 0.111 | 34% |
| Largest effect among the 492: give 4 below 5, keep 17 | 100 of 100 | 4.59 (4.48 to 4.83) | 0.098 | 28% |
| Give 4 below 4, keep 17 | 100 of 100 | 5.00 (4.88 to 5.24) | 0.098 | 24% |
| Highest ratio among the 492: give 2 below 2, keep 22 | 100 of 100 | 18.8 (18.2 to 19.3) | 0.017 | 2.2% |

**Reading.** The instability in section 1 belongs to the rule at the bar; a rule that asks the giver to keep one more unit of
energy was stable. So in this model, with at most one birth per 2,240 steps, gifts worth more than 4 times their cost are
common enough, and 492 rules met the bars across resamples of the recorded episodes. The resampling does not cover errors in the model itself, and
the limits of section 1 all still hold.

**What it is good for.** It may count as the "new reason" the registration asks for, which the user decides. It was found by
looking at many rules after the verdict, so a follow-up needs its own registration and a test that does not share this model's
assumptions: a simulation in which a saved predator competes for food and givers live among non-givers.
