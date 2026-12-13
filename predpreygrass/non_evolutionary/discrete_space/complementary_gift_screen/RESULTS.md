# Gifts in the two-food world: results

**Verdict (2026-12-14): NOT PASSED.** No cell cleared the registered bars. A gift of 2 units of food was followed by more
births of the receiver in every cell (0.29 to 0.95 births in 300 steps). For meat no cost to the giver was shown: where the
receiver was short of meat the givers had more births after giving, not fewer. For fruit a cost was measured and the benefit
was about 6 to 7 times as large, but spare fruit next to a predator running out of fruit was too seldom (1.8% of
predator-steps, 5% needed), and for a predator short of fruit the bars held in 92 of 100 resamples (95 needed) and one of the
two models showed no cost. The registered decision applies: no further gift screens in this world without a new reason. Hard
stop; anything further needs the user.

Registered in [PREREG.md](PREREG.md) (with Amendment 1, made before the run).

## 1. The run

| | |
| --- | --- |
| Registration | commit `97faa5d2` (2026-12-13) |
| Code, tests and Amendment 1 | commit `fe690690` (2026-12-13), pushed before the run; the run used this code (the file hashes in `manifest.json` match it) |
| Command | `.conda/bin/python -m predpreygrass.non_evolutionary.discrete_space.complementary_gift_screen.screen --out predpreygrass/non_evolutionary/discrete_space/complementary_gift_screen/data/screen --workers 10` |
| How | `systemd-run --user --unit=complementary-gift-screen -p RuntimeMaxSec=28800`, one thread per worker |
| Time | 2026-12-13 22:16:47 to 2026-12-14 00:46:40 (2 h 30 min; about 3 h expected) |
| Raw output | [`data/screen/`](data/screen/): `episodes.jsonl.gz` (one line per episode, every drawn gift), `verdict.json`, `halfway.json`, `manifest.json`, `by_sex_unregistered.json` (section 5) |

Episodes played: 400 of 400 for each of the two Shared models and 100 of 100 Unshared, each with all its gifts; 900 lines on
file, none twice. Recomputing the verdict from the file gives `verdict.json` exactly. Of the 800 Shared episodes 78 ended
before step 1,000 (an episode ends when prey or one predator sex has died out); mean length 982 steps, 67 births per episode.

## 2. Verdict against each registered criterion (Shared world, two models pooled)

B: the receiver's births in the 300 steps after the gift, with the gift minus without. C: the giver's births, without minus
with. Intervals: 5th to 95th percentile of 1,000 resamples of episodes.

| Cell | Pairs | B | interval | C | interval | B − 3C, interval | How often | interval |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| meat, running out | 5,529 | 0.948 | 0.898 to 0.999 | 0.005 | −0.039 to 0.050 | 0.777 to 1.074 | 6.08% | 6.01 to 6.15% |
| meat, short | 9,372 | 0.732 | 0.697 to 0.769 | −0.078 | −0.104 to −0.049 | 0.862 to 1.061 | 20.76% | 20.64 to 20.89% |
| fruit, running out | 1,922 | 0.516 | 0.455 to 0.575 | 0.086 | 0.026 to 0.145 | 0.063 to 0.452 | 1.78% | 1.75 to 1.82% |
| fruit, short | 7,651 | 0.285 | 0.253 to 0.316 | 0.040 | 0.009 to 0.073 | 0.062 to 0.264 | 12.23% | 12.07 to 12.41% |

| Cell | Ratio: B ≥ 3C, B > 0 | Cost: C ≥ 0.01 | How often ≥ 5% | (a) three bars | (b) each model alone | (c) resamples meeting the bars (95 needed) | (d) ≥ 1,000 pairs | Passes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| meat, running out | yes | **no** | yes | no | no | 44 of 100 | yes | no |
| meat, short | yes | **no** (below 0) | yes | no | no | 0 of 100 | yes | no |
| fruit, running out | yes | yes | **no** | no | no | 0 of 100 | yes | no |
| fruit, short | yes | yes | yes | yes | **no** | **92 of 100** | yes | no |

Each model alone:

| Cell | Model | Pairs | B | C | How often | Meets (b) |
| --- | --- | --- | --- | --- | --- | --- |
| meat, running out | seed 42 | 2,737 | 0.910 | 0.061 | 6.03% | yes |
| | seed 43 | 2,792 | 0.984 | −0.047 | 6.13% | no (no cost) |
| meat, short | seed 42 | 4,677 | 0.737 | −0.071 | 20.80% | no (no cost) |
| | seed 43 | 4,695 | 0.728 | −0.084 | 20.72% | no (no cost) |
| fruit, running out | seed 42 | 907 | 0.553 | 0.080 | 1.70% | no (too seldom) |
| | seed 43 | 1,015 | 0.483 | 0.092 | 1.86% | no (too seldom) |
| fruit, short | seed 42 | 3,762 | 0.304 | 0.090 | 11.81% | yes |
| | seed 43 | 3,889 | 0.266 | −0.006 | 12.64% | no (no cost) |

**Outcome by the registered rules: NOT PASSED.** No cell passes; all episodes were played and no cell met (a) to (c) while
missing (d), so the outcome is not INCONCLUSIVE.

## 3. The registered reading of each cell

| Cell | Reading | In plain words |
| --- | --- | --- |
| meat, running out | no cost shown | The receiver had almost one birth more. The giver's births did not differ measurably (interval of C from −0.039 to 0.050, which includes both 0 and the bar of 0.01) |
| meat, short | no cost shown | The receiver had 0.73 births more and the giver 0.08 **more**, not fewer (interval of C below 0) |
| fruit, running out | too seldom | B was 6 times C, but a predator could give in 1.78% of its steps |
| fruit, short | could not tell | B was 7 times C and the pooled bars were met, but in 92 of 100 resamples (95 needed), and the model of seed 43 showed no cost |

The registration said beforehand: "no cost shown" together with a benefit above 0 points to the easy case (mutual benefit, no
dilemma), or to a cost too small for this measurement. For meat to a predator that is short, the givers had more births with the gift than without, which is
consistent with the first. For meat to a predator running out, the measurement cannot tell the two apart.

## 4. Reported, not judged

**Births of all predators together** (with the gift minus without, per gift): meat, running out +0.249 (0.001 to 0.492); meat,
short +0.435 (0.236 to 0.617); fruit, running out −0.083 (−0.422 to 0.273); fruit, short +0.028 (−0.184 to 0.240). For meat the
total rose by less than the receiver's own gain (0.25 against 0.95, 0.44 against 0.73); for fruit no change in the total was
shown. This is consistent with part of the receiver's extra births taking the place of births of others; the screen does not
show which.

**Who gave to whom, and what followed** (the drawn pairs):

| Cell | Same band | Parent and child | Receiver alive at the end: with gift | without | Giver alive: with gift | without | Giver's store | Receiver's store | How often, reach 5 | Receivers with a giver in reach |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| meat, running out | 22.0% | 4.8% | 35.0% | 10.3% | 79.0% | 79.3% | 13.1 | 0.58 | 13.5% | 67.4% |
| meat, short | 33.6% | 10.9% | 50.7% | 37.3% | 77.1% | 77.6% | 12.6 | 2.04 | 36.3% | 69.5% |
| fruit, running out | 30.4% | 7.9% | 26.1% | 7.9% | 63.7% | 66.6% | 18.0 | 0.62 | 4.1% | 85.7% |
| fruit, short | 39.1% | 14.3% | 42.2% | 33.7% | 64.1% | 65.2% | 18.6 | 2.23 | 24.9% | 86.3% |

"Alive at the end" is at the end of the 300 steps or of the episode. Plain (unweighted) means of B and C: 0.963 and 0.008;
0.764 and −0.090; 0.519 and 0.085; 0.257 and 0.041.

**By sex of giver and receiver** (point values registered; the intervals are the unregistered check of section 5):

| Cell | Giver to receiver | Pairs | B | interval | C | interval | B − 3C, interval |
| --- | --- | --- | --- | --- | --- | --- | --- |
| meat, running out | male to male | 887 | 0.335 | 0.269 to 0.402 | 0.177 | 0.090 to 0.266 | −0.462 to 0.069 |
| | male to female | 4,086 | 1.097 | 1.031 to 1.166 | −0.069 | −0.117 to −0.020 | 1.139 to 1.477 |
| | female to male | 113 | 0.294 | 0.108 to 0.486 | 0.073 | −0.228 to 0.382 | −0.890 to 1.036 |
| | female to female | 443 | 0.942 | 0.792 to 1.097 | 0.335 | 0.176 to 0.498 | −0.561 to 0.446 |
| meat, short | male to male | 2,750 | 0.143 | 0.102 to 0.181 | 0.032 | −0.015 to 0.082 | −0.114 to 0.199 |
| | male to female | 5,543 | 1.038 | 0.986 to 1.091 | −0.199 | −0.235 to −0.158 | 1.493 to 1.760 |
| | female to male | 325 | 0.220 | 0.112 to 0.337 | 0.072 | −0.082 to 0.228 | −0.484 to 0.480 |
| | female to female | 754 | 0.865 | 0.741 to 0.981 | 0.314 | 0.219 to 0.415 | −0.430 to 0.237 |
| fruit, running out | male to male | 275 | 0.181 | 0.078 to 0.284 | 0.002 | −0.147 to 0.148 | −0.244 to 0.613 |
| | male to female | 1,134 | 0.560 | 0.483 to 0.637 | 0.018 | −0.054 to 0.085 | 0.280 to 0.724 |
| | female to male | 89 | 0.188 | −0.027 to 0.395 | 0.195 | −0.102 to 0.500 | −1.359 to 0.558 |
| | female to female | 424 | 0.672 | 0.537 to 0.809 | 0.306 | 0.162 to 0.447 | −0.678 to 0.170 |
| fruit, short | male to male | 1,536 | 0.164 | 0.111 to 0.219 | −0.022 | −0.091 to 0.053 | 0.014 to 0.445 |
| | male to female | 3,755 | 0.357 | 0.308 to 0.402 | −0.041 | −0.082 to 0.002 | 0.346 to 0.617 |
| | female to male | 731 | 0.152 | 0.067 to 0.240 | 0.098 | −0.017 to 0.211 | −0.495 to 0.217 |
| | female to female | 1,629 | 0.297 | 0.227 to 0.369 | 0.256 | 0.173 to 0.339 | −0.718 to −0.219 |

**The Unshared world** (no sharing by rule; 100 episodes, all ended before step 1,000 because the females died out, mean length
402 steps; reported only):

| Cell | Pairs | B | interval | C | interval | How often | Births of all |
| --- | --- | --- | --- | --- | --- | --- | --- |
| meat, running out | 489 | 0.567 | 0.375 to 0.771 | 0.038 | −0.108 to 0.172 | 6.93% | +0.227 |
| meat, short | 472 | 0.774 | 0.560 to 0.995 | −0.120 | −0.306 to 0.077 | 11.67% | +0.354 |
| fruit, running out | 35 | 0.219 | 0.000 to 0.488 | 0.465 | −0.131 to 1.029 | 0.43% | −1.377 |
| fruit, short | 217 | 0.207 | −0.148 to 0.530 | 0.057 | −0.143 to 0.262 | 3.28% | −1.878 |

The same direction as with sharing for meat (a benefit, no cost shown), on far fewer pairs. Spare fruit next to need was rarer
than with sharing.

**Food left at death** (episodes without gifts):

| World | Cause of death | Deaths | Meat left, each | Fruit left, each | Share of all food taken in |
| --- | --- | --- | --- | --- | --- |
| Shared | no fruit | 16,129 | 4.99 | 0 | 1.1% |
| | no meat | 18,249 | 0 | 15.14 | 3.9% |
| | killed while hunting | 16,933 | 8.77 | 19.50 | 6.7% |
| | all | 51,311 | | | 11.7% |
| Unshared | no fruit | 475 | 3.11 | 0 | 0.5% |
| | no meat | 1,930 | 0 | 29.56 | 17.8% |
| | killed while hunting | 547 | 5.95 | 21.03 | 4.6% |
| | all | 2,952 | | | 22.9% |

A predator that died for lack of meat held 15 units of fruit on average; one that died for lack of fruit held 5 of meat.

**How often two predators could swap meat for fruit** (Amendment 1; no bar, no swap simulated). Share of predator-steps
(steps 150 to 899) in which a predator is part of at least one pair, within 3 cells, of one holding at least 5 meat and less
than 3 fruit and one holding at least 5 fruit and less than 3 meat:

| World | Model | In total | Male has meat, male has fruit | Male has meat, female has fruit | Female has meat, male has fruit | The two mixed kinds together | Two females |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Shared | pooled | 2.03% | 0.13% | 0.34% | 0.48% | 0.81% | 1.19% |
| | seed 42 | 1.79% | 0.11% | 0.25% | 0.48% | 0.73% | 1.04% |
| | seed 43 | 2.26% | 0.15% | 0.42% | 0.48% | 0.89% | 1.33% |
| Unshared | seed 42 | 0.26% | 0.02% | 0.05% | 0.06% | 0.12% | 0.14% |

By these levels a swap was possible in about 2% of predator-steps with sharing, and most often between two females. Whether a
swap would pay either side was not measured.

## 5. Unregistered check, made after the verdict

The split by sex was registered with point values only. After seeing that the cost differed in sign between the rows, intervals
were added with the same resampling of episodes (`by_sex_check.py`, `default_rng(3)`, output in
`data/screen/by_sex_unregistered.json`). It is one look at sixteen rows without a correction for that number, and it cannot
change the verdict. What it shows, in the table of section 4:

- **Male to female**, which is 59% of all drawn pairs: the giving male had more births after a gift of meat (C −0.069 and
  −0.199, both intervals below 0) and no cost was shown for fruit.
- **Female to female:** a cost of 0.26 to 0.34 births in all four cells (intervals above 0), with B at 1.2 to 2.8 times C. The
  interval of B − 3C includes 0 in three cells and lies below 0 for fruit, short.
- **Male to male:** a small benefit (0.14 to 0.34); a cost shown only for meat, running out (0.177).

So in this look, where giving cost the giver, the benefit was not shown to reach 3 times the cost, and where the benefit was
large against the cost, no cost was shown or the giver had more births with the gift. One plausible explanation for the male
givers' extra births is that a
female's extra births need a father within 3 cells, and the giver is within 3 cells; the registration named this as a limit
("the giver's cost includes whatever his gift brings back to him"). It was not tested: the rows on file count births, not who
the other parent was.

## 6. Prediction against outcome

| | Predicted (registered) | Outcome |
| --- | --- | --- |
| PASSED | ~20% (the proposal said ~35%) | NOT PASSED |
| meat, running out passes | ~10% | no: no cost shown |
| meat, short passes | ~7% | no: no cost shown (givers had more births with the gift) |
| fruit, running out passes | ~3% | no: too seldom |
| fruit, short passes | ~3% | no: closest of the four (92 of 100 resamples, one model without a cost) |
| If PASSED, level 2 (once cooperation is common, rare defectors are selected out) in a simulation | ~10% | not reached |

Of the three likeliest ways to fail that were written down: "a cost too small to tell from zero" is what the meat cells showed;
"spare next to need too seldom" held only for fruit, running out (the other three cells had 6%, 21% and 12%); "a gift to a
predator that is only short worth about its cost" was not seen. The order of the cells was wrong: fruit, given the lowest
chance, came closest, and the cell given the highest chance failed on a bar (cost) for which the estimate had no number.

## 7. What was looked at before the end, and deviations from the registration

**Looked at during the run:** the progress lines (episodes done, seconds) and the halfway check, which shows only how often a
predator could give (first 200 episodes of each model: 6.08%, 20.62%, 1.76% and 12.21%; 99th percentiles 6.23%, 20.90%, 1.83%
and 12.53%; no stop). Benefits and costs were not looked at before the run had ended; the episode file was not opened, only its
number of lines and size.

**Deviations:**

1. **Amendment 1, before the run:** the swap count of section 4 was added at the user's request (asked through the main
   session). No bar, verdict rules unchanged.
2. **Additions to the program after the code review, before the run**, not described in the registration. None touches the
   registered arithmetic: an episode on file twice counts once; the output folder records the code, settings and trained
   models it was made with, and a run is only continued with the same; no new episode is started after one fails; a cell
   without measurements reads "could not tell"; the stores of a predator killed while hunting are kept exactly (food left at
   death).
3. **The unregistered check of section 5**, after the verdict.

Cells, levels, bars, seeds, the number of episodes and the halfway rule are as registered. No setting was changed after
results were seen.

## 8. Second opinion (Codex)

- **Registration** (gpt-6.1-sol, medium): 10 findings (among them: the halfway rule called a proof, counters not restored with
  a saved state, an undefined early end, weighting of capped pairs, the order of the verdict rules); all taken over. Re-review:
  all resolved, no new material defect.
- **Code**: 5 findings (an episode written twice on a restart could have counted twice and made a false pass on the number of
  pairs; nothing recorded what a continued run was made with; a failed worker did not stop the queue; missing measurements
  were read as "no cost shown"; food left by a predator killed while hunting was undercounted). All taken over. Re-review:
  three resolved, two in part; after a further fix a narrow last check found both resolved and no new material defect. Codex
  found no defect in the gift itself, the saved states, the birth windows, the weights or the bars.
- **Amendment 1**: the code counts what the amendment says, it cannot change the verdict, a reading, the halfway rule or a
  random draw, and the wording does not overstate.
- **This write-up** (wording check, gpt-reserve, medium): no numbers differed from the files, and the verdict and readings
  follow the registered rules. Two wording points in the README were taken over ("the giver gained" stated a cause too
  plainly; the summary of the bars was not the registered rule).

## 9. What this means for the goal, and its limits

- The goal needs a gift that costs the giver and is worth clearly more to the receiver, often enough (the dilemma). This
  screen did not find such a gift in this world: for meat no cost was shown, which is consistent with mutual benefit or with a cost
  too small to measure; for fruit a cost was measured, but a gift to a predator running out of fruit was possible too seldom,
  and for a predator short of fruit the two models did not agree on a cost.
- That the two foods cannot replace each other did show up in the stores: predators died for lack of one food while holding
  5 to 15 units of the other. It did not, by this measurement, turn into a costly gift that clears the bars.
- Limits as registered: one gift size, one reach, two levels of need, one level the giver keeps; 300 steps; two trained
  models of one configuration, trained with sharing by rule; no evolving trait and no test of givers against non-givers. A
  gift is one hand-over on top of the sharing rule; the comparison shows what followed a gift in that world, not why.
- Decision (registered): no further gift screens in this world without a new reason. Not proposed: a simulation with
  evolving giving. Anything further needs the user.
