# IR sharing in the PPG world: screen result (2026-12-02; screen only, not registered)

Agreed 2026-12-02 after the EvolvedCooperation IR ladder's hard stop (rung 18b theory screen): port the ladder's stack
to `eco_evolutionary_erl_coevolution` step 1 (ERL prey; hand-coded carnivores regulated by prey supply after a
20k-step immigration warm-up; 150 × 150) with b / c = 3 **assumed**. Carnivores carry heritable g and b (start
10% ALLC / 80% DISC / 10% ALLD, mutation 0.05 per gene per birth, σ 0.05); after each corpse bite the carnivore meets a
random carnivore within Chebyshev radius 2 and helps (cost c, benefit 3c) by its private standing view (q 0.8,
o 0.5, e 0.1, a 0.02, as the ladder); shuffled arm consults a third party's reputation. Code `world.py`, `screen.py`
(commit ceb583c5; 14 tests; Codex review, fixes applied; targeted re-review: one reporting gap not affecting
40,000-step runs, fixed after the run). Output `screen_output.txt`, raw `screen_runs.json`. 8 runs, 40,000 steps.

## Result: no reputation-dependent helping contrast

| c | arm | seed | end | late carnivores / prey | late mean g / mean b | late DISC / uncond / ALLD |
| --- | --- | --- | --- | --- | --- | --- |
| 0.5 | test | 0 | 40,000 | 125 / 682 | 0.93 / 0.03 | 1.00 / 0 / 0 |
| 0.5 | test | 1 | 40,000 | 129 / 666 | 0.97 / 0.61 | 0.38 / 0.62 / 0 |
| 0.5 | shuffled | 0 | 40,000 | 116 / 612 | 0.995 / 0.07 | 1.00 / 0 / 0 |
| 0.5 | shuffled | 1 | prey extinct at 739 | – | – | – |
| 1.0 | test | 0 | 40,000 | 118 / 652 | 0.99 / 0.04 | 1.00 / 0 / 0 |
| 1.0 | test | 1 | 40,000 | 109 / 630 | 0.97 / 0.51 | 0.48 / 0.52 / 0 |
| 1.0 | shuffled | 0 | 40,000 | 139 / 633 | 0.95 / 0.03 | 1.00 / 0 / 0 |
| 1.0 | shuffled | 1 | 40,000 | 101 / 662 | 0.99 / 0.91 | 0 / 1.00 / 0 |

Late = steps 30,001-40,000. About half of all bites led to an encounter, and 78-89% of encounters to a help, in both
arms. Late mean carnivores and prey are means over 500-step samples.

**Reading (hedged).** Helping stayed high (mean g 0.93-0.99) in every surviving run, with real or shuffled
reputations, and no defectors were left late in any run. So the screen shows no sign that reputations sustain
helping here; helping was maintained without them. Which classes survived (discriminators or unconditional helpers)
differed by seed but not by arm, consistent with drift in b while g stays high. Not tested: why defectors were lost
(candidates: the assumed threefold benefit among nearby carnivores that are often relatives, weak selection with about
120 carnivores, or the 10% start). Two seeds per cell; this screen cannot estimate rates.

## Outcome

**Stopped at the screen (hard stop agreed 2026-12-02).** With b / c = 3 assumed, the PPG port did not reproduce the
ladder's contrast (shuffled controls collapsing). No registered run. Next steps need a new decision by the user.

## Follow-up: why defectors disappear (drift check, 2026-12-02; screen, not registered)

Agreed with the user after the screen. `drift_check.py` (commits after bd589387): c = 1.0, test arm, seeds 0-3,
genes expressed vs **not expressed** (`ir_neutral`: every donor acts as a discriminator; genes inherited and mutated
as before), 40,000 steps. Output `drift_output.txt`, raw `drift_runs.json`.

| genes | seed | end | min carnivores before step 20,000 | last sample with defectors | late mean g |
| --- | --- | --- | --- | --- | --- |
| expressed | 0 | 40,000 | 0 | 21,000 | 0.987 |
| expressed | 1 | 40,000 | 2 | 19,500 | 0.975 |
| expressed | 2 | extinct 2,195 | 0 | 600 | – |
| expressed | 3 | extinct 39,501 | 3 | 20,000 | 0.968 |
| not expressed | 0 | 40,000 | 1 | 17,400 | 0.911 |
| not expressed | 1 | 40,000 | 0 | 19,500 | 0.965 |
| not expressed | 2 | extinct 826 | 2 | 826 | – |
| not expressed | 3 | 40,000 | 1 | 18,900 | 0.903 |

(A minimum of 0 means the carnivores died out during the warm-up and immigration refounded them.)

**Reading (hedged).** The defector class was lost about as early in the neutral condition as with genes
expressed: in every run that passed the warm-up, the last defectors were seen between steps 17,400 and 21,000, around
the end of immigration at step 20,000. During the warm-up the carnivores repeatedly fell to 0-3 individuals, so a type
that is 10% of the immigrants is easily lost and is only resupplied by immigration. This is consistent with defectors
disappearing by drift through population bottlenecks during the period around the end of immigration, not with selection against them; with
4 seeds per arm, weak selection either way cannot be excluded. Late mean g was also high without expression
(0.90-0.97, close to the founders' 0.9), so the screen's high helping does not by itself show selection for helping.
In this setting the screen therefore could not test indirect reciprocity: defectors were gone before reputations
could act on them.

## Follow-up: defector invasion test (2026-12-02; screen, not registered)

Agreed with the user after the drift check. `invasion_check.py` (commit 8414cfb6; readout fixed before the run):
c = 1.0; at step 20,000 (end of immigration) each living carnivore becomes a defector (g = b = 0) with probability
0.3 (7-80 carnivores per run); arms test, shuffled and neutral (genes not expressed, the drift reference); seeds 0-7;
40,000 steps. Output `invasion_output.txt`, raw `invasion_runs.json`.

| arm | runs past step 20,000 | alive at 40,000 | defectors gone (step of first sample without them) | defector share at 40,000 |
| --- | --- | --- | --- | --- |
| test | 6 | 5 | 6/6 (20,500-31,000; median about 24,000) | 0 in 5/5 |
| shuffled | 7/8 | 7 | 7/7 (20,500-29,000; median about 23,500) | 0 in 7/7 |
| neutral | 4/8 | 4 | 3/4 (29,000-33,000) | 0, 0, 0, 0.47 |

Several runs (2 test, 1 shuffled, 4 neutral) went extinct during the warm-up, before any invasion; the two
seeds shared by the test and neutral arms behave as in the drift check. One test run died at step 34,114, after
its defectors were gone.

**Reading (hedged).** Defectors introduced at about 30% were lost in every surviving run of the test and shuffled
arms, with earlier observed loss times than in the neutral arm (first sample without defectors at 20,500-31,000 in test,
20,500-29,000 in shuffled and 29,000-33,000 in the three neutral runs that lost them; one neutral run still had 47%
defectors at step 40,000). This is consistent with selection against defectors when help is expressed. But the loss was about as fast with
shuffled reputations as with real ones, so it does not depend on reputations: the prediction for indirect reciprocity
(defectors falling in test, rising in shuffled) was not supported. Not tested: why defectors lose without reputations.
A candidate is that helpers sit among related helpers (offspring are born next to the parent and the benefit goes to a
neighbour within 2 cells), which would be kin selection or spatial assortment rather than indirect reciprocity. 4-7
runs per arm reached the invasion point.

## Follow-up: kin check, recipient drawn from the whole grid (2026-12-02; screen, not registered)

Agreed with the user after the invasion test. `kin_check.py` (commit 5a2b62fc; readout fixed before the run):
`invasion_check.py` exactly, except `ir_global = True`: after a carcass bite, sharing still happens only if another
carnivore is within 2 cells (encounter frequency unchanged), but the recipient is drawn uniformly from all other living
carnivores on the grid. Observers: carnivores within 2 cells of the donor, plus the recipient. The flag was on for the
whole run, warm-up included. Output `kin_output.txt`, raw `kin_runs.json`.

| arm | alive at 40,000 | defector share at step 19,500 (before conversion) | defector share at 40,000 | first post-conversion sample at 100% defectors |
| --- | --- | --- | --- | --- |
| test | 7/8 | 0.60-0.89 in 6 runs alive then; 0 in 2 | 1.00 in 7/7 | 21,000-25,500 |
| shuffled | 7/8 | 0.71-0.89 in 6 runs; 0 in 1 (7 carnivores) | 1.00 in 7/7 | 20,500-24,500 |
| neutral | 4/8 | 0.04-0.57 | 1.00, 1.00, 1.00, 0 | 25,500-40,000 (3 runs) |

One test run went extinct at step 20,805, one shuffled and two neutral runs during the warm-up, one neutral run at
20,169 and one at 31,563.

**Reading (hedged).** With the recipient drawn from the whole grid, defectors were already the majority before the
conversion in most runs with help expressed, and reached 100% in all 14 test and shuffled runs that survived to step
40,000, generally earlier than in the neutral reference (ranges overlap at 25,500). In the two surviving runs with no defectors observed at the 19,500 pre-conversion sample
(test seed 7, shuffled seed 6), the converted defectors still took over, which is the closest this screen comes to a
clean invasion test. Real and shuffled reputations again behaved alike. So the screen found no evidence that reputations
maintained helping under global recipient sampling; with local recipients (invasion test) defectors were lost,
with global recipients they won. This is consistent with local recipient targeting contributing to the maintenance of helping;
kin selection or spatial assortment remain unmeasured hypotheses for why. Limits: a screen with
8 seeds per arm; relatedness was not measured; only recipient choice changed (births next to the parent, local
observation, feeding and competition remain local); because the flag was on from the start, this is mainly a
collapse of helping during the warm-up rather than a clean invasion test.

## Follow-up: relatedness measured directly (2026-12-02; measurement screen, not registered)

Agreed with the user after the kin check. `relatedness_check.py` (commit cc905ff3; readout fixed before the run):
the invasion test's test arm (c = 1.0, 30% of living carnivores set to defectors at step 20,000), with local
recipients (as `invasion_check.py`) and global recipients (as `kin_check.py`), seeds 0-7, up to step 25,000. Logging
only, with no random draws (a test checks that logging changes nothing; the local runs reproduced the invasion test's
extinctions and defector shares at step 25,000). For every sharing encounter in steps 20,000-24,999: donor g,
recipient g, and pedigree link. r = regression of recipient g on donor g across encounters. Output
`relatedness_output.txt`, raw `relatedness_runs.json`.

| recipient | runs with data | median r (range) | runs with r > 1/3 | parent-offspring encounters | sibling encounters |
| --- | --- | --- | --- | --- | --- |
| local (within 2 cells) | 6/8 (2 extinct in the warm-up) | 0.88 (0.46-0.91) | 6/6 | 41% (mean) | 8% |
| global (whole grid) | 8/8 | 0.08 (0.02-0.13) | 0/8 | 1% | 0.5% |

**Reading (hedged).** The prediction fixed before the run was met: with local recipients r exceeded c / b = 1/3
(Hamilton's threshold for the assumed b / c = 3) in every run with data, with global recipients it was near 0. About
half of local encounters were between parent and offspring or siblings. Together with the invasion test (defectors lost
with local recipients) and the kin check (defectors took over with global recipients), this is consistent with assortment between relatives
or like types (kin selection or spatial assortment; r does not distinguish descent from spatial clustering) contributing
to the maintenance of helping, and provides no evidence that reputations are required. Because r measures trait
assortment rather than pure pedigree relatedness, r > 1/3 is a comparison with the assumed c / b, not by itself a
test of Hamilton's rule.
Limits: r measures assortment of g among interacting pairs, whatever its cause (descent or spatial clustering of like
types); pedigree links cover only parents, offspring and siblings; a screen with 8 seeds and a 5,000-step window.

## Follow-up: information density (2026-12-02; measurement only, not registered)

`info_density_check.py` (commit 3b89bf44): the relatedness check's local runs (same seeds, logging only, no draws),
window steps 20,000-24,999, compared with the IR ladder's rung 17a2 (EvolvedCooperation
`ladder/side_info_density/probe_info.py`, 4 seeds, 1,000 steps). Output `info_density_output.txt`.

| | ladder 17a2 | this port (6 runs) |
| --- | --- | --- |
| help decisions per individual per step | 10 | 0.020-0.023 |
| observers per act, besides the recipient | 3.49 | 0.26-0.49 (mean 0.34) |
| decisions where the donor had itself observed the recipient act | 0.82 (same step only: lower bound) | 0.35-0.39 (whole lifetime: upper bound) |

**Reading (hedged).** Donors here have far less first-hand information about recipients than in the ladder, even
comparing the ladder's lower bound with this port's upper bound. A plausible, untested reason why reputations had
little to act on. The 37% informed share is likely raised by recipients being nearby relatives seen repeatedly.

## Follow-up: recipient age (2026-12-02; logging only, not registered)

Asked by the user: is the help to relatives mostly parents helping newborns next to them? `age_check.py` (commit
945d40e8): the relatedness check's local runs (same seeds, logging only, no draws), steps 20,000-24,999; for every
sharing encounter the recipient's age (steps since birth) and the direction of the family link. 6 runs (2 extinct in
the warm-up). Output `age_output.txt`.

| encounters | share of all encounters (mean) | recipient age 0-4 / 5-19 / 20-99 / 100-499 / 500+ steps | median recipient age |
| --- | --- | --- | --- |
| all | 1 | 0.08 / 0.08 / 0.27 / 0.49 / 0.08 | 125-133 |
| parent helps offspring | 0.22 (0.18-0.26) | 0.25 / 0.20 / 0.34 / 0.21 / 0.00 | 23-28 |
| offspring helps parent | 0.18 (0.14-0.21) | (parents, not tabulated) | |
| siblings | 0.08 (0.07-0.09) | 0.06 / 0.08 / 0.35 / 0.49 / 0.02 | |

The living population's median age at step 25,000 was 115-269 steps.

**Reading (hedged).** The newborn explanation is only partly supported: 45% of parent-to-offspring help went to
offspring younger than 20 steps, but 55% to older offspring (21% at 100-499 steps); help ran almost as often from
offspring to parent (18% of encounters) as the reverse (22%); and about half of sibling help occurred at ages 100 or more (51%; 49% at
100-499, 2% at 500+). So relatives were often neighbours at older ages. Why they stay close (similar movement towards the same
prey, little dispersal, or something else) was not measured. Ages count from birth; how long each pair stayed adjacent
was not recorded.

## Outcome of the PPG line (2026-12-02)

Screen, drift check and invasion test: in this PPG setting with b / c = 3 assumed, helping is maintained and invading
defectors disappeared in every test and shuffled run that reached the invasion point, whereas the neutral arm lost
them in 3 of 4 runs and kept 47% in the fourth. The kin check (recipient drawn from the whole grid) reversed this:
defectors took over in all surviving test and shuffled runs. Measured relatedness between
donor and recipient was high with local recipients (median r 0.88, above Hamilton's 1/3 in every run with data) and
near 0 with global ones (median 0.08). This is consistent with kin selection or spatial assortment contributing to the
maintenance of helping (r does not distinguish the two), and provides no evidence that reputations are required. The setting does not isolate indirect reciprocity. Stopped
(hard stop; the IR ladder closed 2026-12-02 after the information-density measurement); further steps need a new decision by the user.

**Closing decision (2026-12-02, the user's decision).** The ladder is closed. Reasons: the core question is answered
for this project (indirect reciprocity is maintained in a dense abstract world; in the predator-prey-grass world it
showed no detectable role in five checks); making reputations work there would need further added ingredients
(observation at a distance, gossip, higher density), and the benefit of help would still have to be assumed, since the
modelled ecological benefit was about 1.2-1.3 times the cost. Not pursued: 17c (emergence from zero), learning
predators, and a final PPG screen with random recipients and more information, the one cheap check left of whether
sparse information was the obstacle. The more promising direction for cooperation in the predator-prey-grass world is
the one this line ended on: help to neighbours consistent with kin selection or spatial assortment (see the EvolvedCooperation kin ladder).
