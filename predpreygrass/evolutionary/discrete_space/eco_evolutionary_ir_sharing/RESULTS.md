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
