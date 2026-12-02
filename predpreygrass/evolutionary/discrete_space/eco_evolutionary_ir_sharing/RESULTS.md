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
