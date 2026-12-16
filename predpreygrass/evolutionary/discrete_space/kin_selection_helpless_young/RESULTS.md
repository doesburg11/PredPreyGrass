# Results: kin selection with helpless infants

## 1. Helpless-infant screen (2026-12-16): stopped at halfway by its kill rule, not passed

**Question** ([PREREG_HI.md](PREREG_HI.md)): in a world where infants cannot feed themselves for 60 steps, is 2.5 energy given to a neighbour's
dependent infant worth at least 8.8 times more (in descendants after 750 steps) than it costs a fertile adult? Forked copies, no help gene.

**Run**: registration and code `3e7b7ede`, unit `hi`, 08:09-09:26 on 2026-12-16; raw output `data/hi/runs.jsonl.gz`, verdict
`data/hi/verdict.json`. Command in [PREREG_HI.md](PREREG_HI.md).

**Halfway (20 worlds), at 750 steps** (intervals from 10,000 resamples of worlds):

| Quantity | Estimate | Interval |
|---|---|---|
| b (descendants gained per gift to an infant) | 2.92 | 1.79 to 3.99 |
| c (descendants lost per 2.5 energy taken from an adult) | 1.68 | 0.15 to 3.14 |
| b/c | 1.74 | 0.62 to 9.28 |

763 gifts and 763 losses; no fork lost to extinction. The kill rule (b/c below 3.3 with c above 0) applied, and the run stopped.

**Registered checks** (formally not met, because the halfway stop leaves too few worlds; values at halfway in brackets):

| Check | Predicted | Outcome |
|---|---|---|
| N1 cost is real | ~55% | not formally evaluable (too few worlds); at halfway the interval of c lay above 0: 0.15 to 3.14 |
| N2 b/c ≥ 8.8 | ~30% | not met (1.74) |
| N3 lower end of b/c ≥ 3.3 | ~35% | not met (0.62) |
| Screen passed | ~20% | no |

**Reading fixed in advance**: the upper end of the b/c interval (9.3) just reaches 8.8, so by the registered reading this is *inconclusive (too
noisy), not evidence against*. The point estimate (1.7) is lower than in the newborn screen (2.9), not higher as hoped.

**Described** (not tested):

- At 200 steps: b 0.75, c 0.81, b/c 0.92 (interval 0.64 to 1.32). This is the first time a loss of energy by a fertile adult had an interval
  clearly above 0 in this line.
- 92% of treated infants still had a living mother. Maternal feeding may reduce what an extra gift adds (one plausible explanation for the low b);
  whether these mothers had enough energy to feed them was not measured.
- Others per gift (gift copy, 750 steps): -4.2 descendants; others per loss (cost copy): +0.9. This is consistent with strong local
  competition, where extra descendants of the helped infant displace others. The numbers are noisy (chaotic divergence of copies).
- Adult-infant pairs in view (not mother-child; 3,814): 6% of infants were the adult's own descendants, 35% shared one ancestor 500 steps back.
- Infant energy at the gift (median) 4.55; adult energy at the loss (median) 6.1; k per fork 3.8; predators 137 on average; about 34% of infants
  died before weaning (original copies), as in the pilots.

**Partial results**: only the registered halfway check was looked at; no setting was changed.

**Conclusion**: even with helpless infants, the estimated b/c of a neighbour's energy gift (1.7) is far below the corrected bar (8.8) and below the
bare bar (3.3). Combined with the newborn screen (2.9) and earlier gift screens (about 1 to 3), no form of energy gift between predators in PPG has
shown a value near the bar. The result is formally inconclusive, because the upper end of the interval touches the bar: by the registered reading
a larger repeat would need the user's go. Whether the kin line goes on (a larger repeat, another step, or a stop at its budget) is the user's
decision; the registration does not declare the budget spent for this outcome.

**Prediction vs outcome**: passed predicted ~20%, not passed. N1 predicted ~55%; not formally evaluable, though its condition held at halfway. N2 and N3
were not met, and the point estimate (1.7) was below the expectation.

**Codex check of this write-up** (gpt-6.1-sol, 2026-12-16): numbers, kill rule and the registered "inconclusive" reading confirmed. Three wording
points fixed: the budget sentence used the wrong registered branch; the living-mother share does not show that infants were already fed; c is
energy taken from an adult, not the loss of an adult.

## 2. Hungry-infant screen (2026-12-16): stopped at halfway by its kill rule, not passed; this candidate falls short

**Question** ([PREREG_HUNGRY.md](PREREG_HUNGRY.md)): as in section 1, but a gift can go only to a dependent infant with less than 2.5 energy (15
forks per world, new seeds). The question is whether 2.5 energy to a neighbour's hungry infant is worth at least 8.8 times what it costs a
fertile adult, counted in descendants after 750 steps.

**Run**: registration and code `b8af0748`, unit `hungry`, 10:01-12:01 on 2026-12-16; raw output `data/hungry/runs.jsonl.gz`, verdict
`data/hungry/verdict.json`.

**Halfway (20 worlds), at 750 steps** (intervals from 10,000 resamples of worlds):

| Quantity | Estimate | Interval |
|---|---|---|
| b (descendants gained per gift to a hungry infant) | 3.62 | 2.51 to 4.75 |
| c (descendants lost per 2.5 energy taken from an adult) | 3.51 | 1.14 to 6.15 |
| b/c | 1.03 | 0.58 to 2.90 |

There were 461 gifts and 461 losses, and no fork was lost to extinction. The kill rule (b/c below 3.3 with c above 0) applied, and the run
stopped.

**Registered checks.** The screen did not pass; full-screen validity (36 of 40 worlds) was not reached. At halfway, N1's numerical condition held,
while N2 and N3 fell below their bars.

| Check | Predicted | Outcome |
|---|---|---|
| N1 cost is real | ~45% | not formally evaluable (too few worlds); its condition held at halfway (c interval 1.14 to 6.15) |
| N2 b/c ≥ 8.8 | ~15% | not met (1.03) |
| N3 lower end of b/c ≥ 3.3 | ~15% | not met (0.58) |
| Screen passed | ~12% | no |

**Reading fixed in advance**: the upper end of the b/c interval (2.9) lies below 8.8, so this candidate falls short of the corrected bar. The
candidate is 2.5 energy to a neighbour's infant below 2.5 energy, with r and r_c assumed. This does not establish that no energy gift could
reach Hamilton's rule. As registered, I propose closing the kin line on budget grounds; the user decides.

**Described** (not tested):

- **At 200 steps:** b 1.02, c 0.84, b/c 1.21 (interval 0.76 to 2.20).
- **Point estimates differ between batches** (different seeds and settings; not shown to be caused by targeting hunger):
  - b was 3.6 here against 2.9 for any infant in section 1;
  - c was 3.5 against 1.7, with wide intervals;
  - the median energy of the adults that lost energy was 6.6, against 6.1 in section 1 (birth threshold 12).
- **The infants treated:** median energy at the gift 1.55; 66% had a living mother (92% in section 1); k averaged 1.5 per fork.
- **Other predators, at 750 steps:** they lost 16.6 descendants per gift in the gift copy and 11.5 per loss in the cost copy. Both changes are
  large and of the same sign. They may reflect noisy divergence of the copies; their interpretation is unresolved (no intervals were computed).
- **Adult-infant pairs in view** (not mother-child; 1,151 pairs): 4% of the infants were the adult's own descendants, and 33% shared one
  ancestor with the adult 500 steps back.
- **Infants that died before weaning:** 35%. The run had 143 predators on average.

**Partial results**: only the registered halfway check was looked at; no setting was changed.

**Before the result**, asked why the run might fail, I gave a speculative calculation, not a bound. It assumed that one gift saves at most one
infant, worth roughly one offspring (about 8 descendants after 750 steps, read from noisy estimates), and that c stays near section 1's 1.7. On
those assumptions b/c would be about 5 at most. Neither assumption was measured; a gift can also change later survival and reproduction. The
outcome does not test this calculation.

**Prediction vs outcome**: passed predicted ~12%, not passed; N1 predicted ~45%, its condition held at halfway; N2 and N3 not met.

**Across the restarted kin line.** In three gift screens, the point estimates of b/c were between 1 and 3:

| Gift | Estimated b/c |
|---|---|
| To newborns | 2.9 |
| To any dependent infant | 1.7 |
| To hungry infants | 1.0 |

The bar was 8.8. The interval of section 1 reached 9.3 (registered reading: inconclusive); the newborn screen was stopped at halfway with an
interval reaching 34 (`kin_selection_small_world/RESULTS.md`); only this screen's interval lies wholly below 8.8. One tentative interpretation,
not demonstrated: in this world energy turns into descendants at a similar rate for giver and receiver.

**Codex check of this write-up** (gpt-6.1-sol, 2026-12-16): numbers, kill rule and the registered reading confirmed. Four wording points
fixed:
- The "poorer givers" explanation was unsupported: adult energy was 6.6, against 6.1 in section 1.
- The ceiling was presented as a bound.
- Attributing the others' changes to chaos was stronger than the evidence.
- Validity and numerical conditions were mixed up in the checks.
The cross-line summary now gives point estimates and keeps section 1's inconclusive reading.
