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
