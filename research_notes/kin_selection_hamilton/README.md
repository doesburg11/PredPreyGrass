# Does Hamilton's rule hold for food gifts between predators? A calculation (2026-12-14)

**Status: a calculation after the fact on stored results, not a registered test.** Kin selection was reopened by the user on 2026-12-14. CLAUDE.md section 6 asks for this first:
is **r x b clearly above c**, with predators as helpers, and b and c counted after competition?

**Answer: a hint, no more.** With births as today, the one gift rule checked gives about half of what is needed at an assumed r = 0.5. With births 2,240 steps apart, the three rules checked give
0.9 to 1.6 times what is needed. r is assumed and b and c were measured between arbitrary nearby predators, so this does not show that helping a relative pays. "Clearly above" is not reached.
The line goes on with Codex's plan (KS-00 to KS-05) with predators as the ones that inherit, on branch `research/kin-selection-ks00-02`.

## Where the numbers come from

- **b and c:** [rescue_gift_simulation](../../predpreygrass/evolutionary/continuous_space/rescue_gift_simulation/RESULTS.md), first check, gifts where nobody else gives (the situation of a rare helper). The same world is run
  with and without one gift, and births afterwards are compared: b = extra births of the receiver, c = births the giver loses. Predators share a fixed supply of food, so competition for it is included.
  150,000 gifts per rule in 60 populations (recomputed by [calculate.py](calculate.py), intervals from resampling populations).
- **r:** 0.5 is the textbook value for parent and child with two parents. 0.58 was measured between parent and child in the [continuous kin module](../../predpreygrass/evolutionary/continuous_space/eco_evolutionary_kin_selection/RESULTS.md)
  (another world, births without sex). Relatedness on the helping gene while helping was at work was only 0.27 there.

## Result

r x b / c must be above 1. Births counted over 4,000 steps, with 8,000 steps in brackets.

| Births | Gift | b | c | r needed | r x b / c at r = 0.5 | at r = 0.27 |
| --- | --- | --- | --- | --- | --- | --- |
| as today | 4 energy to a predator below 5, keep 10 | 0.67 (0.78) | 0.70 (0.76) | 1.04 (0.98) | 0.48 (0.51) | 0.26 (0.27) |
| 2,240 steps apart | 4 below 5, keep 17 | 0.42 (0.59) | 0.18 (0.31) | 0.43 (0.54) | 1.17 (0.93) | 0.63 (0.50) |
| 2,240 steps apart | 4 below 5, keep 19 | 0.41 (0.58) | 0.15 (0.28) | 0.36 (0.48) | 1.38 (1.04) | 0.74 (0.56) |
| 2,240 steps apart | 2 below 3, keep 19 | 0.20 (0.30) | 0.06 (0.12) | 0.32 (0.41) | **1.57 (1.23)** | 0.85 (0.66) |

## Reading

- With births as today, this gift is worth about as much to the giver as to the receiver, so it would pay only between near-identical animals. Only one rule was checked; others are not ruled out.
- With 2,240 steps between births the balance is better. The rules differ from the one above in `keep` too, and only this one wait was tried, so the wait is not isolated as the cause.
- The margin is small, and gone at r = 0.27.

## Limits

1. b and c were measured for any predator nearby, not for relatives. A parent's chance of being near, and what a gift is worth to a young child, are not known.
2. Competition is included only as it falls on receiver and giver. Whether those who lose out are relatives too is not known, so this is not an inclusive-fitness balance.
3. The wait between births is set by hand, as are the gift rules; the three rules were chosen earlier from 1,536 for doing well.
4. Children here are clones of their parent. Testing r = 0.5 needs inheritance from two parents, or a stand-in for it.
5. A positive balance is a condition. Whether a helping gene starting rare spreads was not tested.
