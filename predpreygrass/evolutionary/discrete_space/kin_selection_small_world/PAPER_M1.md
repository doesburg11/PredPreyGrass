# Paper comparison before M1: which costly help could meet Hamilton's rule? (2026-12-16)

The user approved M1 after M0 passed (2026-12-16). The project's rules (PredPreyGrass/CLAUDE.md, section 6) require that **before a world is built
or run, a calculation on paper shows r x b clearly above c**. This note does that calculation for the three candidate helps named after M0, using only
numbers measured earlier, mostly in other worlds. Nothing was run for it.

## The bar

- r, relatedness by place in the M0 world (born next to the mother, neighbours within 3 cells): **0.30** (measured, M0).
- Competition between relatives for prey: in the 200 x 200 world (KS-03), next-door neighbours r1 = 0.33, local extra competition r_c = 0.21
  [0.14, 0.31]. Not measured in the M0 world; used here as an assumption.
- Bare rule, no competition: b/c > 1/0.30 = **3.3**; with a margin of 1.5 ("clearly above"): **5**.
- With competition (Taylor's cancellation, b (r - r_c) > c (1 - r_c)), r = 0.30 and r_c = 0.21 assumed: b/c > 0.79/0.09 = **8.8**; with the
  margin **13**. (With KS-03's own r1 = 0.33: 6.6.) If r_c were as high as 0.31, r - r_c would be negative and no b/c would pass. These are
  scenarios, not an interval for the bar.
- b/c must hold **while help is rare** (level 1), not only where all help.

## The candidates

b/c is the receiver's gain in births or descendants over the giver's loss, as measured in earlier screens. Results from other worlds show what
happened **in those settings**; they do not exclude a different value in the M0 world.

| Help | Earlier measurements of b/c | Against the bar (bare 3.3, about 5 with margin; corrected 8.8, about 13) |
|---|---|---|
| Energy to a neighbour close to starving | continuous world, births as today: at most 1.02 (`rescue_gift_screen`, world A); shared fixed food: 2.3-3.1 where giving is rare, 4.4-5.1 where all give, other predators losing 0.20-0.33 births per gift (`rescue_gift_simulation`); with at most one birth per 2,240 steps, rules up to 18.8 in a model of recorded episodes (not registered, after the verdict; the high ratios came with very small effects) | below the bare bar in the tested settings with births as in PPG; higher values only with rare births (a change of ecology) and not tested against competition |
| Energy between equal fertile adults (food sharing) | 1.3-1.6 where all give, 2.1-2.6 where nobody does (`direct_reciprocity_two_foods`, discrete); 2.2-2.4 hunter to gatherer (`specialist_exchange`); insurance screens about 0.9-1.7 | below the bare bar in every tested setting; with births at an energy threshold, energy tends to be worth about the same to giver and receiver |
| Feeding a neighbour's young (newborns start with 5 energy, lose 0.15 a step, starve after 33 steps without a catch) | not measured for newborns. Energy to a young mother: about 4.7 times its value to a 40-50-year-old (first ageing screen); in the isolated screen b = 0.68 [0.63, 0.73] against c = 0.073 [0.027, 0.120] for a 40-50-year-old with fertility to 50, point ratio about 9 (not registered; ageing world, not place-based, giver late in fertility) | **unknown**: the late-fertile result shows that b/c near the corrected bar is possible when the giver's energy is worth little; for a fertile adult giver in the M0 world (no ageing) nothing is measured. A transfer of energy (entry check 3 missing) |
| Help in catching prey (food that would otherwise escape: entry check 3 met) | not measured; the original rules have no such help (a lone predator catches any prey it steps on), so the hunt rules would have to change, a departure from the original ecology. Joint hunts in PPG were mutual benefit (`deer_stag_hunt`; `stag_hunt_inherited_defectors`: refusing paid in 0.09% of encounters); without prey, 481 of 513 settings where joint work held had no dilemma (EvolvedCooperation `joint_harvest_screen`) | **unknown**: could give a large b; earlier lines found a gain to the helper (no dilemma) or a cost close to nothing |

## Conclusion

**No candidate is shown to clear the bar on paper**, so by the project's rule M1 is **not built** on this calculation. The prediction ("one
candidate clears the bar on paper ~40%") was not met. This is not a proof that no help can pass in the M0 world: the energy gifts fell short in
every tested setting, and the other two are not measured for fertile givers in this world.

The bar to aim for is the corrected one (about 9, or 13 with margin, if r_c is like KS-03's), not only the bare 3.3.

What could still change this, each needing the user's decision:

1. A cheap measurement in the M0 world, without a help gene: the value of energy to a newborn neighbour against its cost to a fertile adult
   (forked copies, as in the ageing screens), and r_c there. M1 would go on only if b/c while help is rare clears the corrected bar.
2. A change of the hunt rules so that help in catching creates food, with a cost the helper really pays; a departure from the original ecology,
   and earlier joint hunts found mutual benefit.
3. Stop the line here (agreed budget: the line stops if M1 fails; this is before M1's first attempt).

Second opinion: Codex (gpt-6.1-sol, 2026-12-16) agreed that withholding M1 is justified, and corrected the first draft: the bar mixed r from two
worlds (8.8, not 6.6, with M0's r), evidence from other worlds had been called "ruled out", the ageing screen's point ratio of about 9 and the
rescue-gift exploration up to 18.8 had been left out, and M0's family growth (0.93) had been read as newborn survival, which it does not measure.
