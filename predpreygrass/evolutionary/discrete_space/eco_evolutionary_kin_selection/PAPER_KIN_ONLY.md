# Paper screen: gifts only to young marked as kin (2026-12-15)

Asked by the user after KS-04 stage 1 (stopped at halfway, not demonstrated). The variant: help goes only to young predators the cue marks
as own child or grandchild (recognition assumed; a departure from the user's 2026-12-15 decision "no built-in preference", for this
screen only). No simulation; existing measurements only. Bar set before computing (in the chat, 2026-12-15): r x b at least 2 x c.
Predicted chance of passing: ~55%.

## Inputs (measured earlier in this module, two assumed)

| Quantity | Value | Source |
|---|---|---|
| Precision of the mark (share of marked receivers that are true kin) | 0.80 | KS-04 kin arm, last 4,000 steps |
| r, helper to own child or grandchild | about 1 | asexual: offspring copy the helper's genes (mutation adds noise, regression stays about 1) |
| r, helper to a non-kin young neighbour | about 0.33 (assumed) | KS-02/03 measured all next-door neighbours, not false-alarm receivers in a 7 x 7 view |
| r, helper to those displaced by extra young | about 0.21 (assumed) | KS-03 measured ancestry-weighted prey gains after removals, not fitness displaced by a gift |
| b, descendants added by 2.5 energy to a young mother | 0.68-0.75 | ageing screens (isolated 0.68) |
| c, descendants lost by giving 2.5 energy, age 50+ | 0.001 [−0.03, 0.03] | follow-up screen `old` |
| c, same, age 40-50 with fertility to 50 | 0.073 [0.027, 0.120] | isolated screen |

## Calculation (per 2.5 energy)

r of a marked receiver taken as 0.80 x 1 + 0.20 x 0.33 = 0.87 (an 80/20 mix of regression slopes is itself an assumption; not
measured); a crude competition correction 0.87 − 0.21 = 0.66 (the form (r − r_c) b is a simplification, and KS-03 does not measure
displaced fitness, so this is not a conservative bound). r x b = 0.66 x 0.68 = 0.45.

- Helper 50+: at the upper bound of c (0.03), about 15; the point estimate of c (0.001) is indistinguishable from 0.
- Helper 40-50: 0.45 / 0.073 = 6.1; at the upper bound of c (0.12) 3.7.

**The bar (2) is met, but only conditionally on the two assumed inputs.**

## Why this is not enough to run the kin-only rung

1. **The same arithmetic already applied in KS-04, which showed no sign of it.** In KS-04 the gift to marked young (g_kin) was selected only through
   marked gifts, exactly the gifts a kin-only rule keeps. If r x b were about 0.45 per 2.5 energy at almost no cost, g_kin should have
   risen above the sham arm, where no energy moves. No rise was detected: kin arm 0.70, sham 0.61 at the end (paired +0.09 [−0.17, 0.36], 10 pairs, so a response is not excluded;
   no predicted size was computed), tracking each other throughout (time
   course 0.25 / 0.38 / 0.48 / 0.64 against 0.22 / 0.36 / 0.43 / 0.56). And withholding help left helpers in the kin arm with, if anything,
   more descendants (+0.32 [−0.20, 0.90] per helper over 200 steps; mostly gifts to non-kin). One plausible explanation is that the screen inputs (hand-placed 2.5-energy
   gifts to young mothers, counted over 200 steps) overstate what a gift does in the evolving world; another is that gifts to kin are too
   rare for selection to act on in the time available. This paper screen cannot tell which.
2. **Kin-only does not directly make kin gifts more frequent.** The rule leaves the chance that a chosen receiver is marked unchanged
   (about 1.6 marked gifts per step across about 475 predators in KS-04, roughly one per helper lifetime). Removing g_other can change
   energy reserves, survival and encounters, so selection on g_kin need not be identical, but nothing here suggests it would become much
   stronger. Expected outcome of the rung as stated: g_kin likely close to its control again.
3. **No detectable cost to helpers past fertility.** The `old` screen found no detectable cost of one withdrawal (interval including 0,
   with group-treatment spillovers); repeated evolved help could differ. Unless a cost is shown, a positive result would at most be the
   easy case (no dilemma shown).

## Verdict

Bar met only conditionally (r x b at least about 3.7 times c at the upper limits of c (40-50: 3.7; 50+: about 15; cost of 50+ indistinguishable from 0), with r of marked receivers and the competition correction assumed, not measured),
**so the screen is judged not decisive**: its inputs do not measure this question, and KS-04 gave no sign of the selection they imply
(though 10 pairs cannot exclude it). Not a basis for a run. Prediction against outcome: predicted pass ~55%; met the bar conditionally,
not accepted as a pass.

What could be more informative (not proposed here, needs the user's approval): forks in the evolving world measuring the change in a
helper's own descendants when it gives only to marked kin versus not at all (as the KS-04 withhold experiment), so competition and the
real rate of kin encounters are included. This is mechanistic evidence, not a complete r x b − c (it omits effects on other carriers of
the gene, related competitors included); and, if kin encounters are the bottleneck, a helper that picks a marked
young in view when there is one.
