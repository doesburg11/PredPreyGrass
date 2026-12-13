# Rescue gifts when a saved predator competes for food: results

## 0. Partial results looked at (2026-12-13, 11:33)

For a status update the user asked for, the first 79 of 840 tasks were summarised. Nothing was changed. All giving against none: about
1% more predators (12 populations each). Single gifts: benefit 2.7 and 3.5 times the cost where nobody else gives (two rules, 5 populations
each), 4.5 to 5.2 where everybody does (4 to 6 populations). Estimates: PASSED stays below 1%; single gifts meeting
their bars lowered from ~50% to ~10%.

## 0.1 Costly births: pilot before registering (2026-12-13, 11:40, not registered)

**Why:** the user approved a second check in which a birth costs the parent 8 while the child still starts with 5, to follow this one. The idea: if a replacement
costs food, a saved life saves food. A pilot (`pilot_costly_birth/`, a copy of `world.py` with the birth cost as a setting; 16 populations per
arm, seeds from 900300) asked whether the 2% bar is in reach. Standard errors in brackets.

| Change with all giving | Birth cost 5 | Birth cost 8 |
| --- | --- | --- |
| Give 4 below 5, keep 17: predators | +1.44% (0.09) | +1.16% (0.08) |
| Give 4 below 5, keep 19: predators | +1.20% (0.11) | +0.91% (0.11) |
| Give 2 below 3, keep 19: predators | +0.82% (0.09) | +0.82% (0.09) |
| The same three: mean length of life | +1.3%, +0.8%, +2.6% | −0.4%, −0.6%, +1.6% |
| Food spent on births without gifts | 0% | 7.4% |

Costlier births did not raise the gain. Lives hardly became longer with gifts, so few replacements were saved. This is consistent with a saved predator
eating food that another then lacks. The estimate for this second check falls from ~20% to below 1%.

**Decision (user, 2026-12-13):** the costly birth check is dropped; it was never registered or run.

## 1. The registered check (2026-12-13): NOT PASSED

**Why this round:** the paper model of `rescue_gift_screen` looked at one predator at a time, so a saved predator ate nobody's food. Registered in
[PREREG.md](PREREG.md) (commit 3d151004). Run 11:26 to 12:42, all 840 tasks. Raw output: `data/check/` (`verdict.json`; every task in `results.jsonl.gz`).

**Saving the verdict failed at first:** the program stopped on a value that JSON cannot store (the `valid` flag), after all results were saved. Only that line was changed, and the
verdict was computed from the saved results with the registered code.

| Rule | Predators when all give (2% more needed) | Benefit / cost, nobody else gives (4 needed) | Benefit / cost, all give (4 needed) | Cost in births, nobody else / all give (0.01 needed) | Verdict |
| --- | --- | --- | --- | --- | --- |
| Give 4 below 5, keep 17 | +1.2% (1.1 to 1.3): **no** | 2.3: **no** | 4.4: yes | 0.177 / 0.089: yes | no |
| Give 4 below 5, keep 19 | +1.0% (0.9 to 1.2): **no** | 2.8: **no** | 5.1: yes | 0.150 / 0.079: yes | no |
| Give 2 below 3, keep 19 | +0.7% (0.6 to 0.8): **no** | 3.1: **no** | 4.6: yes | 0.064 / 0.044: yes | no |

Intervals at 1 − 0.05/3; 150,000 gifts in 60 populations per rule and background; 100 populations per arm for the number of predators. No population died out.

- **More predators: hardly.** Gifts cut the wasted food from 1.6% to 0.4 to 0.8%, and the number of predators rose by about that much (49.2 to at most 49.8). This is what
  the energy balance in PREREG.md predicts.
- **The value of a gift shrinks under competition when giving is rare:** 2.3, 2.8 and 3.1 times the cost, where the paper model gave 4.6, 6.0 and 10.2. The worlds also
  differ in other ways (chance meetings, who is near), so the difference is not due to competition alone.
- **When everybody gives, a gift is worth 4.4 to 5.1 times its cost**, because it costs the giver less (0.04 to 0.09 births instead of 0.06 to 0.18). One plausible reason is that a
  giver who runs low is helped too; this was not tested separately.
- **Others pay for it.** Per gift, other predators had 0.20 to 0.33 fewer births within 4,000 steps. Summed over everybody, the change was not distinguishable from zero for the
  two larger gifts and slightly negative for the smallest (−0.06 and −0.04).

**Reported, not judged**

- **Within 8,000 steps:** ratio 1.9, 2.1 and 2.5 when giving is rare; 4.5, 4.4 and 3.8 when all give.
- **Today's births** (give 4 below 5, keep 10): ratio 0.96, as the paper model found (about 1).
- **Neutral labels:** all 1,000 resolved within 2,000,000 steps (22 fixed, 978 lost; about 1 in 49 expected). Fixation tests are feasible in this world, unlike in the
  two grazing screens.
- **Births per 1,000 steps** were about the same with and without gifts (12.8 to 13.1 against 13.1), as expected with a fixed food supply.

**Deviation:** PREREG.md said no interim look; one was made for a status update (section 0). It changed nothing in the run or the criteria.

**Prediction and outcome**

| Prediction | Chance | Outcome |
| --- | --- | --- |
| PASSED | ~35% when proposed, ~1% registered | no |
| Single gifts meet their bars in both backgrounds | ~50% registered, ~10% after the partial look | no (only when all give) |

The first estimate (35%) missed the energy balance, which could have been worked out before proposing.

**What it says and does not say.** In this world, food gifts mostly move births from some predators to others. That limits what giving can do for the population, which was the registered question.
It does not show that givers would lose: a gift worth over 4 times its cost when giving is common could let givers who help only other givers
outcompete non-givers, even if the population gains almost nothing. That was not tested and was not approved.

**Decision (as registered):** hard stop; rescue gifts are not taken further. Reopening needs the user.
