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

## 2. The second check: givers against non-givers (2026-12-13): NOT PASSED

**Why this round:** the first check left open whether givers who help only predators in good standing could outcompete non-givers. Approved by the user after the hard stop ("Do both"); registered in
[PREREG_COMPETE.md](PREREG_COMPETE.md) (commit 26591e7b). Run 15:48 to 16:16, all 2,440 tasks, no interim look. Raw output: `data/compete/` (`verdict.json`, `results.jsonl.gz`).

**Level 2** (once giving is common, rare non-givers are selected out) is not met in either variant, nor is **level 1** (giving starting rare spreads and persists while non-givers keep arising).

| Criterion | Personal standing (newborns start good) | Family standing (newborns inherit it) |
| --- | --- | --- |
| 1. A single non-giver takes over less often than a neutral mutant | **no**: 9.3% against 2.2% | yes: 0.6% against 1.9% |
| 2. So does a half-giver | **no**: 3.8% against 2.2% | yes: 1.4% against 1.9% |
| 3. Control (shuffled standing): a non-giver takes over more often | yes: 10.3% against 1.9% | yes: 9.8% against 2.1% |
| 4. With mutation, giving lasts (32 of 40 runs needed) | **no**: 0 | **no**: 0 |
| 5. Control: giving is lost with mutation (32 of 40 needed) | yes: 40 | **no**: 30 |
| 6. More predators when all give | yes: +1.1% (1.0 to 1.2) | yes: +1.2% (1.1 to 1.3) |
| 7. A single giver among non-givers beats a neutral mutant | **no**: 0.1% against 1.9% | **no**: 2.1% against 2.5% |
| 8. And takes over more often than a non-giver among givers | **no** | yes: 2.1% against 0.6% |
| 9. With mutation, giving spreads from none (32 of 40 needed) | **no**: 0 | **no**: 0 |

10,000 invasions per arm, all decided. Every yes and no in 1 to 3 and 6 to 8 rests on an interval at 1 − 0.05/2; the differences in 1 and 2 under family standing are −1.3 (−1.6 to −1.0) and −0.5
(−0.9 to −0.2) percentage points. Non-givers plus half-givers held on average 92% (personal) and 63% (family) in the judged half; shuffled 93% and 65%.

- **Personal standing hardly protects.** Non-givers take over about as often as with shuffled standing. Givers among givers refused help in only 0.2% of requests: a predator is rarely asked, so few non-givers are
  known as such before they reproduce.
- **Family standing stops single invaders, and only when it is the receiver's own:** the same non-giver took over 16 times as often when standing was shuffled. Refusing pays there (a dilemma), and the mechanism reverses
  it. This is the part of level 2 that was met.
- **It does not hold when non-givers keep arising.** With one newborn in 100 of another type, giving lasted in none of the 40 runs under family standing; in 30
  of 40 it was lost by the registered measure, as in the control.
- **Always-givers** could not be told apart from a neutral mutant (2.3% against 2.2%, and 2.0% against 1.9%), so there is no sign that conditional givers keep them out.

### Why family standing failed with mutation (after the verdict, not registered)

`explore_compete.py`: 28 fresh runs per variant and control, counted every 100,000 steps.

- **A flaw in the rules:** good standing can only be earned by helping somebody seen in good standing. With family standing, once nobody is in good standing nobody ever can be again. That happened in 28
  of 28 runs, at a median of 900,000 steps (600,000 when shuffled), and never reversed. After that only always-givers still give, about 1% of requests are met, and conditional giving cannot restart,
  so the second half of the registered runs says little about whether standing protects givers. It may also be why control 5 failed; that was not tested.
- **But giving was already losing before that point:** at the count before, non-givers were 56% of the predators and 37% were in good standing. So the flaw is not shown to be the whole reason.

The flaw was in the registered rules and was not seen beforehand, by Claude or by Codex. It does not change the verdict: no retuning was registered.

### Prediction and outcome

| Prediction | Chance | Outcome |
| --- | --- | --- |
| Level 2 | ~20% (12% when proposed) | no; with family standing 4 of 6 criteria |
| Level 1 | ~5% | no |
| Family standing does better than personal | expected | yes, against single invaders |

### What it says and does not say

In this world a predator is asked for help too rarely for its own record to protect givers; a record shared by the family did stop single non-givers. Standing was seen by all without error, family standing
was assumed, and all else in PREREG_COMPETE.md under "What it cannot show" applies. The gain for the population stays about 1%.

**Decision (as registered):** rescue gifts are closed, no retuning. Reopening, also with a repaired standing rule, needs the user.

## 3. Pilot of a repaired standing rule (2026-12-13): STOP

**Why this round:** in section 2 good standing could not be regained once nobody had it. Approved by the user ("go ahead with 1"); rule and bar fixed beforehand in
[PILOT_REPAIR.md](PILOT_REPAIR.md). The only change: a gift to anybody earns good standing. Inherited standing, all givers at the start, mutation 0.01, 10,000,000 steps. Run 17:17 to 17:19;
`data/pilot_repair.json`.

| | True standing | Shuffled standing |
| --- | --- | --- |
| Runs in which giving lasted (14 of 28 needed to go on) | **1 of 28** | 0 of 28 |
| Runs in which giving was lost (non-givers plus half-givers at least half on average) | 19 of 28 | 28 of 28 |
| Mean share of non-givers plus half-givers | 58% | 83% |
| Givers, non-givers, always-givers, half-givers | 31%, 34%, 11%, 24% | 12%, 59%, 5%, 24% |
| Requests that were met | 28% | 10% |
| In good standing at the end | 60% | 10% |

- **The repair worked as a repair:** good standing could recover (nobody had it at the end in 3 of 28 runs, 21 when shuffled), and true standing now went with clearly less non-giving than shuffled standing (in section 2 the two hardly differed: 63% and 65%).
- **It was not enough:** non-givers and half-givers still made up more than half on average, slightly more than mutation alone would give (50%). Removing the flaw did not
  restore giving enough to meet the bar.

**Decision (as fixed beforehand):** stop for good; no full test and no further repair of this rule. Level 2 (once giving is common, rare non-givers are selected out) with continuing mutation is not met.
A pilot: no intervals, and one mutation rate. Lower rates might show more giving; that was not tested.

| Prediction | Chance | Outcome |
| --- | --- | --- |
| Pilot goes on | ~25% | no, 1 of 28 |
