# Hunters and gatherers with seasons and stored fruit

## Result (2026-12-15): NOT PASSED at the halfway stop; giving not shown to cost anything

*Written up on 2026-12-16; the run had ended on 2026-12-15 at 10:42 without a write-up.*

**Run**: registered code `9bafcf1d` (unchanged since registration), unit `seasonal-exchange`, 03:40-10:42 on 2026-12-15, 16 workers. Raw
output `data/screen/rows.jsonl` (920 rows), verdict `data/screen/verdict.json`. As registered, the worlds where everybody gives ran first, for all
three groups. The main group missed mark 1 there, so the run stopped (log: "SCREEN NOT PASSED after gifts always"). The worlds where nobody
gives were not run.

**Step 1, the world lasts without giving: passed** in all six cells (20 runs each).

| Cell | Fewest predators after step 4,000 | Mean predators |
|---|---|---|
| main, near / random | 735 / 788 | 900 / 973 |
| equal, near / random | 309 / 330 | 1,042 / 1,008 |
| steady, near / random | 1,145 / 1,260 | 1,266 / 1,364 |

**Step 2, where everybody gives** (means over requests; brackets: one-sided 95% limits from resampled populations):

| Group, newborns | B (extra births of the receiver) | C (births the giver loses) | w (requests later followed by one the other way) | w x B - C |
|---|---|---|---|---|
| **main, near** | 0.128 [0.111, 0.145] | -0.002 [-0.019, 0.014] | 0.61 | 0.081, lower limit 0.060 |
| **main, random** | 0.109 [0.090, 0.127] | 0.002 [-0.014, 0.017] | 0.62 | 0.066, lower limit 0.044 |
| equal, near | 0.140 [0.111, 0.168] | 0.088 [0.059, 0.116] | 0.46 | lower limit -0.059 |
| equal, random | 0.129 [0.100, 0.157] | 0.069 [0.040, 0.099] | 0.47 | lower limit -0.047 |
| steady, near | 0.096 [0.071, 0.121] | -0.008 [-0.031, 0.014] | 0.72 | lower limit 0.044 |
| steady, random | 0.095 [0.067, 0.122] | -0.004 [-0.030, 0.022] | 0.72 | lower limit 0.036 |

**Marks for the main group**, both placements:

| Mark | Outcome |
|---|---|
| 1 Giving costs (C > 0) | **missed**: C about 0, lower limits below 0 (where nobody gives: not run, halfway stop) |
| 2 Repaid by the rough guide (w x B - C > 0) | met (lower limits 0.060 and 0.044) |
| 3 At least 95% of populations complete | met (none unfinished) |
| **Screen** | **NOT PASSED** |

**Reading fixed in advance** ("mark 1 missed, C near zero"): giving is not shown to cost anything, so no dilemma is shown (the easy case). As
PREREG.md expected, a giver with a large store may hardly notice a gift.

**The two further questions** (where everybody gives; yes if w x B - C of the main group is higher in both placements):

- **Specialization (main against equal): yes.** The difference in w x B - C had lower limits of 0.062 (near) and 0.032 (random). It came from a
  The advantage was mainly associated with a lower cost: C was lower by 0.057 to 0.123 near, about 0.090 of the 0.104 difference. B was not
  shown to be higher (its difference interval includes 0), while w was higher.
- **Seasons (main against steady): no.** Seasons were not shown to improve the repayment guide: the difference intervals of w x B - C were
  -0.036 to 0.042 (near) and -0.049 to 0.037 (random). B was higher with seasons near (difference interval 0.003 to 0.063), not random.

**Also reported, main group (near / random):**
- requests per life: 3.4 / 3.3;
- share of requests for fruit: 0.53 / 0.53;
- share for the giver's own food: 0.95 / 0.96;
- requests for fruit in the half-year when little fruit ripens: 12% / 11% of requests, with B 0.19 / 0.14 and C 0.021 / 0.002;
- share of requests between parent and offspring or siblings: 0.11 / 0.002.

**Codex check of this write-up** (gpt-6.1-sol, 2026-12-16): verdict, halfway stop and predictions confirmed. Fixed:
- w x B - C for main near: 0.081, not 0.077.
- The specialization advantage is now described with its parts.
- The kin share was mislabelled as relatedness.
- The seasons statement is now limited to the registered question.

**Partial results**: looked at once during the run (04:20, at the user's request; recorded below). Nothing was changed.

**Prediction vs outcome**:

| Prediction | Chance | Outcome |
|---|---|---|
| Passes (registered) | ~12% | no |
| Passes (at the start, after specialist_exchange) | ~8% | no |
| Passes (at the 04:20 look) | ~5% | no |
| Specialization helps | ~55% | yes |
| Seasons help | ~30% | no |

**Conclusion**: as with the 200-step wait in [specialist_exchange](../specialist_exchange/RESULTS.md), specialists with a store repaid gifts by
the rough guide, but giving was not shown to cost them anything, so no dilemma was shown. Equally able predators again paid a cost and were not
shown to be repaid. Seasons were not shown to improve repayment. **Hard stop reached** (PREREG.md); the line ends here, and any follow-up needs the
user's approval.

## Run started after all (2026-12-15)

**The user asked for the run on 2026-12-15 at 03:39 ("run the seasonal test now")**, after both runs of specialist_exchange had ended. Started 03:40 (unit `seasonal-exchange`), with the registered code and settings of
[PREREG.md](PREREG.md) (commit 9bafcf1d; the code has not changed since). **One change from the registration: 16 workers instead of 28**, because another session's job was using about 18 of the 32 cores. Every task has its own seed, so the
results do not depend on the number of workers; only the duration does.
Since registering, the results of [specialist_exchange](../specialist_exchange/RESULTS.md) were seen in full. Nothing in the design, marks or stop rule was changed because of them.

**Chance of passing, now:** ~8% (registered ~12%). Basis: with a wait of 200 steps giving was not shown to cost anything (mark 1 missed), and a store of fruit may make giving cheaper still; the wait here is shorter (100 steps), which may leave
some cost.

**Looked at during the run (2026-12-15 04:20, at the user's request for a status):** step 1 (passed in all six cells), and B, C and w of the first 59 of 800 populations with gifts, of which 29 of the 400 of the main group. Nothing was
changed because of it. Main group, where everybody gives: C 0.003 near the parent and -0.008 on a random cell, with w x B - C +0.08 and +0.04. Chance of passing lowered to ~5%.

## Cancelled before the run (2026-12-14)

**No registered run was made, so there is no verdict.** The user cancelled it on 2026-12-14 at about 22:25, while it was queued (unit `seasonal-exchange`, stopped while waiting). The question in [PREREG.md](PREREG.md) is unanswered, not answered "no".

**Reason: futility.** The registered chance of passing was about 12%. It was lowered to about 8% after a look at partial results of the run before it, the
[screen with a wait of 200 steps](../specialist_exchange/PREREG2.md), at 22:11 (329 of 600 populations with gifts; at the user's request for a status). With the wait, where everybody gives:

| Newborns | Populations | Cost to the giver C (lower 95% limit) | w x B - C (lower 95% limit) |
| --- | --- | --- | --- |
| next to the parent | 102 of 200 | 0.023 (-0.003) | +0.020 (-0.009) |
| random cell | 110 of 200 | 0.003 (-0.023) | +0.040 (+0.010) |

Giving seemed to cost little there. A larger store of fruit was already named in PREREG.md as a risk to mark 1 (giving must cost something). These are partial numbers, not a result of that screen; nothing in its design, marks or run was changed because of them.

Running it later needs the user's approval.
