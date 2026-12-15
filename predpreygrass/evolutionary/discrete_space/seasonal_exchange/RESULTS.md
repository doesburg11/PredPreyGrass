# Hunters and gatherers with seasons and stored fruit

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
