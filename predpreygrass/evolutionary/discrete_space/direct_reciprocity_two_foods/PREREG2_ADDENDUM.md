# Addendum to the second pre-registration: what happens if only the three-times mark is missed

**Written 2026-12-14, 11:37, while the second run was going, at the user's request and approved by the user. No outcome of that run had been looked at. A list of the output files showed only that stage 2 had started, so stage 1 had passed; there was no stage 2 verdict yet.**

**Nothing in [PREREG2.md](PREREG2.md) changes.** Its marks and its verdict stand: if stage 2 misses any mark, the second run is NOT PASSED.

## Why

Stage 2 asks for B − 3C > 0 (a gift is worth three times its cost) besides w × B − C > 0 (returned often enough). The user asked whether three times is too strict. It can be: with half of the requests
returned, a gift worth 2.5 times its cost satisfies the second and fails the first. The second follows the classic condition for reciprocity, here only a rough guide (it counts requests the other way,
not gifts actually returned); the first was a margin set by hand.

## The rule

"Marks" are the yes/no entries under `bars` in `verdict2.json`, as computed by `judge2` from one-sided 95% limits, not the point estimates.

Stage 3 is run as a **separate test** if, and only if, in stage 2 of the second run:

1. at least one of the four "worth three times its cost" marks is missed (two placements, worlds where nobody and where everybody gives); and
2. **every other mark is met**: giving costs (C > 0, all four), enough populations complete (all four), returned often enough (w × B − C > 0, both placements, in the world where everybody gives).

In any other case nothing further runs under this addendum. If stage 2 passes, stage 3 runs as already registered.

The separate test uses the stage 3 of PREREG2.md without any change: the setting chosen by stage 1, the same arms, invaders, controls, numbers of runs, seeds (not used before), marks and verdict rules. Its result is reported as
"stage 3, run by the addendum after stage 2 was not passed", never as a pass of the second run. If it meets level 2 (once cooperation is common, rare defectors are selected out) in both placements, that is a result in this
simple world that needs a repeat with new seeds before anything is built on it. Hard stop after it.

## Chance (estimate record)

Only the three-times mark missed: ~15%. Level 2 met, if so: ~10%.

## Run

About 74 core-hours, 2.7 hours on 28 cores, in the code of commit 746d7281, with the function `stage(pool, 3, setting, out)` of `screen.py`; output in `data/screen_200_addendum`.

## Second opinion

Codex (gpt-6.1-sol, medium) reviewed this addendum without opening any output of the run: it found the rule complete and the registered verdict intact. Changed because of it: the
wording on theory, and what counts as a mark.
