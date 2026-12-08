# eco_evolutionary_dr_sharing: results

## 1. Encounter screen (2026-12-08): not passed, hard stop

- **Statement:** `README.md`, section "Encounter screen", committed in `8469632f` and clarified after the Codex
  review in `d58a404a`, both before any run.
- **Run:** `python -m predpreygrass.evolutionary.discrete_space.eco_evolutionary_dr_sharing.screen 30000 12` at
  `d58a404a` (25 minutes on 12 processes). 6 variants × seeds 100 to 103, 30,000 steps. The report step crashed on
  the runs that had died out (a key held a count where a list was expected); the runs had already been saved, the
  report was fixed and rebuilt from them with `--report`. No run was repeated.
- **Output:** `screen_output.txt` (committed). `screen_runs.json` (every logged turn, 8 MB) is not committed.

| Variant (rule, gift, births) | Usable runs | Predators | w (return) | Informed | Kin share | Turnovers per 10,000 steps |
| --- | --- | --- | --- | --- | --- | --- |
| P, none, local | 4/4 | 117 | 0.494 | 0.524 | 0.630 | 35.8 |
| P, none, global | 0/4 | – | – | – | – | – |
| **P, all, local** | 4/4 | 129 | **0.487** | 0.487 | **0.517** | 32.6 |
| **P, all, global** | **0/4** | – | – | – | – | – |
| R, all, local | 2/4 | 117 | 0.457 | 0.465 | 0.527 | 29.1 |
| R, all, global | 0/4 | – | – | – | – | – |

Medians over a variant's usable runs. Per run: `screen_output.txt`.

**Bars:**

1. Viable (at least 3 of 4 usable runs in every variant): **fails**. All 12 runs with global births ended early:
   prey died out in 6 (steps 847 to 3,302, during the warm-up with immigration) and predators died out in the
   other 6 (steps 20,017 to 20,329, within 329 steps of the end of immigration). Rule R with local births lost 2 of
   4 runs to early prey extinction (steps 996 and 1,857).
2. Partners meet again (median w at least 0.50, rule P, gift `all`, both birth rules): **fails**. Local births:
   0.487 (the four runs 0.478 to 0.489). Global births: no usable run.
3. Global births remove relatives (median kin share at most 0.05): **fails**, no usable run.
4. Selection has time (25 turnovers within 100,000 steps, both birth rules): **fails** for global births (no usable
   run). With local births 25 turnovers take about 7,700 steps.

**Other figures (rule P, gift `all`, local births, the four runs):** 107 to 142 predators; 0.022 to 0.026 donor
turns per predator per step; with about 33 turnovers per 10,000 steps a predator lives about 310 steps on average,
so it has about 7 donor turns in a life; kin share 0.48 to 0.52, of which parent and offspring 0.39 to 0.44.

**What it shows.** In this world, at these settings:

- The birth rule the planned 2 × 2 needs to keep relatives apart (newborns on a random cell) did not give a lasting
  population in any of 12 runs. Why was not measured. It is in line with the erl_coevolution module's earlier
  observation that less predator dispersal leaves prey refuges.
- With the world's own birth rule (next to the parent), about half of the donor turns were between a parent and its
  offspring or between siblings. A sharing result there could not be attributed to reciprocity: help to nearby
  relatives is a second route, the one that carried helping in the indirect-reciprocity port
  (`../eco_evolutionary_ir_sharing/RESULTS.md`) and that made the control fail to collapse in the ladder's side
  rung 11c.
- The chance that a donor turn was followed by a turn in the other direction was just under one half, above the
  1 / 3 that a 3 : 1 gift needs in the simplest calculation. Taken alone this bar missed narrowly; the screen fails
  on the birth rule and the relatives, not mainly on it.

**Limits.** Four seeds per variant, one world, one radius (2 cells), one partner rule, 10,000 steps after the end of
immigration. No strategies, no selection, no memory limit: nothing here tests reciprocity itself. The early prey
extinctions happen in the warm-up, where the birth rule and the gift bracket already act.

**Decision (kill rule, agreed in advance):** the goal rung is not attempted. No second encounter rule, radius, gift
size or birth rule is tried. The ladder's closing stands with this screen added.

**Codex review (2026-12-08, gpt-6.1-sol, medium), before the run:** the probe implements the stated rules; two
defects in the report could have changed the verdict (a window end one step late; a verdict printed for a shortened
run) and two bars were under-specified (how bar 4 is aggregated; what a run with too few turns counts as). All were
fixed and the statement clarified before the run. The targeted re-review found one more gap (the report checked the
number of runs, not that they are the stated variants and seeds); fixed after the run, with no effect on these 24
runs.
