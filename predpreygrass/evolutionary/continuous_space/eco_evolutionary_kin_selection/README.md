# eco_evolutionary_kin_selection

A ladder from the continuous PredPreyGrass world towards kin selection, one new
mechanism per rung, each with a gate ([DESIGN.md](DESIGN.md)). It is built on
[eco_evolutionary_deer_stag_hunt](../eco_evolutionary_deer_stag_hunt/)'s touch world,
which it subclasses and never edits.

## Status (2026-12-02): rungs 0 and 1 built and screened; gate not yet run

| rung | what | status |
| --- | --- | --- |
| 0 | measure whether relatives stay close (pedigree and neutral-gene r by distance) | built, tested; screen done; gate waits for the section 3 checkpoints |
| 1 | theory screen: Hamilton's rule with the catch recipients' r, four feasibility checks | pre-registered, built (`rung1.py`), tested; runs with the rung 0 gate |
| 2 | unconditional helping gene, evolution only, frozen L policy | planned |
| 3 | births next to the parent vs at random | planned |
| 4 | kin recognition vs green beard (visible tag) | planned |
| 5 | nature, nurture and both: helping gene (E), learned share action (L), both (B); gene vs selfish learner | planned |

**Rung 0 gate** (pre-registered in DESIGN.md): on the final checkpoints of
`main3_L1-6`, 50 episodes each, the 95% interval of the excess r near − r all
on the neutral gene must lie at or above 0.1. Near means within 128 units; the
excess is measured against all pairs of the same snapshots. `main3_B1-6` is
reported alongside.

**Rung 1 screen** (pre-registered in DESIGN.md; counts only if rung 0 says go):
from the L arm's catch recipients, r_low (lower 95% bound of their excess r)
sets k* = 1 / r_low and k_run = 1.25 k*. Pass needs: a recipient at ≥ 25% of
catches; k_run ≤ 5; the energy the act creates at most doubles a median
catch; the recipient has room for the benefit in ≥ 75% of events. In practice
r_low must reach about 0.25-0.35.

**Screen** (hand-coded hunters and deer, no trained policies; tests the
pipeline, not the gate; [results/screen_seed0/](results/screen_seed0/)): 30
episodes, only 4 coexisting. Excess r near − r all −0.015 (95% interval −0.060
to 0.027). Hedged: with these hand-coded hunters, nearby relatives were no
more related than average. Rung 1 on it: catch-recipient excess r 0.009
(−0.066 to 0.078), stop.

## Running

From the repository root:

```bash
# The gate: all twelve section 3 checkpoints, then each arm pooled
# (needs eco_evolutionary_deer_stag_hunt/runs/main3_*; writes runs/rung0/)
systemd-run --user --unit kin-rung0 bash $PWD/predpreygrass/evolutionary/continuous_space/eco_evolutionary_kin_selection/launchers/run_gate.sh

# One checkpoint
python -m predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.run_rung0 checkpoint CHECKPOINT 50 OUT --workers 10

# Screen without trained policies
python -m predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.run_rung0 screen 30 OUT --seed 0

# Rung 1's screen on rung 0 records (run_gate.sh does this per arm)
python -m predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.rung1 OUT --from DIR [DIR ...]

# Recompute summary.json and gate.json, optionally pooling runs
python -m predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.run_rung0 analyse OUT [--from DIR ...] [--workers N]
```

## Files

| file | what |
| --- | --- |
| [DESIGN.md](DESIGN.md) | the ladder, rung 0's pre-registration, the screen result |
| [kin_tracking.py](kin_tracking.py) | `KinTrackingDeerStagHunt`: the stag hunt world plus a draw-free record of parents, genomes, positions and catch recipients |
| [relatedness.py](relatedness.py) | pedigree distance, neutral-gene r, summaries by distance and time, the bootstrap gate |
| [run_rung0.py](run_rung0.py) | checkpoint, screen and analyse modes |
| [rung1.py](rung1.py) | rung 1's theory screen on rung 0's records |
| [launchers/run_gate.sh](launchers/run_gate.sh) | the rung 0 gate and rung 1 screen over `main3_L1-6` and `main3_B1-6` |
| [tests/](tests/) | same episodes as the parent world; family links; pedigree and r on synthetic records; the gate |
