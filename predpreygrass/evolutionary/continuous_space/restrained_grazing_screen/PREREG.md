# Restrained grazing screen in PredPreyGrass grass: pre-registration

**Status: registered 2026-12-12; nothing run except the pilots disclosed below.** Approved by the user on 2026-12-12
("Do both": the EvolvedCooperation dilemma test and this rule-based PredPreyGrass screen). Revised before the run
after a Codex review (gpt-6.1-sol, medium): DILEMMA also needs the over-grazer to out-breed its cluster-mates (the
within-group part of a dilemma), not only a private payoff; extinctions after an introduction are capped by a
validity check; the neutral lifetime check requires every pair to be equal; the hard kill no longer waits for a
task to finish.

## Goal, how, chance, where

- **Goal (CLAUDE.md section 1):** level 2 (once restraint is common, rare over-grazers are selected out; repeated
  invasions fail) and level 1 (restraint starting rare spreads and persists while over-grazers keep arising), among
  gatherers in PredPreyGrass's grass world, with a real dilemma: restraint must cost the individual, else it is the
  easy case.
- **Why this step:** EvolvedCooperation `restrained_grazing` replicated Pepper & Smuts (2000) and met both levels on
  a grid with small, well-separated plant patches (step 2), but its registered dilemma test (step 3) found that
  restraint pays the restrainer over its life there (verdict SHORT_RUN_TEMPTATION: switching to over-grazing cost
  the forager 0.6 to 0.8 lifetime offspring). Every earlier mechanism fell short once moved into PredPreyGrass. This
  screen asks, before any training, whether restraint is maintained in PredPreyGrass's own grass and whether there
  it costs the individual.
- **How:** CPU only, rule-based gatherers (no learning); one heritable trait, the stop level. The same registered
  tests as EvolvedCooperation step 2 (invasion trials, maintenance under mutation, mechanism-off control) plus step
  3's lifetime payoff test.
- **Chance (estimate record):**
  - batch valid ~65% (the slow mechanism-off control may leave trials unresolved);
  - level 2 met ~25% (the control must show over-grazers taking over in evenly spread grass, and the pilot showed
    only a slow drift there);
  - level 1 met ~15%;
  - DILEMMA ~35% (several gatherers share each cluster and the over-grazer moves on, so the cost of a depleted
    patch falls more on others than in the grid, where it fell on the over-grazer);
  - screen passed (level 2 met and DILEMMA) ~10%.

  This is below the ~20% futility guide for the combined pass. It is run anyway because the user approved it, it
  takes about an hour of CPU, and each part decides something: level 2 without a dilemma closes restraint as the
  easy case in PredPreyGrass too, and a dilemma without level 2 says the commons is real but not solved by patches.
- **Where:** new module `predpreygrass/evolutionary/continuous_space/restrained_grazing_screen/`. Grass: a frozen
  copy of `non_evolutionary/continuous_space/deer_stag_hunt/grass.py` (tested to be identical except its import),
  chosen over the continuous-traits module's grass because its "grazed" mode has graded biomass, logistic regrowth,
  bites, die-back and cluster collapse, the closest PredPreyGrass analogue to Pepper & Smuts' plants. Gatherers:
  `world.py`; runner and verdicts: `screen.py`; tests of the world's rules and the verdict logic:
  `tests/test_screen.py`.

## World

- **Grass** (deer_stag_hunt defaults, "grazed"): 800 × 800 torus, 100 patches in 20 clusters (spread 24); biomass
  b in [0, 1] grows by 0.0187 (b + 0.01)(1 − b) per step; a bite takes at most 0.1; a patch kept below 0.5 (mature)
  for 400 steps dies back and re-seeds next to a mature patch of its cluster; a cluster with no mature patch
  collapses and regrows elsewhere after 400 steps. Patches start whole.
- **Grazing:** each patch is bitten each step by the closest gatherer within 12 units for which the patch is above
  that gatherer's stop level (ties by index), taking min(0.1, b − stop). With all stop levels at the stubble this is
  exactly `Grass.advance` (tested).
- **Stop levels (the heritable trait):** restrained 0.6 (a bitten patch stays mature: no die-back, no collapse);
  over-grazer 0.2 (PredPreyGrass's stubble).
- **Gatherers:** each step a gatherer heads for the nearest patch within 267 units (all directions) that is above
  its stop level and not occupied by a closer gatherer within reach; within 12 units it stays and grazes; with no
  such patch it searches (speed 6, heading noise sd 0.3 rad). Energy: + 2 × biomass eaten (cap 16), − 0.0016 resting,
  − 0.00094 per unit of speed; death at 0. Birth at energy ≥ 7: the parent pays 3, the child starts with 2, 32 units
  from the parent in a random direction, of the parent's type (other type with probability μ). No population cap.
- **Calibration (disclosed):** the gatherers use deer_stag_hunt's deer constants (the grass eater of this grass
  model). A pilot with the predator's constants (costs about 3 times higher, threshold 12) gave no viable
  population: restrained populations fell to a few gatherers and over-grazers died out within 2,000 steps. With deer
  constants (pilot, 2 seeds each, 20,000 steps): pure restrained about 110 gatherers (clustered) and 120 (even);
  pure over-grazers about 20 (clustered) and 58 (even); mixed starts drifted slowly. No other setting was tried.
  The gatherers stand for humans in name only: their energetics are a grazer's.
- **Mechanism-off control:** grass spread evenly (clustered off, so no dispersal or cluster collapse), as the
  uniform world was in Pepper & Smuts and EvolvedCooperation steps 1-2.
- Offspring next to the parent only (PredPreyGrass's rule); random placement is not tested here.

## Part A: invasion trials

25 burn-ins per arm (40 gatherers of the resident type, 30,000 steps, μ = 0), 40 trials each (1,000 per arm). A
trial switches one random gatherer to the other type and runs (μ = 0) until either type is gone, the population
dies out, or 400,000 steps (unresolved).

| Arm | Grass | Resident | Stop levels (restrained label, over label) |
| --- | --- | --- | --- |
| D_P | clustered | restrained | 0.6, 0.2 |
| D_N (neutral label) | clustered | restrained | 0.6, 0.6 |
| D_W (control) | even | restrained | 0.6, 0.2 |
| D_NW (neutral, control) | even | restrained | 0.6, 0.6 |
| R_P | clustered | over-grazer | 0.6, 0.2 |
| R_N (neutral label) | clustered | over-grazer | 0.2, 0.2 |

ρ = fixed / trials. Comparisons: one-sided permutation tests that permute burn-ins (the unit) between two arms,
10,000 permutations, rng seed 0, p = (hits + 1) / 10,001.

## Part B: maintenance with recurrent mutation

μ = 0.01 per birth, 100,000 steps, 20 runs per arm and start. Starts: common (36 restrained, 4 over-grazers), rare
(4, 36). Arms: M_P (clustered; common and rare), M_W (even grass, control; common), M_N (clustered, neutral labels;
common, reported). Counts every 100 steps. D share over the second half (d_long) and the last 1/20 (d_end).
Keeps over-grazers down: alive, mean population over the second half ≥ 40, final population ≥ 20, d_long ≤ 0.25
and d_end ≤ 0.25. Takeover: alive, d_long ≥ 0.75 and d_end ≥ 0.75.

## Part C: lifetime payoff of over-grazing (dilemma test)

25 fresh burn-ins per arm (as in part A), 40 trials each. A trial picks a random gatherer and runs two copies of the
burned-in world with the same trial seed: one with that gatherer switched to the other type, one without. Each runs
until that gatherer dies, at most 30,000 steps. Measure: its births after the switch, switched minus unswitched;
mean and 95% interval from 10,000 bootstrap resamples of burn-ins. Arms: L_D_P (over-grazer into restrainers,
clustered; registered), L_D_W (even grass, reported), L_R_P (restraint into over-grazers, reported), L_D_N
(neutral label, must give exactly 0 in every pair).

Within-group measure (registered for L_D_P): a gatherer's group is the cluster of the nearest grass patch within 48
units (two cluster spreads) at the switch. In the switched run the focal gatherer and its group-mates are followed
until all have died (cap 30,000 steps); measure: the focal gatherer's births minus its group-mates' mean births
after the switch, over trials with group-mates; interval as above. Unclustered grass has no groups.

## Verdicts

- **Level 2 MET** = I2 and M2 and C:
  - I2: ρ(D_P) < ρ(D_N), p < 0.01;
  - M2: M_P common keeps over-grazers down in ≥ 15 of 20 runs;
  - C (mechanism-off control): ρ(D_W) > ρ(D_NW), p < 0.01, and M_W takeover in ≥ 15 of 20 runs.
- **Level 1 MET** = I1a and I1b and M1 and C:
  - I1a: ρ(R_P) > ρ(R_N), p < 0.01, and ρ(R_P) > 1/N (N = resident population at the switch);
  - I1b: ρ(R_P) > ρ(D_P), p < 0.01;
  - M1: M_P rare keeps over-grazers down in ≥ 15 of 20 runs.
- **Dilemma** (L_D_P): DILEMMA if the self-difference interval is above 0 (over-grazing raises the gatherer's own
  lifetime offspring) and the within-group interval is above 0 (it ends ahead of its cluster-mates);
  NO_LASTING_COST if the self-difference interval is at or below 0; otherwise UNRESOLVED. (No Price decomposition
  here; the within-group measure stands in for EvolvedCooperation step 3's P1.)
- **Screen passed** = level 2 MET and DILEMMA. Only then would a learning version be proposed (which needs the
  user's approval).

## Validity (checked before the verdicts)

- V1: per trial arm, ≥ 20 of 25 burn-ins alive, ≤ 5% of trials unresolved and ≤ 5% of trials ending with the
  whole population extinct.
- V2: neutral arms D_N, D_NW, R_N: 0.25/N ≤ ρ ≤ 4/N.
- V3: M_W common: ≤ 5 of 20 runs extinct.
- V4: lifetime arms: ≥ 20 of 25 burn-ins alive, ≤ 5% of focal gatherers and ≤ 5% of group-mates still alive at
  the cap.
- V5: L_D_N: switched and unswitched births equal in every trial.
- Level 2 is INVALID if V1 fails for D_P, D_N, D_W or D_NW, V2 for D_N or D_NW, or V3; level 1 likewise with R_P,
  R_N, D_P, D_W, D_NW and R_N's V2; the dilemma verdict is INVALID if V4 fails for L_D_P, V5 fails, or L_D_P has no trial with group-mates. An invalid
  part is reported, not rerun with changes.

## Seeds

Burn-ins 7.0e9 + 1e7 × arm + 1,000 × b; trials burn-in seed + 1 + k; maintenance 7.5e9 + 1e7 × arm + 1e6 × start +
s; lifetime 8.0e9 + 1e7 × arm + 1,000 × b. The pilots used other seeds (9e5 range and 1.2e8 range).

## Pilots (disclosed)

- Viability pilot (seeds 900,000-900,001): described under Calibration.
- Timing pilot (seeds in the 1.2e8 range, one task of each kind, code before the review fixes): stopped after 15
  minutes to free the cores. Maintenance and lifetime tasks finished in under 3 minutes; trial tasks (burn-in plus
  40 trials) were still running at 15 minutes. Its outcomes were buffered and never seen.

## Budget and stops

One batch, expected about 1 to 3 hours on 30 cores (timing pilot below); hard kill at 10 hours, enforced while
waiting. No reruns with changed settings. Any
next step (a learning version, another grass setting) needs the user's approval.

## Run

```
.conda/bin/python -m predpreygrass.evolutionary.continuous_space.restrained_grazing_screen.screen --out predpreygrass/evolutionary/continuous_space/restrained_grazing_screen/data/screen
```
