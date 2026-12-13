# Restrained grazing screen: results

## 0. Pilots (2026-12-12, before registration)

- Viability with the predator's energy constants (2 seeds, 20,000 steps): restrained populations fell to a few
  gatherers; pure over-grazers died out within 2,000 steps (clustered and even grass). Not viable; not used.
- Viability with the deer's constants: pure restrained about 110 (clustered) and 120 (even); pure over-grazers about
  20 (clustered) and 58 (even); mixed 20/20 starts drifted slowly over 20,000 steps. Mean lifespan about 2,000 steps.
- Timing pilot: see PREREG.md.

## 1. The registered batch (2026-12-12): NOT PASSED

Registered in [PREREG.md](PREREG.md) (commit 1efd8a15). Run 16:43 to 22:10 (326 minutes, 30 workers), complete, with
the registered command. Raw output: `data/screen/` (`verdict.json`, `results.json`, `maintenance_series.json`).

### Verdicts

| Verdict | Result |
| --- | --- |
| Level 2 (once restraint is common, rare over-grazers are selected out) | **INVALID** (V1 fails for D_N, D_W, D_NW; V2 for D_N, D_NW) |
| Level 1 (restraint starting rare spreads and persists) | **INVALID** (V1 fails for D_W, D_NW; V2 for D_NW) |
| Dilemma (clustered grass) | **NO_LASTING_COST**: over-grazing costs the over-grazer |
| Screen passed (level 2 and a dilemma) | **No** |

### Dilemma test (valid)

Switching one gatherer, difference in its own later births (95% interval over burn-ins):

| Arm | Own births | Own births minus group-mates' mean |
| --- | --- | --- |
| Over-grazer among restrainers, clustered (registered) | −0.34 (−0.58 to −0.09) | +0.07 (−0.13 to +0.27) |
| Over-grazer among restrainers, even grass | −1.61 (−1.96 to −1.26) | no groups |
| Restrainer among over-grazers, clustered | +3.34 (+3.13 to +3.57) | +3.75 (+3.52 to +3.99) |
| Neutral label | 0 in every pair | +0.07 (−0.09 to +0.25) |

Restraint pays the restrainer here, whether it is common or rare. That is the easy case, as in EvolvedCooperation
`restrained_grazing` step 3.

### Invasion trials (validity failed, so descriptive only)

| Arm | Fixed of 1,000 | Unresolved at 400,000 steps | Valid |
| --- | --- | --- | --- |
| D_P: over-grazer among restrainers, clustered | 1 | 0 | yes |
| D_N: neutral label | 0 | 112 | no |
| D_W: over-grazer, even grass | 0 | 182 (174 trials reached half the population) | no |
| D_NW: neutral label, even grass | 0 | 145 | no |
| R_P: restrainer among over-grazers, clustered | 940 | 2 | yes |
| R_N: neutral label | 49 | 0 | yes |

Restrained populations hold about 110 to 120 gatherers with few births, so a neutral label needs longer than the limit to fix
or vanish: at most 5% of trials may be unresolved, and 11 to 18% were. With no fixed neutral trials there is no baseline for
the level 2 comparison. Over-grazer populations are small (about 22), so there trials resolved.

### Maintenance with mutation (20 runs per arm)

| Arm | Over-grazers kept down (needs 15) | Takeover | Mean over-grazer share, second half |
| --- | --- | --- | --- |
| Clustered, restraint common | 8 | 0 | 0.23 |
| Clustered, restraint rare | 2 | 0 | 0.44 |
| Even grass (control), restraint common | 0 | 6 (needs 15) | 0.65 |
| Neutral label, clustered | 5 | 0 | 0.25 |

So apart from validity, the bars for maintenance (8 and 2 of 20) and for the control (6 of 20) were also missed. The
over-grazer share with restraint common was about the same as that of a neutral label in the same time.

### Open puzzle

In even grass a lone over-grazer loses births, yet over-grazers rose to about 0.65 on average and 174 invasion trials
passed half the population. A single switched gatherer among restrainers does not show what happens at higher frequencies or
among its descendants; which of these matters was not tested.

### Prediction against outcome

| Prediction | Chance | Outcome |
| --- | --- | --- |
| Batch valid | ~65% | no, for the foreseen reason (slow trials) |
| Level 2 met | ~25% | not met (invalid) |
| Level 1 met | ~15% | not met (invalid) |
| DILEMMA | ~35% | no: NO_LASTING_COST |
| Screen passed | ~10% | no |

**Decision (registered):** no rerun with changed settings and no learning version. Only one extreme over-grazer was tested;
`restrained_grazing_map` (finished 2026-12-13, level 2 not shown) lets the stop level evolve over 32 layouts.

## 2. Closed (2026-12-13)

The user closed the grazing restraint line in PredPreyGrass on 2026-12-13, after `restrained_grazing_screen` (no dilemma) and
`restrained_grazing_map` (level 2 not shown: in the one suitable layout of 32, four of five over-grazers were not kept down). What stays:
in that layout restraint evolved and was kept in 18 of 20 runs against 0 of 20 in the control, as a mixture. Reopening needs the user.
