# Restrained grazing screen (PredPreyGrass grass, rule-based gatherers)

**Status: CLOSED 2026-12-13. NOT PASSED (2026-12-12)** ([PREREG.md](PREREG.md), [RESULTS.md](RESULTS.md) section 1). Both cooperation verdicts
are invalid (neutral trials too slow to resolve) and their maintenance bars were missed too; the dilemma test was valid and shows
that over-grazing costs the over-grazer its own births (−0.34), so restraint is the easy case here.

A CPU-only screen, before any training: do gatherers that leave grass standing (stop biting at biomass 0.6) hold
against over-grazers (stop at 0.2) in PredPreyGrass's own grass, and does over-grazing pay the individual there (a
real dilemma)? It ports EvolvedCooperation `ecological_models/restrained_grazing` (Pepper & Smuts 2000), where
restraint was maintained and spread from rare on small plant patches, but paid the restrainer over its life
(closer to the easy case).

- Grass: frozen copy of `non_evolutionary/continuous_space/deer_stag_hunt/grass.py` in "grazed" mode (logistic
  biomass, bites, die-back, cluster collapse, dispersal).
- Gatherers (`world.py`): a fixed foraging rule, PredPreyGrass energy and birth rules with the deer's constants
  (the predator's constants gave no viable population in a pilot), one heritable trait (stop level), mutation.
- Tests (`screen.py`): single-mutant invasion trials with neutral-label baselines, maintenance under mutation,
  a mechanism-off control (grass spread evenly), and the lifetime payoff of over-grazing (same gatherer switched vs
  unswitched) plus its edge over its cluster-mates.

```
.conda/bin/python -m predpreygrass.evolutionary.continuous_space.restrained_grazing_screen.screen --out <dir>
.conda/bin/python -m pytest predpreygrass/evolutionary/continuous_space/restrained_grazing_screen/tests
```

Results: [RESULTS.md](RESULTS.md).
