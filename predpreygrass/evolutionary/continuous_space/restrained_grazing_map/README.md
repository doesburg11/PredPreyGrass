# Restrained grazing over grass layouts

**Status (2026-12-13): hard stop; level 2 not shown (verdict INVALID).** One of 32 layouts (8 patches per cluster, spacing 270, children
near the parent) qualified. On fresh seeds restraint was kept in 18 of 20 evolving runs and lost in 20 of 20 in the control, but
the neutral trials did not finish, and four of five over-grazers were not kept below a quarter of the population, which rules out a
pass either way. [PREREG.md](PREREG.md), [RESULTS.md](RESULTS.md) section 2.

## Question

Is there a grass layout in PredPreyGrass where gatherers evolve grazing restraint although restraint costs the individual?
The grid model (EvolvedCooperation `restrained_grazing`) kept costly restraint only in a narrow band of layouts and only
against an extreme over-grazer; milder ones took over. So here the stop level (the biomass below which a gatherer does
not bite a patch) evolves freely, and five over-grazers are tested.

## Method

Rule-based gatherers on `deer_stag_hunt`'s "grazed" grass, the world of
[restrained_grazing_screen](../restrained_grazing_screen/README.md). 32 layouts: patches per cluster, cluster spacing, and
children near the parent or at random; controls regroup the same grass in four big clusters or spread it evenly. Stage A
maps the evolved stop level and the lifetime payoff of over-grazing, and a fixed rule picks at most three layouts; stage B
confirms on fresh seeds. CPU only, no learning.

- `fast.py`: compiled copy of the screen's world (tested equal with the same random draws; about 10 times faster).
- `layout.py`: worlds, measures, runner, verdicts.

## Run

```bash
M=predpreygrass.evolutionary.continuous_space.restrained_grazing_map.layout
.conda/bin/python -m pytest -q predpreygrass/evolutionary/continuous_space/restrained_grazing_map/tests
.conda/bin/python -m $M map --out <dir>
.conda/bin/python -m $M confirm --map <map dir> --out <dir>
```
