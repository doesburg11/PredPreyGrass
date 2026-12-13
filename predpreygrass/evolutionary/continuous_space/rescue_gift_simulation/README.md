# Rescue gifts when a saved predator competes for food

**Status: pre-registered 2026-12-13 ([PREREG.md](PREREG.md)), not run yet.**

## Question

[rescue_gift_screen](../../non_evolutionary/continuous_space/rescue_gift_screen/) found, on paper and for one predator at a time, that food given
to a predator close to starving can be worth more than 4 times its cost when births are far apart. That left out that a saved
predator eats food others need. Does the value survive, and do gifts let the same food support more predators?

## Method

Rule-based predators on a square without edges, living on food that arrives at a fixed rate; energy rules of PredPreyGrass, cost
and catch energy measured in its recorded plays. No learning, and in this first check nothing evolves: all predators give, or none.

- `world.py`: the world (compiled).
- `screen.py`: populations with and without gifts; the same moment with and without one gift; verdict.

## Run

```bash
.conda/bin/python -m pytest -q predpreygrass/evolutionary/continuous_space/rescue_gift_simulation/tests
.conda/bin/python -m predpreygrass.evolutionary.continuous_space.rescue_gift_simulation.screen --out <dir>
```
