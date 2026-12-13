# Rescue gifts when a saved predator competes for food

**Status: NOT PASSED, hard stop (2026-12-13; [PREREG.md](PREREG.md), [RESULTS.md](RESULTS.md)).** With all giving, the same food supported only 0.7 to 1.2%
more predators (2% needed). A gift was worth 2.3 to 3.1 times its cost where nobody else gave and 4.4 to 5.1 times where everybody did (4 needed in
both). Gifts mostly moved births from some predators to others.

**Second check, registered 2026-12-13 and running** ([PREREG_COMPETE.md](PREREG_COMPETE.md), `compete.py`): givers who help only predators in good standing, against
non-givers, half-givers and always-givers; approved by the user after the hard stop.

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
