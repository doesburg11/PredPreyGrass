# Rescue gifts when a saved predator competes for food

**Status: NOT PASSED, hard stop (2026-12-13; [PREREG.md](PREREG.md), [RESULTS.md](RESULTS.md)).** With all giving, the same food supported only 0.7 to 1.2%
more predators (2% needed). A gift was worth 2.3 to 3.1 times its cost where nobody else gave and 4.4 to 5.1 times where everybody did (4 needed in
both). Gifts mostly moved births from some predators to others.

**Second check: NOT PASSED, closed (2026-12-13;** [PREREG_COMPETE.md](PREREG_COMPETE.md), RESULTS.md section 2, `compete.py`**).** Givers who help only predators in good standing, against
non-givers, half-givers and always-givers. When newborns inherit their parent's standing, a single non-giver took over in 0.6% of trials (neutral 1.9%; 9.8% with shuffled standing). But giving lasted in
none of the 40 runs in which non-givers kept arising by mutation; one likely part of the reason is that the registered rules do not let standing recover once nobody is in good standing.

**Pilot of a repaired standing rule: STOP, closed for good (2026-12-13;** [PILOT_REPAIR.md](PILOT_REPAIR.md), RESULTS.md section 3**).** With standing that can be regained, giving lasted in 1 of 28 runs
(14 needed), although non-giving was clearly lower than with shuffled standing (58% against 83%).

## Question

[rescue_gift_screen](../../non_evolutionary/continuous_space/rescue_gift_screen/) found, on paper and for one predator at a time, that food given
to a predator close to starving can be worth more than 4 times its cost when births are far apart. That left out that a saved
predator eats food others need. Does the value survive, and do gifts let the same food support more predators?

## Method

Rule-based predators on a square without edges, living on food that arrives at a fixed rate; energy rules of PredPreyGrass, cost
and catch energy measured in its recorded plays. No learning, and in the first check nothing evolves: all predators give, or none. In the second, the type is inherited and may mutate.

- `world.py`: the world (compiled).
- `screen.py`: populations with and without gifts; the same moment with and without one gift; verdict.

## Run

```bash
.conda/bin/python -m pytest -q predpreygrass/evolutionary/continuous_space/rescue_gift_simulation/tests
.conda/bin/python -m predpreygrass.evolutionary.continuous_space.rescue_gift_simulation.screen --out <dir>
```
