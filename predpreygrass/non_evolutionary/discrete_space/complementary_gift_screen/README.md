# Gifts in the two-food world: a payoff screen

In [predator_bands](../predator_bands/) a predator needs meat and fruit, and neither replaces the other. Is a gift of one food,
from a predator with spare to a neighbour that is short, worth at least 3 times what it costs the giver, and how often could a
predator give? Measured on the trained predators of that module: the same episode is continued with and without one gift, and
births are compared. No training, no evolving traits.

**Status: registered 2026-12-13, amended once before the run ([PREREG.md](PREREG.md)); run pending.**

## Method in short

- **World:** the viable setting of `predator_bands` (5 bands; by rule 60% of meat and 30% of fruit goes to band-mates within 5
  cells), two trained models, 400 episodes each. A world without sharing is reported next to it.
- **Gift:** 2 units of meat or fruit from a predator holding at least 5 of it to a predator within 3 cells that is running out
  (below 1) or short (1 to below 3). Four cells: two foods, two levels of need.
- **Benefit and cost:** births of receiver and giver in the next 300 steps, with the gift against without.
- **Bars:** benefit at least 3 times the cost, cost at least 0.01 births, a predator can give in at least 5% of its steps,
  stable in 95 of 100 resamples of episodes, and the same direction in each model alone.
- **Also counted, no bar (added before the run):** how often two predators within 3 cells could swap, one holding at least 5
  meat and less than 3 fruit, the other the reverse. No swap is simulated.

## Files

| File | What |
| --- | --- |
| [PREREG.md](PREREG.md) | Registered design, bars and verdict rules |
| [engine.py](engine.py) | Episodes, saved states, givers and receivers, the gift |
| [screen.py](screen.py) | The run, the registered arithmetic and the verdict |
| `tests/` | 36 tests: exact continuation from a saved state, the gift, counts, bars, resamples, verdict, the files of a run |
| `data/screen/` | Raw output of the run |

The trained models are local files (`predator_bands/runs/`, not in git).
