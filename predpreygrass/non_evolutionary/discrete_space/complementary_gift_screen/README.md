# Gifts in the two-food world: a payoff screen

In [predator_bands](../predator_bands/) a predator needs meat and fruit, and neither replaces the other. Is a gift of one food,
from a predator with spare to a neighbour that is short, worth at least 3 times what it costs the giver, and how often could a
predator give? Measured on the trained predators of that module: the same episode is continued with and without one gift, and
births are compared. No training, no evolving traits.

**Status: NOT PASSED (2026-12-14).** Registered 2026-12-13 and amended once before the run ([PREREG.md](PREREG.md)); results
in [RESULTS.md](RESULTS.md). Hard stop: anything further needs the user.

## Result in short

No cell cleared the bars. A gift of 2 units was followed by 0.29 to 0.95 more births of the receiver in the next 300 steps.

| Gift | Benefit (births) | Cost (births) | A predator could give in | Reading |
| --- | --- | --- | --- | --- |
| meat, receiver running out | 0.95 | 0.005 (not different from 0) | 6.1% of its steps | no cost shown |
| meat, receiver short | 0.73 | −0.08 (the giver had more births with the gift) | 20.8% | no cost shown |
| fruit, receiver running out | 0.52 | 0.09 | 1.8% (5% needed) | too seldom |
| fruit, receiver short | 0.29 | 0.04 | 12.2% | could not tell: bars met in 92 of 100 resamples (95 needed), one model without a cost |

- For meat, no cost to the giver was shown, which is consistent with mutual benefit (no dilemma) or with a cost too small
  to measure. Most meat gifts went from a male to a female, and those males had more births after giving (unregistered check).
- Two predators could swap meat for fruit in about 2% of predator-steps (counted only; no swap was simulated).
- Predators died for lack of one food while holding 5 to 15 units of the other.

## Method in short

- **World:** the viable setting of `predator_bands` (5 bands; by rule 60% of meat and 30% of fruit goes to band-mates within 5
  cells), two trained models, 400 episodes each. A world without sharing is reported next to it.
- **Gift:** 2 units of meat or fruit from a predator holding at least 5 of it to a predator within 3 cells that is running out
  (below 1) or short (1 to below 3). Four cells: two foods, two levels of need.
- **Benefit and cost:** births of receiver and giver in the next 300 steps, with the gift against without.
- **Bars:** benefit at least 3 times the cost, cost at least 0.01 births, a predator can give in at least 5% of its steps,
  the three bars met in at least 95 of 100 resamples of episodes, and in each model alone a benefit of at least 3 times the
  cost, both above 0, and the 5%.
- **Also counted, no bar (added before the run):** how often two predators within 3 cells could swap, one holding at least 5
  meat and less than 3 fruit, the other the reverse. No swap is simulated.

## Files

| File | What |
| --- | --- |
| [PREREG.md](PREREG.md) | Registered design, bars and verdict rules, with Amendment 1 |
| [RESULTS.md](RESULTS.md) | The run, the verdict against each criterion, what was reported next to it |
| [engine.py](engine.py) | Episodes, saved states, givers and receivers, the gift |
| [screen.py](screen.py) | The run, the registered arithmetic and the verdict |
| `tests/` | 36 tests: exact continuation from a saved state, the gift, counts, bars, resamples, verdict, the files of a run |
| [by_sex_check.py](by_sex_check.py) | Unregistered check after the verdict: intervals for the split by sex |
| `data/screen/` | Output of the run: `episodes.jsonl.gz`, `verdict.json`, `halfway.json`, `manifest.json`, `by_sex_unregistered.json` |

The trained models are local files (`predator_bands/runs/`, not in git).
