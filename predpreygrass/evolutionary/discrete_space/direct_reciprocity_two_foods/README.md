# Direct reciprocity with two necessary foods

A predator needs both meat and fruit, and neither replaces the other. Does that make a gift worth much more to a hungry partner than it costs the giver, and can giving
that depends on the partner's last act then hold out against cheaters?

**First run: not passed, 2026-12-14, at stage 1 ([RESULTS.md](RESULTS.md)); giving was never tested.** Without giving, populations with newborns on a random cell kept swinging
below the registered minimum of 50 predators (229 of 240 runs; 0 of 240 with newborns next to the parent); none died out. Hard stop. Registered 2026-12-13 ([PREREG.md](PREREG.md)).

**Second run, on a grid four times as large ([PREREG2.md](PREREG2.md), [addendum](PREREG2_ADDENDUM.md)): not passed, 2026-12-14, at stage 2 ([RESULTS.md](RESULTS.md)).** The world lasts. A gift was worth 1.3 to 1.6 times
its cost in births where everybody gives and 2.1 to 2.6 times where nobody does (3 needed), and favours were not shown to come back often enough to repay the cost. Whether giving lasts against cheaters was not tested. Hard stop.

**Third run, a call for help heard within 15 cells ([PREREG3.md](PREREG3.md)): not passed, 2026-12-14, stopped halfway ([RESULTS.md](RESULTS.md)).** With today's limits more calls were later followed by one the other way (53 to 55%), but that was
not shown to repay the cost of giving, nor was it with a larger surplus. Hard stop.

## Method in short

- **World:** a simplified [predator_bands](../../../non_evolutionary/discrete_space/predator_bands/): one parent per birth, no sexes, no bands, no sharing by rule, no learning. A grid of 100 x 100 cells with
  about 200 predators, prey that graze and flee, and fruit plants.
- **Two stores:** upkeep takes the same from both; death when either is empty; a birth needs enough of both.
- **Partners:** two unattached neighbours become partners and stay near each other. Who is short of a food can ask its partner; the partner's inherited traits decide.
- **Control:** givers see what another pair's partner did, not their own.
- **Three stages,** each ending the line if it fails: (1) does the population last without giving, (2) is a gift worth at least 3 times its cost and returned often enough,
  (3) does giving last, and spread, while cheaters keep arising.

## Files

| File | What |
| --- | --- |
| [PREREG.md](PREREG.md) | Registered design, bars and verdict rules |
| [PREREG2.md](PREREG2.md) | Second registration: the same on a grid of 200 x 200 |
| [PREREG3.md](PREREG3.md), [call.py](call.py) | Third registration and its screen: a call for help |
| [RESULTS.md](RESULTS.md) | Outcome, per bar and setting |
| [world.py](world.py) | The world, compiled with numba |
| [screen.py](screen.py) | The three stages and their verdicts |
| [analysis/dips.py](analysis/dips.py) | Check after the verdict: when the dips in numbers come |
| `tests/` | Tests of the world, the arithmetic and the verdict |
