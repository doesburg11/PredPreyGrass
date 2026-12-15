# Hunters and gatherers

A predator needs both meat and fruit. If some are good at hunting and others at gathering, is food given to a partner of the other kind worth enough to repay what it costs the giver?

**Not passed, 2026-12-14, stopped halfway ([RESULTS.md](RESULTS.md)).** Where everybody gives, a gift was worth 2.2 to 2.4 times its cost in births and half of the requests were later followed by one the other way. That was not shown to repay
the cost (estimates just above zero, limits on both sides of it). Specialists did do better than equally able predators (1.3 to 1.5 times, 37 to 38%). Hard stop. Nothing evolves here: whether cheaters are kept out was not tested.
Registered in [PREREG.md](PREREG.md).

**Second screen, with 200 steps of waiting after each birth ([PREREG2.md](PREREG2.md)): not passed, 2026-12-15, stopped halfway ([RESULTS.md](RESULTS.md#second-screen-a-wait-of-200-steps-between-births-2026-12-15)).** Gifts were now repaid by
the rough guide, but giving was no longer shown to cost anything, so no dilemma is shown. The wait lowered both the cost and the benefit of a gift; that it helps on balance was not shown. Hard stop.
**Comparison, equal predators with the same wait ([PREREG3.md](PREREG3.md)), 2026-12-15: specialists did better**, mainly through a lower cost to the giver. Among equal predators that wait, giving cost the giver and was not repaid by the rough guide.
All three screens are done; hard stop.

## Method in short

- **World:** that of [direct_reciprocity_two_foods](../direct_reciprocity_two_foods/README.md): two food stores, death when either is empty, births that need both, partners that can ask each other for food.
- **New:** every newborn is a hunter or a gatherer by chance; attempts at the own food succeed 97.5% of the time, at the other food 2.5%. Partners are one of each.
- **Comparison:** the same world where every attempt succeeds half the time.
- **Measured:** the same request once granted and once refused, and the births of both predators counted until they die.

## Files

| File | What |
| --- | --- |
| [PREREG.md](PREREG.md) | Registered design, marks and reading of outcomes |
| [RESULTS.md](RESULTS.md) | Outcome, per mark |
| [world.py](world.py) | The world, compiled with numba |
| [screen.py](screen.py) | The steps and the verdict |
| [PREREG2.md](PREREG2.md), [wait.py](wait.py) | Second registration and its screen: a wait between births |
| [PREREG3.md](PREREG3.md), [equal_wait.py](equal_wait.py) | Third registration: equal predators with the same wait, for comparison |
| `tests/` | Tests of the world, the arithmetic and the verdict |
