# Hunters and gatherers

A predator needs both meat and fruit. If some are good at hunting and others at gathering, is food given to a partner of the other kind worth enough to repay what it costs the giver?

**Registered 2026-12-14 ([PREREG.md](PREREG.md)), running.** One screen, hard stop after it. Nothing evolves here: whether cheaters are kept out is not tested.

## Method in short

- **World:** that of [direct_reciprocity_two_foods](../direct_reciprocity_two_foods/README.md): two food stores, death when either is empty, births that need both, partners that can ask each other for food.
- **New:** every newborn is a hunter or a gatherer by chance; attempts at the own food succeed 97.5% of the time, at the other food 2.5%. Partners are one of each.
- **Comparison:** the same world where every attempt succeeds half the time.
- **Measured:** the same request once granted and once refused, and the births of both predators counted until they die.

## Files

| File | What |
| --- | --- |
| [PREREG.md](PREREG.md) | Registered design, marks and reading of outcomes |
| [world.py](world.py) | The world, compiled with numba |
| [screen.py](screen.py) | The steps and the verdict |
| `tests/` | Tests of the world, the arithmetic and the verdict |
