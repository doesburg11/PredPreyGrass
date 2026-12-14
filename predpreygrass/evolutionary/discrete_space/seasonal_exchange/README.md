# Hunters and gatherers with seasons and stored fruit

A predator needs both meat and fruit. Gatherers can store fruit in good times. When little fruit ripens, is sharing that reserve with a hunter worth enough to repay what it costs the giver?

**Registered 2026-12-14 ([PREREG.md](PREREG.md)), queued** behind the runs of [specialist_exchange](../specialist_exchange/README.md); it starts only if the screen with a wait of 200 steps there does not pass. Hard stop after it. Nothing evolves here:
whether cheaters are kept out is not tested.

## Method in short

- **World:** that of specialist_exchange: born hunters and gatherers, partners one of each, gifts on request.
- **New:** a year of 800 steps in which fruit and meat are plentiful in turn; a large store for fruit, not for meat; predators that gather fruit ahead; more fruit plants; a wait of 100 steps between births.
- **Comparison groups:** equally able predators with seasons, and specialists without seasons.
- **Measured:** the same request once granted and once refused, and the births of both predators counted until they die.

## Files

| File | What |
| --- | --- |
| [PREREG.md](PREREG.md) | Registered design, marks and reading of outcomes |
| [world.py](world.py) | The world, compiled with numba |
| [screen.py](screen.py) | The steps and the verdict |
| `tests/` | Tests of the world, the arithmetic and the verdict |
