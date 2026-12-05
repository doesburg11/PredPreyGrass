# aging_continuous: results

## 1. Life tables with frozen base policies (2026-12-04)

**Question:** how long do animals live in the base world, and what do the four
aging rules do to deaths, births and eating when the policies stay the same?

**This is a measurement, not a test.** Nothing was predicted in advance. The
policies are those of base run BE-01 (3,000 iterations, trained without aging),
frozen; they cannot see age and never met an aging world in training.

**Runs:** 100 episodes each (seeds 0-99, stochastic actions), with
[measure_lifespans.py](measure_lifespans.py): `base` (no aging) and `AGING`
([config/config_env.py](config/config_env.py)). Summaries:
[analysis/results/lifespans_base.json](analysis/results/lifespans_base.json) and
[analysis/results/lifespans_aging.json](analysis/results/lifespans_aging.json).
Ages are in physics steps (8 per decision; an episode lasts at most 8,002).
Survival ages allow for animals still alive at the end of an episode
(Kaplan-Meier) and leave out the initial animals that started with a drawn age.

### 1.1 Base world: the lifespans the settings were scaled to

| | Predators | Prey |
|---|---:|---:|
| Mean number alive | 11.3 | 15.9 |
| Deaths: caught / starved | - / 100% | 97.4% / 2.6% |
| Age that 75% reach | 914 | 38 |
| Age that 50% reach | 2,130 | 153 |
| Age that 25% reach | 4,271 | 418 |
| Age that 10% reach | 7,231 | 724 |
| Parent's age at a birth, median | 1,547 | 261 |
| Births per life (of those that died) | 0.65 | 0.98 |
| Died without offspring | 69% | 63% |

Predators and prey both coexisted to the end in 73 of 100 episodes; prey went
extinct in the other 27.

Predators already die at a steady rate from starvation, with a long tail: one in
ten lives close to a whole episode. With 100 physics steps as a human year, that
tail reaches about 72 "years", which is why the `AGING` settings use that scale.

### 1.2 With aging on

| | Predators, base | Predators, aging | Prey, base | Prey, aging |
|---|---:|---:|---:|---:|
| Mean number alive | 11.3 | 10.1 | 15.9 | 18.7 |
| Deaths: caught | - | - | 97.4% | 91.7% |
| Deaths: starved | 100% | 83.7% | 2.6% | 3.9% |
| Deaths: old age | - | 16.3% | - | 4.4% |
| Age that 50% reach | 2,130 | 2,784 | 153 | 194 |
| Age that 25% reach | 4,271 | 4,965 | 418 | 481 |
| Age that 10% reach | 7,231 | 6,705 | 724 | 852 |
| Parent's age at a birth, median | 1,547 | 2,240 | 261 | 314 |
| Births per life (of those that died) | 0.65 | 0.60 | 0.98 | 0.94 |

Both species coexisted to the end in 93 of 100 episodes (prey extinct in 6,
predators in 1).

- **Deaths of old age happen, and mostly late.** One in six predator deaths is of
  old age, at a median age of 5,850 (half between 4,553 and 6,799). Starvation
  remains the main cause of death for predators, and being caught for prey.
- **Fewer predators reach a very old age** (10% reach 6,705, against 7,231), while
  more reach middle age (50% reach 2,784, against 2,130).
- **Births come later:** the median parent is about 700 steps older, as expected
  with no births before age 1,500.

### 1.3 What predators of each life stage eat

| Life stage (age) | Share of predator time | Share of energy eaten | Energy eaten per 1,000 steps | Catches per 1,000 steps |
|---|---:|---:|---:|---:|
| Immature (under 1,500) | 42.5% | 42.5% | 12.1 | 5.2 |
| Fertile (1,500-3,500) | 33.4% | 36.0% | 13.0 | 5.6 |
| Fertility declining (3,500-5,000) | 15.3% | 15.8% | 12.5 | 5.4 |
| Post-fertile (5,000 and over) | 8.8% | 5.7% | 7.8 | 3.3 |

A post-fertile predator ate about 60% of what a fertile one ate per step. The
post-fertile were present 8.8% of predator time and took 5.7% of the food. The
measurement does not separate the three causes (satiation, slower top speed, and
which predators survive to that age).

### 1.4 Limits

- **The comparison with the base is not clean.** Besides the four rules, the aging
  runs start with animals of mixed ages, the base runs with everyone at age 0. The
  higher coexistence (93 against 73 of 100) and the longer middle lifespans are
  not attributed to any one rule.
- **Policies were not trained for this world.** What trained policies would do
  (for example whether the old still hunt) is not shown.
- **Episodes are short for predators.** An episode is 8,000 physics steps, so the
  oldest ages are seen mainly in animals that started the episode already old.
- **One checkpoint.** All numbers come from a single trained run (BE-01).
- **Prey aging hardly bites.** More than nine in ten prey are caught, mostly young,
  so few live to the ages where the rules act.

### 1.5 Checks

- With every aging setting off, the environment replays the base environment bit
  for bit ([tests/test_regression.py](tests/test_regression.py)).
- 85 tests pass, 37 of them for the aging rules
  ([tests/test_aging.py](tests/test_aging.py)).
- An independent review (Codex) found six defects in the first version, all fixed
  before these numbers were produced: a death of old age could overwrite an
  episode ending that was already decided; starvation ages were one step short;
  time per life stage was counted per decision, not per physics step; a rounding
  error in the survival ages; an overflow for extreme mortality settings; and
  births per life counted initial animals whose earlier life was not observed.
