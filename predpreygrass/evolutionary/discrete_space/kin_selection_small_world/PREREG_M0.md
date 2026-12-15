# Pre-registration: M0, a small PPG world for kin selection (2026-12-15)

Approved by the user ("agree budget, start M0 small world"; goals in
[GOALS_KIN.md](../eco_evolutionary_kin_selection/GOALS_KIN.md)). Attempt 1 of at most 3. Nothing here helps anyone: M0 only checks that
the world can carry the later tests.

## Why

Level 1 and 2 need many trials in which a rare type either dies out or takes over. In the 200 x 200 world (about 475 predators with
ageing) one neutral takeover takes about an hour, so the tests could not finish. Help by place also needs neighbours to be relatives.

## Exploration seen before registering (seed 41, policy 43, one run per size, 4,000 steps, not a test)

| World | Predators | Prey | Founder lineages left | Mother's age at birth (steps) | Steps/s (1 thread, loaded machine) |
|---|---|---|---|---|---|
| 50 x 50 (scale 2) | ~77 | ~83 | 19 -> 3 | ~144 | ~6 |
| 75 x 75 (scale 3) | ~173 | ~191 | 47 -> 5 | ~151 | ~6 |
| 100 x 100 (scale 4) | ~310 | ~330 | 77 -> 5 | ~148 | ~6 |

All persisted. Speed hardly depends on size, so the smallest is chosen: **scale 2 (50 x 50)**.

## Design (`m0.py`, `m0_runs.py`)

- World: keyed discrete PPG world, scale 2, original rules (no ageing: the help will be by fertile adults), predators inheriting their
  moving network (sigma 0.03, trained start), prey on a frozen trained policy.
- 5 policies (43-47) x 4 seeds (10000 + 100 x policy index + i) x 2 placements: newborns **near the mother** (original rule) and
  **scattered** (on a random free cell; the control for help by place). 40 runs, 1,500 burn-in steps + 30,000 steps each, 20 workers of
  one thread. Halfway after seeds 0-1.
- **Growth trials** (the user's decision, 2026-12-15: the growth of a rare lineage over a fixed time replaces full takeover, rho_C > 1/N,
  for this line): every 150 steps (about one generation) a newborn becomes a neutral marker; its carriers (itself and descendants) are
  followed for 750 steps (about 5 generations). Outcome per marker: the carriers' share of all predators at 750 steps, relative to 1/N at
  its start (1 = kept its share; recorded also at 150 and 300). Several markers run at once, each with its own carriers.
- Described only: full-takeover trials one after another (lost / fixed / censored at 15,000 steps) and the time back to the common
  ancestor of all living predators, every 2,500 steps.
- Relatedness of neighbours every 2,500 steps: pairs within 3 cells (the view), shared ancestor 500 steps back, against all pairs:
  r = (p_near − p_all) / (1 − p_all).

## Checks (all must be met for M0 to pass)

| Check | Met if |
|---|---|
| P1 predators persist | at least 18 of 20 runs per placement reach the end with both species alive |
| P2 the growth test has power | with the **world** as the unit (markers in one world are not independent): from the per-world mean growth at 750 steps of the near-mother runs (mean m, sd s of the world means), worlds needed per arm to detect a 20% difference in mean growth between two arms (two-sided 5%, 80% power: 2 x 2.80² x s² / (0.2 m)²) at most the worlds per arm one night gives at the measured core-seconds per world (all attempted worlds' time counted, extinct ones included; 28 one-thread workers x 10 hours / 4 arms); at least 5 worlds and 30 markers |
| P4 neighbours are related by place | mean r near mother at least 0.10; mean r scattered at most 0.03; paired difference (near − scattered, per policy and seed) with bootstrap 95% interval above 0, from at least 18 pairs |

(P3 and P5, about full takeover, were dropped with the switch to growth trials, before any run.)

The power calculation uses whole worlds, so the correlation of markers within a world is kept. It assumes the later tests run worlds of
the same length with as many markers per world, and that the helper arm varies between worlds about as much as the neutral one; both are
assumptions to check there.

**Halfway rule** (after 20 runs, seeds 0-1): stop, M0 not passed, if P1 can no longer be met in either placement, or projected worlds
per arm are below half of those needed.

**Described**: mean growth at 150, 300 and 750 steps (a neutral marker need not keep exactly 1: a newborn's prospects differ from the
average predator's), share of markers with no carriers at 750; full-takeover trials resolved and censored; time back to the common
ancestor; predators; steps per second; growth markers in the scattered runs.

## Reading fixed in advance

- Passed: the 50 x 50 world carries M1 (Hamilton's rule measured for a costly help) and later growth tests of levels 1 and 2.
- P2 not met: attempt 2 with a longer horizon or more markers per world, or a smaller world.
- P4 not met: at the registered depth (500 steps) and view, neighbours are not related enough, or the scattered control keeps some
  relatedness, or too few pairs remain; this is spatial assortment at that depth, not kinship in general. Attempt 2 would change birth
  placement or the world size.

## Predictions

| Check | Chance met |
|---|---|
| P1 | ~90% |
| P2 | ~60% (rough: about 200 markers per world average out much of the noise; about 360 worlds per arm per night) |
| P4 | ~80% |
| M0 passed | ~45% |

The earlier "M0 ~70%" (GOALS_KIN.md) was for M0 within its 3 attempts.

## Codex review (2026-12-15)

Found: censoring could never happen (cap 40,000 beyond the 30,000-step window), and throughput could pass on quick losses with no
takeover ever finishing. Fixed: cap 15,000, and P5 (takeover time from the common-ancestor time). Also toned down the 1/N comparison and
the P4 reading, and added deterministic tests (carrier dying in a birth step, fixation on a birth step, loss, censoring at the cap,
ancestor depth, TMRCA).

After the review, the user chose growth trials instead of full takeover; the design was changed before any run (this version).

## Run

```
systemd-run --user --unit m0 -p WorkingDirectory=/home/doesburg/Projects/PredPreyGrass-kin-ks00-02 \
  -E PYTHONPATH=/home/doesburg/Projects/PredPreyGrass-kin-ks00-02 -E OMP_NUM_THREADS=1 \
  /home/doesburg/Projects/PredPreyGrass/.conda/bin/python -u -m predpreygrass.evolutionary.discrete_space.kin_selection_small_world.m0_runs \
  --runs-dir /home/doesburg/Projects/PredPreyGrass/predpreygrass/non_evolutionary/discrete_space/base_environment_discrete/runs \
  --out predpreygrass/evolutionary/discrete_space/kin_selection_small_world/data/m0 --workers 20
```
