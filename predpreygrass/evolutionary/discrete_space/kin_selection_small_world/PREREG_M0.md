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
- Neutral trials, one after another in each world: a newborn becomes the marker; the trial ends when no living predator carries the mark
  (lost), all do (fixed), or after 15,000 steps (censored; inside the 30,000-step window, so stuck trials show). The trial still running when the world ends is not counted.
- Every 2,500 steps: the time back to the most recent common ancestor of all living predators (TMRCA; about how long a neutral
  takeover takes; "not coalesced" when more than one founder line is alive).
- Relatedness of neighbours every 2,500 steps: pairs within 3 cells (the view), shared ancestor 500 steps back, against all pairs:
  r = (p_near − p_all) / (1 − p_all).

## Checks (all must be met for M0 to pass)

| Check | Met if |
|---|---|
| P1 predators persist | at least 18 of 20 runs per placement reach the end with both species alive |
| P2 trials finish in time | resolved trials (lost or fixed) per core-second in the near-mother runs, projected to one night (28 one-thread workers, 10 hours) and split over 4 arms: at least 2,000 per arm |
| P3 trials do not hang | censored trials at most 5% of finished trials (near-mother runs) |
| P5 takeovers finish | mean TMRCA (near-mother runs, snapshots from 10,000 steps after burn-in on; "not coalesced" counts as longer than any bar) at most 15,000 steps |
| P4 neighbours are related by place | mean r near mother at least 0.10; mean r scattered at most 0.03; paired difference (near − scattered, per policy and seed) with bootstrap 95% interval above 0, from at least 18 pairs |

**Halfway rule** (after 20 runs, seeds 0-1): stop, M0 not passed, if P1 can no longer be met in either placement, or the projected P2
throughput is below 1,000 per arm.

**Described**: share of resolved trials that fixed, next to the mean 1/N at their start (a comparison only: with overlapping generations
and unequal energy a random newborn need not fix with chance exactly 1/N, and completed trials are a biased sample); mean
trial length, and of fixed trials; predators; steps per second; resolved trials in the scattered runs.

## Reading fixed in advance

- Passed: the 50 x 50 world carries M1 (Hamilton's rule measured for a costly help) and later the invasion tests.
- P2 not met only: the tests need a shorter criterion or a smaller world (attempt 2: scale 1, or the growth of a rare lineage over a fixed
  number of generations, which needs the user's approval since it departs from rho_C > 1/N).
- P5 not met: the coalescence screen failed. TMRCA is a proxy: it counts the common ancestor's age at the snapshot, including time
  after its line took over, so it can overstate how long a takeover takes; a miss does not by itself show that takeovers are too slow.
  Attempt 2 as for P2, or a direct measure of completed takeover times.
- P4 not met: at the registered depth (500 steps) and view, neighbours are not related enough, or the scattered control keeps some
  relatedness, or too few pairs remain; this is spatial assortment at that depth, not kinship in general. Attempt 2 would change birth
  placement or the world size.

## Predictions

| Check | Chance met |
|---|---|
| P1 | ~90% |
| P2 | ~50% (rough estimate from the exploration: about 1,200 per arm) |
| P3 | ~85% |
| P4 | ~80% |
| P5 | ~50% (exploration: 19 founder lines left 3 after 4,000 steps) |
| M0 passed | ~20% |

The earlier "M0 ~70%" (GOALS_KIN.md) was for M0 within its 3 attempts; attempt 1 alone is about 20%.

## Codex review (2026-12-15)

Found: censoring could never happen (cap 40,000 beyond the 30,000-step window), and throughput could pass on quick losses with no
takeover ever finishing. Fixed: cap 15,000, and P5 (takeover time from the common-ancestor time). Also toned down the 1/N comparison and
the P4 reading, and added deterministic tests (carrier dying in a birth step, fixation on a birth step, loss, censoring at the cap,
ancestor depth, TMRCA).

## Run

```
systemd-run --user --unit m0 -p WorkingDirectory=/home/doesburg/Projects/PredPreyGrass-kin-ks00-02 \
  -E PYTHONPATH=/home/doesburg/Projects/PredPreyGrass-kin-ks00-02 -E OMP_NUM_THREADS=1 \
  /home/doesburg/Projects/PredPreyGrass/.conda/bin/python -u -m predpreygrass.evolutionary.discrete_space.kin_selection_small_world.m0_runs \
  --runs-dir /home/doesburg/Projects/PredPreyGrass/predpreygrass/non_evolutionary/discrete_space/base_environment_discrete/runs \
  --out predpreygrass/evolutionary/discrete_space/kin_selection_small_world/data/m0 --workers 20
```
