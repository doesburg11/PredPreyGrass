# Pre-registration: what is energy worth to a newborn neighbour? (screen before M1, 2026-12-16)

**Why this screen:** the paper comparison ([PAPER_M1.md](PAPER_M1.md)) showed no help clearing Hamilton's rule on paper, so M1 was not built.
Feeding a neighbour's young was the one help never measured for a fertile giver; the user chose to measure it first (2026-12-16).
Energy gifts between predators were worth about 0.9 to 3.1 times their cost in every earlier tested setting with PPG's births (births at an
energy threshold make energy worth about the same to giver and receiver). A newborn has 5 energy and starves after 33 steps without a catch,
so extra energy might be worth more to it than to an adult.

- **Goal:** level 2 (once help is common, rare non-helpers are selected out), then level 1 (rare helpers spread while non-helpers keep arising),
  through M1 (r x b > c measured for a costly help by place).
- **How:** if a gift to a newborn neighbour is worth enough more than it costs a fertile adult, help by place can pay among relatives (r 0.30
  in this world), and M1 can be designed around it. If not, the last untested energy help is closed, and only a change of ecology remains.
- **Where:** `PredPreyGrass/predpreygrass/evolutionary/discrete_space/kin_selection_small_world` (`newborn_value.py`, `nv_runs.py`), branch
  `research/kin-selection-ks00-02`, M0's world.

## Design

World: M0's, unchanged (keyed discrete world, 50 x 50, original rules without ageing, newborns next to their mother, predators inheriting their
network with sigma 0.03 from the trained one, prey frozen). No help gene. After 1,500 steps, 10 forks per world, one after another.

At each fork three copies run on for 750 steps (about 5 generations): the original; a **gift copy**, in which k eligible newborns get 2.5 extra
energy; a **cost copy**, in which k eligible adults lose 2.5 energy. Eligible newborn: at most 10 steps old, with an eligible adult within 3
cells. Eligible adult: at least 50 steps old, more than 2.5 energy, with a newborn of at most 10 steps within 3 cells (a possible helper by place;
in this world every adult is fertile, births come at an energy threshold of 12). k = max(1, eligible newborns // 2), at most the eligible adults,
equal in both copies; a few gifts per fork among about 75 predators, so help is rare. If no pair is eligible, the world steps on until one is.

Outcome of each predator alive at the fork: its descendants born after the fork (children, grandchildren, ...). Gain b per treated newborn = gift
copy minus original; loss c per treated adult = original minus cost copy. The copies share each animal's random numbers, so they differ only where
the energy change reaches. b and c are effects of moving energy, counted after competition with the other predators (but not split by
relatedness); not regressions on a gene.

Seeds: policies 43-47 x 8 seeds (seed 20000 + 100 x policy index + i), 40 worlds, in two halves of 20 (seeds 0-3, then 4-7).

If a copy dies out during a fork, that fork and the world's later forks are lost; its finished forks still count, and which copy died is
reported. If any fork is lost because only a treated copy (gift or cost) died while the original lived, the screen is **invalid** (dropping it
would bias b or c); in M0 no world died out in 40 runs of 31,500 steps.

## Checks (pooled over all treated predators of all finished forks, at 750 steps; intervals from 10,000 resamples of worlds; a resample with c ≤ 0 has no defined ratio and counts as failing N3)

| Check | Bar |
|---|---|
| N1 the cost is real | c > 0, interval wholly above 0 (a dilemma: the helper loses descendants) |
| N2 b/c reaches the corrected bar | b/c ≥ 8.8 (b (r - r_c) > c (1 - r_c) with r 0.30 from M0 and r_c 0.21 assumed from KS-03) |
| N3 b/c clearly above the bare bar | lower end of the b/c interval ≥ 3.3 (1 / r) |

Valid only with at least 36 of 40 worlds finished and at least 200 treated newborns and 200 treated adults. **Passed** = N1, N2 and N3 met.

**Halfway (after 20 worlds), kill rule:** stop if more than 4 worlds can no longer finish, if c's interval lies wholly below 0, or if b/c (with c
above 0) is below the bare bar 3.3.

Described, not tested: b, c and b/c at 200 steps; change in descendants of all other predators per gift and per loss; for adult-newborn pairs in
view, the share where the newborn descends from the adult and where both descend from one ancestor alive 500 steps earlier; energies at the
fork; k; predators.

## Reading fixed in advance

- Passed: M1 is designed around help to newborn neighbours (a gene for help, b, c and r as regressions, scattered-birth control); M1 still needs
  the user's go.
- N1 not met: a cost is not shown (no dilemma shown; it does not show that there is none); not a basis for M1.
- N2 or N3 not met, with the upper end of the b/c interval below 8.8: energy to newborns is shown to be worth less than the corrected bar in
  this world. With the earlier energy gifts, no energy help by place in PPG's rules is then shown to pay among relatives, and the kin line stops
  (the agreed budget) unless the user chooses a change of ecology.
- N2 or N3 not met, with the interval reaching 8.8: inconclusive (too noisy); reported as such, not as evidence against. The line still does not
  go to M1 on it (the rule asks for a shown margin); a larger repeat needs the user's go.

## Limits

- r_c (competition among relatives) is not measured in this world; the corrected bar uses KS-03's value from the 200 x 200 world.
- The keyed copies diverge chaotically once a change reaches an animal, so single outcomes vary widely (a pilot fork changed one adult's
  descendants by 11 within 150 steps); pooled means are noisy, and N1 may fail for noise alone.
- b and c are effects of a sparse batch: a treated newborn's gain includes effects of gifts to the other treated newborns of that fork (and
  likewise for losses); treated adults and newborns are drawn separately, not as matched helper-receiver pairs. So the screen estimates the
  value of a few rare gifts, not the b/c of one actual transfer, and with the borrowed r_c it is a screen, not a test of Hamilton's rule.
- A gift lands in one step; a real helper would give over time and might choose whom to feed.

## Codex review (2026-12-16, before any run)

Found no indexing or counting bugs. Fixed: extinction no longer drops a world's finished forks (and the dying copy is reported); undefined ratios
(c ≤ 0 in a resample) count as failing instead of as infinite, without NaN intervals; the readings separate evidence below the bar from an
inconclusive estimate; the batch nature of b and c is stated; tests added (undefined ratios, extinct worlds, a non-skipping energy check).
Targeted re-review: dropping a fork in which only a treated copy died would still bias b or c; such a loss now makes the screen invalid.

## Predictions

| Check | Chance met |
|---|---|
| N1 | ~55% (energy is worth something to a fertile adult, but noise is large) |
| N2 | ~8% (earlier energy gifts 0.9-3.1) |
| N3 | ~10% |
| Passed | ~6% |

## Run

```
systemd-run --user --unit nv -p WorkingDirectory=/home/doesburg/Projects/PredPreyGrass-kin-ks00-02 \
  -E PYTHONPATH=/home/doesburg/Projects/PredPreyGrass-kin-ks00-02 -E OMP_NUM_THREADS=1 \
  /home/doesburg/Projects/PredPreyGrass/.conda/bin/python -u -m predpreygrass.evolutionary.discrete_space.kin_selection_small_world.nv_runs \
  --runs-dir /home/doesburg/Projects/PredPreyGrass/predpreygrass/non_evolutionary/discrete_space/base_environment_discrete/runs \
  --out predpreygrass/evolutionary/discrete_space/kin_selection_small_world/data/nv --workers 20
```

Expected about 2 hours (about 1 hour per world, two halves of 20).
