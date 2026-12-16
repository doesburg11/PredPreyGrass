# Measurement plan: descendant value of a weaned infant (2026-12-16)

Asked by the user on 2026-12-16 ("measure the descendant value of a weaned infant first"), after the hungry-infant screen ([RESULTS.md](RESULTS.md)
section 2) fell short (b/c 1.0, interval 0.6 to 2.9, bar 8.8). This is a **described measurement, not a registered test**. It informs whether
to close the kin line (the user decides).

**Question:** how many descendants (after 750 steps) is one infant that reaches weaning worth, compared with one that dies? If that value is far
below 8.8 x c, no gift that saves at most one infant per 2.5 energy taken from a fertile adult can reach the corrected bar. Here c is the cost
measured in the screens: 1.7 to 3.5 descendants per 2.5 energy.

**Goal**: levels 2 and 1 of the kin line. Level 2: once help is common, rare non-helpers lose share. Level 1: rare helpers gain share while
non-helpers keep arising. This measurement says whether energy help to infants could clear Hamilton's rule here at all.
**Where**: `PredPreyGrass/predpreygrass/evolutionary/discrete_space/kin_selection_helpless_young` (`weaned_value.py`, branch
`research/kin-selection-ks00-02`).

## Design

The world is the one of the helpless-infant screens: scale 4, infants dependent for 60 steps, burn-in 1,500 steps. There are 20 worlds
(policies 43-47 x 4 seeds; seed 50000 + 100 x policy index + i) with 6 forks each. Each fork has two copies.

1. **Observed.** In the original copy, the descendants after 750 steps of every infant dependent at the fork, split by whether it reached
   weaning. An infant cannot reproduce before weaning. Infants that reach weaning may differ in other ways (a richer mother or place), so this
   value is not causal.
2. **Rescue.** In the second copy, up to 4 hungry infants get enough energy to reach weaning without any feeding: 0.15 per remaining dependent
   step + 0.3 - their energy. Hungry means eligible as in the hungry-infant screen: energy below 2.5 and a non-mother adult within 3 cells.
   - gain per rescue = rescue copy minus original;
   - deaths averted per rescue = weaned in the rescue copy minus weaned in the original;
   - **value per averted death** = summed gain / summed deaths averted.

   This is an intervention, but the rescue also leaves some surplus energy (0.3 at weaning, more where the mother still feeds) and can
   change the ecology around it. It measures the effect of this rescue, not the isolated value of survival; the size and direction of the
   difference are not known.

Intervals come from 10,000 resamples of worlds. A resample in which no death is averted counts its value as unbounded (against closing), not
dropped. Forks lost because a copy died out are reported; if any fork is lost where only the rescue copy died, the reading below does not apply
(inconclusive).

## Reading fixed in advance

| Value per averted death | Reading |
|---|---|
| Upper end of the interval below 15 (= 8.8 x 1.7, the lowest c measured) | Rescuing randomly chosen hungry infants, as here, is worth too little to reach the corrected bar at the costs measured, even if each rescue cost only 2.5 energy. This supports closing the tested approach (energy gifts to infants chosen by place and hunger). It does not rule out more selective targeting or other gift rules. |
| Interval reaching 15, or no point estimate (no death averted) | Saving infants could in principle be worth enough. Closing rests on the screens alone, and a gift that saves more surely or costs less could be considered (the user decides). |

## Predictions

- **Value per averted death:** about 8 (rough guess from earlier noisy estimates). Chance that the upper end lies below 15: ~70%.
- **Observed value of a weaned infant:** close to the rescue value, perhaps a little higher, because infants that wean on their own come from
  better places.

## Smoke test (unregistered seed 41, policy 43, 3 forks, window 80)

All rescued infants weaned in the rescue copy; 2 of 9 did in the original. The extra energy needed was 0 to 2.8.

## Codex review (2026-12-16, before the run)

The weaning check was confirmed correct. Fixed:
- The rescue counted one dependent step too many.
- Resamples without an averted death were silently dropped; they now count as unbounded.
- Lost forks are now reported, and a loss in the rescue copy alone makes the reading inconclusive.
- The reading claimed impossibility; it is now limited to the tested approach.

Tests added for the unbounded case. Re-review: a negative gain with no death averted gave -inf; it now counts as +inf too.

## Run

Expected about 40 minutes.

```
systemd-run --user --unit weaned -p WorkingDirectory=/home/doesburg/Projects/PredPreyGrass-kin-ks00-02 \
  -E PYTHONPATH=/home/doesburg/Projects/PredPreyGrass-kin-ks00-02 -E OMP_NUM_THREADS=1 \
  /home/doesburg/Projects/PredPreyGrass/.conda/bin/python -u -m predpreygrass.evolutionary.discrete_space.kin_selection_helpless_young.weaned_value \
  --runs-dir /home/doesburg/Projects/PredPreyGrass/predpreygrass/non_evolutionary/discrete_space/base_environment_discrete/runs \
  --out predpreygrass/evolutionary/discrete_space/kin_selection_helpless_young/data/weaned --workers 20
```
