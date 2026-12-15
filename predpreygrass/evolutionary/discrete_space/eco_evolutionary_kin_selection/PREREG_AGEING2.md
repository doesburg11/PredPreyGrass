# Pre-registration: two follow-up screens of help by older predators (2026-12-15)

Branch `research/kin-selection-ks00-02`, module
`PredPreyGrass/predpreygrass/evolutionary/discrete_space/eco_evolutionary_kin_selection`.
Requested by the user ("do 1 and 2") after the first screen (PREREG_AGEING.md) was stopped halfway, not met: a gift of 2.5 energy
added 0.70 descendants to a young mother (20-30 years) and cost a 40-50-year-old 0.15, about 4.7 times (6 needed).
Written before either run. Same code, measures and tests as PREREG_AGEING.md unless stated here; the runner is
`ageing_runs.py --screen old` and `--screen early`.

## Why two screens, and what each changes

- **`old`: predators of 50+ bear the cost.** The world is unchanged (fertility ends at 50). Only the registered cost group changes
  from 40-50 to 50+. **This is chosen after seeing data**: in the first screen the 50+ lost 0.07 [−0.03, 0.16] per gift (not a
  registered test there). New seeds, so the first screen's runs are not reused, but the choice of group is not independent of them;
  a pass here should be read with that in mind.
- **`early`: fertility ends at 45 instead of 50.** The registered cost group stays 40-50, as in the first screen; one variable
  changes, the world. The curve is unchanged up to 32.5 years; above that, the Coale & Trussell decline is compressed so that it
  reaches 0 at 45 (relative fertility at 40 years 0.33 instead of 0.53; `fast_world.fertility`). Human natural fertility ends
  around 45-50 with the last birth at about 38-41 (Coale & Trussell 1974; Hadza and !Kung); 45 is at the early end of that range,
  so this is a departure toward a longer life after the last birth, not a better fit. Old-age deaths are unchanged.

- **Goal**: an entry check for KS-04 (help by fading predators to young they can recognise, as a help gene), toward level 2
  (once help is common, rare non-helpers are selected out) and then level 1 (help starting rare spreads and lasts while
  non-helpers keep arising).
- **How**: a screen passes only if energy is worth more than 6 times as much to a young mother as to the giver, the room
  Hamilton's rule r·b > c needs with r = 1/3 and a factor 2 to spare; without that, a help gene has nothing to be selected on.
- **Chance**: `old` S3 met ~35%, `early` S3 met ~30%, at least one ~50%; if one passes, KS-04 reaches level 2 ~12%.

## Design (both screens)

Policies 43-47 × 8 seeds = 40 runs per screen (seeds 5000 + 100·policy index + i for `old`, 6000 + ... for `early`, i = 0..7;
not used before), scale 8, burn 1,500 steps, **30 forks** per run (15 in the first screen), window 200 steps. More runs and forks
than the first screen because its margin varied strongly between runs (standard deviation 0.93 per run for the 50+ margin). With
40 runs of 30 forks a single test at alpha 0.05 would detect a true margin of 0.3 about 80% of the time (normal approximation,
assuming the per-run variance halves with twice the forks, which is not checked); the halfway stop and the 4-of-5-policies rule
lower the power of the registered screen below that.

**Changed from the first screen, so that effects do not mix within a copy**: in the cost copy only the giving group loses energy
(in the first screen all four age groups did, so a 50+ predator's loss also held the losses of its younger descendants), and in
the gift copy only young mothers get gifts (in the first screen newborns did too, some of them children of helped mothers). The
newborn test (S3b) is therefore dropped; losses of other age groups are not measured.

## Tests per screen (alpha 0.05; one test, S3, per screen)

- **S1 viable**: at least 36 of 40 runs keep both species to the end.
- **S2 storage**: on average at least 50% of the giving group hold more than two gifts (`old`: predators of 50+; `early`: 40+).
- **S3 mothers**: per run, margin = gain of a helped mother (20-30) − 6 × loss of a treated predator of the giving group (`old`:
  50+, `early`: 40-50). Met if the mean over runs is above 0 (sign-flip test over runs, p_holm < 0.05), the mean per policy is
  above 0 in at least 4 of 5 policies, and at least 36 runs completed.
- **S4 described**: as in the first screen.
- **Screen passes** if S1, S2 and S3 are met. Then KS-04 may be proposed; building it needs the user's approval.

**Interim and kill rule (per screen)**: after the first batch (4 seeds per policy, 20 runs), stop that screen if a run died out
or its mean S3 margin is not above 0; the verdict is then "not met". At a stop S1 is judged on the runs done (scaled bar: 18 of 20),
as in the first screen. The screens run one after the other (`old` first); a stop of one does not stop the other. A crash stops the queue.

The two screens are not compared with each other and no correction is made across them. If neither effect were real, the chance
that at least one screen passes by luck would be up to about 10%, not 5%; a pass is read with that in mind.

A run interrupted before its verdict is resumed only from runs of the same screen and seeds (checked by the runner).

## Predictions

| Screen | S1 | S2 | S3 (expected margin) |
|---|---|---|---|
| `old` | met ~95% | met ~90% (about 90% of 50+ hold two gifts) | ~35% (b 0.7, c 0.08: +0.2) |
| `early` | met ~85% (fewer births) | met ~90% | ~30% (b 0.7, c 0.09: +0.15) |

## Seen before registering

The first screen's 10 runs (above). A smoke run of the `early` world (exploration seed 41, policy 43, 300 steps, one fork of 50
steps) to check that it runs: both species present, 512 predators; and a smoke run of the `old` settings (same seed, 200 steps,
one fork of 30 steps) to check that only the 50+ lose energy and no newborn gets a gift. No other look at the new settings.

## Second opinion (Codex, gpt-6.1-sol medium, before the run)

Confirmed that `ageing=True` runs are bit-identical to before and that the first screen's verdict reproduces. Three findings, fixed:
(1) resuming could mix the `old` and `early` screens (same run identifiers): rows now carry screen and seed and are checked;
(2) within one copy, energy was taken from all age groups at once and given to newborns and mothers at once, so the measured loss
of an old predator also held effects on its descendants: now only the giving group and only mothers are treated; (3) the power
statement was unqualified and the cross-screen error rate unstated: both now stated.

## Run

```
systemd-run --user --unit ageing-screen2 -p WorkingDirectory=/home/doesburg/Projects/PredPreyGrass-kin-ks00-02 \
  -E PYTHONPATH=/home/doesburg/Projects/PredPreyGrass-kin-ks00-02 -E OMP_NUM_THREADS=2 /bin/bash -c '
  P=/home/doesburg/Projects/PredPreyGrass/.conda/bin/python; M=predpreygrass.evolutionary.discrete_space.eco_evolutionary_kin_selection
  R=/home/doesburg/Projects/PredPreyGrass/predpreygrass/non_evolutionary/discrete_space/base_environment_discrete/runs
  D=predpreygrass/evolutionary/discrete_space/eco_evolutionary_kin_selection/data
  $P -u -m $M.ageing_runs --screen old --runs-dir $R --out $D/ageing_old --workers 4 &&
  $P -u -m $M.ageing_runs --screen early --runs-dir $R --out $D/ageing_early --workers 4'
```
Expected: about 2 hours per screen (the first screen took 14 minutes for 10 runs of 15 forks), 4 hours for both, less if one stops halfway.
