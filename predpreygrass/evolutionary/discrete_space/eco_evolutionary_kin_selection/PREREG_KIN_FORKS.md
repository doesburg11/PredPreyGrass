# Pre-registration: kin-only forks, best case (2026-12-15)

Asked by the user after KS-04 (stopped at halfway, not demonstrated) and the kin-only paper screen (not decisive): "run the kin-only
forks test", then, before the run: wider reach, younger receivers, siblings, nieces and cousins as kin, full recognition first. All four
taken: **best case first**. Departures from KS-04, all deliberate: full recognition (no cue errors); kin = every descendant of the
helper's grandmother (with asexual inheritance close relatives carry nearly the same genes); receivers of any age below 30 (KS-04: 20-30);
reach 10 cells in each direction, 21 x 21 (KS-04 and the predators' view: 3, 7 x 7); gift 2.5 energy (as in the ageing screens). The
departure from the user's earlier "no built-in preference" (2026-12-15) holds for this test only.

## Question

Does an old predator that gives only to kin leave more living family than when it gives nothing (F1), and more than when it gives the same
gifts, on steps when kin are within reach, to any young predator within reach (F2)? This measures, in the real world with competition and real encounter
rates, a demographic benefit of an old predator's kin-only giving to its family. It is not a measure of selection on a rare help allele
(the family members need not carry it, and helping is neither inherited nor done before fertility ends here); it asks whether the benefit
that such selection would need exists at all. It is a step before any evolving run toward level 1 (help starting rare spreads and lasts while non-helpers keep
arising). It cannot show level 1 or 2 by itself, and with helpers past fertility it is not expected to show a cost (no dilemma).

## Design (`kin_forks.py`, `kin_forks_runs.py`)

- World: KS-04's world (200 x 200, humanlike ageing, fertility to 50, inherited moving networks, prey frozen), **nobody helps** in the
  base world, so a helper is rare.
- 5 policies (43-47) x 4 seeds (9000 + 100 x policy index + i, i = 0..3) = 20 worlds. Burn-in 4,000 steps, then 4 rounds starting at
  steps 4,000, 4,700, 5,400 and 6,100 (a 200-step window, then 500 base steps).
- Per round: up to 8 predators aged 50+ with energy above 5, more than 45 cells apart, chosen at random (seeded). For each, two copies run
  200 steps beside the unchanged base: **kin** (it gives, each step, 2.5 energy (never below 5 left) to one random kin receiver within
  reach) and **any** (on the same condition, at least one kin receiver within reach, the same gift to one random receiver within
  reach, kin or not). Each copy checks this in its own state, so gift times and amounts can drift apart once the copies differ;
  F2 is the total effect of the two targeting rules, not recipient identity at exactly matched effort (gifts and energy given per arm
  are reported).
- Outcome per focal and copy: living members of its family (descendants of its grandmother, the focal not counted) at step 200, copy
  minus base. Unit of analysis: the world (mean over its focals).

## Tests (Holm over F1 and F2, alpha 0.05; two-sided paired sign-flip test; bootstrap 95% interval)

| Test | Measure per world | Met if |
|---|---|---|
| F1 kin-only giving raises the family | mean (kin − none) family at 200 | Holm p < 0.05, mean > 0, interval above 0, at least 4 of 5 policies > 0 |
| F2 kin-only beats giving to anyone | mean (kin − any) family at 200 | same |

A world where any copy died out is excluded entirely (no outcome-dependent censoring of rounds). Valid only with at least 18 complete
worlds that have focals; otherwise "invalid".

**Halfway rule**: after seeds 0-1 (10 worlds), stop if mean F1 is not above 0, or if too few worlds with focals are left to reach 18;
verdict "not met".

**Described, not tested**: the same at steps 50 and 100; own descendants instead of family; any − none; gifts per focal and the share to
family and to own descendants; energy given; share of focals that gave at least once; F1 among focals that gave; rounds not done.

## Reading fixed in advance

- F1 met: help to kin, in the best case, raises the family's numbers: a basis to propose an evolving run (with recognition errors added
  later, one at a time). Still no cost shown, so at best the easy case.
- F1 not met: even in the best case, a gift to kin does not raise the family detectably in 200 steps; one plausible explanation is
  competition within the family or too few kin within reach. The kin line would then be at its hard stop.
- F2 is about whether aiming at kin matters; F1 met with F2 not met means giving helps the family whoever receives it (e.g. through
  neighbours being mostly family).

## Predictions (chance met)

| Test | Prediction | Chance |
|---|---|---|
| F1 | kin − none about +0.5 family members | ~40% |
| F2 | kin − any about +0.3 | ~30% |
| Both | | ~25% |

If both are met: level 1 in a later evolving run ~5%, mostly because no cost and so no dilemma is expected.

## Eight entry checks (CLAUDE.md section 3)

1 cheating pays at the level reached: unknown (no cost expected: likely missing). 2 benefit clearly above cost: this test. 3 more food
instead of moving it: missing (gifts move energy). 4 protection acts often: not applicable (no protection mechanism, kin selection
only). 5 strict vs lenient: not applicable. 6 evolving traits from the start: missing (fixed rules: a mechanistic screen). 7 recovery: not
applicable. 8 control loses cooperation: the "any" and "none" copies are the controls here.

## Run

```
systemd-run --user --unit kin-forks -p WorkingDirectory=/home/doesburg/Projects/PredPreyGrass-kin-ks00-02 \
  -E PYTHONPATH=/home/doesburg/Projects/PredPreyGrass-kin-ks00-02 -E OMP_NUM_THREADS=4 \
  /home/doesburg/Projects/PredPreyGrass/.conda/bin/python -u -m predpreygrass.evolutionary.discrete_space.eco_evolutionary_kin_selection.kin_forks_runs \
  --runs-dir /home/doesburg/Projects/PredPreyGrass/predpreygrass/non_evolutionary/discrete_space/base_environment_discrete/runs \
  --out predpreygrass/evolutionary/discrete_space/eco_evolutionary_kin_selection/data/kin_forks --workers 7
```
