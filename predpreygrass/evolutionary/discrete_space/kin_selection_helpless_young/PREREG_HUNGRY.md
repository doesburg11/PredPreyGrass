# Pre-registration: hungry-infant screen (2026-12-16)

Approved by the user on 2026-12-16 ("go ahead with the hungry-infant screen"), after the helpless-infant screen ([PREREG_HI.md](PREREG_HI.md),
[RESULTS.md](RESULTS.md) section 1) stopped at halfway with an estimated b/c of 1.7 (interval 0.6 to 9.3). There, 92% of the infants that got a gift
still had a living mother, and the median infant had 4.55 energy. A gift may add little to an infant that its mother already feeds.

**Question:** is 2.5 energy given to a neighbour's **hungry** dependent infant worth at least 8.8 times more (in descendants after 750 steps) than
it costs a fertile adult? A helper can see an infant's hunger; the gift is still given by place, with no recognition of kin.

**Goal**: levels 2 and 1 of the kin line, through M1. Level 2: once help is common, rare non-helpers lose share. Level 1: rare helpers gain share
while non-helpers keep arising. For this line both are tested by family growth over about 5 generations.
**How**: if gifts to hungry infants clear Hamilton's rule with competition counted, an inherited allocare gene (help to hungry infants nearby)
can be built in M1.
**Where**: `PredPreyGrass/predpreygrass/evolutionary/discrete_space/kin_selection_helpless_young` (branch `research/kin-selection-ks00-02`).

## Design: as PREREG_HI.md, with three changes

1. **Only hungry infants are eligible:** an infant can receive a gift only if its energy is below **2.5**. Unfed, it would starve within about
   16 steps. Eligible adults are as before, but must have such an infant (not their own child) within 3 cells. k = min(4, max(1, eligible
   infants // 2), eligible adults), the same in the gift and cost copies.
2. **15 forks per world** instead of 10, because fewer infants qualify.
3. **New seeds:** 40000 + 100 x policy index + i (policies 43-47, i 0-7), 40 worlds in two halves of 20.

The threshold 2.5 (equal to the gift) was chosen without looking at gains split by hunger, and without any outcome from the smoke test. Only the
pooled gain of the earlier screen was known. The only data used to choose it were the energies of the infants treated in
the helpless-infant screen (18% were below 2.5; a covariate, not an outcome) and a smoke test on an unregistered seed (policy 43, seed 41,
window 60). In the smoke test, 1-2 hungry infants per fork were eligible, k = 1, and 3 of 4 had a living mother. Expected: about 300 gifts
at halfway and 600 in all. World, gift size, marks, bars and code otherwise as in PREREG_HI.md (`infant_value.py` with `hungry=2.5`,
`hungry_runs.py`).

## Checks (unchanged from PREREG_HI.md)

Pooled over all finished forks at 750 steps; intervals from 10,000 resamples of worlds; a resample with c ≤ 0 counts as failing N3.

| Check | Bar |
|---|---|
| N1 the cost is real | c > 0, interval wholly above 0 |
| N2 b/c reaches the corrected bar | b/c ≥ 8.8 (r 0.30 from M0, r_c 0.21 assumed from KS-03) |
| N3 b/c clearly above the bare bar | lower end of the b/c interval ≥ 3.3 |

**Validity.** The screen is valid only if:
- at least 36 of 40 worlds finish;
- there are at least 200 treated infants and at least 200 treated adults;
- no fork is lost because only a treated copy died.

**Passed** means N1, N2 and N3 are all met.

**Halfway kill rule (after 20 worlds).** Stop if any of these holds:
- more than 4 worlds can no longer finish;
- the interval of c lies wholly below 0;
- b/c (with c above 0) is below 3.3.

## Reading fixed in advance (as PREREG_HI.md)

- **Passed:** M1 is designed around allocare to hungry infants nearby. It needs the user's go.
- **N1 not met:** a cost is not shown; not a basis for M1.
- **N2 or N3 not met, with the upper end of the b/c interval below 8.8:** this candidate (2.5 energy to a neighbour's infant below 2.5 energy,
  with r and r_c assumed) is shown to fall short of the corrected bar. That does not establish that no energy gift could reach Hamilton's rule.
  I will propose closing the kin line on budget grounds; the user decides.
- **N2 or N3 not met, with the interval reaching 8.8:** inconclusive (too noisy), not evidence against. A larger repeat needs the user's go.

## Limits

- As in PREREG_HI.md: r and r_c are not re-measured in this world.
- Separate gift and cost interventions are not one matched transfer.
- Keyed copies diverge chaotically, so pooled means are noisy.
- With k usually 1, c rests on fewer treated adults per fork than before, so its interval is likely wider.
- Hungry infants are a selected group, often of poor mothers. Their gain says what help is worth where it is most needed, not on average.

## Predictions

| Check | Chance met |
|---|---|
| N1 | ~45% (c was above 0 at halfway last time, but fewer adults per fork) |
| N2 | ~15% |
| N3 | ~15% |
| Passed | ~12% (as proposed) |

If passed, level 2 ~10%.

## Run

Expected: about 1.9 hours per half (15 forks per world, about 7.5 minutes per fork), about 3.8 hours in all.

```
systemd-run --user --unit hungry -p WorkingDirectory=/home/doesburg/Projects/PredPreyGrass-kin-ks00-02 \
  -E PYTHONPATH=/home/doesburg/Projects/PredPreyGrass-kin-ks00-02 -E OMP_NUM_THREADS=1 \
  /home/doesburg/Projects/PredPreyGrass/.conda/bin/python -u -m predpreygrass.evolutionary.discrete_space.kin_selection_helpless_young.hungry_runs \
  --runs-dir /home/doesburg/Projects/PredPreyGrass/predpreygrass/non_evolutionary/discrete_space/base_environment_discrete/runs \
  --out predpreygrass/evolutionary/discrete_space/kin_selection_helpless_young/data/hungry --workers 20
```

## Codex review (2026-12-16, before any run)

No correctness mismatch between code and registration; no sign of outcome-based choice of the threshold. Fixed:
- The negative reading was too general; it is now limited to this candidate.
- "Before any gain was looked at" is now precise: the pooled gain of the earlier screen was known.
- Tests now check that the runner passes `hungry` and `forks`, and that an infant at exactly 2.5 energy is excluded. That the filter reaches `run`
  and `one_fork` was checked in the smoke test: all treated infants had energy below 2.5.
