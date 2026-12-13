# Restrained grazing map: results

## 0. Partial results looked at (2026-12-12, 23:23)

For a status update the user asked for, the partial output was summarised at 4,100 of 5,248 tasks. Nothing was changed: the
registered rules pick the layouts. One layout (k = 8, spacing 270, children near the parent) looked likely to become a
candidate: restrained in 5 of 5 runs so far, a dilemma against the over-grazer at 0.35, and restraint lost in 3 of 3 runs
of the big-cluster control. Estimate of at least one candidate raised from ~15% to ~80%.

A second look at 4,435 tasks (23:37) raised the estimate to ~95%.

## 1. Stage A: the map (2026-12-12/13): one candidate

Registered in [PREREG.md](PREREG.md) (commit d424091c). Run 20:28 to 00:12 with 26 workers, all 5,248 tasks. Raw output:
`data/map/` (`verdict.json`; every task in `results.jsonl.gz`). This stage picks layouts; it gives no verdict on a level.

**Candidate: k = 8 patches per cluster, spacing 270, children near the parent; control "big".**

| | Candidate |
| --- | --- |
| Restrained from 0.6 (needs 5 of 6) | 6 of 6; mean stop level 0.537 |
| Restrained from 0.2 | 4 of 6; 0.509 |
| Restraint lost in the controls (needs 5 of 6 in one) | big 6 of 6; even 6 of 6 |
| Own births after switching to 0.45 | +0.41 (+0.10 to +0.72) |
| to 0.35 | +0.44 (+0.17 to +0.67) |
| to 0.2 | −0.02 (−0.52 to +0.35): no dilemma shown |
| Cluster-mates' births, at 0.45 / 0.35 | −0.24 / −0.26 each |

Also registered as reported, for the candidate at 0.45 / 0.35 / 0.2: births of the whole cluster in the trial −1.63 (−2.21 to −1.07) / −1.84 (−2.54 to −1.22) / −2.24 (−2.90 to −1.61). Counting only offspring that bred: self +0.30 (+0.19 to +0.41) / +0.21 (+0.10 to +0.31) / +0.03 (−0.12 to +0.17); minus the
cluster-mates' mean +0.36 (+0.23 to +0.49) / +0.27 (+0.15 to +0.41) / +0.13 (+0.01 to +0.25); cluster-mates' change −0.10 (−0.13 to −0.08) / −0.13 (−0.16 to −0.11) / −0.10 (−0.13 to −0.08). The population mean was at least 0.5 during 94%
of the second half from 0.6, and 82% from 0.2. The other layouts' values are in `verdict.json`.

Three cautions: the mean stop level is just above the 0.5 limit; in the runs from 0.6, on average 27% of the
gatherers were below it in the second half (36% in the runs from 0.2), so this is a mixed population; and both neighbouring spacings (180 and 360) lost restraint in 6 of 6 runs, so the band is narrow. The
layout was also picked as the best of 32, which is why stage B uses fresh seeds.

**Over the 32 layouts:** restraint was kept in 5 and over-grazing posed a dilemma in 21, but both were true in only 1. Where restraint was
kept otherwise (3 patches at 180, near and random; 3 at 270 near; 5 at 270 near), no gain to the individual from over-grazing was shown. With
children placed at random, restraint was kept in only 1 of 16 layouts, against 4 of 16 with children near.

| k | Spacing | Children | Restrained from 0.6 (of 6) | From 0.2 (of 6) | Lost in control big / even (of 6) | Dilemma against |
| --- | --- | --- | --- | --- | --- | --- |
| 3 | 180 | near | 6 | 1 | 6 / 4 | none |
| 3 | 270 | near | 6 | 0 | 6 / 0 | none |
| 3 | 360 | near | 0 | 0 | 6 / 0 | none |
| 3 | 540 | near | 0 | 0 | 0 / 5 | none |
| 5 | 180 | near | 4 | 4 | 6 / 6 | none |
| 5 | 270 | near | 6 | 0 | 6 / 0 | none |
| 5 | 360 | near | 0 | 0 | 6 / 0 | none |
| 5 | 540 | near | 0 | 0 | 6 / 0 | 0.45, 0.35, 0.2 |
| 8 | 180 | near | 0 | 0 | 6 / 6 | 0.45 |
| 8 | 270 | near | 6 | 4 | 6 / 6 | 0.45, 0.35 |
| 8 | 360 | near | 0 | 0 | 6 / 0 | none |
| 8 | 540 | near | 0 | 0 | 6 / 0 | 0.35, 0.2 |
| 12 | 180 | near | 0 | 0 | 6 / 6 | 0.35, 0.2 |
| 12 | 270 | near | 0 | 0 | 6 / 6 | 0.45 |
| 12 | 360 | near | 0 | 0 | 6 / 5 | 0.45, 0.35 |
| 12 | 540 | near | 0 | 0 | 6 / 0 | 0.35 |
| 3 | 180 | random | 5 | 1 | 6 / 6 | none |
| 3 | 270 | random | 1 | 0 | 6 / 6 | none |
| 3 | 360 | random | 0 | 0 | 6 / 6 | none |
| 3 | 540 | random | 2 | 3 | 6 / 6 | 0.45, 0.35 |
| 5 | 180 | random | 0 | 0 | 6 / 6 | 0.45, 0.2 |
| 5 | 270 | random | 0 | 0 | 6 / 6 | 0.45, 0.35 |
| 5 | 360 | random | 0 | 0 | 6 / 6 | 0.45, 0.35, 0.2 |
| 5 | 540 | random | 0 | 0 | 6 / 6 | 0.45 |
| 8 | 180 | random | 0 | 0 | 6 / 6 | 0.45, 0.35, 0.2 |
| 8 | 270 | random | 0 | 0 | 6 / 6 | 0.45, 0.35, 0.2 |
| 8 | 360 | random | 0 | 0 | 6 / 6 | 0.45, 0.35, 0.2 |
| 8 | 540 | random | 0 | 0 | 6 / 6 | 0.45, 0.35, 0.2 |
| 12 | 180 | random | 0 | 0 | 6 / 6 | 0.45, 0.35, 0.2 |
| 12 | 270 | random | 0 | 0 | 6 / 6 | 0.45, 0.35, 0.2 |
| 12 | 360 | random | 0 | 0 | 6 / 6 | 0.45, 0.35 |
| 12 | 540 | random | 0 | 0 | 6 / 6 | 0.45, 0.35 |

### Prediction against outcome (stage A)

| Prediction | Chance | Outcome |
| --- | --- | --- |
| Restraint kept in at least one layout | ~85% | yes (5) |
| Kept with a dilemma in at least one | ~30% | yes (1) |
| A candidate | ~20% (~15% after the first screen) | yes (1) |

**Next (registered):** stage B on this layout, started 2026-12-13 00:13 with 27 workers (section 2).

## 2. Stage B: confirmation (2026-12-13): INVALID, level 2 not shown

**Why this round:** the candidate was the best of 32 layouts, so it was tested on fresh seeds and against five over-grazers. Run 00:13 to
06:18, all 1,480 tasks, 27 workers. Raw output: `data/confirm/` (`verdict.json`; every task in `results.jsonl.gz`). During the run
only task counts were looked at, no outcomes.

| Registered verdict | Outcome |
| --- | --- |
| Level 2 (once restraint is common, rare over-grazers are selected out) | **INVALID** |
| Level 2 with a dilemma (primary) | not met |
| Level 1 with a dilemma (restraint spreads from rare while over-grazers keep arising) | not met, also invalid |

**What made it invalid.** (1) The neutral trials did not finish: 611 of 6,000 (10%) in the layout and 438 (7%) in the control were
unresolved after 2,000,000 steps (5% allowed), and none of them fixed, where about 1 in 138 was expected. Without a usable neutral
reference, "fixes less often than neutral" cannot be tested. The same thing happened in `restrained_grazing_screen`. (2) Four censored lifetimes for
the over-grazer at 0.1.

**A valid neutral reference would not have given a pass.** RESISTED also needs the over-grazer kept down (share at most 0.25, with a
population of at least 40) in at least 15 of 20 runs with recurrent mutation. That part does not use the neutral trials, no run died out,
and four of the five over-grazers missed it by a wide margin:

| Over-grazer stops at | Own births after switching | Cluster-mates' births | Dilemma | Single ones fixed (of 6,000): layout / control | Mean share under mutation | Kept down (15 needed) |
| --- | --- | --- | --- | --- | --- | --- |
| 0.45 | +0.33 (+0.15 to +0.50) | −0.23 | yes | 0 / 26 | 0.26 | 5 of 20 |
| 0.4 | +0.13 (−0.07 to +0.31) | −0.21 | not shown | 0 / 43 | 0.31 | 1 of 20 |
| 0.3 | +0.09 (−0.09 to +0.27) | −0.27 | not shown | 0 / 87 | 0.32 | 1 of 20 |
| 0.2 | −0.03 (−0.19 to +0.13) | −0.26 | not shown | 0 / 38 | 0.27 | 6 of 20 |
| 0.1 | −0.64 (−0.82 to −0.47) | −0.21 | invalid (censored) | 0 / 0 | 0.02 | 20 of 20 |

Over-grazers did not take over in any of these 100 runs (the registered bar for that is a share of 0.75). With the over-grazers at 0.45 to 0.2,
the mixed populations averaged 42 to 49 gatherers, against 137 for restrainers alone and 28 to 30 for those over-grazers alone.

**What did hold (registered arms, but no level verdict):**

- **Evolution:** with the stop level free to evolve and over-grazers arising by mutation, the population stayed restrained in 18 of 20 runs
  from 0.6 and became restrained in 18 of 20 from 0.2 (mean stop level 0.53 in both). With the same grass in four big clusters it was lost in
  20 of 20 (0.39). These are mixtures: 28 to 29% of gatherers were below 0.5.
- **Single over-grazers** disappeared in all 30,000 trials over the five types. All trials resolved; what is missing is the neutral comparison.
- **Rare restraint pays:** a single restrainer among over-grazers at 0.2 fixed in 98% of trials (a neutral label in 3.6%), and had 3.4 more births
  than it would have had as an over-grazer. So restraint cost the rare restrainer nothing here, which points to the easy case. This lifetime test is itself invalid for
  level 1 as registered (one censored child), so this is a description, not a verdict.

**Reading.** In this one layout restraint evolves and mostly lasts, but its populations keep a sizeable share of over-grazers. The cost of
restraint was shown only against the mildest over-grazer (0.45), just below the limit; in the control that type fixed in 26 of 6,000 trials, no more
than the roughly 41 expected of a neutral label by 1/N, so there the control does not show it spreading either. One lone
over-grazer was always lost, while in the runs with recurrent mutation the over-grazers at 0.45 to 0.2 held a mean share of 0.26 to 0.32. Those
runs also start with more over-grazers and measure something else, so the difference is not pinned on mutation.

**Prediction against outcome**

| Prediction | Chance | Outcome |
| --- | --- | --- |
| Level 2 with a dilemma confirmed, given a candidate | ~35% registered, ~25% before the run ended | no (invalid; a required part failed regardless) |
| Level 1 with a dilemma | ~2% registered (overall), ~4% before the run ended | no |

The registered chance did not count the risk that neutral trials fail to finish. The first screen showed that risk, but only after this
design was registered; stage B was then run as registered.

**Decision (as registered): hard stop.** No retuning and no rerun with a longer horizon. Recommendation: close the grazing restraint line in PredPreyGrass;
the user decides.

## 3. Closed (2026-12-13)

The user closed the grazing restraint line in PredPreyGrass on 2026-12-13, after `restrained_grazing_screen` (no dilemma) and
`restrained_grazing_map` (level 2 not shown: in the one suitable layout of 32, four of five over-grazers were not kept down). What stays:
in that layout restraint evolved and was kept in 18 of 20 runs against 0 of 20 in the control, as a mixture. Reopening needs the user.
