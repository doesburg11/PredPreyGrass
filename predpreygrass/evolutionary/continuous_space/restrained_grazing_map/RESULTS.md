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

**Next (registered):** stage B on this layout, started 2026-12-13 00:13 with 27 workers.
