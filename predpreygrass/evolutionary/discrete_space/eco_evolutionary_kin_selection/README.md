# Kin selection pilot in the discrete world (KS-00 to KS-02)

Checks of the apparatus for later work on kin selection: do inherited alleles and founder lineages behave as they
should in the original discrete world, can a direct advantage be detected, and does the place of birth change how
related neighbours are? Prey only; predators have no genes. No learning, no kin recognition, **no helping behaviour**.

**Nothing here is evidence of kin selection or altruism.** Clusters of one lineage follow from being born next to the
parent. No animal does anything for another in any arm.

## Kin-only forks, best case (2026-12-15): F1 and F2 met

Old predators giving only to family (full recognition, family = grandmother's descendants, reach 21 x 21) left about 0.9 more living
family members after 200 steps than when giving nothing (+0.94 [0.61, 1.31], 5/5 policies), and more than when giving to anyone nearby
(+0.63 [0.28, 0.97]). A demographic benefit to the family in the best case, not selection on a help gene; no cost was demonstrated (the
helpers were past fertility). See [PREREG_KIN_FORKS.md](PREREG_KIN_FORKS.md) and RESULTS.md. The kin line then restarted:
[GOALS_KIN.md](GOALS_KIN.md), module [kin_selection_small_world](../kin_selection_small_world).

## Paper screen, gifts only to kin (2026-12-15): not decisive, no run

r x b came to at least about 3.7 times c (at the upper limits of c) only with two assumed inputs; the same inputs imply a rise of the kin gift that KS-04 did not show.
See [PAPER_KIN_ONLY.md](PAPER_KIN_ONLY.md).

## KS-04 stage 1, help gene with kin recognition (2026-12-15): stopped at halfway for futility, not demonstrated

Inherited help (onset age, gift to young marked as kin, gift to others; nobody helps at first) in four arms. At halfway (10 pairs):
no detectable excess of help over a sham arm where gifts move no energy (+0.09 [−0.13, 0.35]); kin got no detectably more than with a
random cue (+0.21 [−0.24, 0.71]; the within-arm kin gap, +0.15, was the same in the sham arm); no surviving-child cost to helpers was
observed (0 in all runs; mean age 58), so costly help was not demonstrated. Help went with about 75 more predators, with the kin and
with the random cue (abundance, not a shown reproductive benefit). Stopped by the user on my advice for futility; registered tests
incomplete, stage 1 not demonstrated. See [PREREG_KS04.md](PREREG_KS04.md)
and RESULTS.md, last section.

## Cost of help at 40-50 with fertility to 50, isolated screen (2026-12-15): not met, cost small but above 0

Only 40-50-year-olds lose energy: losing 2.5 energy went with 0.073 [0.027, 0.120] fewer descendants per treated predator, against 0.68 gained by a young mother. The
registered margin (b − 6c) was +0.24, interval including 0 (not met); the registered reading of the cost is "undecided" (neither clearly
below 0.10 nor clearly above 0.05). Consistent with help at 40-50 being mildly costly there. See [PREREG_AGEING3.md](PREREG_AGEING3.md).

## Help by older predators, two follow-up screens (2026-12-15): both met, mainly because giving cost them little

With only the giving group treated, 2.5 energy added about 0.7 descendants to a young mother and cost a predator of 50+ about 0
(0.001), or a 40-50-year-old about 0 (0.018) when fertility ends at 45; both registered tests met (margin b − 6c +0.71 and +0.65,
5 of 5 policies). Consistent with energy of predators that can hardly reproduce being worth little to their own descendants here: help
by them would be cheap, with at most a weak dilemma (close to the easy case), not yet costly help and not yet kin selection. Each screen changed two things
against the first (group or world, and isolated treatment), so the reason for the low cost is not isolated. See
[PREREG_AGEING2.md](PREREG_AGEING2.md) and RESULTS.md, last section. Next: KS-04 (see the section above).

## Help by predators whose fertility fades: first screen (2026-12-15), stopped halfway, not met

With humanlike ageing (fertility fading gradually and at random, a wait after each birth, old-age deaths), energy moved by hand in
copies of the world: 2.5 energy added about 0.7 descendants to a young mother (20-30 years) and cost a predator of 40-50 about 0.15,
about 4.7 times; the registered bar was 6 times (room for Hamilton's rule at r = 1/3), and the halfway kill rule stopped the run. A
40-50-year-old seldom has a young mother in view (0.10 on average at a fork), and one in five of those is its own descendant. Predators of 50+
lost least (0.07; not a registered test). No help gene yet. See [PREREG_AGEING.md](PREREG_AGEING.md) and RESULTS.md, last section.

## KS-03 with predators (2026-12-15): competition is local; relatives bear part of it, both tests met

Removing predators from copies of the world: the extra prey per predator was greatest among next-door neighbours and fell with distance (most of the total
went to the many predators further away), and more of it went to the removed predator's relatives when newborns stay next to the mother than when they are
placed at random (both registered tests met, 5 of 5 policies). Pooled over 1-5 cells, relatives gained about as much per head as non-relatives. The relatedness of the local competition (0.21) was below that of next-door neighbours (0.33): consistent with partial,
not complete, cancellation of help to neighbours. Measured in prey eaten, not Hamilton's b and c. Still no helping. See [PREREG_KS03.md](PREREG_KS03.md),
RESULTS.md (KS-03 section), and the notes [KS04_HAMILTON.md](KS04_HAMILTON.md) and [PORT_KIN_MODELS.md](PORT_KIN_MODELS.md) on the next step (help by
predators whose fertility fades, the user's choice).

## Predators that inherit, in a larger world (2026-12-15): all four tests met

The user's plan: Codex's steps with the roles swapped. Predators inherit their network (starting from the trained one) and an allele; prey keep a frozen trained policy; 200 x 200
cells, about 1,250 predators. A 2% energy saving spread (0.66 against 0.50), random birth places removed relatedness of neighbours (0.35 to 0.00), and selection slowed the decay of the
inherited networks (0.43 against the trained network, below the trained one; drifted ones 0.10); it did not improve them. Still no helping in any run.
See [PREREG_PREDATORS.md](PREREG_PREDATORS.md) and RESULTS.md, last section. A video of predator families: `python -m ...visualize` ([visualize.py](visualize.py)).

## Status (2026-12-14): run; both predictions met, in a world that loses its predators

| | question | result (20 seed pairs) |
| --- | --- | --- |
| KS-00 | is the world unchanged when all additions are off? | yes: identical step by step (random actions and the fixed heuristic, 3 seeds each) |
| KS-01 | does an allele that halves its bearer's energy loss spread? | yes: frequency +0.109 at the episode end, +0.379 at step 1,000 |
| KS-02 | do random birth places remove local relatedness? | yes: from 0.359 to about 0 at the episode end, from 0.615 to 0.014 at step 1,000 |

**Main limit: the predators died out in all 60 different runs, between steps 34 and 321.** The engine then ends the
episode, so no run reached 1,000 steps under the original rules. The step-1,000 figures come from stepping the same world
on without predators, which is outside the original episode.

**Control runs with trained policies (same day):** with the base environment's trained policies instead of the heuristic,
both species lasted 1,000 steps in 98 of 100 runs (5 policies, 20 seeds each). But only about 21 prey are alive at a
time, and by step 1,000 chance alone had removed one of the two neutral alleles in 87 of the 98.

**KS-01 with trained policies (same day):** over 200 seed pairs the energy-saving allele ended at a mean frequency of 0.707
against 0.546 without an effect (+0.161 [0.069, 0.252], p = 0.0006, 5 of 5 policies; registered test met). It still
lost to the other allele in 56 of 200 runs. KS-02 was not repeated with these policies. See [RESULTS.md](RESULTS.md).

## Set-up

- The engine, [base_environment_discrete](../../../non_evolutionary/discrete_space/base_environment_discrete), is
  imported and not changed; `KinEnvironment` in [simulation.py](simulation.py) is a subclass.
- 8 founder prey, each its own lineage, 4 with each allele. Offspring are clones (mutation exists as an option, 0 here).
- In the first runs of KS-01 and KS-02 both species follow a fixed rule based on what they see: predators go towards prey, prey towards grass and away from
  predators.
- **KS-01:** allele 1 pays 0.025 instead of 0.05 energy per step. Control: the allele does nothing.
- **KS-02:** newborn prey appear on a random free cell. Control: the engine's rule, next to the parent.
- Local relatedness r = (local - global) / (1 - global): how much more often prey within distance 2 share a founder than
  any two prey do. 0 = no more often, 1 = always.

## Deviations from the original ecology

| deviation | where |
| --- | --- |
| A fixed heuristic chooses the actions, not trained policies | KS-01, KS-02 |
| Frozen trained policies choose the actions | the runs with trained policies |
| Halved energy loss for allele 1 | KS-01 treatments only |
| Random birth place for prey (predators keep the engine's rule) | KS-02 treatment only |
| Stepping on after the predators are gone | after the recorded episode end, reported apart |
| A second `reset()` starts clean (the engine keeps old entries in its per-species position tables) | not used in the runs |

Configuration, energy rules, movement, catching, grass and births are the engine's own.

## Files

| file | what |
| --- | --- |
| [PREREG.md](PREREG.md) | protocol and predictions, registered before seeds 0-19 were run |
| [RESULTS.md](RESULTS.md) | results, checks after the fact, limits, corrections to the first version |
| [simulation.py](simulation.py) | world, heuristic, measures, runs |
| [analysis.py](analysis.py) | registered analysis |
| [PREREG_TRAINED.md](PREREG_TRAINED.md), [trained_policies.py](trained_policies.py) | protocol and code of the control runs with trained policies; output in [data/trained/](data/trained/) |
| [PREREG_TRAINED_KS01.md](PREREG_TRAINED_KS01.md), [trained_ks01.py](trained_ks01.py) | protocol and code of KS-01 with trained policies; output in [data/trained_ks01/](data/trained_ks01/) |
| [posthoc.py](posthoc.py) | checks chosen after seeing the results |
| [data/](data/) | every run (`ks01.jsonl.gz`, `ks02.jsonl.gz`: all steps and all lives), `summary.json`, `posthoc.txt` |

## Running

From the repository root (about 4 minutes with 28 processes):

```sh
M=predpreygrass.evolutionary.discrete_space.eco_evolutionary_kin_selection
python -m pytest predpreygrass/evolutionary/discrete_space/eco_evolutionary_kin_selection
OUT=ks_rerun; mkdir $OUT   # a new folder; the simulation does not overwrite existing files
python -m $M.simulation --experiment KS-01 --steps 1000 --seeds 20 --workers 14 --output $OUT/ks01.jsonl.gz
python -m $M.simulation --experiment KS-02 --steps 1000 --seeds 20 --workers 14 --output $OUT/ks02.jsonl.gz
python -m $M.analysis $OUT/ks01.jsonl.gz $OUT/ks02.jsonl.gz --output $OUT/summary.json
python -m $M.posthoc --data $OUT --workers 28
```
