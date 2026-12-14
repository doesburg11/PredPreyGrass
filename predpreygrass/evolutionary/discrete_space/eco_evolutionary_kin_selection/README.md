# Kin selection pilot in the discrete world (KS-00 to KS-02)

Checks of the apparatus for later work on kin selection: do inherited alleles and founder lineages behave as they
should in the original discrete world, can a direct advantage be detected, and does the place of birth change how
related neighbours are? Prey only; predators have no genes. No learning, no kin recognition, **no helping behaviour**.

**Nothing here is evidence of kin selection or altruism.** Clusters of one lineage follow from being born next to the
parent. No animal does anything for another in any arm.

## Status (2026-12-14): run; both predictions met, in a world that loses its predators

| | question | result (20 seed pairs) |
| --- | --- | --- |
| KS-00 | is the world unchanged when all additions are off? | yes: identical step by step (random actions and the fixed heuristic, 3 seeds each) |
| KS-01 | does an allele that halves its bearer's energy loss spread? | yes: frequency +0.109 at the episode end, +0.379 at step 1,000 |
| KS-02 | do random birth places remove local relatedness? | yes: from 0.359 to about 0 at the episode end, from 0.615 to 0.014 at step 1,000 |

**Main limit: the predators died out in all 60 different runs, between steps 34 and 321.** The engine then ends the
episode, so no run reached 1,000 steps under the original rules. The step-1,000 figures come from stepping the same world
on without predators, which is outside the original episode. See [RESULTS.md](RESULTS.md).

## Set-up

- The engine, [base_environment_discrete](../../../non_evolutionary/discrete_space/base_environment_discrete), is
  imported and not changed; `KinEnvironment` in [simulation.py](simulation.py) is a subclass.
- 8 founder prey, each its own lineage, 4 with each allele. Offspring are clones (mutation exists as an option, 0 here).
- Both species follow a fixed rule based on what they see: predators go towards prey, prey towards grass and away from
  predators.
- **KS-01:** allele 1 pays 0.025 instead of 0.05 energy per step. Control: the allele does nothing.
- **KS-02:** newborn prey appear on a random free cell. Control: the engine's rule, next to the parent.
- Local relatedness r = (local - global) / (1 - global): how much more often prey within distance 2 share a founder than
  any two prey do. 0 = no more often, 1 = always.

## Deviations from the original ecology

| deviation | where |
| --- | --- |
| A fixed heuristic chooses the actions, not trained policies | all runs |
| Halved energy loss for allele 1 | KS-01 treatment only |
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
