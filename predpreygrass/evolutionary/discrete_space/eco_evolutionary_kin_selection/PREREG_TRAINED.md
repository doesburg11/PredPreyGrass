# Can predators last in the KS world with trained behaviour? Control runs only (registered 2026-12-14, before the run)

- **Why.** With the fixed heuristic the predators died out in all 60 runs of KS-01 and KS-02 ([RESULTS.md](RESULTS.md)).
  Selection under lasting predation cannot be studied that way. Approved by the user on 2026-12-14.
- **Goal.** Groundwork for level 2 (once cooperation is common, rare defectors are selected out). Nobody helps anybody
  here; it cannot itself reach a level and says nothing about kin selection or altruism.
- **Change.** One thing: actions come from trained policies instead of the heuristic. World, birth rule (next to the
  parent), neutral alleles, seeds 0-19 and 1,000 steps are those of the KS control arm. No KS-01 or KS-02 treatment.
- **Policies.** The five independent training runs of `base_environment_discrete` with seeds 43-47, final checkpoint (300
  iterations). Their configuration is identical to the one used here. Actions are sampled from the policies, as in
  training. No learning during the runs: the policies are frozen, shared within a species and unrelated to the alleles.

## What was known before

In earlier work on the same policies
([base_environment_step_energy, section 19](../../../non_evolutionary/discrete_space/base_environment_step_energy/RESULTS.md))
predators died out in 0% of late training episodes, with about 19 predators. The outcome is therefore largely expected.
This run checks it in the KS code and records what earlier work did not: prey lineages, causes of death and relatedness.
The code was tried on throwaway seed 1000 (one run per
policy): the first two policies, the only ones looked at, kept their predators, and in both a single founder lineage and a single allele
were left at step 1,000.

## Test

A run *survives* if both species are alive at step 1,000. **Met**: at least 16 of 20 runs survive in at least 4 of the 5
policies. The policy is the unit; runs of one policy are not independent evidence about training.

**Interim check:** after seeds 0-9 of all policies. Stop, verdict not met, if 2 or more policies have already lost 5 or
more runs: the test can then no longer be met. No other stopping.

Predicted chance that it is met: 95%. (The proposal to the user said 60%; that overlooked the earlier result.)

## Described, not tested (runs that survive)

Predators and prey in the second half; births; prey caught and starved; founder lineages left; how often one lineage or
one allele is all that remains, and the step at which that happens; local relatedness at step 100 (all runs that get
there) and at step 1,000, undefined values counted. If one lineage usually takes over long before step 1,000,
relatedness to 8 founders is of little use in longer runs.
Runs in which the prey IDs ran out are counted: births are blocked from then on.

The comparison with the heuristic is not a controlled test of predation: the policies change the behaviour of prey and
predators together. One run, no other settings, then stop; a treatment arm needs the user's approval.
