# KS-01 and KS-02: registered protocol (2026-12-14, before the run of seeds 0-19)

Two checks of the apparatus for later kin-selection work in the discrete world. **Neither tests kin selection or
altruism: no animal helps another in any arm.**

- **Goal.** Groundwork for both target levels of the repository (level 1: cooperation starting rare spreads and persists
  while defectors keep arising; level 2: once common, it keeps rare defectors out). It cannot itself reach either one.
- **How.** A later test of costly help needs (a) inherited alleles whose spread can be detected when they affect
  reproduction, and (b) a way to switch local relatedness on and off. KS-01 checks (a), KS-02 checks (b).
- **Where.** `PredPreyGrass/predpreygrass/evolutionary/discrete_space/eco_evolutionary_kin_selection`, a subclass of
  the unchanged `PredPreyGrass/predpreygrass/non_evolutionary/discrete_space/base_environment_discrete`.

## What was seen before registering

The delivered code was first run on seeds 1000-1011, the corrected code on seeds 1000-1005 (1,000 steps). Seeds 0-19
were not run, except that the unit tests run seeds 0-3 for up to 300 steps and seed 7 for 150 steps and report no
outcome. The throwaway runs showed:

- **The predators died out in every run** (steps 34 to 273). The engine ends an episode when a species is gone, so
  "1,000 steps per simulation" cannot be met with the original episode rule and this fixed policy.
- KS-01: hardly any difference in allele frequency at that point, a clear one at step 1,000.
- KS-02: local relatedness clearly higher with local births at both points.

The predictions below therefore are not blind.

## Design

- 20 paired seeds (0-19), control and treatment, 1,000 steps, configuration `config_env` unchanged, no mutation.
- 8 founder prey, 4 with each allele (random assignment, same in both arms of a pair), each its own lineage. Offspring
  are clones. Predators have no genes. Behaviour: the branch's fixed heuristic for both species, no learning.
- Pairing means the same initial world, the same founder alleles and the same random streams; the arms diverge at the
  first difference in events. It is not the same noise throughout.
- **KS-01** control: neutral allele. Treatment: allele 1 halves the bearer's energy loss per step (0.05 to 0.025).
- **KS-02** control: the engine's birth rule (the first free cell above, below, left or right of the parent; a random
  free cell if all four are taken). Treatment: newborn prey on a random free cell.
  Predator births are local in both arms. The allele is neutral in both arms.
- The control arms of KS-01 and KS-02 are the same 20 runs. The two experiments are not independent.

## Readouts

1. **Episode end**: the last step of the original episode (first loss of a species, or step 1,000). This is the only
   readout within the original ecology.
2. **Step 1,000**: the same run stepped on after the predators are gone. This is an **extension outside the original
   episode rule**, in a world of prey and grass only. Results are reported apart from readout 1.

The arms of a pair can have different episode ends. Readout 1 therefore compares each arm at its own stopping time, not
at matched exposure. Rates per prey-step correct for the number of prey-steps, but still average over different ages,
densities and phases. Readout 2 has the same length in both arms.

## Measures

- **Extinction**: end reason and end step per run; prey extinct by step 1,000.
- **Reproductive success**: births per 100 prey-steps, by the parent's allele; offspring per founder, by allele.
- **Allele frequency** among living prey.
- **Local relatedness** r = (local - global) / (1 - global), where *local* is the share of distinct prey pairs within
  Chebyshev distance 2 with the same founder and *global* that share among all distinct pairs. 0 = neighbours are like
  random pairs, 1 = neighbours always share a founder. Raw local, global and excess identity are reported too.
  With clones from 8 founders this is genealogical identity relative to the living population. It is not a
  measurement of Hamilton's r for a social act: there is no act, actor or recipient here.
- Undefined values (no local pairs, one lineage left, no prey) are dropped pairwise and counted, never set to 0. The
  result then holds for pairs in which both arms are defined, which is itself an outcome of the run.
- Cause of death: *caught* if a predator took the prey, also if it was out of energy in the same step; else *starved*.

## Tests

| experiment | primary measure, treatment minus control | predicted sign | chance it is met at episode end / step 1,000 |
| --- | --- | --- | --- |
| KS-01 | allele-1 frequency | positive | 25% / 97% |
| KS-02 | local relatedness | negative | 98% / 99% |

Unit: the seed pair. Two-sided sign-flip test on the mean difference (all 2^n sign patterns), Holm-corrected over the
two readouts within an experiment; an invalid test still counts as one of the two. The test assumes that, without an
average effect, the paired differences would be symmetric about 0. The design does not guarantee that, so this is not
an exact test of "mean difference 0" in general. As a check without that assumption, the binomial sign test on the
number of seeds up and down is reported beside it (uncorrected, no verdict depends on it). Verdict: **met** = corrected p < 0.05 and the predicted sign. Percentile bootstrap 95% intervals over seeds. All
other measures are descriptive, with intervals and no test. Time steps and animals are never used as replicates.

A test counts as invalid, not as failed, and gets no p-value, if fewer than 15 pairs are defined or the prey IDs ran out in any run.

## Reading

- KS-01 met: a direct advantage to the bearer is detected by this apparatus at that exposure. It says nothing about
  helping. Not met at episode end: the episode is too short or too noisy to detect even this advantage; it does not show
  that the advantage is absent.
- KS-02 met: the birth rule changes how clustered founder lineages are. This is expected from the rule itself. Random
  birth places also change competition between parent and offspring, density and exposure to predators, so any effect on
  births or numbers cannot be assigned to relatedness.
- **In no case is clustering of lineages read as evidence of kin selection or altruism.**

Chance that this pilot leads on to one of the target levels: under 5%. Follow-up work needs the user's approval.
One run, no repeats with other settings.
