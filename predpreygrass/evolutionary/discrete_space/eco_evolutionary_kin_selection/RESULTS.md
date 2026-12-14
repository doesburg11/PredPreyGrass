# Results: KS-00, KS-01, KS-02 (2026-12-14)

Protocol: [PREREG.md](PREREG.md), committed with the code in `6b568577` before seeds 0-19 were run. Ran 10:35 to 10:38
on 2026-12-14, 20 seed pairs per experiment, up to 1,000 steps, with
`python -m predpreygrass.evolutionary.discrete_space.eco_evolutionary_kin_selection.simulation --experiment KS-01 --steps 1000 --seeds 20 --workers 14 --output data/ks01.jsonl.gz`
(and the same for KS-02; all commands in the [README](README.md#running)). Raw output in [data/](data/). Differences are treatment
minus control, means over seed pairs with bootstrap 95% intervals.

## Verdicts

| test | predicted chance | difference | p (Holm) | seeds up/down | verdict |
| --- | --- | --- | --- | --- | --- |
| KS-00: additions off = original world | - | identical | - | - | passed |
| KS-01, allele-1 frequency, episode end | 25% | +0.109 [0.063, 0.153] | 0.0003 | 18/2 | **met** |
| KS-01, allele-1 frequency, step 1,000 (extension) | 97% | +0.379 [0.323, 0.433] | 0.000004 | 20/0 | **met** |
| KS-02, local relatedness, episode end | 98% | -0.360 [-0.423, -0.300] | 0.000004 | 0/20 | **met** |
| KS-02, local relatedness, step 1,000 (extension) | 99% | -0.601 [-0.652, -0.552] | 0.000004 | 0/20 | **met** |

All 20 pairs were defined in every test and no run used up its prey IDs. The sign test agrees (p at most 0.0004). For KS-01 at
the episode end the prediction was 25% and the outcome met; it rested on six throwaway seeds that showed no difference.

## Extinction

- **Predators died out in every run**: 20 of 20 in the control, in KS-01 and in KS-02. The episode ended at step 34 to
  205 in the control (mean 95), 66 to 214 in KS-01 (mean 122) and 34 to 321 in KS-02 (mean 97). Step 34 is when a
  predator that never eats runs out of energy.
- Prey never died out, in the episode or in the extension to step 1,000.
- Predators caught 3.6 prey per run in the control, 4.9 in KS-01 and 3.0 in KS-02. There was little predation to act as
  a selection pressure. Prey and predators move equally fast, and prey see further (4 cells against 3) and flee.
- So this is not a sustainable predator-prey world under the repository's own standard.

## KS-01: an allele that saves its bearer energy

| | control | treatment | difference |
| --- | --- | --- | --- |
| **Episode end** | | | |
| allele-1 frequency | 0.470 | 0.579 | +0.109 [0.063, 0.153] |
| prey | 55.1 | 69.6 | +14.5 [8.0, 21.1] |
| offspring per founder, allele 1 minus allele 0 | -0.05 | 0.26 | +0.31 [-0.29, 0.89] |
| births per 100 prey-steps, allele 1 minus allele 0 | -0.063 | 0.157 | +0.220 [-0.048, 0.470] |
| deaths per 100 prey-steps, allele 1 minus allele 0 | -0.013 | -0.067 | -0.054 [-0.114, 0.005] |
| **Step 1,000 (extension)** | | | |
| allele-1 frequency | 0.478 | 0.857 | +0.379 [0.323, 0.433] |
| prey | 75.1 | 138.7 | +63.6 [59.4, 67.7] |
| offspring per founder, allele 1 minus allele 0 | -0.30 | 2.19 | +2.49 [1.43, 3.51] |
| births per 100 prey-steps, allele 1 minus allele 0 | -0.003 | -0.049 | -0.046 [-0.067, -0.025] |
| deaths per 100 prey-steps, allele 1 minus allele 0 | -0.002 | -0.129 | -0.127 [-0.139, -0.114] |

- The allele spread. At the episode end the reproductive measures point the same way, but none of their intervals
  excludes zero.
- By step 1,000 founders with the allele had left more offspring. The large difference between the alleles is in deaths;
  births per prey-step were slightly *lower* for allele 1. Averaged over windows of 100 steps the
  birth difference is compatible with zero (see below). One plausible explanation is when the carriers lived (more of
  them later, in a crowded world); this was not tested.
- **This is an advantage to the bearer itself, not cooperation.** It shows that the apparatus can detect direct
  selection of this size.

## KS-02: where the young are born

| | control (next to parent) | treatment (random) | difference |
| --- | --- | --- | --- |
| **Episode end** | | | |
| share of near pairs with the same founder | 0.479 | 0.195 | -0.284 [-0.341, -0.231] |
| share of all pairs with the same founder | 0.187 | 0.196 | +0.008 [-0.013, 0.030] |
| local relatedness r | 0.359 | -0.000 | -0.360 [-0.423, -0.300] |
| births | 52.6 | 57.3 | +4.8 [-5.9, 14.7] |
| allele-1 frequency (neutral) | 0.470 | 0.495 | +0.026 [-0.038, 0.091] |
| **Step 1,000 (extension)** | | | |
| share of near pairs with the same founder | 0.706 | 0.288 | -0.418 [-0.453, -0.380] |
| share of all pairs with the same founder | 0.235 | 0.277 | +0.042 [0.009, 0.080] |
| local relatedness r | 0.615 | 0.014 | -0.601 [-0.652, -0.552] |
| births | 280.1 | 293.5 | +13.4 [7.3, 19.4] |
| founder lineages left (of 8) | 6.75 | 5.75 | -1.00 [-1.55, -0.45] |
| allele-1 frequency (neutral) | 0.478 | 0.484 | +0.006 [-0.083, 0.094] |

- With births next to the parent, neighbours are related far more often than chance; with random birth places they are
  not. This follows almost directly from the birth rule.
- Random birth places went with slightly more births and fewer surviving lineages by step 1,000. They change crowding
  and competition as well as relatedness, so these differences cannot be assigned to relatedness.
- **Clustering of lineages is not evidence of kin selection or altruism.** Kin selection needs an act that affects the
  reproduction of others, with a cost and a benefit. There is none here.

## After the fact

Chosen after seeing the results ([posthoc.py](posthoc.py), output in [data/posthoc.txt](data/posthoc.txt)). No verdict
depends on them.

1. **Matched time.** KS-01 episodes lasted 26 steps longer than their controls (interval 4 to 48), which gives the allele
   more time to spread. Compared at the earlier of the two ends of each pair, the KS-01 difference is smaller but remains:
   +0.072 [0.026, 0.115]. For KS-02 it is -0.388 [-0.450, -0.329].
2. **Birth and death rates within 100-step windows** (whole run, extension included; every window counts equally, so
   this is a different average from the rates in the table). KS-01 treatment, allele 1 minus
   allele 0: births +0.009 [-0.014, 0.033], deaths -0.179 [-0.196, -0.163] per 100 prey-steps.
3. **Is the KS-01 effect an artefact of the heuristic?** Prey count a cell as food as soon as any grass energy is back. An
   eaten cell regrows 0.04 per step: less than the normal loss (0.05), more than the halved loss (0.025). So a prey that
   stays on one regrowing cell slowly starves with allele 0 and gains with allele 1. Such staying was limited: prey stayed
   on the same grass cell in 8 to 11% of prey-steps (steps in which a prey died are left out of this share). But the threshold remains, and the size of the effect belongs to
   these numbers and this heuristic.

The replay for check 3 reproduced all 40 KS-01 runs exactly.

## Limits

1. The original ecology is seen only up to the loss of the predators, mostly about 100 steps. Everything at step 1,000
   is a world of prey and grass. No claim about selection under lasting predation is possible.
2. One fixed heuristic, not learned or evolved. Trained policies could give other numbers, survival and movement.
3. KS-01 and KS-02 share the same 20 control runs, so they are not independent.
4. Pairing shares the starting world and random streams, not the later events.
5. Lineages are tracked back to 8 founders that are treated as unrelated. r is measured relative to the living
   population, is noisy with few prey, and is not Hamilton's r for a social act.
6. The sign-flip test assumes differences symmetric about zero under the null; the design does not guarantee that.
7. Only the two primary measures were tested. The other intervals are descriptive and not corrected for their number.
8. Offspring per founder is cut off at the readout: founders still alive could have had more.
9. One setting, one strength of advantage, no mutation in the runs, no test of how small an advantage can be seen.
10. The predictions were made after looking at throwaway seeds 1000-1011.

## What was corrected before the run

In the version of `057f7d59`:

| problem | correction |
| --- | --- |
| The world, the alleles and the heuristic drew from three generators with the same seed, so from identical numbers | separate streams |
| The parent was looked up by cell; two animals on one cell would stop the run with an error | looked up by the position object the engine passes |
| A second `reset()` would count the previous episode's prey as founders | tables cleared first |
| No births, deaths or lives per allele, so reproductive success could not be analysed | recorded |
| Only raw excess identity, whose maximum depends on the population | relatedness r added |
| Runs stopped without saying why, well before 1,000 steps | end step and reason recorded; extension kept apart |
| The equivalence test used random actions only | also with the heuristic, past the loss of the predators |

Codex reviewed code and protocol before the run and found, among other things, deaths given the wrong cause, a registered
validity rule missing from the analysis and a crash when every final value is undefined. All were fixed before the run.

After the run Codex recomputed all reported numbers and verdicts from the raw data and confirmed them. It asked for
three corrections, all made: the paths in the run commands, two sentences that claimed more than the numbers show, and
the description of one share.

## Decision

The pilot did what it was registered for: the apparatus detects direct selection, and the birth rule switches local
relatedness on and off. It brings neither target level closer by itself (level 1: rare cooperation spreads and persists
while defectors keep arising; level 2: common cooperation keeps rare defectors out). Before any test of costly help in
this world, the predators must be able to survive. Follow-up work needs the user's approval.
