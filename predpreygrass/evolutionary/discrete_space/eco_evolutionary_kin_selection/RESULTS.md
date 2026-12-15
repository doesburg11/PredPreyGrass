# Results: KS-00, KS-01, KS-02, and runs with trained policies (2026-12-14)

The runs with trained policies are in the last two sections: [control runs](#control-runs-with-trained-policies) and
[KS-01](#ks-01-with-trained-policies). All sections before them are about the runs with the fixed heuristic.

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
11. Animals act one after the other, in the order of their ID as text (`prey_10` before `prey_2`). The engine does this, and it was kept
    for KS-00. It may favour some animals or lineages. The founders' alleles were assigned at random, so it should not favour one
    allele on average, but its effect was not tested. This also holds for the runs with trained policies below. (Added after the
    runs; the original plan had named it.)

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

## Control runs with trained policies

Registered in [PREREG_TRAINED.md](PREREG_TRAINED.md), committed with the code in `92af4c4f` before the run. Ran 20:23 to
20:28 on 2026-12-14 with

`python -m predpreygrass.evolutionary.discrete_space.eco_evolutionary_kin_selection.trained_policies --runs-dir <base_environment_discrete/runs> --workers 4 --output data/trained`

Raw output in [data/trained/](data/trained/). The checkpoints are not in git; their SHA-256 sums are in
`trained_summary.json`.

**Question.** Can predators last for 1,000 steps in the KS world if both species act on trained policies instead of the
heuristic? Nothing else was changed, and there is no treatment arm.

**Verdict: met** (predicted chance 95%; needed: 16 of 20 runs in 4 of 5 policies). The interim check after seeds 0-9 did not
stop the run (49 of 50 survived).

| policy (training seed) | both species alive at step 1,000 | predators | prey | prey births | one lineage left | one allele left | r at step 100 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 43 | 20/20 | 19.2 | 20.1 | 599 | 18/20 | 18/20 | 0.29 |
| 44 | 20/20 | 18.9 | 20.9 | 594 | 18/20 | 18/20 | 0.26 |
| 45 | 18/20 | 18.8 | 22.5 | 583 | 13/18 | 14/18 | 0.25 |
| 46 | 20/20 | 19.1 | 20.8 | 576 | 18/20 | 19/20 | 0.36 |
| 47 | 20/20 | 18.8 | 20.7 | 577 | 16/20 | 18/20 | 0.21 |

Predators and prey: mean over the second half of surviving runs. Lineages, alleles and births: surviving runs at step 1,000.
r: the 99 runs whose episode reached step 100
(19 for policy 45). The two lost runs are both of policy 45: prey gone at step 317, predators gone at step 51.

- **Lasting predation.** Over all surviving runs together 99.6% of prey deaths were catches. With the heuristic, predators were
  gone after about 100 steps.
- **Prey are few and turn over fast**: about 21 alive at a time and nearly 600 births in 1,000 steps. In some surviving runs a
  species was down to one or two animals for a moment.
- **Chance alone removes the variation.** The alleles do nothing here, yet in 87 of 98 surviving runs only one of the two was left
  by step 1,000 (allele 1 in 50, allele 0 in 37). In 83 of 98 all prey descended from one founder. Where that happened it
  took a median of about 500 steps.
- **Relatedness to the founders soon has nothing to compare.** It was defined in all 99 episodes that reached step 100 and in only 15 of 98
  surviving runs at step 1,000. Values at step 1,000 are not interpreted.

### What this means for a later test

With the trained policies the predators last. The next obstacle is drift. In this world a frequency at step 1,000 is
mostly 0 or 1 (87 of 98 runs), also for an allele without any effect. A test of selection would have to compare how often an allele takes
over with how often a neutral one does, over many more runs, or use a larger world with more prey. Founder identity
would have to be replaced by a measure that looks back a fixed, short time.

### Correction after the run

Codex recomputed all numbers and confirmed the verdict. It found that the mean r at step 100 for policy 45 included a run
that had lost its predators at step 51. The code now leaves it out; the mean went from 0.250 to 0.254. `trained_summary.json` was
recomputed from the stored runs; nothing was rerun.

### Limits

1. The policies are frozen and shared by all animals of a species. Behaviour does not evolve and does not depend on the allele.
2. Predator and prey behaviour changed together, so the comparison with the heuristic does not say which of the two keeps the
   predators alive.
3. Five trained policies; the 20 runs of one policy share that policy.
4. Survival was largely known from earlier work on the same policies.
5. No helping, so nothing here bears on kin selection or altruism.

## KS-01 with trained policies

Registered in [PREREG_TRAINED_KS01.md](PREREG_TRAINED_KS01.md), committed with the code in `c55bb046` before the run. Ran
20:50 to 21:16 on 2026-12-14 with

`python -m predpreygrass.evolutionary.discrete_space.eco_evolutionary_kin_selection.trained_ks01 --runs-dir <base_environment_discrete/runs> --workers 4 --output data/trained_ks01`

Output in [data/trained_ks01/](data/trained_ks01/): the measures of every run at its end and the numbers at every tenth step.

**Question.** Does an allele that halves its bearer's energy loss take over more often than the same allele without an
effect, in a world where predators last and chance alone removes most variation?

**Verdict: met.** Final frequency of allele 1, treatment minus control: **+0.161 [0.069, 0.252]**, p = 0.0006 (200 seed pairs),
above 0 in 5 of 5 policies (4 needed).

| | control (no effect) | treatment (half the energy loss) | difference |
| --- | --- | --- | --- |
| final frequency of allele 1 | 0.546 [0.479, 0.613] | 0.707 [0.645, 0.768] | +0.161 [0.069, 0.252] |
| last state while prey were alive: only allele 1 / only allele 0 / both | 101 / 86 / 13 | 135 / 56 / 9 | |
| births per 100 prey-steps, allele 1 minus allele 0 | 0.067 | 0.639 | +0.572 [0.446, 0.697] |
| deaths per 100 prey-steps, allele 1 minus allele 0 | 0.055 | 0.540 | +0.485 [0.382, 0.587] |
| offspring per founder, allele 1 minus allele 0 | -0.165 | 0.374 | +0.539 [0.306, 0.766] |
| prey at the episode end | 21.2 | 19.8 | -1.4 [-2.6, -0.2] |
| predators at the episode end | 19.0 | 21.4 | +2.5 [1.8, 3.1] |
| runs that ended early (prey extinct) | 1 of 200 | 4 of 200 | |

| policy | 43 | 44 | 45 | 46 | 47 |
| --- | --- | --- | --- | --- | --- |
| difference in final frequency | +0.045 | +0.172 | +0.222 | +0.213 | +0.154 |
| 95% interval | -0.150, 0.239 | -0.040, 0.381 | 0.027, 0.414 | 0.016, 0.411 | -0.059, 0.363 |

**Prediction and outcome.** Predicted chance 80% (35% in the proposal): met. Predicted difference about +0.3: the estimate is
about half of that, and +0.3 lies outside the interval. The calculation behind it was too optimistic. At the interim check
the difference was +0.099 and the calculated chance of success 48%, so the run went on.

As registered, a run in which the prey died out counts with the last frequency before that. Of the 4 such treatment runs 3 had
only allele 1 and 1 only allele 0; the one in the control had only allele 0.

### Reading

- Direct selection can be seen above drift in this world with lasting predators, with 200 seed pairs.
- **Even this large advantage often loses to chance**: the allele that costs its bearer nothing and halves its energy loss
  lost to the other allele in 56 of 200 runs. A single run, or a few, says nothing about selection here.
- Carriers had more births per prey-step, and also more deaths, nearly all of them catches. There were also more predators and no
  more prey. That is consistent with predators taking most of the extra prey, but this was not tested. The rates are averages
  over each run, which mix times with many and with few carriers.
- Here almost no prey starve. With the heuristic, in the extension without predators, no catches were possible and carriers
  died less often; at the episode end there the lower death rate of carriers was split about equally between starvation and
  catches, with an interval that included zero. This is consistent with the advantage working along different paths in the two
  versions. Behaviour, length and predation all differ between them, so the comparison isolates no cause.
- **This is an advantage to the bearer, not help to others.** It is not evidence of cooperation, altruism or kin selection.

### What this means for a later test

An inherited trait that helps others at a cost would probably have a smaller net effect than this one. In this world, with about 21
prey and seven-tenths against one-half as the result of a halved energy loss, such an effect would need many more than 200 pairs, or a
larger population. That is a judgement, not a result.

### Limits

1. Five frozen policies, trained without the treatment; the p-value is about these five. For policy 43 the difference was small, and
   for three of the five the interval includes 0.
2. The sign-flip test assumes differences symmetric about 0 without an effect.
3. One strength of advantage, starting at one half of 8 founders. Spread from a rare mutant was not tested.
4. Only the final frequency was tested; the other rows are descriptive, not corrected for their number.
5. The policies see the energy of nearby animals, so changed behaviour can be part of the effect.
6. Only measures per run were kept, not every life. The rates can be checked only by running the code again (same seeds).

After the run Codex recomputed all averages, intervals, the p-value and the verdict and confirmed them. Two descriptions were
corrected: how extinct runs are counted, and the comparison with the heuristic.

## Predators that inherit, in a world 8 times wider (2026-12-15; [PREREG_PREDATORS.md](PREREG_PREDATORS.md))

The user's plan: Codex's KS-00 to KS-05 with the roles swapped. Predators inherit (their policy network and an allele), prey keep one frozen trained policy, and the world is
200 x 200 cells instead of 25 x 25, with about 1,250 predators and 1,250 prey. Code: `fast_world.py` (the engine's rules, compiled), `predators.py`, `predator_runs.py`.
Registered in commit `867596cb`; after a crash for lack of graphics memory in the long runs, resumed in `9a548735` with the saved short runs (note in the registration).
Raw output: [data/predators/runs.jsonl.gz](data/predators/runs.jsonl.gz), verdict: [data/predators/verdict.json](data/predators/verdict.json).

```sh
python -m predpreygrass.evolutionary.discrete_space.eco_evolutionary_kin_selection.predator_runs --runs-dir <base_environment_discrete/runs> --out <new folder> --workers 3
```

**KS-00 (tests):** replaying the engine's actions in the compiled world gives the engine's positions, energies, grid and observations exactly, with three trained policies over 600 steps
and in four crowded worlds. The start (where founders and grass are placed) is drawn differently, so this checks the rules, not the start.

| test | treatment | control | difference [95% interval] | policies in the right direction | verdict |
| --- | --- | --- | --- | --- | --- |
| KS-01a: allele that saves 10% energy, share at step 2,000 | 0.979 | 0.496 | +0.484 [0.453, 0.515] | 5 of 5 | **met** |
| KS-01a: allele that saves 2% | 0.664 | 0.496 | +0.168 [0.134, 0.203] | 5 of 5 | **met** |
| KS-01b: evolved (against drifted) networks, share in a contest with the trained one | 0.427 | 0.096 | +0.331 [0.291, 0.374] | 5 of 5 | **met** |
| KS-02: relatedness of neighbours, birth on a random cell (against next to the mother) | -0.001 | 0.349 | -0.350 [-0.361, -0.339] | 5 of 5 | **met** |

40 seed pairs each (20 for KS-01b); all p (Holm, four tests) below 0.0001. No species died out in any of the 200 runs or the 40 contests.

### Reading

- **Selection is visible at this size.** In the original world (about 21 prey) an allele that halved its bearer's energy loss still lost to chance in 56 of 200 runs. Here an
  advantage of 2% moved the share from about one half to two thirds in 2,000 steps. This shows that a small direct advantage is measured; whether costly help, whose effects fall
  on others and may depend on how common it is, can be measured as well is not tested.
- **Selection slowed the decay of inherited networks; it did not improve them.** Without selection, mutations made the networks much worse (0.10 against the trained one). With selection, the evolved networks
  held 0.43 [0.38, 0.47] against the trained one: below one half, so after 10,000 steps they were somewhat worse than where they started, not better. Selection removes bad
  mutations; there is no sign that it finds better behaviour in this time. Behaviour new to the trained policy, such as help, would have to arise against that.
- **Predators live near relatives** (0.35 more often the same founder than random pairs, on a scale from 0 to 1) because they are born next to their mother. This is clustering of ancestry that could
  support kin selection; it says nothing yet about relatedness at a helping allele or about Hamilton's rule. Nobody
  was given a preference for relatives. As before, clustering alone is not kin selection: nobody helps anybody in any of these runs.
- In the long runs only about 6 (evolving) or 7 (drifting) of the 384 founder lineages were left after 10,000 steps. Relatedness counted by founder then says little; later steps (KS-03 onwards) need
  relatedness from the family tree.

### Limits

1. One world size, one mutation size (0.03 of each layer's spread), 10,000 steps. The mutation size was chosen in exploration, with seeds below 1,000.
2. The effects were known from that exploration before registering (stated there); these runs check them on new seeds and all five policies.
3. Children are copies of one parent. Every predator acts by its own network; prey share one, frozen, trained without the changes made here.
4. Animals act in a new random order every step, not in the engine's alphabetical order; population sizes were close under both orders in exploration.
5. KS-01b shows that selection acts on inherited networks by removing worse ones. It does not show that it can build new behaviour.

**Predictions:** KS-01a 10% met (98%), 2% met (90%), KS-01b met (92%), KS-02 met (98%); "evolved clearly better than the trained network" (10%): not so.

## KS-03 with predators: how relatedness affects competition for prey (2026-12-15; [PREREG_KS03.md](PREREG_KS03.md))

Codex's KS-03 with the roles swapped: does a predator's competition fall on its relatives? Removal experiments in the keyed world (each animal its own random
numbers; networks in batches of fixed size): at 20 forks per run, three copies of the world each lose about 14 predators far apart, and the extra prey energy
eaten by every predator within 20 cells of a removed one is counted over 100 steps, minus the background (the gain 16-20 cells away). Kin: same ancestor born
at least 500 steps before the fork. 5 policies x 5 seeds x 2 arms (newborns next to the mother, or on a random free cell). Registered and reviewed by Codex in
commit `29e3ccce`; run 03:59-06:14 (2 h 15, a little over the 1-2 h stated in the registration; same design). The halfway rule was checked automatically after
30 runs and did not stop the run; no other partial result was looked at. Raw output: [data/ks03/runs.jsonl.gz](data/ks03/runs.jsonl.gz), verdict:
[data/ks03/verdict.json](data/ks03/verdict.json).

```sh
python -m predpreygrass.evolutionary.discrete_space.eco_evolutionary_kin_selection.ks03_runs --runs-dir <base_environment_discrete/runs> --out <new folder> --workers 4
```

| test | local births | random birth places | difference [95% interval] | policies in the right direction | verdict |
| --- | --- | --- | --- | --- | --- |
| H3a: extra prey energy per predator 1-5 cells from a removed one, minus background | +0.35 | (not tested) | +0.35 [0.26, 0.44] against 0 | 5 of 5 | **met** |
| H3b: extra prey energy to the removed predator's kin 1-5 cells away, beyond their share by chance, per removed predator | 0.28 | 0.02 | +0.26 [0.16, 0.37] | 5 of 5 | **met** |

25 pairs each, p (Holm) below 0.0001; no species died out in any of the 50 runs; about 20,700 removed predators per arm.

**Described (registered, no pass bar), local births, kin at depth 500:**

| quantity | value [95% interval over runs] |
| --- | --- |
| extra prey energy per predator, by distance (minus background) | 1 cell: 0.74 [0.45, 1.04]; 2-3: 0.45; 4-5: 0.23; 6-10: 0.12; 11-15: 0.08 |
| per kin and per non-kin predator 1-5 cells away | 0.32 and 0.36 |
| relatedness of next-door neighbours, r1 (counts) | 0.33 |
| relatedness of all predators 1-5 cells away (counts) | 0.24 |
| r_c, relatedness of the local extra competition (1-5 cells) | 0.21 [0.14, 0.31] |
| r_c within 1-10 and 1-15 cells | 0.20 and 0.17 |
| r1 - r_c (1-5 cells) | 0.12 [0.02, 0.20] |
| r_c with children instead of prey eaten | 0.16 [-0.02, 0.33] |
| a removed predator would have eaten, in 100 steps | 10.4 prey energy |

At the other depths the same pattern: r1 - r_c was 0.12 [0.02, 0.21] (250 steps), 0.10 [-0.01, 0.19] (1,000) and 0.06 [-0.04, 0.15] (founder). With random
birth places all relatedness measures were close to 0.

### Reading

- **Competition is local but spreads further than families.** The extra prey per predator was greatest among next-door neighbours and fell with distance,
  still measurable 11-15 cells away. Because there are many more predators further away, next-door neighbours received only about 7% of the total gain
  within 1-15 cells. Relatives cluster more tightly (r1 0.33, 0.24 over 1-5 cells).
- **Pooled over 1-5 cells, relatives gained about as much per head as non-relatives** (0.32 and 0.36; not adjusted for distance, no interval for the
  difference). r_c (0.21) was close to the relatedness of all predators 1-5 cells away (0.24), consistent with the kin share of competition following from
  how many relatives live nearby.
- **So a predator's local competition falls on relatives less than help to a next-door neighbour would** (r1 - r_c about 0.12, interval above 0 but not
  clearly above 0.1). This is consistent with partial, not complete, cancellation of help to next-door neighbours by competition between relatives. It does not
  establish it: what was measured is competition in prey eaten over 100 steps after thinning out about 1% of predators, near the removed ones; not Hamilton's
  b and c, which are regressions of relative fitness on a help gene (`KS04_HAMILTON.md`), and not the effect of help itself.
- Nobody helps anybody in these runs; nothing here is evidence of kin selection.

### Limits

1. About 14 predators were removed together in each copy; a predator's gain is a response to that thinning, attributed to the nearest removed one; the
   background correction assumes the far part is even and the same for kin and non-kin (registered limitation, not tested).
2. Prey energy eaten over 100 steps; children (a closer measure of fitness) were too noisy (r_c 0.16, interval -0.02 to 0.33).
3. Kin from the family tree (shared ancestor), a proxy for relatedness at a gene.
4. One world size, one mutation size, burn-in of 1,000 steps.

**Predictions** (registered): H3a met 85%, H3b met 70%: both met. r_c about 0.3: it was 0.21. r1 - r_c about 0.05, with 20% that its interval lies wholly
above 0.1: it was 0.12 [0.02, 0.20], not wholly above 0.1.

## First screen of help by predators whose fertility fades (2026-12-15; [PREREG_AGEING.md](PREREG_AGEING.md)): stopped halfway, not met

Question: with humanlike ageing (fertility fading gradually and at random from about 35 to 50 years, a wait of about 3 years
after each birth, old-age deaths peaking at 72), is energy worth clearly more to a young mother (20-30 years) than to a predator
of 40-50? Bar: gain of a helped mother more than 6 times the loss of a 40-50-year-old (r·b ≥ 2c at r = 1/3). No help gene:
energy is moved by hand in copies of the world, and the effect is counted in all descendants born in the next 200 steps (80 years).

- Code: commit `af2ca0e9` (Codex review before the run: three defects fixed, see the registration). Run: unit `ageing-screen`,
  06:41-06:55, 4 workers on the graphics card; command in PREREG_AGEING.md.
- Raw output: `data/ageing/runs.jsonl.gz`, verdict `data/ageing/verdict.json`.
- **Halfway kill rule applied**: after 10 runs (policies 43-47, seeds i = 0, 1) the mean S3 margin was −0.20, not above 0. Stopped;
  the registered verdict of S3 and S3b is "not met". The other 10 runs were not run.

| Test | Bar | Result | Verdict | Predicted |
|---|---|---|---|---|
| S1 viable | 18 of 20 registered; the judge scaled it to 9 of 10 at the halfway stop (not stated in the registration) | 10 of 10 | met at the interim only; the full test was not reached | met, ~95% |
| S2 storage | ≥ 50% of 40+ hold more than two gifts | 86% | met | met, ~90% |
| S3 mothers | margin b − 6c > 0 | −0.20 (runs −2.36 to +1.91) | not met (stopped) | ~45% |
| S3b newborns | margin > 0 | −0.67 | not met (stopped) | ~5% |

Described (10 runs, 15 forks each; means over runs with 95% intervals over runs):

| | descendants per 2.5 energy |
|---|---|
| gain of a helped mother (20-30 years) | 0.70 [0.63, 0.78] |
| gain of a helped newborn | 0.23 [0.02, 0.42] |
| loss, predators 20-30 | 0.54 [0.42, 0.66] |
| loss, 30-40 | 0.23 [0.04, 0.41] |
| loss, 40-50 | 0.15 [0.03, 0.27] |
| loss, 50+ | 0.07 [−0.03, 0.16] |

- Ratio of the pooled gain of mothers to the pooled loss at 40-50: 4.7 (no bootstrap interval: in some resamples the pooled loss
  was not above 0). The loss at 40-50 varied strongly between runs (−0.19 to +0.49), and the factor 6 multiplies that noise.
- About 490 predators and 2,930 prey. Median energy: 8.8 (20-30), 8.3 (30-40), 8.8 (40-50), 12.2 (50+).
- Opportunity and cue: a 40-50-year-old has on average 0.28 newborns (up to 35 steps old) and 0.10 young mothers within its
  7 × 7 view; 46% of those newborns and 19% of those mothers are its own descendants.

### Reading

- A gift to a young mother adds about 0.7 descendants; taking the same energy from a 40-50-year-old costs it about 0.15
  (including grandchildren through living children, since the fix to the descendant count). So energy is worth about 4-5 times
  more to the young mother, less than the registered 6 times. By the bare rule (r·b > c) at r = 1/3, 0.23 against 0.15 would be
  positive, but without the registered room to spare and with a wide interval on c. One plausible reading: in this world fading
  fertility still leaves 40-50-year-olds some births (relative fertility 0.36-0.05 there), so their energy is not yet free.
- Predators of 50+ hold the most energy and lose least by giving (0.07, interval including 0). This was not a registered test
  and was seen after the result; it suggests, but does not show, that the oldest predators are the better candidate helpers.
- Help can only reach young that are near. At a fork a 40-50-year-old had on average 0.10 young mothers in view, and only one in five of
  those was its own descendant, so help given without recognition would mostly reach non-descendants. The relatedness of such
  receivers was not measured here; if it is below the 1/3 of next-door neighbours in KS-03, b/c of 4.7 leaves less room. A cue
  that lets the helper recognise its descendants (the user's design for KS-04) could raise it, if help came to be restricted to
  them; not tested.
- Newborns gain little (0.23, interval from 0.02), as in the pilot.
- The partial results were looked at only through the registered halfway rule; nothing in the registration was changed.

### Limits

- Energy is moved by hand and only once per fork; a help gene would give repeatedly and to chosen receivers.
- Gift and cost are measured in different copies; interactions are not measured.
- Only half the registered runs; the stop was by the registered rule.
- These are effects of moving energy, not Hamilton's regression b and c.

## Two follow-up screens of help by older predators (2026-12-15; [PREREG_AGEING2.md](PREREG_AGEING2.md)): both met

Requested by the user after the first screen ("do 1 and 2"). `old`: predators of 50+ bear the cost, world unchanged. `early`:
fertility ends at 45 instead of 50, predators of 40-50 bear the cost. In both, unlike the first screen, only the giving group loses
energy in the cost copy and only young mothers (20-30) get gifts in the gift copy, so effects of treating several groups do not mix.

- Code: commit `8689ba8f` (Codex review before the run: three findings fixed, see the registration). Run: unit `ageing-screen2`,
  `old` 10:18-11:52, `early` 11:52-13:14, 4 workers on the graphics card; command in PREREG_AGEING2.md.
- Raw output: `data/ageing_old/` and `data/ageing_early/` (`runs.jsonl.gz`, `verdict.json`).
- Halfway checks passed (mean margin 0.57 in both after 20 runs); both screens ran all 40 runs. The partial results were looked
  at only through the registered halfway rule.

| Test | Bar | `old` (50+ give) | `early` (fertility ends at 45, 40-50 give) |
|---|---|---|---|
| S1 viable | ≥ 36 of 40 runs | 40 of 40: met | 40 of 40: met |
| S2 storage | ≥ 50% of givers hold more than two gifts | 88% (50+): met | 89% (40+): met |
| S3 margin b − 6c > 0 | p < 0.05, ≥ 4 of 5 policies | +0.71 [0.50, 0.92], p = 5e-6, 5 of 5: **met** | +0.65 [0.31, 0.98], p = 5e-4, 5 of 5: **met** |
| Predicted chance of S3 | | ~35% | ~30% |

Described (means over 40 runs, 95% intervals over runs; descendants per 2.5 energy):

| | `old` | `early` |
|---|---|---|
| gain of a helped young mother (b) | 0.72 [0.66, 0.77] | 0.75 [0.70, 0.81] |
| loss of a treated giver (c) | 0.001 [−0.03, 0.03] (50+) | 0.018 [−0.04, 0.07] (40-50) |
| predators / prey | 477 / 2,990 | 383 / 3,340 |
| median energy 40-50 / 50+ | 8.7 / 12.1 | 9.5 / 13.6 |
| young mothers in view of a 40-50-year-old at a fork | 0.10, 19% its own descendants | 0.09, 21% its own descendants |

### Reading

- **The registered bar is met, but because the cost is about zero, not because the gain is large.** The gain of a mother is the
  same as in the first screen (about 0.7). What changed is the cost: about 0 for predators of 50+ and for 40-50-year-olds whose
  fertility ends at 45 (both intervals include 0). Energy held by a predator that can no longer (or hardly) reproduce is worth
  almost nothing to its own descendants in this world. The ratio b/c is not informative when c is about 0 (point values 980 and 43).
- **What this means for kin selection.** Even taking these numbers as rough stand-ins for b and c (they are not Hamilton's
  regression coefficients), r·b > c would need only a small r (about 0.001 for `old`, 0.02 for `early` at the point estimates;
  the cost intervals reach 0.035 and 0.074). The results are consistent with little direct cost of a single withdrawal for
  these predators: help by them would be cheap, and non-helpers would gain little by keeping their energy. That would be help
  with at most a weak dilemma, close to the easy case of PredPreyGrass/CLAUDE.md section 1, and in line with the grandmother
  hypothesis in humans, where post-reproductive help is thought cheap for the helper. It does not show kin selection, and it
  does not exclude a dilemma. Help at younger ages is likely costlier (the first screen: 0.15 at 40-50 with fertility ending at
  50, but measured with mixed treatments).
- **Spillovers remain within the treated group.** Only one age group is treated now, but half of it is treated at once, and
  treated predators can be related or compete with each other, so an individual's measured loss can hold effects of other
  treated predators. This does not change the registered verdicts; it limits reading them as individual costs.
- **The two screens do not isolate their reasons.** Compared with the first screen, each changed two things: the giving group or
  the world, and the isolated treatment. In the first screen the 40-50 and 50+ losses (0.15, 0.07) also held effects of energy
  taken from their younger descendants at the same time; how much of the drop to about 0 comes from that is not known. So `early`
  does not show that ending fertility at 45 is what made help cheap; one plausible part is, since fertility at 40-50 is lower there.
- With fertility ending at 45, there were fewer predators (383 against 477) and more prey.
- Opportunity is still rare: at a given moment a 40-50-year-old has about 0.1 young mothers in its 7 × 7 view, one in five of them its
  own descendant.

### Limits

- Energy is moved by hand, once per fork; no help gene, no choice of receiver.
- The gain is that of a random young mother, not of one an older predator could reach.
- `old` was chosen after seeing the first screen's data (new seeds). Up to about 10% chance that one of two screens passes by luck
  if neither effect is real; both passed with small p-values.
- These are effects of moving energy, not Hamilton's regression b and c.

## KS-04 pilot: help traits evolving (2026-12-15, exploration seed 41, policy 43; not a test)

Approved by the user ("do as you suggested"). Code `ks04.py` at commit `ed122b7d` (before Codex's fixes). One run per arm, 20,000
steps, CPU. Raw output: `data/ks04_pilot/`.

| Start | Arm | onset (years) | g_kin | g_other | share helping |
|---|---|---|---|---|---|
| nobody helps (60, 0, 0) | kin cue | 43 | 0.99 | 0.49 | 32% |
| | random cue | 50 | 0.19 | 1.66 | 22% |
| | sham (no energy moves) | 56 | 0.19 | 0.65 | 17% |
| | random birth places | 52 | 0.95 | 0.29 | 23% |
| help at 40 (40, 1, 1) | kin cue | 35 | 0.99 | 1.35 | 39% |
| | random cue | 51 | 2.59 | 1.22 | 23% |

Reading: help rose in the sham arm too (the traits drift away from their bounds), and g_kin − g_other swung between −1.5 and +0.7 in
arms where the cue carries no information; one run per arm cannot separate selection from drift. So the registered run
(PREREG_KS04.md) uses 20 seed pairs per arm. The random arm here had a defect (the current label could be drawn as its own source),
fixed before registration.

## Isolated screen: cost of help at 40-50 with fertility to 50, giving group treated alone (2026-12-15; [PREREG_AGEING3.md](PREREG_AGEING3.md)): S3 not met, cost undecided

Approved by the user ("do as you suggested"). The first screen's world (fertility ends at 50); 40-50-year-olds give; in the cost copy only
they lose energy, in the gift copy only young mothers get it. 40 runs, no halfway stop.

- Code: commit `5222fb09`. Run: unit `ageing-screen3`, 13:29-15:14, 4 workers on the graphics card. Raw output: `data/ageing_isolated/`.

| Test | Bar | Result | Verdict | Predicted |
|---|---|---|---|---|
| S1 viable | ≥ 36 of 40 | 40 of 40 | met | ~95% |
| S2 storage | ≥ 50% of 40+ hold two gifts | 86% | met | ~90% |
| S3 margin b − 6c > 0 | p < 0.05, ≥ 4 of 5 policies | +0.24 [−0.05, 0.53], p = 0.11, 5 of 5 | **not met** | ~55% |

Main description (registered reading by the interval of c):

| | descendants per 2.5 energy |
|---|---|
| gain of a helped young mother (b) | 0.68 [0.63, 0.73] |
| loss of a treated 40-50-year-old (c), 30 forks | 0.073 [0.027, 0.120] |
| the same, first 15 forks only (the first screen's period) | 0.108 [0.043, 0.173] |

- Reading as registered: the upper bound (0.120) is not below 0.10, the lower bound (0.027) is not above 0.05: **undecided** (predicted
  cheap ~45%, costly ~20%, undecided ~35%; c predicted about 0.05).
- Beside the earlier screens (different seeds, no test between them): first screen, all groups treated, 0.15 [0.03, 0.27]; `early`
  (fertility ends at 45), 0.018 [−0.04, 0.07]; here 0.073 [0.027, 0.120]. The interval here lies above 0: taking energy from 40-50-year-olds was followed
  by fewer descendants per treated predator when fertility runs to 50 (spillovers among treated relatives possible), at a point ratio b/c of about 9 (not a registered quantity). This is consistent with
  help at 40-50 being mildly costly in this world, between the nearly free help of predators past fertility and the costlier help of
  younger ones; it does not separate why the first screen's estimate was higher.
- For KS-04 (running): help given at 40-50 in that world likely carries a small direct cost, so the withhold test (T3) there can detect
  a cost only if evolved helpers give at those ages or younger.

### Limits

As PREREG_AGEING2.md: energy moved by hand; half of the group treated at once (spillovers among treated relatives possible); effects of
moving energy, not Hamilton's regression b and c.

## KS-04 stage 1, registered run ([PREREG_KS04.md](PREREG_KS04.md)): stopped at halfway by the user for futility; registered tests incomplete, stage 1 not demonstrated

**What was tested.** Predators carry three inherited help traits (onset age, gift to young marked as own child or grandchild, gift to
other young; founders: nobody helps). After each step, predators past their onset with energy above 5 give one gift to a random young
predator (20-30 years) in view. Four arms on the same seeds: kin cue, random cue, sham (no energy moves), scatter (newborns on a random
cell). T1: gift size kin minus sham; T2: g_kin − g_other, kin minus random (plus the within-arm interval above 0); T3: surviving own
children a helper loses by helping (withhold copies).

**Run.** Started 2026-12-15 14:31 (unit `ks04`, 7 CPU workers, branch `research/kin-selection-ks00-02`, code at `7e75521d`, command in
PREREG_KS04.md), output `data/ks04/runs.jsonl.gz` (40 runs) and `data/ks04/verdict_stopped.json`. Halfway (40 of 80 runs, all reached
20,000 steps, no withhold copy died out) at 19:01; the registered futility rule did not stop it (T1 and T2 both pointed the right way).
At 20:20 the partial results were looked at for a status request (only the predictions were updated; nothing registered was changed).
At 20:25 **the user stopped the run** on my advice for futility (chance of meeting all tests below 1%, T3 decided at a cost of
0 in all runs, and a miss would not change the next decision). The registered halfway rule did not fire, and the registered tests need
18 pairs; so this is not a completed registered negative result: **registered tests incomplete; stage 1 not demonstrated**. The
software applies "not met" to a stopped run (column below), as an administrative outcome.

**Results at halfway** (10 pairs per test, 5 policies x 2 seeds; unadjusted):

| Test | Result | Policies right way | Verdict (software, stopped run) | Predicted chance | Outcome |
|---|---|---|---|---|---|
| T1 help above drift (gift kin − sham) | +0.09 [−0.13, 0.35], p 0.52 | 3/5 | not met | ~45% | not demonstrated |
| T2 recognition used (g_kin − g_other, kin − random) | +0.21 [−0.24, 0.71], p 0.45 | 2/5 | not met | ~30% | not demonstrated |
| T2 within the kin arm | +0.15 [−0.05, 0.38] (sham arm +0.15 too) | | | | |
| T3 surviving own children lost by helping | 0 in all 10 runs (129 helpers, mean age 58, 22% under 50) | | not met | ~25% | not demonstrated |
| All three | | | | ~10% | not demonstrated |

Random-cue leak 0.011 (below 0.10, T2 would have been valid).

**Described.** Mean gift size: kin 0.63, random 0.70, sham 0.54, scatter 0.56; share of predators helping 0.19-0.24 in all arms; onset
kin − sham −2.0 years [−6.5, 2.2]. Own children lost per helper −0.02 [−0.06, 0]; all descendants born in the 200-step window +0.32
[−0.20, 0.90] (copy without helping minus base; interval includes 0). Predators: kin 474, random 478, sham 399, scatter 635; kin minus
sham +75 [29, 135], 5/5 policies, and random minus sham about the same (+79).

### Reading

- Gift size showed no detectable excess over the sham arm, where gifts move no energy but mutation from the bounds is the same; this
  is consistent with drift. Ten pairs cannot rule out weak selection for the help gene.
- Kin got slightly more than others within the kin arm (+0.15), but the sham arm shows the same gap (+0.15), so the gap is consistent
  with drift; use of the cue was not shown.
- No surviving-child cost was observed over the next 200 steps (0 in all runs; most helpers were past fertility, mean age 58). Costly
  help, and so a dilemma, was not demonstrated; this does not show that help costs nothing (all descendants: +0.32, interval
  including 0).
- Moving energy to young predators went with more predators in the world (about +75 against sham, with the kin and with the random
  cue): higher predator abundance, not a demonstrated reproductive benefit, and no detectable advantage for the help gene.
- Relatedness was low: only about 1 in 6 gifts reached true kin in the pilot (gifts go to a random young predator in view).

### Limits

Half the registered runs (10 pairs instead of 20); the stop was the user's decision on my advice, not a registered rule. Single
ecology (fertility to 50, view 7 x 7, young 20-30). Selection over about 275 generations; a weaker effect could need longer.

### Decision

Stage 1 not demonstrated; no stage 2. The line is at its hard stop for KS-04. Possible next rung (needs the user's approval): gifts only to
young marked as kin (recognition assumed, shuffled-cue control), to raise relatedness; it would likely still show no cost to helpers
past fertility.

## Paper screen: gifts only to young marked as kin (2026-12-15; [PAPER_KIN_ONLY.md](PAPER_KIN_ONLY.md)): not decisive, no run

Asked by the user after KS-04. From earlier measurements, r x b came to at least about 3.7 times c at the upper limits of c (bar 2; cost of 50+ indistinguishable from 0), but only with two inputs assumed
rather than measured (relatedness of marked receivers, a crude correction for competition). The same inputs imply that g_kin should
have risen above sham in KS-04, which showed no sign of it (+0.09 [−0.17, 0.36], 10 pairs, not excluded). A kin-only rule also does not
by itself make kin gifts more frequent (about one per helper lifetime). Judged not decisive, not a basis for a run. Predicted pass ~55%;
met the bar conditionally, not accepted as a pass. Codex review: the competition correction and the 0.87 were unmeasured, and KS-04 does
not exclude a response; wording fixed accordingly.

## Kin-only forks, best case ([PREREG_KIN_FORKS.md](PREREG_KIN_FORKS.md)): F1 and F2 met

**What was tested.** In KS-04's world with nobody else helping, single predators aged 50+ (past fertility) were followed in matched
copies for 200 steps: giving 2.5 energy per step only to family (descendants of their grandmother; full recognition; receivers under 30;
reach 21 x 21), giving the same to anyone within reach on the same condition, or giving nothing. Outcome: living family members at
step 200, copy minus base.

**Run.** 2026-12-15 21:04-23:04, unit `kin-forks`, code `d244f559`, 20 worlds (5 policies x 4 seeds), 640 focals, all worlds complete,
no round skipped. Halfway at 22:01, not stopped; partial results looked at 22:52 for a status request (predictions only). Output
`data/kin_forks/runs.jsonl.gz`, `verdict.json`. Command in PREREG_KIN_FORKS.md.

| Test | Result (per world, 20 worlds) | Policies | Holm p | Verdict | Predicted | Outcome |
|---|---|---|---|---|---|---|
| F1 kin-only giving raises the family | +0.94 [0.61, 1.31] family members | 5/5 | 6e-5 | met | ~40% | met |
| F2 kin-only beats giving to anyone | +0.63 [0.28, 0.97] | 5/5 | 0.003 | met | ~30% | met |
| Both | | | | | ~25% | met |

**Described.** Gifts per focal: kin copy 3.1 (all to family, 1.7 to own descendants), 6.4 energy; any copy 3.2 (2.0 to family), 6.6
energy. 57% of focals gave at least once; among them F1 was +1.64. Time course, family: kin − none +0.47 / +0.78 / +0.94 at 50 / 100 /
200 steps; any − none +0.33 / +0.40 / +0.31. Own descendants: kin − none +0.24 / +0.31 / +0.17; any − none +0.16 / +0.13 / −0.02.
Mean focal age 62; mean living family in the base 7.6.

### Reading

- In this best case, an old predator's gifts to family went with more living family members 200 steps later (about 0.9 per helper; the ratio
  of mean family gain to mean energy given, about 0.37 per 2.5 energy, is descriptive only, not an estimated effect per gift), and aiming at family did better than giving to anyone nearby. This is a demographic benefit to the
  family, measured in the real world with competition.
- It is not selection on a help gene: family members need not carry a rare helper's gene (a new mutation is carried only by the helper's
  own descendants, where the gain was smaller, +0.17 at 200 steps, not tested), helping is not inherited here, and the helpers were past
  fertility, so no cost and no dilemma were shown.
- Departures from KS-04 that could explain the difference with KS-04's null: full recognition, a wider family, younger receivers, a
  reach three times the view, gifts of 2.5 (larger than KS-04's evolved ~0.6). Several changed at once, so none is isolated.

### Decision

Background for the new line (GOALS_KIN.md): the benefit side of help to kin can be detected in PPG's ecology when help reaches kin. The
old line (help by old predators) ends here; no further step on it.
