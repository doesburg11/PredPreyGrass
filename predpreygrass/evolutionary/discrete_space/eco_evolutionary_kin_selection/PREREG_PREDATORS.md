# KS-00 to KS-02 with predators as the ones that inherit (registered 2026-12-15, before the runs)

- **Why.** The user wants Codex's plan (KS-00 to KS-05) with the roles swapped: predators stand for humans, so they inherit and evolve; prey keep one
  frozen trained policy. Predators start from the trained policy (the user's choice). The user also asked to scale the world up, because chance ruled with about 20 animals.
- **Goal.** Groundwork for KS-04, where level 1 (helping starts rare, spreads and lasts while non-helpers keep arising) can first be tested. No animal helps another here;
  nothing below can be evidence of kin selection or altruism.

## World

`fast_world.py`: the rules of `base_environment_discrete`, compiled. **KS-00** (tests, not statistics): replaying the engine's actions gives the same positions, energies, grid and
observations, number for number, in the original world with trained policies (3 policies, 600 steps) and in crowded worlds (4 runs).

Differences from the original in the runs below:

| difference | why |
| --- | --- |
| side 200 instead of 25; 64 times the founders and grass | about 1,250 predators instead of 19, at the same density |
| within a species, a new random acting order every step | the engine always uses the alphabetical order of names |
| founders and grass placed by a uniform shuffle of all cells | the engine lists a Python set of cells, whose order is not a uniform shuffle; KS-00 starts from the engine's own placement, so it tests the rules, not the start |
| no limit on IDs; 2,000 or 10,000 steps | the engine stops births at 2,000 IDs and runs at 1,000 steps |

No training, no reward, no recognition of relatives, no control of numbers. Children are copies of one parent.

## Runs: 5 trained policies, new seeds; the arms of a pair share policy and starting world

| | treatment | control | pairs | measure |
| --- | --- | --- | --- | --- |
| KS-01a | predators with allele 1 (half of the founders) lose 10% less energy per step; separately 2% less | the allele does nothing | 40 each | share of allele 1 at step 2,000 |
| KS-01b | every predator has its own network; a child's is its mother's plus noise (0.03 of each layer's spread); 10,000 steps | same, but all predators act by the trained network, so the weights only drift | 20 | share at step 1,000 of a new contest, half evolved (or drifted) founders, half trained, no mutation |
| KS-02 | newborn predators on a random free cell | next to the mother, as in the engine | 40 | relatedness of neighbours at step 2,000: (share of pairs within 2 cells with the same founder - share among all pairs) / (1 - share among all pairs) |

The same controls serve both KS-01a treatments and KS-02.

## Tests

Paired difference, two-sided sign-flip test on the mean, Holm over the four tests at 0.05. **Met**: p (Holm) below 0.05, the mean difference in the expected direction, and so in at least 4 of 5 policies. If a
species dies out, or the last step is not reached, in any run or contest of a test, that test is invalid. KS-01b shows that selection acts on inherited networks (at least by removing bad ones). Whether evolved networks
become *better* than the trained one is described, not tested.

**Stop rule:** KS-01b stops halfway (2 seeds per policy) as "not met" if evolving networks do not do better than drifting ones on average, or if a run or contest has already failed (then "invalid"). The other three tests are judged all the same,
with Holm still counting four. They take minutes.

## Known beforehand, and predictions

Exploration with policies 43 and 44 and seeds below 1,000 (two runs per setting or fewer): control share 0.41 and 0.55; 10% saving 0.98 and 0.99; 2% saving 0.71 and 0.74; relatedness 0.35
against about 0 with random birth places; evolved networks 0.47 against the trained one, drifted ones 0.03; noise of 0.1 was too much (evolved networks 0.005).
So the design was chosen knowing these effects; the runs check them with new seeds and all five policies.

Met: KS-01a 10% 98%, KS-01a 2% 90%, KS-01b 92%, KS-02 98%. Evolved networks clearly better than the trained one: 10%. If all are met, chance that KS-04 reaches level 1: about 12%.

## Note during the run (2026-12-15)

The first start (commit `867596cb`) finished and saved the 160 short runs, then crashed in the first long runs: out of graphics memory, because room was reserved for
20,000 genomes. No KS-01b result had been saved or seen. The reserve is now about twice the number of predators and the program can resume; nothing in the design, seeds or tests changed.
The short results had been seen when the long runs were restarted.
