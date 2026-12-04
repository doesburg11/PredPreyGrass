# eco_evolutionary_aging

The evolution of aging (senescence) in PredPreyGrass, inspired by Primer's
*Simulating the Evolution of Aging* (2025). Selection weakens with age
because extrinsic causes may already have killed the animal. The two
mechanisms are mutation accumulation and antagonistic pleiotropy. In PPG,
prey are mostly eaten and predators mostly starve, so the two species face
different extrinsic mortality. Design, ladder and pre-registration are in
[DESIGN.md](DESIGN.md), outcomes in [RESULTS.md](RESULTS.md).

## Status (2026-12-04): steps 1 and 1b done; step 2: force of selection measured in PPG, evolution in PPG not met (step 2c)

Step 1: T2 and T4 met, T1 not met (5/10 runs), T3 not evaluable, because at
m = 0.005 animals outlived the 0-400 activation range. Step 1b re-ran the
uniform and deaths-regulated arms with a 0-1600 range: T1b, T2b and T3b all
met. The toy shows the Primer mutation-accumulation pattern, earlier onset
under higher uniform mortality when density acts on births (A50 about 500 vs
150), almost no shift when density acts on deaths at all ages (+4.8,
consistent with Abrams 1993), and later onset under one condition-dependent
rule that also raises total extrinsic mortality (step 1, T4). These are toy
results, not claims about PPG.

Step 2a measured lifespans and causes of death in PPG (CT-05, frozen):
predators mostly starve, essentially always among the weakest, prey are mostly caught, and
populations are about 11 predators and 24 prey per island. Step 2b ran the
toy at those sizes and failed its pre-registered screen. Hazard alleles
accumulated at every age, senescence caused most deaths, and the screen gave no
interpretable onset age to compare. A second screen with sexual
reproduction and free recombination (step 2b-sex) failed the same way, so the
result does not support Muller's ratchet as a sufficient explanation. A candidate explanation,
not tested, is drift load: each further hazard allele costs less the more
an animal already carries, and 11-24 animals cannot hold back alleles of
small cost. With all 8 islands fully mixed (88 predators, 192 prey;
step 2b-pool) the toy passed its screen: early-bin frequencies were low and
onset was earlier for prey-like than predator-like demography in 8/8 seeds.

Step 2d measured Hamilton's force of selection directly from PPG
demography, with no aging genome. The share of lifetime reproduction still
ahead falls to half at age 85 decisions in prey and 341 in predators (to
10% at 254 and 930). Selection against an age-specific hazard therefore
fades earlier in prey, which under Hamilton's model supports the module's
main hypothesis of earlier senescence in prey (T2d met; predators' values are biased low by
the episode length, which works against the test).

Step 2e added PPG's islands and episode resets to the toy (founders keep
their age; a share d of founders drawn from all islands). It passed at
d = 0.25 and d = 1.0 (PRED A50 about 660-720, PREY about 100-120, 8/8
seeds), so step 2c, evolving aging in PPG itself with migration
d = 0.25, looked feasible. Step 2c was then built and run (2026-12-04):
toy gate passed, but 3 of 4 registered PPG runs became invalid
(predators extinct across all islands) and seed 0 was stopped without an
endpoint, so 2c is not met (hard stop; see RESULTS.md).

| step | what | status |
| --- | --- | --- |
| 1 | minimal NumPy model ([minimal_sim.py](minimal_sim.py)): mutation accumulation; uniform vs condition-dependent extrinsic mortality; density regulation via births vs deaths (Abrams 1993) | done: T2, T4 met; T1 not met; T3 not evaluable. Step 1b (range 0-1600): T1b, T2b, T3b met |
| 2 | PPG continuous, frozen policy, persistent gene pool carrying genomes and ages across episodes, predators vs prey | 2a measured; 2b screens failed at 11/24 animals per island (asexual, sexual), passed with 8 islands mixed; 2d: force of selection fades ~4x faster in prey (met); 2e: toy with islands + resets passed at migration 0.25; 2c not met 2026-12-04 (toy gate passed, but 3/4 registered runs invalid with predators extinct, seed 0 stopped without endpoint; hard stop) |
| T1 | transfers and aging: imposed end of fertility, helping allele toward young kin, race from the start | not met 2026-12-04: helping allele drifted, old age disappeared as without helping; line closed (hard stop) |
| 3 | antagonistic-pleiotropy allele | not built |
| 4 | learning on (PPO) while the genome evolves | not built |

Steps 2 and later fork
[eco_evolutionary_continuous_traits](../eco_evolutionary_continuous_traits/),
which already has per-agent genomes, inheritance with mutation and a gene
pool pooled across workers and saved with checkpoints.

## Files

- [genes.py](genes.py): `AgingGenome`, the haploid aging genome (one per species).
- [minimal_sim.py](minimal_sim.py): the step-1 model and its analysis helpers (A50, l(x), q(x)).
- [measure_ppg.py](measure_ppg.py): step 2a, lifespans and causes of death in PPG.
- [run_step2b.py](run_step2b.py): step 2b, the theory screens (asex, sex, pool).
- [force_of_selection.py](force_of_selection.py): step 2d, Hamilton's force of selection from PPG demography.
- [run_step1.py](run_step1.py): the registered arms, runs, tests and plots;
  [launchers/run_step1.sh](launchers/run_step1.sh) runs everything.
- [tests/](tests/): `pytest predpreygrass/evolutionary/continuous_space/eco_evolutionary_aging/tests`.
