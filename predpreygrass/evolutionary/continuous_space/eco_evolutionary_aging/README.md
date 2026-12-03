# eco_evolutionary_aging

The evolution of aging (senescence) in PredPreyGrass, inspired by Primer's
*Simulating the Evolution of Aging* (2025). Selection weakens with age
because extrinsic causes may already have killed the animal. The two
mechanisms are mutation accumulation and antagonistic pleiotropy. In PPG,
prey are mostly eaten and predators mostly starve, so the two species face
different extrinsic mortality. Design, ladder and pre-registration are in
[DESIGN.md](DESIGN.md), outcomes in [RESULTS.md](RESULTS.md).

## Status (2026-12-03): step 1 done (hard stop), step 2 not started

Step 1: T2 and T4 met, T1 not met (5/10 runs), T3 not evaluable. Both
failures come from one design limit: at m = 0.005 animals outlive the
0-400 activation range, so no onset age exists. Where lifespans fit the
range, the Primer mutation-accumulation pattern is clear, and
condition-dependent mortality delays onset (5/5). Under regulation via
deaths, onset barely moves with m (consistent with Abrams; not formally
tested).

| step | what | status |
| --- | --- | --- |
| 1 | minimal NumPy model ([minimal_sim.py](minimal_sim.py)): mutation accumulation; uniform vs condition-dependent extrinsic mortality; density regulation via births vs deaths (Abrams 1993) | done: T2, T4 met; T1 not met; T3 not evaluable |
| 2 | PPG continuous, frozen policy, persistent gene pool carrying genomes and ages across episodes, predators vs prey | not built |
| 3 | antagonistic-pleiotropy allele | not built |
| 4 | learning on (PPO) while the genome evolves | not built |

Steps 2 and later fork
[eco_evolutionary_continuous_traits](../eco_evolutionary_continuous_traits/),
which already has per-agent genomes, inheritance with mutation and a gene
pool pooled across workers and saved with checkpoints.

## Files

- [genes.py](genes.py): `AgingGenome`, the haploid aging genome (one per species).
- [minimal_sim.py](minimal_sim.py): the step-1 model and its analysis helpers (A50, l(x), q(x)).
- [run_step1.py](run_step1.py): the registered arms, runs, tests and plots;
  [launchers/run_step1.sh](launchers/run_step1.sh) runs everything.
- [tests/](tests/): `pytest predpreygrass/evolutionary/continuous_space/eco_evolutionary_aging/tests`.
