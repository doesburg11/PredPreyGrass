# eco_evolutionary_aging

The evolution of aging (senescence) in PredPreyGrass, inspired by Primer's
*Simulating the Evolution of Aging* (2025). Selection weakens with age
because extrinsic causes may already have killed the animal. The two
mechanisms are mutation accumulation and antagonistic pleiotropy. In PPG,
prey are mostly eaten and predators mostly starve, so the two species face
different extrinsic mortality. Design, ladder and pre-registration are in
[DESIGN.md](DESIGN.md), outcomes in [RESULTS.md](RESULTS.md).

## Status (2026-12-04): steps 1 and 1b done (hard stop), step 2 not started

Step 1: T2 and T4 met, T1 not met (5/10 runs), T3 not evaluable, because at
m = 0.005 animals outlived the 0-400 activation range. Step 1b re-ran the
uniform and deaths-regulated arms with a 0-1600 range: T1b, T2b and T3b all
met. The toy shows the Primer mutation-accumulation pattern, earlier onset
under higher uniform mortality when density acts on births (A50 about 500 vs
150), almost no shift when density acts on deaths at all ages (+4.8,
consistent with Abrams 1993), and later onset under one condition-dependent
rule that also raises total extrinsic mortality (step 1, T4). These are toy
results, not claims about PPG.

| step | what | status |
| --- | --- | --- |
| 1 | minimal NumPy model ([minimal_sim.py](minimal_sim.py)): mutation accumulation; uniform vs condition-dependent extrinsic mortality; density regulation via births vs deaths (Abrams 1993) | done: T2, T4 met; T1 not met; T3 not evaluable. Step 1b (range 0-1600): T1b, T2b, T3b met |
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
