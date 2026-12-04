# Draft pre-registration: step 2c, aging evolves in continuous PPG

Status: DRAFT v2 for the user's review, 2026-12-04 (Codex review of v1
applied; approved by the user 2026-12-04).
Built (ppg_aging.py, run_step2c.py; Codex review + re-review applied);
toy gate passed; RUN 2026-12-04: not met (seeds 1-3 predators extinct; seed 0 stopped), see RESULTS.md.

## Question

With behaviour frozen (CT-05 policies), does the AgingGenome evolve in
continuous PPG itself so that prey age earlier than predators, as PPG's
demography predicts (step 2d: force of selection falls to half at age 85
in prey vs 341 in predators) and as the island toy reproduced (step 2e)?

## Model

- Base: eco_evolutionary_continuous_traits environment, CT-05 checkpoint,
  frozen policies, inference only (as measure_ppg.py and evolve_frozen.py;
  no RLlib, so no API-stack mixing). Speed/vision/FOV traits do not
  evolve: every founder and every newborn gets an independent draw from
  CT-05's fixed gene pool (no inheritance, no mutation of these traits),
  so their distribution stays CT-05's and only aging evolves.
- Every animal carries an AgingGenome (asexual, as PPG reproduction):
  one common architecture for both species (same loci, activation ages
  0-2000, hazards; arch seed 0), 2000 loci, max hazard 0.02, 10%
  controls, mu 1e-4, so any species difference comes from demography, not
  from the genome. 2000 covers 2d's predator a10 (about 930) with room;
  prey loci above their lifespans accumulate as in the toy. One bin width
  (40 decisions) for both species.
- Per decision, after the environment step: each animal dies of senescence
  with probability 1 − survival(genome, age) (cause "senescent"; removed
  like a starved animal). Age unit: decisions, as in step 2a/2d.
- Births: the child inherits the parent's AgingGenome with mutation and
  starts at age 0.
- Islands and resets: 8 islands (processes) synchronized by episode
  index: every island plays episode e to its end (time limit or
  extinction); when all 8 have ended, founders for episode e+1 are drawn,
  then all start. At that point the founders (6 predators, 8 prey, PPG's
  counts) are drawn per species from that island's survivors, keeping
  genome AND age; each founder slot with probability d = 0.25 from all
  islands' survivors pooled (island_sim._draw_founders: random slot order,
  an island without survivors uses the pool, no animal used twice). If the
  pooled survivors of a species are fewer than its slots, the remaining
  slots are filled by copies (genome and age) of uniformly drawn
  survivors. Energy, position and velocity reset to PPG's initial values;
  only genome and age carry over. The base environment's archive
  resurrection is disabled. A species extinct on all islands at once:
  run invalid.
- Steps (fixed after the smoke test, 2026-12-04: 8.9 s per episode with
  8 islands, about 1250 decisions per episode, so about 4 h per run): the
  run ends at the first episode end at which the mean island has played
  2M decisions; every island must have played at least 1M (else invalid);
  at most 4000 episodes (else invalid). Senescence is applied after each
  environment step, including an episode's last decision. The newborn
  window is per island: births once that island has played 1.6M decisions
  (last 20%).
- Toy gate before the PPG runs: rerun the step-2e toy with exactly this
  architecture (common 0-2000, bins 40), d = 0.25, the chosen duration and
  4 seeds, with 2e's PRED/PREY demography; it must pass the pass rule
  below. If not, STOP (the architecture or duration cannot show the
  pattern even in the toy).

## Replicates and measures

- 4 independent runs (seeds 0-3), each 8 islands. Each run gives one
  predator and one prey A50 from newborn allele frequencies pooled over
  all islands in the last 20% of steps (2b/2e definitions: A50, Spearman
  ρ, first-bin ratio, censoring and invalid-endpoint rules as in
  run_step2b._pair; bins 40 for both).

## Hypotheses

- H2c-a valid pattern: in every run and for both species: valid
  endpoints by the run_step2b rules (not censored, not invalid), finite
  A50, first-bin ratio < 0.25, and Spearman ρ > 0 with p < 0.01. Any
  invalid or extinct run fails H2c-a.
- H2c-b prey earlier: prey A50 < predator A50 in 4/4 runs.
- H2c-c separation: max SD of A50 across runs < half the mean
  predator-prey difference.
- Met if a, b and c all hold. Senescence share of deaths, cause shares
  and population sizes reported descriptively.

## Interim kill check

No futility rule on the aging pattern (mutation accumulation may not
have produced a finite A50 by halfway; the toy gate checks the timescale
instead). Demographic stop only: if the mean number of living predators
per island, averaged over each episode's decisions, is below 4 for 50
consecutive episodes in any run, stop that run (invalid, so H2c-a fails)
and report.

## Hard stop

One registered run set. No retuning after results. If not met, step 2c
closes and steps 3-4 are not built on it without the user.

## Known limits (stated in advance)

- Frozen policies: behaviour cannot adapt to aging; old animals act like
  young ones apart from dying.
- Aging only adds a death risk (mutation accumulation); it does not lower
  speed or energy use.
- Founder counts, reset culls and energy renewal at each reset are
  ecological interventions of this design; their effect on the species
  contrast is not known in advance.
