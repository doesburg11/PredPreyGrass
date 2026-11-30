# Results — eco_evolutionary_erl_coevolution

**Status: CLOSED (2026-10-02), POSITIVE result. Not a null; keep in this repo (not an archive candidate).**

**Key message: the new work replicates "nature + nurture beats nature alone" robustly.**
With prey-regulated carnivores (150×150), ERL prey went extinct in 1/20 runs vs. 10/20 for
evolution alone (E), p=0.003, and ERL also beats F and B. Against nurture alone (L) the
advantage is conditional: it shows up as prey survival in a harsh world (100×100: 3/20 vs.
13/20, p=0.003), and as ecosystem stability in an easier one (150×150: prey survival not
detectably different, but carnivores die out with L prey and never with ERL prey, 16/229
vs. 0/230, p≈1e-5). How the two combine (whether learning steers genetic evolution, i.e.
a Baldwin effect proper) is not shown.

Consolidated findings, 2026-09-28 to 2026-10-01. The dated, step-by-step log with
every run, including the dead ends, is in [README.md](README.md). All runs use
ERL prey (evolution + lifetime learning) unless stated. Results live under
`~/simulation_results/erl_results/coevo_*`.

## Related work: "nature + nurture beats nature alone" is well established

This module's key message is a **replication in a new ecological setting**, not a first
demonstration. Citations below were written from memory (2026-10-02) and **have not been
checked against the sources**. Verify titles, venues and years before citing.

**Computational Baldwin-effect line (direct ancestors):**
- **Hinton & Nowlan (1987)**, "How Learning Can Guide Evolution", *Complex Systems*. On a
  needle-in-a-haystack fitness landscape, evolution alone essentially never finds the
  target, but evolution plus learning does. The classic demonstration.
- **Ackley & Littman (1991)**, "Interactions Between Learning and Evolution", *Artificial
  Life II*. ERL beats evolution alone, learning alone, neither, and random behavior. This is
  the paper this module family rebuilds; erl_baldwin §9 replicated it.
- **Nolfi, Elman & Parisi (1994)**, "Learning and Evolution in Neural Networks", *Adaptive
  Behavior*. Agents that learn during life, even on an auxiliary task, evolve better
  foraging than evolution alone.
- **Belew (1990)**; **Mayley (1996–97)**. Mayley showed the benefit is conditional on the
  cost of learning and the shape of the fitness landscape. That is consistent with this
  module's finding that the advantage over learning alone depends on how hard the world is.

**Optimization / machine learning (same idea, different framing):**
- **Whitley, Gordon & Mathias (1994)**, "Lamarckian Evolution, the Baldwin Effect and
  Function Optimization". Genetic algorithms with local search outperform plain genetic
  algorithms.
- **Memetic algorithms** (Moscato, late 1980s onward). Evolution plus local search as a
  standard, widely confirmed improvement.
- **Evolved plasticity in neural networks:** Floreano & Urzelai (2000), evolved learning
  rules in robots; Soltoggio, Stanley & Risi (2018), "Born to Learn" review, *Neural
  Networks*; Fernando et al. (2018), "Meta-Learning by the Baldwin Effect".
- **Singh, Lewis & Barto (2009–10)**, optimal rewards. Evolution shapes what learning
  optimizes; erl_baldwin §17 replicated their pattern.

**Biology:** that plasticity aids adaptation is broadly supported (e.g. West-Eberhard 2003;
"plasticity-first" evolution). Clean empirical evidence for a Baldwin effect in nature is
still debated.

**What is new here** is the setting, not the core claim. It is a spatial predator–prey
ecology where predators' numbers are regulated by prey, with hundreds of seeds. The most
distinctive finding is that **the advantage over learning alone shifts from prey survival
(harsh world) to ecosystem stability (easier world)**. Whether this has been reported
before has **not been checked** against the literature.

## Summary

Starting from erl_baldwin's §9 result (ERL beats E/L/F/B, p<0.00001), this module
moves step by step toward predator–prey coevolution.

1. **Faithful baseline.** Step 0 reproduces §9 run-for-run (100/100). erl_baldwin's
   own HEAD does not, because later genes shifted its RNG stream (noted in its
   RESULTS.md).
2. **Prey-regulated carnivores coexist robustly, but only in a large enough world.**
   On 150×150 (step-0 densities), 60/63 established populations keep their
   carnivores after immigration stops. On 100×100 only 13/45 do (8/17 for ERL), most
   lost at cycle lows when few carnivores remain.
3. **The ERL advantage holds against prey-regulated carnivores, with one change.**
   ERL beats E, F and B. Against learning-alone (L), prey survival was not detectably
   different in the larger world (5/60 vs. 8/60, p=0.56), but L systems lost their
   carnivores 7/52 times vs. ERL's 0/55 (p=0.005). ERL's observed edge there is lower
   carnivore loss, consistent with greater ecosystem stability. This replicated at
   n=100 in a second setting: after the switch, carnivores died out in 0/170 ERL runs
   vs. 11/166 L runs (p=0.0004), against both evolving and fixed carnivores (§7).
4. **Carnivore evolution: purifying selection, but no better reactive behavior found.**
   Evolving carnivores coexist and recover to the seed rule's level, no further, and
   their seeded traits show no consistent directional change. Competition tests found
   selection purging a worse variant (an exploratory whole-trajectory analysis) and no
   better reactive behavior among the variants tested, even with richer senses. That is
   consistent with the seed rule lying on or near a local fitness peak.
5. **A memory-based strategy has headroom, and a plateau appears to block it.**
   Persistent search beats the seed carnivore (p=1.6e-5, pre-registered). Starting near
   zero with small variation, evolution did not produce a detectable rise, and an
   exploratory lineage analysis estimated a near-zero selection gradient. With wide
   founder variation, the mean rose in 18/20 seeds (p=0.0002), meeting two of three
   pre-registered conditions.
6. **Paper-style lifetime learning did not bridge that plateau in exploratory smokes.**
   ERL carnivores learned persistence slightly *down* in 18/18 smoke seed-runs across
   one-step, baseline, trace and pure-energy variants. That makes the planned Baldwin
   test unpromising as designed. The signal scale and credit horizon suggest learning
   may be too weak and too short-horizon for a search strategy whose payoff comes many
   steps later. The full pre-registered comparison was not run.
7. **No pre-registered evidence of faster-than-drift policy movement in §11–12;
   §13 did not meet its secondary decision rule.** On fixed probes, the carnivore
   cohort policy moved only about 1.1× as much as a neutral arm (bar 1.25). The
   prey's innate policy moved *less* than in-run neutral markers (excess ratio 0.90;
   the batch stopped at interim). That second result is partly confounded by flatter
   innate prey logits. Both verdicts were NOT_SHOWN.
   
   §13 was a secondary, data-informed MODES-style reanalysis of the same prey cohort.
   Its rule was fixed before it ran. It found higher late novelty counts for the prey
   genome than for the markers (33/49 runs, p = 0.011). Here novelty means discrete
   types first crossing an occupancy threshold. The novelty *fraction* was not
   detectably higher (28/49, p = 0.20), so the registered conjunction was NOT_SHOWN.
   It does not establish faster, persistent or adaptive policy turnover.
   
   None of this is evidence of stagnation. This ends open-endedness analysis of the
   step 2c data (hard stop).

Against the project's three criteria: **sustainability** met (2); **Darwin/Baldwin loop**
met for prey (3); **coevolution** not yet. Predators can evolve, and headroom exists
(5), but no arms race has been produced.

## 1. Step 0 — faithful baseline

`config_step0` = erl_baldwin at commit 47534a0 (the §9 study), with the §9-era genome.
It matches §9's extinction steps on 100/100 runs (20 seeds × 5 strategies, 50k-step
budget). At that sample size ERL beats L (p=0.008), F (p=2e-6) and B (p=0.005); ERL vs. E
is p=0.1 (§9 needed n=100 and 1M steps).

## 2. Step 1 — carnivores regulated by prey

In §9, carnivore numbers are set by immigration (one per 200 steps). Step 1 keeps that
for a 20k-step warm-up, then stops it; afterwards carnivores live or die by prey through
their own energy budgets.

- Stopping immigration from the start fails in ~90% of runs. Naive prey die on walls,
  the corpses fuel a carnivore boom, and carnivores then starve. Faster carnivore
  breeding looked better only because newborns received more energy than the parent
  paid (fixed by an energy-conserving birth option; with it, ~1/10).
- **Warm-up + 150×150 world (all densities scaled by area) is the step-1 preset.**
  Carnivore minima after the switch are 18–54, vs. 2–14 on 100×100.

| 150×150, 20 seeds × 60k | prey extinct | alive at switch | coexist to 60k | carnivores die out |
|---|---|---|---|---|
| ERL | 1 | 19 | 19 | 0 |
| E | 10 | 10 | 10 | 0 |
| L | 3 | 17 | 15 | 2 |
| F | 12 | 8 | 7 | 1 |
| B | 11 | 9 | 9 | 0 |

ERL vs. E/F/B on prey extinction: Fisher p=0.003 / 0.0004 / 0.001.

**ERL vs. L at n=60:** prey extinct 5 vs. 8 (p=0.56). Carnivores die out after the
switch 0/55 vs. 7/52 (p=0.005). A founder-count check (60 vs. 135 founders) showed
most of L's improvement goes with the larger world rather than founder count: with the
same 60 founders, L goes from 13/20 prey extinct on 100×100 to 5/20 on 150×150. Which
feature of the larger world matters is unresolved. Every prey
extinction on 150×150 happens in the first ~11k steps, so once established, both prey
types almost always survive the budget. This early-extinction pattern may explain why
prey survival no longer separates ERL from L. The mechanism behind L's lost carnivores is not established.

Predation is only ~13% (100×100) to ~20% (150×150) of prey deaths. Most deaths are
wounds, largely from walking into walls.

## 3. Step 2 — carnivores with a genome (evolution only)

Carnivores act with a single-layer network over 10 inputs (prey signal and blocked, per
direction; energy; health). Founders are seeded to approximate the hand-coded rule
("chase the strongest prey signal, avoid obstacles") plus N(0, 1) noise, with sexual
reproduction like the prey. The neutral control is a neutral marker: identical
inheritance, but the genome isn't expressed.

- **Coexistence holds** (20/20).
- **No directional genome change** in the seeded traits, and no single weight changes
  consistently. Performance recovers from the founder-noise handicap to about the seed
  rule's level (kill rate 14.7 → 16.7 per 1,000 carnivore-steps; neutral 16.4 → 17.1),
  never beyond.
- **Per-capita kill rate is not a valid selection measure here.** It tracks ecological
  state (numerical response), not hunting skill. A matched non-heritable control
  diverged from step 2 within a few hundred steps despite identical founders. That
  control also lost its prey in the opening 8/20 vs. 0/20; the cause is not known, and no
  bug was found.

**Headroom probes.** In monomorphic populations (every carnivore using one fixed behavior),
per-capita carnivore fitness is nearly flat across quite different behaviors. The
differences appear at the population level instead: carnivore numbers 87–149, prey
385–737. Competition tests, where one variant is mixed 50/50 with seed-network
residents, measure within-population selection:

| mutant vs. seed resident | result |
|---|---|
| no obstacle avoidance | purged: 0.5 → 0.09 by the switch, 0 by 40k (p=0.0006 vs. identical) |
| sharper / softer pursuit | neutral |
| richer senses: live-prey or carcass preference, ignoring sheltered prey | neutral or slightly worse |
| wounded / sated scavenger (state-dependent) | worse / tends worse |
| **persistent search** (repeat the last move when nothing is visible) | **better** |

Confirmatory test for persistent search, with a 50/50 split after the warm-up and no
immigration afterwards: net growth rate difference +0.44 vs. +0.04 for the identical
control (p=1.6e-5). It took over in 13/13 completed runs. In 2 of the persistent-search
runs the carnivores later died out (identical: 0); possibly over-exploitation, but too
few cases to say.

## 4. Can evolution find persistence?

With the previous move added as an input (22 inputs), a single-layer network can express
persistence (weight ≈ +3.3 matches the hand-coded rule).

| founders' persistence weights | persist mean, early → late | rises in | selection gradient |
|---|---|---|---|
| seed 0, noise N(0, 1) (step 2b) | +0.04 → +0.14 | 10/20 (neutral 9/18) | ≈ 0 (median −0.001) |
| **N(0, 3)** (step 2c) | **+0.45 → +2.03** | **18/20, p=0.0002** | **positive in 17/20** |

In step 2c, two of the three pre-registered conditions were met. The third, a per-seed
upper-tail test, failed; seeds that converged just below +2 made it a poor indicator.
Together these runs are consistent with a **fitness plateau near zero**: persistence
pays, but small amounts carry no detectable advantage, so small mutations are unlikely
to start the climb. This
is the Hinton & Nowlan (1987) setting in which learning is predicted to help evolution.

## 5. Step 3 — can lifetime learning bridge the plateau?

ERL carnivores: a live network learns each step by the prey's one-step REINFORCE rule on
the change of an evolvable innate evaluation (founders seeded "more energy = good").
Offspring inherit the genome only.

In exploratory smoke runs (6 seeds × 25k each), learned persistence (live − genome) is negative in
18/18 seed-runs across all variants: one-step; + reward baseline; + eligibility trace;
+ both; pure-energy goal. Magnitudes range from −0.003 to −0.075. Scale arithmetic
suggests why (a hypothesis, not tested directly):
- Reinforcement is ~0.03 per step. With a learning rate of 0.05 over ~280-step
  lifetimes, a weight can move at most ~0.1–0.4, far from +3.3.
- Persistence pays off over a whole search (tens to hundreds of steps), which
  one-step or ~10-step credit cannot see. What it does see is that walking costs
  energy.

**With the paper's learning rule, lifetime learning did not increase persistence in these
smokes, so a Baldwin test on this trait is unpromising as designed.** The full step-3
comparison was not run.

## 6. ERL vs. L prey against evolving vs. fixed carnivores (2026-09-30): pilot, inconclusive

2×2, 20 seeds per cell, 60k steps, 150×150, rich_memory carnivores with wide founder
persistence variation. The ERL cells reuse step 2c (replay-verified); the L cells are new
(commit b126e0d). Analysis `analyze_prey_vs_predators.py`, fixed before the run. Results
in `~/simulation_results/erl_results/coevo_prey_vs_pred` and `coevo_step2c`.

| prey × carnivores | prey extinct | carnivores extinct | any collapse |
|---|---|---|---|
| ERL × evolving | 0 | 0 | 0/20 |
| L × evolving | 2 | 1 | 3/20 |
| ERL × fixed | 3 | 0 | 3/20 |
| L × fixed | 3 | 1 | 4/20 |

- **Primary (vs. evolving carnivores): not significant.** Any collapse is 0/20 vs.
  3/20 (Fisher p=0.23); prey extinction 0/20 vs. 2/20 (p=0.49). Against fixed carnivores
  the two are nearly equal (3/20 vs. 4/20). The interaction points the predicted way
  (+0.10) but is far from significant (permutation p=0.74). n=20 is underpowered.
- Most collapses happen in the opening (steps 1,077–3,946), before carnivores have
  evolved much. Only 3 are late (> 19k steps): L × evolving 2, L × fixed 1, ERL 0. Too few
  to test.
- Exploratory: carnivores evolved somewhat less persistence against L prey (late median
  +1.58 vs. +2.04 against ERL prey, p=0.18). n.s.
- Reading: consistent with the prediction that L falls behind against a moving target,
  but not evidence for it. Late collapses are rare (~0–10% per cell), so separating the
  cells would take on the order of 100 seeds per cell.

## 7. ERL vs. L prey against evolving vs. fixed carnivores at n=100 (2026-10-01)

Seeds 21–100 added to all four cells under the same tags and pre-registered analysis
(job finished 2026-10-01 01:55; log `~/simulation_results/erl_results/coevo_prey_vs_pred_n100.log`).

| prey × carnivores | prey extinct | carnivores extinct | any collapse |
|---|---|---|---|
| ERL × evolving | 3 | 0 | **3/100** |
| L × evolving | 10 | 7 | **17/100** |
| ERL × fixed | 27 | 0 | 27/100 |
| L × fixed | 24 | 4 | 28/100 |

**Pre-registered:** primary PASS. Any collapse against evolving carnivores is ERL 3/100
vs. L 17/100 (Fisher p=0.0015). Prey extinction alone: 3 vs. 10 (p=0.08). Against fixed
carnivores: 27 vs. 28 (p=1). Interaction: +0.13, permutation p=0.12, not significant.

**When collapses happen** (exploratory breakdown):

| | before the switch (all prey extinctions) | after the switch (all carnivore extinctions) |
|---|---|---|
| ERL × evolving | 3 | 0 / 97 |
| L × evolving | 10 | 7 / 90 (vs. ERL p=0.005) |
| ERL × fixed | 27 | 0 / 73 |
| L × fixed | 24 | 4 / 76 (vs. ERL p=0.12) |

Reading, hedged:
- The primary pass combines two effects, and neither is specific to *evolving*
  predators. (a) Opening prey extinctions: ERL 3 vs. L 10, p=0.08 n.s. (b)
  Post-switch carnivore loss, which happens only in L systems. It occurs against
  fixed carnivores too (4/76), and pooled it is ERL 0/170 vs. L 11/166, p=0.0004.
  That replicates step 1's finding (L 7/52 vs. ERL 0/55) in a second setting.
- The key prediction, that L falls *further* behind against a moving target, is
  **not supported**. The interaction is n.s. (p=0.12), and L's post-switch carnivore
  loss appears against fixed carnivores as well.
- **Design confound:** "fixed" carnivores are the neutral marker. They all act with the
  noise-free seed network, so from the start they are more competent hunters than the
  noisy evolving founders. That likely explains their many opening prey extinctions
  (24–27 vs. 3–10). Fixed vs. evolving therefore differs in starting competence as
  well as in evolution, which weakens the interaction test.
- So the robust result is the general one: with ERL prey, the predator population
  never died out after the switch in 170 runs, while with L prey it did in 11 of 166.
  Why is still not established.

## 8. Moving-target retest, competence-matched fixed control (2026-10-01): prediction not supported

`step2_nonheritable` control, ERL and L prey × 100 seeds (commit 816db53; job finished
12:31; log `~/simulation_results/erl_results/coevo_matched_fixed.log`). The evolving cells
are reused (n=100).

| prey × carnivores | before the switch (prey extinct) | after the switch (carnivores extinct) | any collapse |
|---|---|---|---|
| ERL × evolving | 3 | 0/97 | 3/100 |
| L × evolving | 10 | 7/90 | 17/100 |
| ERL × matched-fixed | 40 | 0/60 | 40/100 |
| L × matched-fixed | 37 | 5/63 | 42/100 |

- **Primary (pre-registered): FAIL.** Interaction on any collapse: +0.12, permutation
  p=0.18. Post-switch only: +0.02, p=0.77. With two different fixed-control designs, L
  does not fall detectably further behind against evolving carnivores. **The
  moving-target prediction is not supported.**
- **Robust in every setting tested:** after the switch, carnivores die out only with L
  prey. Pooled over the three carnivore settings run at n=100 (evolving, neutral-marker
  fixed, matched-fixed), that is ERL 0/230 vs. L 16/229 (Fisher p≈1e-5). Step 1
  (hand-coded-rule carnivores) adds 0/55 vs. 7/52. Mechanism unknown.
- **New, strong and unexplained: heritable carnivores do far less damage in the opening.**
  Opening prey extinction is 3/100 vs. 40/100 (ERL prey) and 10/100 vs. 37/100 (L prey)
  for evolving vs. matched non-heritable carnivores. Both are p < 1e-6 (exploratory). The
  founders are identical (verified), so the difference arises from inheritance during
  the first ~1–4k steps. This replicates step 2's unexplained 0/20 vs. 8/20 at n=100.
  Candidate explanations, not tested: selection removing over-exploiting carnivore
  lineages early, which would be ecologically interesting; reduced phenotypic diversity
  as a few lineages take over; or both. This also means the "matched" control is matched
  in starting competence but not in opening dynamics, which loads the any-collapse
  interaction with opening noise. The post-switch interaction avoids that and is also null.

## 9. Why heritable carnivores are milder in the opening (2026-10-01, exploratory)

Paired comparison of the evolving (`step2`) and matched non-heritable runs. Same seeds,
identical founders. Opening time series for all 100 seeds, plus instrumented replays of
seeds 1–8 (diagnostic scripts in the session scratchpad; no module code changed).

1. **It is not that evolving carnivores kill less.** Over steps 0–500 they are *more*
   numerous at step 500 (median 453 vs. 372) and kill *more* per carnivore (23.3 vs. 18.4
   per 1,000 carnivore-steps, paired p≈5e-16). Yet prey are far more abundant at step 500
   (648 vs. 84, p≈4e-18). The "selection removes over-exploiters" candidate, in its simple
   form, is rejected.
2. **The difference is prey numbers, not corpse competition.** Carnivores eat similar
   amounts of carrion in both modes. Prey eat more plants and corpses under evolving
   carnivores, but that follows from there being more prey. Per-capita prey birth rates
   are nearly equal (~22 vs. ~21 per 1,000 prey-steps through step 400).
3. **The divergence is in per-capita predation risk, from about step 200–250.** Kills per
   1,000 prey-steps are 4.1 vs. 6.2 at step 350 and 6.8 vs. 15.4 at step 450 (median of
   8 seeds), at similar carnivore numbers.
4. **Non-heritable carnivores are spread over much more of the map.** Occupied 15×15
   blocks (of 100): 39 vs. 66 at step 350, 58 vs. 90 at step 450. They move ~25% further
   from their birthplace (0.174 vs. 0.217 cells per step, paired p=0.008, 8 seeds).
   Under evolving carnivores, prey keep predator-free refuges. Under non-heritable ones,
   predation covers almost the whole map, and the prey crash.
5. **Open: why heritable carnivores disperse less.** Mean expressed traits at step 400
   barely differ (|persistence| 2.09 vs. 2.42, p=0.31; action-bias spread 1.91 vs. 2.06,
   p=0.2; 8 seeds). Candidates: selection trimming the extreme wanderers (the tails, not
   the mean), or offspring inheriting their parents' local movement habits so lineages
   stay together, whereas each non-heritable newborn draws fresh travel traits. Not
   tested.

Reading (hedged): the mechanism looks spatial. Inheritance keeps carnivore populations
clustered, which leaves prey refuges, a classic stabilizing effect in predator–prey
ecology. Effects 1–4 are clear; the link from heritability to lower dispersal (5) is
unresolved.

## 10. Why heritable carnivores disperse less (2026-10-01, exploratory)

Instrumented replays of the opening (16 seeds × 500 steps × both modes; parent ids,
expressed traits, displacement from birthplace, offspring; ~15,600 carnivores aged ≥ 20
steps; diagnostic scripts in the session scratchpad, module code unchanged).

| | heritable (`step2`) | non-heritable |
|---|---|---|
| offspring rate vs. displacement, within-seed Spearman | median +0.04, negative in 4/16 seeds | +0.00, 8/16 |
| parent–offspring correlation of displacement | **r=+0.40** (7,449 pairs) | r=+0.11 (7,669 pairs) |
| mean displacement/step: founders → born 150–299 → born 300–480 | 0.227 → **0.114** → 0.149 | 0.239 → 0.168 → 0.204 |
| single traits vs. displacement (|persist|, persist, bias spread, pursuit) | all \|Spearman\| < 0.10 | all < 0.10 |

- **"Selection trims wanderers" is not supported** among carnivores that live ≥ 20 steps:
  carnivores that move further don't have fewer offspring in either mode. Viability
  selection on carnivores dying younger than 20 steps (excluded here) is not measured.
- **"Lineages keep their movement habits" is supported.** Displacement is strongly
  heritable in the heritable mode (r=0.40). The non-heritable mode's r=0.11 is the
  baseline from offspring starting at the parent's location, so roughly 0.3 of it
  looks genetic. After the founders, the heritable population's displacement falls well
  below the non-heritable one's (0.114 vs. 0.168 for births in steps 150–299).
- **Not identified:** which weights encode dispersal (no single summary trait predicts
  it, so it is a property of the whole network in its local setting), and why the
  heritable mean drops without selection on offspring rate. Early-death viability
  selection is the remaining candidate.

## 11. Does the carnivore cohort policy keep moving? (pre-registered 2026-11-30, run 2026-11-30: NOT_SHOWN)

**Why.** First step of a learning-progress (Oudeyer) line. The premise of that line
is that selection settles the population: behaviour stops moving into new regions.
Before building any learning-progress signal, this checks the premise on existing
data. No training and no new simulation. The claim is narrow: it concerns the
**birth-cohort mean policy on fixed probes**, not open-endedness in general.

**Data.** Step 2c (`coevo_step2c`, §4), strategy ERL: `step2wide_8e28093` (expressed,
selected genome) vs. `neutralwide_8e28093` (same inheritance, genome not expressed:
drift only). Every run in `results.jsonl` is accounted for. It is either analysed or
excluded with a reason: did not reach the 60k budget, missing lineage file, or too
few births. Expected: 97 and 73 complete runs. Prey behaviour is not logged in these
runs and is not covered.

**Behaviour descriptor** (`analyze_open_endedness.py`). Each carnivore's genome
network is applied to a fixed set of 2,340 probe observations for the 22-input
layout. The probes are a restricted subset of possible inputs:
- no prey, or one living, sheltered or carcass prey in one direction, at distance 1
  or at the sense range;
- one extra blocked side or none;
- any previous move or none;
- energy 0.25 or 0.75, and health 0.5 or 1.0.

The blocked bit of the prey's direction follows the world's observation:
- living prey at distance 1 stands on open ground, so the bit is 0;
- sheltered prey at distance 1 is in a tree, so the bit is 1;
- a carcass at distance 1 can lie in either, so both are probed;
- prey seen at the sense range means the adjacent cell is open, so the bit is 0.

A carnivore's descriptor is its action distribution on every probe. The distance
between two groups is the mean, over probes, of the total variation distance between
their mean action distributions.

**Windows.**
- Births from step 20,000 to 60,000, in twenty 2,000-step windows. Immigrants
  (generation 0; immigration is still on at step 20,000) are excluded.
- Each window uses a random subsample of exactly 300 carnivores (fixed seed), so
  birth counts cannot drive the result. A run with fewer than 300 eligible births in
  any window is excluded and reported.
- Late period: windows starting at 40,000 or later. Final period: 50,000 or later.

**Per run.**
- **Novelty of window *t*:** distance to the nearest earlier window.
- **Change:** distance to the previous window.
- **Permutation null:** the same novelty after randomly shuffling window labels among
  the subsampled carnivores (20 shuffles). This keeps counts and diversity but
  removes temporal order.
- **Excess novelty:** observed mean novelty / null mean novelty, for the late and the
  final period.
- **Return ratio:** late novelty / late change (near 1: new ground; small:
  revisiting).

**Confirmatory test (one hypothesis, one direction).** The verdict is **OPEN** only
if all three hold; otherwise it is **NOT_SHOWN**:
- the selected arm has greater excess late novelty than neutral (one-sided
  Mann–Whitney, p < 0.05);
- the same holds for excess final novelty (p < 0.05). This rules out movement that
  stops right after 40k. It is an average over the final five windows, so it does
  not show that movement continues up to the very last window;
- the median excess late novelty ratio, selected/neutral, is ≥ 1.25.

With fewer than 10 usable runs in an arm the verdict is **INSUFFICIENT_DATA**.
NOT_SHOWN means only that faster-than-drift movement was not detected. It does
**not** show stagnation or equivalence with drift.

**Descriptive (no verdict).**
- Median excess late and final novelty per arm.
- Fraction of selected runs with excess late novelty > 1.25.
- Median return ratio per arm. A selected median ≤ 0.5 is reported as "cycling".
- Net displacement from the first to the last window.

**Decision rule, agreed in advance.**
- **OPEN:** the premise fails for carnivores. The learning-progress line does not
  continue on this basis.
- **NOT_SHOWN:** the premise is not contradicted for carnivores. That alone does not
  start a build; a next step needs a new agreed proposal.
- **INSUFFICIENT_DATA:** no conclusion; report and discuss.

**Result (2026-11-30, commit a97f01d9): NOT_SHOWN.** Usable runs: 97 selected and
73 neutral. Excluded: 3 and 27 runs whose prey went extinct before 60k. No run was
excluded for low births. Output: `coevo_step2c/open_endedness.json`.

| | selected | neutral |
|---|---|---|
| median excess novelty, late (40–60k) | 3.44 | 3.11 |
| median excess novelty, final (50–60k) | 3.35 | 3.02 |
| median return ratio | 1.00 | 0.97 |
| median net displacement, 20k → 60k | 0.10 | 0.17 |

- Both one-sided tests were significant: late p = 0.001, final p = 0.010.
- The median ratio, selected/neutral, was 1.11, below the pre-registered 1.25. The
  verdict is therefore NOT_SHOWN.
- Under the decision rule, the premise is not contradicted for carnivores. A next
  step needs a new agreed proposal.

**Reading (descriptive, hedged).**
- In both arms the cohort mean policy on fixed probes moves at about 3× the
  permutation null. Return ratios are near 1, consistent with little revisiting
  under this metric (descriptive, not tested).
- The neutral arm, where the genome is never expressed, moves similarly. Movement of
  this size is therefore consistent with drift in a related population. The design
  cannot say how much of the selected arm's movement is drift; the arms also differ
  in ecology and survival.
- Selected runs had about 10% higher median excess late novelty than neutral runs.
  The difference is detectable but small.
- The selected arm had lower net displacement (0.10 vs. 0.17). The mechanism was not
  tested.
- In short: for the birth-cohort mean policy on these fixed probes, there is no
  evidence of movement meaningfully faster than drift in the late and final periods
  (the final test is an average over five windows). This is not evidence of
  stagnation either.

**Known limits.**
- The probes are weighted uniformly, not by how often each situation occurs, and
  cover only a subset of possible inputs.
- A cohort mean can hide turnover between distinct policies. A shift in mixture
  proportions can also move the mean without any new policy appearing.
- The permutation null treats carnivores as exchangeable across windows. Relatives
  born in the same window can make real windows differ more than the null even
  without directional movement. This is one reason OPEN is judged against the
  neutral arm (same inheritance) and not against the null alone.
- 40k steps after the warm-up is short for a claim about open-endedness.
- The neutral arm differs in ecology (canonical behaviour) and lost more runs
  (27 vs. 3), so the arms are conditioned on survival differently. The conclusion
  holds only for the included runs.
- Step 2c's selected arm is known to climb in persistence (§4), so early change is
  expected. The test looks only at the late and final periods.

## 12. Does the prey's innate policy keep moving faster than a neutral marker? (pre-registered 2026-11-30, run 2026-11-30: NOT_SHOWN, stopped at interim)

**Why.** This follows §11. In this module the prey are the ERL agents: they carry a
genome and also learn during life. §11 covered only the carnivores. This applies the
same premise check to the prey: does the birth-cohort innate policy keep moving into
new regions faster than drift? As in §11, the claim concerns the **cohort mean
policy on fixed probes**, not open-endedness in general. No training and no new
mechanism. Only logging and passive markers are added.

**Expectation, stated before running.** With mean prey lifespans of roughly 80 steps
there are many prey generations in 40k steps. Stabilising selection on the innate
action network, and learning that can compensate for innate errors, both predict
that the selected genome moves *no faster* than the markers. My prior is
NOT_SHOWN. Both outcomes are informative for the learning-progress line, as set out
in the decision rule below.

**Design: neutral markers inside the same runs.** The step 2c batch did not log prey
genomes, so the selected arm is rerun with prey logging:
- Same configuration as `step2wide_8e28093`: preset `step2`, overrides
  `carnivore_obs=rich_memory` and `carnivore_founder_prev_std=3`, strategy ERL,
  seeds 1–100, budget 60,000 steps. Output in `coevo_step2c_prey/`. The source
  revision, resolved configuration and package versions are recorded with the
  output.
- **Every** prey, logged or not, carries three **marker genomes B1, B2, B3** from
  initialisation on. Each is an action network of the same shape as the real
  genome's action network A, and is never expressed. Founders draw each marker from
  the same distribution as A's action sites (`founder_weight_std`). At every prey
  birth each marker follows the parent and mate *already chosen* for A: crossover
  with the mate's marker when there is a mate, otherwise a copy, then mutation with
  the same per-site rate and size as A. Nothing is re-chosen or re-placed for the
  markers.
- A's own crossover and mutation are unchanged and keep drawing from the main
  random-number generator exactly as now, including the draws for the evaluation
  network.
- The markers draw from a separate generator seeded with
  `SeedSequence([run_seed, 0xB0B12])`, a fixed namespace that is not the run seed
  itself, so its stream differs from the main stream. The main generator is never
  used for markers.
- The markers are a drift null **conditional on the realised pedigree**. They share
  parents, reproductive skew, bottlenecks and ancestry with A, but have no direct
  fitness effect. They are not a counterfactual population in which selection on A
  was removed. Using three independent markers shows how much one marker
  realisation varies; the confirmatory comparison uses their per-run median.

**Logging.** A prey is logged if `splitmix64(agent_id + 0xB0B12) % 20 == 0`, where
`splitmix64` is the standard 64-bit SplitMix64 finaliser (add `0x9E3779B97F4A7C15`,
then the two xor-shift-multiply rounds with `0xBF58476D1CE4E5B9` and
`0x94D049BB133111EB`, all modulo 2^64). This mixes the id thoroughly, so the rule is
not periodic in the id, and it is deterministic with no random draws. That is about 800 logged births
per 2,000-step window (about 500k prey per run). Per logged prey:
- `agent_id`, `born_step`, `generation`, `death_step`, censored flag;
- genome A action weights and bias (innate policy);
- markers B1–B3 action weights and bias;
- the live, learned action weights and bias at death, or at the budget for
  survivors (censored).

Each selected birth must have exactly one record, survivors included. A missing or
corrupt log file is a data-integrity failure that must be fixed or rerun. It is not
an exclusion.

**Gate before the main batch (pass or stop).**
- **Smoke test:** for 2 seeds at a 3,000-step budget, run with markers and logging on
  and off. After initialisation and after every step, the full ecological state and
  the main generator's state must be identical. The seeds and budget must include
  prey births both with and without a mate. The log format and record counts are
  checked too.
- **Alarm during the batch:** every completed run must match its
  `step2wide_8e28093` record exactly on `end_step`, `end_reason`, `final_agents`,
  `final_carnivores`, `carnivore_births` and `carnivore_kills`. One mismatch stops
  the batch for investigation. This alarm is a cheap check, not proof of identity.
  The smoke test is the proof.

**Behaviour descriptor.** As in §11, but with a prey probe set. The prey sees 7
inputs in this order: a visual signal per direction N, S, E, W (1 at distance 1, 5/6,
2/3, 1/2 at the sense range of 4, 0 for nothing; it does not say *what* is there),
in-tree, health, energy. Probes: every combination of
- visual signal 0, 0.5 or 1.0 in each of the 4 directions (81);
- in-tree 0 or 1;
- health 0.5 or 1.0;
- energy 0.25 or 0.75.

That is 648 probes, weighted uniformly. A network's descriptor is its softmax action
distribution on every probe. The distance between two groups is the mean, over
probes, of the total variation distance between their mean action distributions.

**Windows and per-run metrics.** As in §11:
- births in `[20,000, 60,000)` in twenty half-open 2,000-step windows, founders
  (generation 0) excluded;
- a random subsample of exactly 300 logged prey per window. The *same* 300 prey and
  the *same* permutation shuffles are used for A and for each marker. The analysis
  generator is seeded from `(analysis seed 12345, run seed)`. A run with fewer than
  300 eligible logged births in any window is excluded and reported;
- for A and for each marker separately:
  - **raw novelty**: distance to the nearest earlier window, averaged over the late
    (≥ 40k) and the final (≥ 50k) windows;
  - **change**: distance to the previous window;
  - **permutation null**: the same novelty after shuffling window labels (20
    shuffles). As in §11's analyzer, each shuffle's novelty is first averaged over
    the late (or final) windows, then the arithmetic mean over the 20 shuffles is
    the null;
  - **excess novelty**: raw / null.
- The marker value per run is the median of the three markers for each metric.

**Confirmatory test (one hypothesis, one direction).** A run is a usable pair if it
reaches the budget, passes the births check, and has finite, positive late and final
raw novelty and null novelty for A and all three markers. Nonfinite or zero values
exclude the pair and are counted. Usable pairs are the same for every condition
below.

Tests use `scipy.stats.wilcoxon` on per-run log ratios, log(A) − log(marker),
one-sided "greater", `zero_method="wilcox"`, default method. Version numbers are
recorded. The verdict is **OPEN** only if all five hold; otherwise it is
**NOT_SHOWN**:
1. excess late novelty, A > marker (p < 0.05);
2. excess final novelty, A > marker (p < 0.05);
3. raw late novelty, A > marker (p < 0.05). Without this, A could "win" only through
   a smaller permutation denominator while moving less in absolute terms;
4. raw final novelty, A > marker (p < 0.05);
5. the median over usable pairs of excess late A / excess late marker is ≥ 1.25. This
   is a size gate on the observed median, not a confidence bound.

With fewer than 10 usable pairs the verdict is **INSUFFICIENT_DATA**, which takes
precedence over every other outcome. NOT_SHOWN means only that faster-than-marker
movement was not detected. It does not show stagnation.

**Interim check (pre-registered, once, futility only).** Seeds 1–50 are queued first.
The check runs once all of seeds 1–50 have ended, whatever the completion order. It
uses only those seeds; later results cannot change the interim decision. If there
are fewer than 10 usable pairs, report INSUFFICIENT_DATA at interim, pause the
batch (no new seeds are started; running ones may finish) and discuss before
continuing. Otherwise
stop if the median per-run ratio, excess late A / marker, is < 1.0 *and* the
one-sided p for condition 1 is > 0.5. The verdict is then NOT_SHOWN (stopped at
interim), with the same qualification. There is no early OPEN. Otherwise all 100 seeds
run. There are no other peeks.

**Descriptive (no verdict).**
- Median raw novelty, null novelty and excess novelty, late and final, for A and
  each marker; the spread among the three markers; the reverse one-sided p (marker
  > A), as a number only.
- Return ratio and net displacement for A and the markers.
- **Saturation and diversity diagnostics** per window, for A and the markers: the
  probe-averaged action-logit spread (max minus min logit, unaffected by a common
  offset), policy entropy, and within-window policy diversity. These are reported and
  never used to exclude runs after the fact.
- **Learned policy:** the same novelty metrics on the live action network at death,
  grouped by *birth* window, against its permutation null only. Age at death and
  censoring are kept with each record. There is no drift null for learned weights,
  and the weights at death mix innate policy with age and experience. Reported only.
- Fraction of runs with excess late A > 1.25.

**Decision rule, agreed in advance.**
- **OPEN:** under this metric, the prey's innate cohort policy keeps moving faster
  than neutral markers on the same pedigree. The premise of the learning-progress line
  fails for prey on this measure. Together with §11, that would point a learning-progress
  signal at carnivores first. It would not show continuing adaptation, new individual
  policies, or that such a signal helps carnivores. Nor does §11's NOT_SHOWN show
  that carnivores stagnate.
- **NOT_SHOWN:** the premise is not contradicted for prey either. That alone does
  not start a build; a next step needs a new agreed proposal.
- **INSUFFICIENT_DATA:** no conclusion; report and discuss.
- A failed gate or integrity failure is not a verdict: stop, investigate, report.

**Cost.** 100 runs of about 55 minutes each (step 2c's timing), plus some logging
overhead. At 28 parallel workers that is roughly 4 hours. Disk use is about 1–2 GB.

**Known limits.**
- The prey's visual input does not distinguish food, shelter, walls, prey or
  carnivores, so the probes cover a narrow behavioural space. The probes are weighted
  uniformly, leave out intermediate distances, and cover only a subset of possible inputs.
- Independent per-site crossover prevents permanent physical linkage between A and
  the markers. It does not remove pedigree associations: copies without a mate pass
  both on together, and transient associations with selected backgrounds remain.
- The markers share the realised pedigree, including any reduction in effective
  population size caused by selection. A smaller effective size generally increases
  neutral drift per generation. Its net effect on this bounded, normalised
  cohort-policy statistic is not known in advance.
- A softmax descriptor saturates for large logit differences. That can damp
  measured movement and also change the within-window diversity behind the
  permutation null, in either direction for A or the markers. The diagnostics above
  are there to show this.
- The confirmatory test is about the innate policy. What a prey actually does is
  the learned policy, which is reported only descriptively.
- As in §11: a cohort mean can hide turnover between distinct policies, and 40k
  steps is short for a claim about open-endedness.

**Result (2026-11-30, code 07d404a8, tag `prey_07d404a`): NOT_SHOWN, stopped at the
registered interim.**
- **Gate passed** (seeds 1 and 2, 3,000 steps): the full ecological state and the
  main generator matched markers-off every step. Both birth paths occurred (with a
  mate 16,417 / 4,406; without 13,124 / 4,747), and the prey log passed its
  integrity check.
- **Batch:** started 17:20, with 28 workers. The identity alarm against
  `step2wide_8e28093` never fired. When seeds 1–50 had ended (19:04), the interim
  ran and stopped the batch. Runs still in progress were terminated. Of seeds
  51–100, only 51–57 and 65 had finished by then. None of seeds 51–100 are used.
- **Usable pairs:** 49. Seed 28 was excluded because its prey went extinct at step
  1,806, as in the reference run.
- **Output:** `coevo_step2c_prey/prey_open_endedness_interim.json`. 648 probes.

| (medians over 49 runs) | A (innate) | markers (median of B1–B3) | learned at death |
|---|---|---|---|
| raw novelty, late (40–60k) | 0.016 | 0.026 | 0.017 |
| raw novelty, final (50–60k) | 0.016 | 0.024 | 0.016 |
| permutation-null novelty, late | 0.0041 | 0.0062 | 0.0050 |
| excess novelty, late | 3.84 | 4.19 | 3.18 |
| excess novelty, final | 4.04 | 4.17 | 3.35 |
| return ratio | 0.99 | 0.97 | 0.98 |
| net displacement, 20k → 60k | 0.07 | 0.14 | 0.07 |
| action-logit spread (window mean) | 1.18 | 2.21 | 1.25 |
| policy entropy (window mean) | 1.28 | 1.09 | 1.27 |
| within-window diversity | 0.075 | 0.115 | 0.101 |

- **Interim rule:** the median per-run ratio, excess late A / marker, was 0.90
  (IQR 0.85–1.02), below 1.0. The one-sided p (A > marker) was 0.9998, above 0.5.
  The registered stop applied: NOT_SHOWN.
- **The other confirmatory conditions,** on the same 49 seeds, as numbers only:
  - p_excess_final = 0.99;
  - p_raw_late = 1.0;
  - p_raw_final = 1.0.
- **Descriptive:**
  - The reverse one-sided p (marker > A) was 0.0002 for excess late and below 1e-14
    for raw late. Raw late novelty of A was below the marker median in 49/49 runs;
    excess late was below in 34/49.
  - Every run had A's own excess late novelty above 1.25 (49/49). This is the
    registered descriptive diagnostic, not the confirmatory A/marker size gate. The
    median spread among the three markers was 0.90 in excess late.
  - Learned weights: the median of the 49 per-run median ages at death was 64 steps;
    at most 0.5% of records per run were censored.

**Reading (descriptive, hedged).**
- On this measure, the innate prey cohort policy did not move faster than neutral
  markers riding the same pedigree. Its observed movement was *lower*. This is a
  description, not a separate confirmatory verdict:
  - raw late novelty about 0.64× the markers;
  - excess novelty about 0.9×;
  - half the net displacement.
  
  Both A and the markers move at roughly 4× their permutation nulls, so neither is
  static. The difference from the markers is in the other direction from OPEN.
- **A measurement confound limits what "less" means.**
  - A's logits are about half as spread as the markers', and its policies are closer
    to uniform (higher entropy). A softmax descriptor moves less for a given weight
    change when logits are compressed.
  - So the lower raw novelty may partly reflect a flatter innate policy, not only a
    difference in underlying genome movement. The excess ratio (0.90) is less
    exposed to this, because the null is computed on the same network, but it is
    not immune to this scale effect.
  - The design does not separate these two explanations. Constraining (stabilising)
    selection on the innate network is consistent with both the lower movement and
    the compressed logits, but it was not tested directly.
- **Together with §11:** neither carnivores (ratio 1.11, below 1.25) nor prey (0.90)
  show cohort-policy movement meaningfully faster than drift on these probes, over
  40k steps after warm-up. As §11 already said, this is not evidence of stagnation.
- **Under the agreed rule:** the premise of the learning-progress line is not
  contradicted for prey either. No build follows from this alone; a next step needs
  a new agreed proposal.

**Limits specific to this result.**
- The verdict rests on the interim (n = 49), as registered; there is no full-batch
  verdict.
- The diagnostics above were registered as descriptive. The logit-spread difference
  is reported here, not used to adjust or exclude anything.

## 13. Do discrete prey policy types turn over faster than neutral markers? MODES-style reanalysis (pre-registered 2026-11-30, run 2026-11-30: NOT_SHOWN)

**Why.** §11 and §12 measured the **cohort mean** policy. Both list the same limit: a mean
can hide turnover between distinct policies. The MODES toolbox (Dolson, Vostinar, Wiser &
Ofria 2019, *Artificial Life*; C++ in `devosoft/Empirical`, `include/emp/Evolve/OEE.hpp`)
counts discrete types instead.

We adapt MODES's change, novelty and diversity formulas to sampled birth-cohort policy
types. We cannot reproduce its ancestry-based persistence filter. Instead we use a
within-cohort occupancy threshold and compare the resulting statistics with
pedigree-matched neutral markers.

This is a reanalysis only: no new simulation, no training. It is a **secondary,
data-informed analysis**. The endpoint and the masking were chosen after seeing §12, on a
cohort fixed by §12's futility stop. Freezing it now limits further choices, but it is not
an independent confirmation. Nominal p-values do not account for that history.

**What was seen before writing this.**
- The continuous §12 interim result on these same 49 runs (NOT_SHOWN).
- Its diagnostics: A's logits are about half as spread as the markers' (1.18 vs. 2.21),
  and A's within-window diversity is lower (0.075 vs. 0.115).
- No discrete or argmax statistic of any network has been computed.

**Expectation, stated before running.** Prior NOT_SHOWN, with low confidence. Margins near
ties could make A's argmax types more volatile. Lower diversity and the occupancy filter
can push A's counts either way (see Known limits).

**Data (fixed in advance).**
- `coevo_step2c_prey`, tag `prey_07d404a`, the fixed 49-run cohort of the §12 interim
  (seeds 1–50, seed 28 excluded). Seeds 51–57 and 65 finished before the stop but are
  **not** used.
- §12's positivity criteria are not reapplied to discrete metrics. Zero counts are valid
  observations. A missing or corrupt log is an integrity failure that stops the analysis;
  it is never an exclusion. All conditions use the same runs.
- The same individuals as §12, reproduced exactly:
  - prey logs are read with `load_prey` and its integrity checks;
  - eligible means generation > 0 and birth in 20k–60k;
  - 2,000-step windows, 300 per window;
  - `subsample_windows` in stored row order with `default_rng([12345, seed])`.
- A and every marker use these same individuals.

**Type (skeleton).**
- Logits are pre-softmax, `obs @ W + b`, computed in float64. For each individual and each
  network, the type is the string of argmax actions over a fixed probe set. Networks are
  genome A, markers B1–B3, and the learned network at death (descriptive only). Ties go to
  the lowest action index.
- **Resolution ladder,** finest first:
  - L0: all 648 §12 probes.
  - L1: 32 probes: visual {0, 1}^4 × in_tree {0, 1}, at health 1.0 and energy 0.75.
  - L2: 16 probes: visual {0, 1}^4, in_tree 0, at health 1.0 and energy 0.75.
- **Choice rule (label-invariant, not outcome-independent).**
  - For each level, take each run × window × network group of 300 individuals separately.
    Networks are A, B1, B2 and B3, with unmasked types and the learned network excluded.
  - Within each group, count the individuals whose type occurs exactly once in that group.
    Matches across groups never count.
  - The pooled singleton fraction = the sum of those counts over all groups, divided by
    the total number of individuals over all groups.
  - Use the finest level with pooled fraction ≤ 0.5. **One global level** applies to every
    run and every condition.
  - Before any per-network statistic, the script computes and records only these pooled
    fractions and the chosen level.
  - The rule sees the same type occupancy that drives novelty, and 3 of the 4 pooled
    networks are markers.
  - If no level qualifies: **DEGENERATE**.
  - The ladder screens fragmentation only. A qualifying level can still collapse distinct
    policies into one type. That limits a NOT_SHOWN reading, and no diagnostic can trigger
    a different level.
- **Margin-masked type** (sensitivity condition). Same level. A probe whose top-1 minus
  top-2 logit is strictly < 0.1 gets `?`, which is an ordinary symbol.
  - This suppresses distinctions between near-tied actions.
  - It also creates action/`?` boundaries and is not invariant to logit scale.
  - Passing it does not remove margin-related confounding.

**Metrics per network, per run.** The set formulas follow `OEE.hpp` (lines 170–195), with
one window as one time point.
- **Filter.** A type passes the filter in window t if at least 2 of the 300 sampled
  individuals carry it.
  - This removes types represented by one sampled individual. It does not establish
    persistence.
  - F_t is the set of passing types.
- **Archive.** Each network and each masking condition has its own archive.
  - S_0 = F_0, from the 20k window, which yields no novelty value.
  - For t ≥ 1, novelty is computed against S_{t−1}; then S_t = S_{t−1} ∪ F_t. Types are
    kept permanently.
- **Change_t** = |F_t \ F_{t−1}|.
- **Novelty_t** = |F_t \ S_{t−1}|.
- **Novelty fraction_t** = novelty_t / |F_t|, and 0 if F_t is empty. A zero therefore
  combines "no passing types" with "passing types but none new".
- **Ecology_t** = filtered birth-cohort type entropy: the Shannon entropy (natural log)
  over the carriers of passing types, and 0 if F_t is empty.
- **Late values** are computed per network: the mean over the ten windows starting at
  40k–58k, as in §11–12. For the fraction, this is the mean of the ten window fractions.
  The marker value per run is then the median of the three markers' late values. The final
  period (50–60k) is descriptive only.
- MODES's **complexity** metric is not computed. It needs informative sites, and there is
  no agreed definition for real-valued weights.

**Registered decision test (secondary analysis).**
- Each condition uses an exact one-sided binomial sign test: H1 is P(A > marker) > 1/2
  across runs. A run is a success only if A is strictly greater; ties count as
  non-successes. Implemented with `scipy.stats.binomtest(k, n, 0.5, alternative="greater")`.
- This avoids the symmetry assumption of the signed-rank test. The run-level comparison is
  one A realisation against the median of three markers.
- **OPEN** requires all four:
  1. late novelty count: sign test p < 0.05;
  2. late novelty fraction: sign test p < 0.05, on the plain paired values (no ratio, no
     log);
  3. late novelty count, median per-run r ≥ 1.25, where r = (A + 1) / (marker + 1). The +1
     is one type per window, added after averaging the ten late windows. The gate concerns
     this pseudocount-adjusted ratio (A ≥ 1.25·marker + 0.25), not a plain percentage. It
     is an observed median, not a confidence bound;
  4. late novelty count on margin-masked types: sign test p < 0.05.
- Only the conjunction supports OPEN. Single conditions, other ladder levels, the final
  period and reverse tests cannot support a verdict.

**Order of verdicts:**
1. Integrity failure: stop, no verdict.
2. Otherwise DEGENERATE if no ladder level qualifies.
3. Otherwise INSUFFICIENT_DATA if there are fewer than 10 runs.
4. Otherwise OPEN if all four conditions hold.
5. Otherwise NOT_SHOWN.

There is no interim; the run takes minutes.

**Descriptive (no verdict).**
- Medians for A, the markers and the learned network:
  - late and final change, novelty, novelty fraction and ecology;
  - |F_t|;
  - the fraction of carriers in passing types.
- Unadjusted late novelty counts and the paired absolute differences, A − marker.
- The reverse sign-test p (marker > A) for conditions 1, 2 and 4, as numbers only.
- The pooled singleton fraction at every level.
- The median top-1 minus top-2 margin for A and the markers.
- The fraction of probes masked.

**Decision rule, agreed in advance.**
- **OPEN:** in this pre-specified secondary analysis, sampled innate prey policy types
  cross the occupancy threshold for the first observed time more often for A than for the
  marker median, under all registered conditions. This concerns a different statistic from
  §12. It does not establish biological origination, persistent or adaptive turnover, or
  continuing open-ended evolution. A next step needs a new agreed proposal.
- **NOT_SHOWN:** the registered A-over-marker pattern was not detected. Measurement
  collapse, the occupancy filter and limited power remain possible explanations. This is
  not evidence of stagnation.
- **DEGENERATE / INSUFFICIENT_DATA:** no conclusion; report.
- **Hard stop:** whatever the outcome, this is the last open-endedness analysis of the
  step 2c data. There is no further reanalysis (other levels, thresholds, filters, tests,
  windows, carnivores) without a new agreed proposal.

**Out of scope.** Carnivores. §11's neutral arm is a separate set of runs with different
survival and has no in-run markers, so the pedigree-matched design does not transfer.

**Implementation.**
- A new script, `analyze_prey_modes.py`, reuses the probes, loader, windows and subsample
  from `analyze_prey_open_endedness.py`.
- Tests on synthetic data:
  - change, novelty and archive counting against hand-computed cases;
  - the filter;
  - masking (strict <, `?` as a symbol);
  - tie-breaking;
  - level choice: grouping per network, and invariance to permuting network labels;
  - the sign test with ties;
  - the order of verdicts.
- Code is reviewed before it runs.

**Known limits.**
- The occupancy filter couples novelty to richness, abundance distribution and sampling
  detection.
  - A type with cohort frequency p passes with probability 1 − (1 − p)^300 − 300p(1 − p)^299.
  - Lower diversity can raise *or* lower passing-type counts, and the novelty fraction does
    not remove this dependence.
  - "Novel" means the first observed passing of the threshold, not the first biological
    occurrence.
- A window pools births over 2,000 steps. It is a birth cohort, not a simultaneous
  population. Two independent transient mutants can pass; a lasting rare lineage can fail.
- The argmax discards everything except the top action. Very different policies can share
  a type.
- L1 and L2 probes leave out intermediate distances, health and energy variation.
- As in §12, the registered test concerns the innate policy, not what prey actually do.
- 40k steps is short for a claim about open-endedness.

**Result (2026-11-30, code ac11d5a2, clean tree; run once): NOT_SHOWN.**
- **Run:** 22:49, 2 min 18 s. Python 3.11.13, NumPy 2.4.6, SciPy 1.17.1. Output
  `coevo_step2c_prey/prey_modes_result.json`. All 49 registered runs passed the
  integrity checks.
- **Ladder** (pooled singleton fraction): L0 0.94, L1 0.58, L2 0.27. The chosen level is
  **L2 (16 probes)**.

| condition (49 runs) | A > marker | p | met |
|---|---|---|---|
| 1. late novelty count | 33/49 | 0.011 | yes |
| 2. late novelty fraction | 28/49 | 0.20 | **no** |
| 3. median (A + 1)/(marker + 1), late novelty | 1.29 | bar 1.25 | yes |
| 4. late novelty count, margin-masked | 31/49 | 0.043 | yes |

Condition 2 failed, so the verdict is NOT_SHOWN. Reverse p (marker > A) was 0.995, 0.87
and 0.98 for conditions 1, 2 and 4.

| late medians (40–60k), L2 | A | marker median | learned |
|---|---|---|---|
| passing types per window | 46.7 | 36.5 | 44.3 |
| change per window | 26.3 | 18.0 | 23.9 |
| novelty per window | 11.9 | 8.0 | 10.1 |
| novelty fraction | 0.24 | 0.20 | 0.23 |
| entropy of passing types | 3.58 | 3.05 | 3.56 |
| fraction of individuals in passing types | 0.68 | 0.83 | 0.58 |
| masked: novelty / novelty fraction | 16.4 / 0.52 | 13.9 / 0.37 | — |

- **Late novelty, A − marker:** median +3.5 per window (IQR −2.9 to +8.5).
- **Passing types:** A had more than the marker median in 36/49 runs.
- **Final period (50–60k), descriptive:**
  - novelty 10.4 vs. 6.6;
  - fraction 0.21 vs. 0.19.
- **Top-1 minus top-2 logit margin** (median):
  - A 0.36; markers 0.55–0.71; learned 0.42.
  - Probes masked: A 16%, markers 8–10%.

**Reading (descriptive, hedged).**
- At L2, A had higher late novelty counts than the marker median in 33/49 runs (p =
  0.011). Here "novelty" means the first observed crossing of the occupancy threshold,
  not the first biological occurrence. This is the opposite direction to §12's
  continuous cohort-mean measure, which concerns a different statistic. A mean can move
  little while individuals occupy more observed argmax types.
- The higher counts went together with more passing types and higher entropy. The
  novelty *fraction* was not detectably higher. This pattern is consistent with a richer
  spread over types rather than a faster rate of turnover. That reading is descriptive;
  the design does not separate richness from turnover, and the registered conjunction
  does not support OPEN.
- A's top-action margins are smaller, which can make argmax types more sensitive to small
  weight differences. Under masking the count condition still passed, but only narrowly
  (p = 0.043). Masking does not remove margin effects (§13, Known limits).
- **Under the agreed rule:** the registered A-over-marker pattern was not detected.
  Whether turnover hidden by the cohort mean exists is not settled by this measure. This
  is not evidence of stagnation.
- **Hard stop reached.** This was the last open-endedness analysis of the step 2c data.
  - Across §11–12, no pre-registered measure showed faster-than-drift policy movement
    for carnivores or prey.
  - §13 likewise did not meet its registered A-over-marker conjunction. It does not
    resolve whether turnover hidden by the cohort mean exists.
  - A next step needs a new agreed proposal.

## Corrections made along the way

Each was caught before it became a conclusion; details are in README.md.

- "6/6 coexist" after the warm-up came from runs with 10 initial carnivores instead of 5.
- Fast carnivore breeding "worked" only because births created energy.
- The first neutral control leaked viability selection. It drew donor genomes from
  living carnivores; Codex review caught this.
- The step-2 kill-rate "pass" compared against a control that started ahead.
- The competition test's pre-registered window (after the switch) missed selection
  that happened during the warm-up. It also has low power, because of the opening
  bottleneck and immigration reset. Both were fixed by the delayed-split design.

## Open questions

- **A stronger learner** (long eligibility trace or full-return REINFORCE, larger
  learning rate): can a capable learner discover persistence and produce a Baldwin
  effect? This departs from Ackley & Littman.
- **The ERL-vs-L gap against evolving predators** (§7). Tested at n=100 with carnivores
  evolving persistence from wide founder variation. ERL's advantage is there (collapse
  3/100 vs. 17/100), but it is not detectably larger than against fixed carnivores,
  with either control design (interaction p=0.12 neutral marker; p=0.18, post-switch
  p=0.77 matched non-heritable, §8). Not supported.
- **Why heritable carnivores disperse less** (§9–10). The opening difference traces to
  carnivore spread and prey refuges. Displacement is strongly heritable (r=0.40 vs. a
  0.11 shared-birthplace baseline), with no selection on it via offspring rate.
  Open: which weights encode it, and whether early-death viability selection drives
  the drop.
- Why L systems lose their carnivores, and why the non-heritable control lost its prey
  in the opening.
- An arms race (step 4) needs both sides to keep adapting; not reached.
