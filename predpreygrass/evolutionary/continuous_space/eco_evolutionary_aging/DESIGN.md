# eco_evolutionary_aging: design

Inspired by Primer, *Simulating the Evolution of Aging* (2025). Natural
selection weakens with age, because extrinsic causes may already have killed
the animal. Two mechanisms follow:

- **Mutation accumulation (MA):** late-acting harmful alleles keep arising by
  mutation and drift up, because selection against them is weak.
- **Antagonistic pleiotropy (AP):** alleles with an early reproductive
  benefit and a later (or constant) mortality cost can be favoured.

PPG is a natural testbed because predators and prey die of different
extrinsic causes: prey are mostly eaten, predators mostly starve.

**Main hypothesis (for the PPG steps):** prey evolve earlier or steeper
senescence than predators. **Caveat** (Abrams 1993; Caswell 2007): in a
density-regulated population, uniform extrinsic mortality need not bring
senescence forward. Whether it does depends on where density regulation acts.
Condition-dependent extrinsic mortality can even slow senescence (Williams
1957; Abrams 1993; Chen & Maklakov 2012). Step 1 tests both points in a
model where the answer is known in advance.

## Genome (genes.py, `AgingGenome`, one instance per species)

- Haploid, asexual. Bool vector: False = normal, True = mutant aging allele.
- Each gene has an `activation_age` (steps), uniform on 0..max_activation_age,
  and a per-step hazard uniform on [0, max_hazard) when mutant and active.
- About 10% are neutral controls (hazard 0): the drift baseline.
- Per step, intrinsic survival = prod(1 − hazard[active mutant genes]); a
  death from it has cause `senescence`.
- At birth the child copies the parent and each allele flips with
  probability μ (both directions). n_genes × μ = 0.1 new mutations per birth.
- The architecture is fixed by `arch_seed`, so arms share it within a seed.

## Ladder

| step | what | status |
| --- | --- | --- |
| 1 | minimal non-RL model (minimal_sim.py): MA as in Primer; uniform vs condition-dependent extrinsic mortality; regulation via births vs via deaths (Abrams) | done (RESULTS.md): step 1 T2, T4 met; step 1b T1b-T3b met |
| 2 | PPG continuous, frozen policy (inference only), persistent gene pool, MA only, predators vs prey, controls as baseline | 2a measured; 2b screens failed (asexual, sexual) at per-island sizes, 2b-pool passed (8 islands mixed); 2d force of selection: prey fades ~4x faster (T2d met); 2e islands + resets toy passed (d 0.25 and 1.0); 2c not met (3/4 runs invalid, predators extinct; seed 0 stopped without endpoint) |
| 3 | add an AP allele (e.g. lower birth energy threshold + hazard) | not built |
| 4 | learning on: PPO keeps training while the genome evolves; optionally age in the observation (Baldwin link) | not built |

Step 2 and later fork `eco_evolutionary_continuous_traits` (per-agent genome,
inheritance with mutation, a gene pool pooled across workers and saved with
checkpoints), adding `AgingGenome` next to it and a `senescence` death cause.

### Carrying genes across episodes (step 2 onward)

- The env keeps `self.gene_pool[species]` and does not clear it in `reset()`.
  At episode end it stores the living animals; after an extinction the last
  non-empty pool is kept. Pools are saved to disk with each checkpoint, as in
  continuous_traits' `gene_pools.json`, because Ray restarts lose env state.
- **Ages must carry over too.** If founders restart at age 0 and episodes are
  short compared with lifespans, late-acting genes never switch on. Selection
  would then vanish because of truncation, not extrinsic mortality, and that
  would confound MA. So either founders carry (genome, age) pairs across the
  reset, or episodes are much longer than lifespans. The choice gets made and
  checked at step 2: report the age distribution at the end of episodes
  against the activation-age range.
- Every env runner is a separate island: replicates, with optional migration
  through a shared Ray actor.

## Step 1: minimal model (pre-registered 2026-12-03, before the main runs)

Model: see the minimal_sim.py docstring. K = 1000, maturity age 5, n_genes
1000, max activation age 400, max hazard 0.02, 10% controls, μ = 1e-4,
400 000 steps, demographic logs after a 200 000-step burn-in. Births
regulation uses birth_prob 0.1; deaths regulation uses birth_prob 0.05, so
total mortality there sits above m at both levels and the cull is always
active. A smoke test showed m = 0.04 with birth_prob 0.05 could not hold K,
so m is set to {0.005, 0.02}. Condition strength c = 1: an animal with
intrinsic hazard h faces extrinsic risk m(1 + h / 0.02).

Arms, 5 seeds each (seed s uses arch_seed s and history seed s in every arm,
so arms are paired):

| arm | extrinsic | m | regulation |
| --- | --- | --- | --- |
| U_low | uniform | 0.005 | births |
| U_high | uniform | 0.02 | births |
| D_low | uniform | 0.005 | deaths |
| D_high | uniform | 0.02 | deaths |
| C_high | condition | 0.02 | births |
| C_low | condition | 0.005 | births (exploratory, no test) |

Measure: the pooled genomes of all **newborns of the last 20 000 steps**
(inherited frequencies before any mortality, so arms with different age
structures are compared on the same footing). For the hazard genes: mean
mutant frequency per activation-age bin (width 20; the last bin is 380-400
inclusive) over the mean newborn frequency of all controls. **A50** is the
activation age at which that ratio first reaches 0.5 (linear interpolation
between bin centres). A lower A50 means senescence genes are tolerated from
an earlier age: earlier senescence. A run with no crossing is
**right-censored** (A50 beyond 400). Directional tests (T2, T4) count a
finite A50 as below a censored one, and a seed where both are censored as
not met. T1 needs a finite A50. T3 needs every U and D A50 finite, or it is
not met (reported as not evaluable). A run that went extinct or had no
newborns in the window has an invalid endpoint, which is never read as
censored: every test involving it is not met. The A50 of the final living
census is reported alongside.

Tests:

- **T1, MA reproduced** (Primer): in all 10 U_low and U_high runs, the
  Spearman correlation between activation age and final frequency over the
  hazard genes is > 0 with p < 0.01, A50 exists, and the first bin (activation
  age 0-20) has a ratio < 0.25.
- **T2, higher uniform extrinsic mortality brings senescence forward when
  density acts on births:** A50(U_high) < A50(U_low) in 5/5 seeds.
- **T3, Abrams cancellation when density acts on deaths at all ages:**
  |mean over seeds of A50(D_high) − A50(D_low)| is below 0.25 ×
  |mean over seeds of A50(U_high) − A50(U_low)|.
- **T4, condition-dependent extrinsic mortality delays senescence:**
  A50(C_high) > A50(U_high) in 5/5 seeds. Also reported: each arm's share of
  deaths that are extrinsic, because the condition rule raises total
  extrinsic mortality somewhat as well.

Reported with T3: the paired D differences and their SD (the test bounds
only the mean, so large opposing effects could cancel), and the share of
logged steps on which the density cull was active. With T4: the condition
rule with these settings is p_ext = min(1, 0.02 + h), which directly raises
selection against active aging alleles. T4 tests that particular
vulnerability rule, not condition dependence at matched total mortality.
q(x) by cause is a competing-risk probability (senescence is drawn first),
not a raw hazard.

Exploratory, no test: C_low vs C_high (can more condition-dependent
predation *slow* senescence?), l(x), q(x) split by cause, the evolved
intrinsic hazard curve, generations elapsed.

What a result means for PPG: if T1-T4 hold, the toy behaves as theory says,
and step 2 can ask which regime each PPG species is in. That means measuring
how condition-dependent predation and starvation are, and where density
regulation acts (births, i.e. energy for reproduction, vs deaths). Step 1 makes
no claim about PPG itself. If T1 fails, the toy or its parameters are wrong:
fix the model before step 2, without more arms.

Amended 2026-12-03 after Codex review, before any main run: the endpoint
moved from the final living census to newborn frequencies; the activation
age of 400 joined the last bin; newborns entered the at-risk census at age 0;
censoring rules added; saved configs are checked before skipping or
analysing. The only runs made so far were 3000-step smoke tests (pipeline
check, outcome not used).

Hard stop for step 1: one main run of these 30 runs.

## Step 1b: wider activation range (pre-registered 2026-12-03, before any 1b run)

Why: in step 1, U_low animals outlived the 0-400 activation range
(l(400) ≈ 0.1), so they had no A50. T1 failed 5/10 and T3 could not be
computed (RESULTS.md). Step 1 keeps its verdicts. Step 1b is a new test with
one change in the design: the range now covers the low-m lifespan, and
gene count and mutation rate are scaled with it.

Changes from step 1 (everything else identical, same seeds 0-4):

- max_activation_age 1600 (was 400). With extrinsic death alone, U_low has
  l(920) ≈ 0.01 and l(1380) ≈ 0.001, so the range reaches past the age by
  which almost every animal is dead.
- n_genes 2000 (was 1000) and bin width 40 (was 20), so a bin holds about
  45 hazard genes, as in step 1.
- μ stays 1e-4 per gene, so per-gene mutation and drift dynamics are as in
  step 1. New mutations per birth double to 0.2. (A draft halved μ to keep
  0.1 per birth; Codex pointed out that U_low controls would then reach only
  about 0.09, making A50 depend more on short-run mutation dynamics.
  Changed before any 1b run.)
- age_log_max 2000.
- Arms U_low, U_high, D_low and D_high only (20 runs). T4 was met in step 1
  and is not re-tested; C_low (exploratory) is not run.

Theory screen (a rough expectation, not a test): in step 1, U_high crossed
at A50 ≈ 115-135, where extrinsic survivorship is e^(−0.02·125) ≈ 0.08. At
the same survivorship level U_low would cross near 500. Expect U_low A50 of
roughly 400-700, U_high about 100-150, and D arms about 60-100.

Tests (definitions as in step 1, including the censoring and
invalid-endpoint rules, with bin width 40):

- **T1b**: all 10 U_low and U_high runs: Spearman ρ > 0 with p < 0.01, A50
  exists, first bin (activation age 0-40) ratio < 0.25.
- **T2b**: A50(U_high) < A50(U_low) in 5/5 seeds.
- **T3b**: |mean of A50(D_high) − A50(D_low)| < 0.25 × |mean of
  A50(U_high) − A50(U_low)|. The paired D differences and their SD are
  reported.

No interim check: the whole run takes about an hour. Hard stop: one main run
of these 20 runs. If U_low again has no A50, report it; there is no step 1c
without the user. If a test fails, report
it, check for a bug, and do not re-tune the parameters to make it pass.

## Step 2a: measurement in PPG (done 2026-12-04, no test)

[measure_ppg.py](measure_ppg.py), results/step2a. Without any aging gene, CT-05's final
checkpoint, both policies and the gene pool frozen, 64 episodes (all to
the time limit, about 1243 decisions each). The age unit is one decision.

| | predators | prey |
| --- | --- | --- |
| deaths | starved 63%, alive at episode end 37% | caught 92%, starved 2%, alive at end 6% |
| condition dependence | starved animals rank lowest in energy (mean rank 0.002) | caught prey rank 0.58 in energy (not weaker than average) |
| median age at death | 257 | 55 |
| Kaplan-Meier l(x) | l(200) 0.72, l(500) 0.44, l(750) 0.28; l(x) = 0.1 near 1260 | l(50) 0.54, l(200) 0.15, l(500) 0.007 |
| population per island, mean / harmonic | 13.3 / 11.4 | 34.0 / 24.3 |
| decisions at population cap | 0% | 0.3% |

## Step 2b: theory screen (pre-registered 2026-12-04, before any 2b run)

Question: with PPG's tiny populations and measured mortality, would a
predator-vs-prey difference in onset (A50) be detectable in a run length
PPG can afford? If not, step 2c (the PPG run) is not built.

Model: the step-1 toy (minimal_sim.py), uniform extrinsic mortality,
regulation via births, birth_prob 0.1, maturity age 5, one toy step = one
decision. Two arms, matched to step 2a:

| arm | K (harmonic mean) | m (constant hazard fitted to l(x)) | activation range | bin width |
| --- | --- | --- | --- | --- |
| PRED | 11 | 0.0017 | 0-6000 | 150 |
| PREY | 24 | 0.010 | 0-1500 | 40 |

Both arms: n_genes 2000 (10% controls), max hazard 0.02, 2 000 000 steps
(about 7 h of PPG per island at the measured ~80 decisions/s), burn-in 1 000
000, newborn window the last 200 000 steps, seeds 0-7 (8 islands, paired by
seed). The range is about twice the age at which constant-hazard l(x)
reaches 0.01 (2700 and 460).

Pass rule, for μ = 1e-4:

- (a) all 16 runs have a valid endpoint, a finite A50, and Spearman ρ > 0
  with p < 0.01 over the hazard genes;
- (b) A50(PREY) < A50(PRED) in 8/8 seed pairs;
- (c) the larger of the two arms' between-seed SDs of A50 is below half the
  difference of their means.

If μ = 1e-4 fails only on (a), the screen is repeated once at μ = 1e-3
(drift-mutation equilibrium is ~10x faster), with the same rule; that μ
would then be used in step 2c. If that also fails, or if (b) or (c) fails
at μ = 1e-4, step 2 stops here and is reported. No other parameter is
varied.

What a pass means: only that at these population sizes, mortality levels
and run length, the A50 contrast survives drift in the toy. It is a
necessary condition for step 2c, not a prediction that PPG will show it:
the toy has constant hazards, no energy, no population swings and no
coupling between the species. The A50 values are the expected ranges for
the step-2c pre-registration.

Amended before any 2b run: PREY bin width 40 (was 37.5; bin widths must
be integers in activation_bin_edges).

Clarified 2026-12-04 after the main runs started, before any result was
seen (Codex review of the analysis code): (b) uses the step-1 rules (an
invalid endpoint is not met; a missing A50 on a valid endpoint is
right-censored, so a finite A50 counts as earlier and two censored ones as
not met). (c) is computed whenever every endpoint is valid with a finite
A50, whatever the Spearman tests say, and is not evaluable otherwise.
"Fails only on (a)" means (a) fails while (b) and (c) are both met; only
then is the μ = 1e-3 repeat allowed.

## Step 2b-sex: theory screen with sexual reproduction (pre-registered 2026-12-04, before any 2b-sex run)

Why: the asexual screen failed (RESULTS.md, step 2b). Hazard alleles
accumulated at every age, consistent with Muller's ratchet in small
asexual populations. Recombination is the textbook remedy: it can rebuild
the least-loaded genotype, so selection can purge early-acting alleles
even at small N. The user asked for this screen.

One change from step 2b: `reproduction = "sexual"` in minimal_sim.py.
Haploid, no separate sexes. Each mother (chosen as before: mature, with
birth_prob 0.1, births only into vacancies) gets a father drawn uniformly
from the other mature animals; a mother with no other mature animal does
not breed. Each gene of the child comes from either parent with
probability 1/2 (free recombination, the most favourable case for purging),
then mutates with μ. The asexual code path is unchanged (checked to replay
bit-identically against the previous code).

Everything else as in step 2b: arms PRED (K 11, m 0.0017, range 0-6000,
bins 150) and PREY (K 24, m 0.010, range 0-1500, bins 40), n_genes 2000,
μ = 1e-4, 2 000 000 steps, burn-in 1 000 000, newborn window 200 000,
seeds 0-7 paired. Same pass rule (a)-(c), with the step-2b clarifications
(censoring and invalid endpoints as in step 1; (c) computed whenever every
endpoint is valid with a finite A50).

Rough expectation, not a test: with births regulation an allele with
hazard h active from age a costs about s ≈ e^(−m·a) · h / (m + h), and
drift dominates below s ≈ 1/(2K). For h = 0.01 this puts the edge near
2.9/m: about 1700 (PRED) and 290 (PREY). In step 1b, A50 fell well below
the same heuristic, so A50 may be much earlier than this. The direction
(PREY earlier) is what the screen checks.

Reported alongside: senescence share of deaths, first-bin ratio and mean
age at death against the asexual screen (descriptive).

No μ repeat and no other variant. Hard stop: one run of these 16 runs. If
the screen passes, step 2c (the PPG run) needs sexual reproduction in
continuous_traits, its own pre-registration and the user's go. If it
fails, step 2 stops again and is reported.

## Step 2b-pool: theory screen at pooled population size (pre-registered 2026-12-04, before any 2b-pool run)

Why: both 2b screens failed at 11 and 24 animals per island (RESULTS.md).
This screen asks whether migration between islands could rescue the
approach. Its best case is full mixing of all 8 islands, so K is set to
8 × the step-2b K: PRED 88, PREY 192. Everything else as in step 2b
(asexual, as PPG is; μ = 1e-4; same arms, ranges, bins, run length,
seeds and pass rule (a)-(c) with the step-2b clarifications). No μ repeat,
no other variant, one run of 16 runs.

What a result means: a fail closes the migration lever (real migration
mixes less than this), and evolving a Primer-style hazard genome in PPG at
its current population sizes is not pursued further. A pass shows only that
fully mixed islands escape the load in the toy; step 2c with migration would
then need its own pre-registration, a check of how strongly islands mix,
and the user's go.

## Step 2d: Hamilton's force of selection measured in PPG (pre-registered 2026-12-04, before any 2d run)

Why: theory predicts senescence from demography alone (Hamilton 1966).
This needs no aging genome, so the small-population problem of step 2b does
not arise. It uses PPG's real ecology, including energy-driven births.

Data: [measure_ppg.py](measure_ppg.py) as in step 2a (CT-05 final checkpoint, policies
and gene pool frozen), extended to log each birth's parent, and so the
parent's age at each birth. 200 episodes, episode seeds 2000-2199 (step 2a
used 1000-1063).

Measures per species, ages in decisions, all animals pooled (founders count
from age 0, like newborns, and start with the same energy):

- L(x): Kaplan-Meier probability of being alive at the start of age x,
  censored at episode end.
- m(x): births by parents aged x over animals at risk at age x.
- S(a) = Σ_{x≥a} L(x) m(x) / Σ_{x≥0} L(x) m(x): the share of expected
  lifetime reproduction still ahead at age a. Up to scaling this is
  Hamilton's force of selection on a hazard acting at age a, with r = 0
  (populations do not grow across episodes).
- a50 and a10: the first ages at which S(a) ≤ 0.5 and ≤ 0.1.

Uncertainty: 2000 bootstrap resamples of whole episodes; 95% percentile
intervals.

Test (T2d): selection fades earlier for prey: a50(prey) < a50(predator)
and a10(prey) < a10(predator), with both bootstrap 95% intervals of the
difference (prey − predator) entirely below 0. Validity: at least 200 births
per species; otherwise the test is not met.

Known bias: no animal is observed beyond the episode length (about 1243
decisions), and predators often live that long (37% are censored in step
2a). Reproduction beyond that age is missed, which makes predators' S(a)
fall too early. The bias works against T2d, so a pass is conservative on
the direction. a10(predator) within 10% of the longest observed age is
reported as limited by the episode length.

Expected: the direction is very likely, given step 2a's survivorship. The
main value of this step is quantitative: the ages at which selection fades,
the shape of m(x) (e.g. delayed first births in predators), and the
activation range a step 2c would need. Exploratory: S(a) with founders
excluded. One run;
no re-run with other settings.

## Step 2e: island-and-episode screen for step 2c (pre-registered 2026-12-04, before any 2e run)

Why: the user chose step 2c (evolving aging in PPG). Step 2b-pool passed
with 8 islands fully mixed, but it ignored how PPG works: each episode
(about 1243 decisions) restarts every island from only 6 predator and 8
prey founders drawn from the survivors. That is a repeated bottleneck. This
screen models that structure before anything is built in PPG.

Model: [island_sim.py](island_sim.py). 8 islands, each regulated via births to K animals
(constant extrinsic hazard m, asexual, birth_prob 0.1, maturity 5, the
step-2b genome). Every 1243 steps each island is reset to F founders drawn
from the survivors; founders keep genome and age (the step-2c design). Each
founder comes from the survivors of all islands pooled with probability d
(migration), else from its own island. The reset cull is logged as cause
"density". Newborn frequencies pool all islands.

| arm | K per island (step-2a mean) | F | m | range | bins |
| --- | --- | --- | --- | --- | --- |
| PRED | 13 | 6 | 0.0017 | 0-6000 | 150 |
| PREY | 34 | 8 | 0.010 | 0-1500 | 40 |

K is now the mean population (13, 34), not the harmonic mean, because the
bottleneck is modelled explicitly. μ = 1e-4, n_genes 2000, 2 000 000
steps, burn-in 1 000 000, newborn window 200 000, seeds 0-7 paired across
arms. Migration d ∈ {0.25, 1.0}.

Pass rule, separately for each d: (a)-(c) exactly as in step 2b, with its
clarifications (PRED vs PREY pairs at the same d and seed).

Decision: step 2c uses the smallest d that passes. If neither passes, step
2c with episode resets is not built, and step 2 stops and is reported (a
design without resets would need the user's decision). No other d, μ or
setting is tried. One run of these 32 runs. No interim check (about 25
minutes).

Amended 2026-12-04 after Codex review, before any result was seen (the
first launch was stopped after a few minutes and its files deleted):
founder slots are filled in a random order each reset (islands drew in a
fixed order, giving source islands 5.7-6.3 founders instead of 6 each), and
a reset that removes no animal is not logged as a cull step.
