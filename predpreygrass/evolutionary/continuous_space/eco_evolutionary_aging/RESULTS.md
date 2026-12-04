# eco_evolutionary_aging: results

## Step 1: minimal NumPy model (2026-12-03)

Pre-registration in [DESIGN.md](DESIGN.md), committed before the runs
(cc364138). 30 runs: 6 arms × 5 seeds, 400 000 steps each, all at K the
whole time, none extinct. Data: [results/step1/summary.json](results/step1/summary.json),
plot [results/step1/step1_summary.png](results/step1/step1_summary.png).

### Verdicts

| test | prediction | verdict |
| --- | --- | --- |
| T1 | mutation-accumulation pattern in U_low and U_high (rising with activation age, Spearman p < 0.01, first-bin ratio < 0.25, A50 exists) | **not met**: 5/10 runs. U_high 5/5. U_low 0/5, only because A50 does not exist |
| T2 | higher uniform m brings onset forward (births regulation) | **met** 5/5, but only through censoring: U_low never crosses within 0-400 |
| T3 | Abrams: with regulation via deaths, m barely shifts onset | **not met (not evaluable)**: U_low has no A50, so the bound cannot be computed |
| T4 | condition-dependent extrinsic mortality delays onset vs uniform at m = 0.02 | **met** 5/5: C_high − U_high = +9, +24, +4, +11, +17 (mean +13) |

### A50 by arm (activation age where hazard genes reach half the controls' newborn frequency)

| arm | A50 per seed | mean age at death | extrinsic share of deaths | generations |
| --- | --- | --- | --- | --- |
| U_low (m 0.005) | none (censored > 400) ×5 | 182 | 0.91-0.92 | ~1 950 |
| U_high (m 0.02) | 135, 116, 135, 130, 115 | 45-46 | 0.90-0.92 | ~8 750 |
| D_low (m 0.005, deaths) | 76, 78, 81, 76, 62 | 23.8 | 0.12 | ~14 970 |
| D_high (m 0.02, deaths) | 76, 70, 77, 60, 67 | 24.2 | 0.48 | ~15 070 |
| C_high (condition, 0.02) | 144, 141, 139, 142, 132 | 46-47 | 0.96 | ~8 520 |
| C_low (condition, 0.005) | none (censored) ×5 | 182 | 0.93 | ~1 990 |

### What this shows

- **T1's failure is a range problem in the design, not a missing MA pattern.**
  At m = 0.005, about 10% of newborns are still alive at age 400 (l(400) ≈ 0.1
  in the plot). Selection therefore still acts on every gene in the 0-400
  activation range. Hazard-gene frequencies stay mostly below 5% of the
  controls (a few noisy single-seed bins reach about 20%), so no A50 exists.
  The other T1 conditions do hold in all 5 U_low runs: Spearman ρ 0.46-0.51
  (p < 1e-45) and first-bin ratio about 0.001-0.002. In U_high, where lifespans fall well inside the range, the
  Primer pattern appears clearly. Early-acting genes are kept near zero.
  Genes acting after about age 150 reach the control frequency, as expected
  when selection is too weak to hold them back. I set the 0-400 range and
  did not check it against the m = 0.005 lifespan, so the registered verdict
  stands. Per the hard stop, there is no re-run with a wider range.
- **T2** agrees with theory: onset is earlier at higher uniform m (U_high
  115-135 vs U_low > 400). It counts as met only because a censored value is
  treated as later.
- **T3, Abrams (exploratory, since not evaluable).** Regulated via deaths, D_low
  and D_high have almost the same mean age at death (23.8 vs 24.2) and the
  same A50 range. The paired differences are +0.1, −7.8, −4.0, −16.2, +5.7
  (mean −4.5, SD 8.3), and the D_low and D_high curves overlap in the plot. The
  births-regulated contrast is at least about 265 (from > 400 down to ≈ 135).
  The pattern is consistent with cancellation, but the registered test could
  not be computed. The cull was active on 99-100% of logged steps, so the
  regulation premise held.
- **T4:** with the condition rule (p_ext = min(1, 0.02 + h)), onset came 4-24
  steps later than under uniform mortality in all seeds, and C_high's
  intrinsic hazard curve sits below U_high's. This rule raises selection
  against active aging alleles directly (DESIGN.md). The result supports
  that mechanism. It does not show condition dependence at matched total
  mortality.
- **Neutral controls** rose from zero by mutation, as expected, to newborn
  frequencies 0.10-0.19 (U_low) and 0.38-0.46 (U_high). They had not
  reached equilibrium (0.5), and the A50 normalisation divides by them.

### Implications for step 2 (PPG)

1. Activation ages must span the species' real lifespans with plenty of room.
   Measure the lifespan distribution in PPG first, then set
   max_activation_age to several times the age at which l(x) ≈ 0.01.
2. Within the model, both directions show up: uniform extrinsic mortality
   brings senescence forward when density acts on births, and condition-
   dependent mortality partly offsets that. So in PPG it matters *how*
   prey die (condition-dependent or not) and *where* density acts (energy for
   births vs deaths), not just how often they die.

Step 1 is closed at the hard stop. A re-run of T1/T3 with a wider activation
range would need a new pre-registration.

## Step 1b: wider activation range (2026-12-04)

Pre-registration in [DESIGN.md](DESIGN.md), committed before the runs
(ea4e12d9). One change from step 1: activation ages span 0-1600 (n_genes
2000, bin width 40, μ unchanged). 20 runs: U_low, U_high, D_low, D_high × 5
seeds, 400 000 steps each, none extinct. U and D_low were at K on every
logged step, D_high on 99.6-99.7%. Data:
[results/step1b/summary.json](results/step1b/summary.json), plot
[results/step1b/step1b_summary.png](results/step1b/step1b_summary.png).

### Verdicts

| test | prediction | verdict |
| --- | --- | --- |
| T1b | mutation-accumulation pattern in U_low and U_high | **met** 10/10: Spearman ρ 0.33-0.41 (U_low) and 0.16-0.22 (U_high), all p < 1e-11; first-bin ratio 0.001-0.064; A50 exists in every run |
| T2b | higher uniform m brings onset forward (births regulation) | **met** 5/5, now with finite values on both sides: U_high − U_low = −358, −384, −280, −341, −359 |
| T3b | Abrams: with regulation via deaths, m barely shifts onset | **met**: mean D_high − D_low = +4.8 (paired differences +9.1, +2.2, +1.0, +12.9, −1.3; SD 6.0), bound 0.25 × 344 = 86 |

### A50 by arm

| arm | A50 per seed | mean age at death | extrinsic share of deaths | density cull active |
| --- | --- | --- | --- | --- |
| U_low (m 0.005) | 507, 518, 435, 499, 524 | 173-179 | 0.87-0.89 | 0% of steps |
| U_high (m 0.02) | 149, 134, 155, 158, 165 | 48 | 0.95-0.96 | 0% |
| D_low (m 0.005, deaths) | 76, 74, 95, 76, 83 | 23.8 | 0.12 | 100% |
| D_high (m 0.02, deaths) | 85, 76, 96, 89, 81 | 24.1 | 0.48 | 99.4% |

### What this shows

- With a range that covers the low-m lifespan, the toy model shows all three
  registered patterns. Hazard genes acting early stay near zero frequency,
  and genes acting after the age by which most animals are already dead
  drift up to the control frequency (top-left panel of the plot).
- **T2b:** under density regulation via births, a fourfold higher uniform
  extrinsic mortality brought the onset age forward from about 500 to about
  150. The theory screen expected U_low at roughly 400-700 and U_high at
  100-150; U_low fell inside that range and U_high slightly above it.
- **T3b:** under density regulation via deaths at all ages, the same change
  in m moved onset by +4.8 on average, against −344 under births regulation.
  This matches the Abrams (1993) argument in this model: when the density
  cull dominates mortality at all ages, extra uniform extrinsic mortality
  mostly replaces cull deaths (the extrinsic share rose from 0.12 to 0.48)
  and leaves A50 and the mean age at death nearly unchanged (23.8 vs 24.1).
- U_high's A50 is somewhat higher than in step 1 (134-165 vs 115-135). The
  bin width changed (40 vs 20) and the gene architecture differs (2000 genes
  drawn from the same seed), so the two steps are not directly comparable.
- **Caveat:** neutral controls had not reached mutation-drift equilibrium,
  especially at m = 0.005 (newborn control frequency 0.12-0.19 vs 0.34-0.46
  at m = 0.02), and A50 is a ratio to the controls. U_low's late bins are
  noisier for the same reason (wide band in the plot).

Step 1b is closed at the hard stop. Together with step 1's T4, the toy
reproduces mutation accumulation, the effect of uniform extrinsic mortality
under births regulation, its cancellation under deaths regulation, and (step 1,
T4) later onset under one condition-dependent rule that also raises total
extrinsic mortality. It makes no claim about PPG. The hypothesis for step 2
is that these regimes matter there too; testing it means measuring where density regulation acts in PPG and how
condition-dependent each species' deaths are, and setting the activation
range from measured lifespans.

## Step 2a: lifespans and causes of death in PPG (2026-12-04, measurement)

CT-05's final checkpoint, both policies and the gene pool frozen, no aging
genes, 64 episodes (all to the time limit, about 1243 decisions each). Table
in [DESIGN.md](DESIGN.md) (step 2a); data
[results/step2a/summary.json](results/step2a/summary.json). In short:
predators mostly starve, essentially always among the lowest-energy animals
at that moment (mean energy rank 0.002), and
37% are still alive when the episode ends (median age at death 257 decisions,
l(x) ≈ 0.1 near 1260). Prey are mostly caught, and caught prey are not
weaker than average (energy rank 0.58; median age at death 55). Populations
are small (harmonic mean 11 predators and 24 prey per island) and almost
never at their caps.

## Step 2b: theory screen at PPG population sizes (2026-12-04)

Pre-registration in [DESIGN.md](DESIGN.md) (7ffb0a4c, with the bin-width
amendment and the pass-rule clarification in ee429e29, both before any
result was seen). The step-1 toy with K = 11, m = 0.0017 (PRED) and K = 24,
m = 0.010 (PREY), 8 seeds each, 2 000 000 steps, μ = 1e-4. Data:
[results/step2b_mu1e-4/summary.json](results/step2b_mu1e-4/summary.json),
plot [results/step2b_mu1e-4/step2b_screen.png](results/step2b_mu1e-4/step2b_screen.png).

### Verdict: screen failed, step 2 stops here

| criterion | result |
| --- | --- |
| (a) valid endpoint, finite A50, Spearman ρ > 0 with p < 0.01, all 16 runs | **not met**: 1/16 (PRED seed 5). One PREY run went extinct (seed 5, step 731 726) |
| (b) A50(PREY) < A50(PRED) in 8/8 seed pairs | **not met**: 7/8 (seed 5 invalid) |
| (c) separation | **not evaluable** (an endpoint invalid) |

The μ = 1e-3 repeat requires (b) and (c) to be met, so it is not allowed.

### What this shows

- **The hazard alleles accumulated at all ages, including the earliest.**
  First-bin ratios (activation ages 0-150 for PRED, 0-40 for PREY) were
  0.41-0.98 and 0.23-0.65, against 0.001-0.064 at K = 1000 in step 1b.
  The "A50" values of 75 and 20 are the first bin centres: the ratio was
  already above 0.5 there, so they mark no onset age. Spearman ρ was near
  zero (−0.02 to 0.07): no age pattern.
- **Senescence took over as the main cause of death**: 80-91% of deaths in
  PRED and 65-73% in PREY. Mean age at death fell to 52-116 (PRED) and
  28-36 (PREY), against about 590 and 100 expected from extrinsic
  mortality alone. The mean evolved intrinsic hazard at age 10 was 0.03
  (PRED seed 0) and 0.14 (PREY seed 1) per step.
- Neutral controls reached about 0.5, consistent with their being near
  mutation-drift equilibrium by the end of the runs.
- (Superseded by step 2b-sex below, where recombination did not help.)
  This pattern is consistent with mutational meltdown through Muller's
  ratchet: in a small asexual population, the class carrying the fewest
  harmful alleles is lost by drift and cannot be rebuilt without
  recombination or back-mutation at that locus. Lifespans then shorten,
  which weakens selection on still more genes. The screen did not test
  this mechanism directly.
- **For PPG:** the continuous_traits animals also reproduce asexually, and
  each island holds about 11 predators and 24 prey. The toy screen
  suggests that a Primer-style hazard genome with these settings could melt
  down there too, rather than show a predator-vs-prey contrast in onset. It
  does not establish what PPG would do (the screen is only a necessary
  condition). Per the
  registration, step 2c is not built.

Changes that might avoid this all alter the design and would need your
decision and a new screen. They include larger effective populations
(migration between islands, or bigger worlds), a lower mutation rate,
sexual reproduction with recombination, and smaller hazard effects.

## Step 2b-sex: theory screen with sexual reproduction (2026-12-04)

Pre-registration in [DESIGN.md](DESIGN.md) (a81304f6), committed before
the runs. As step 2b, but with haploid sexual reproduction and free
recombination. Data: [results/step2b_sex/summary.json](results/step2b_sex/summary.json),
plot [results/step2b_sex/step2b_screen.png](results/step2b_sex/step2b_screen.png).

### Verdict: screen failed, step 2 stops

| criterion | result |
| --- | --- |
| (a) valid endpoint, finite A50, Spearman ρ > 0 with p < 0.01, all 16 runs | **not met**: 0/16. One PREY run went extinct (seed 5, step 1 402 396) |
| (b) A50(PREY) < A50(PRED) in 8/8 seed pairs | **not met**: 7/8 (seed 5 invalid) |
| (c) separation | **not evaluable** |

### Sexual vs asexual (means over valid runs)

| | first-bin ratio | senescence share of deaths | mean age at death |
| --- | --- | --- | --- |
| PRED asexual (step 2b) | 0.70 | 0.86 | 82 |
| PRED sexual | 0.75 | 0.86 | 81 |
| PREY asexual (step 2b) | 0.46 | 0.68 | 32 |
| PREY sexual | 0.46 | 0.70 | 31 |

### What this shows

- **Recombination made no visible difference.** Hazard alleles were
  again often frequent at the earliest activation ages (first-bin ratios
  0.58-0.96 in PRED, 0.08-0.67 in PREY), senescence again
  caused most deaths, and Spearman ρ was again near zero (−0.05 to 0.06).
  The "A50" values (75 and 20) are again first-bin artifacts.
- **So the result does not support Muller's ratchet as a sufficient
  explanation of the step-2b failure.** It does not rule out ratchet
  effects, but free recombination did not rescue the screen.
- **A candidate explanation (not tested): drift load with diminishing
  returns.** Hazards add up across genes, and lifespan falls roughly as
  1/(total hazard). Each further allele therefore costs less the more
  hazard an animal already carries (about h / (H + m + h)). In a
  population of 11-24 animals, drift can fix alleles whose cost is below
  about 1/(2K) ≈ 0.02-0.05. So load may build up until the marginal cost of
  another allele falls to that level, whether or not genes recombine. The
  pre-registered expectation (s ≈ e^(−m·a) · h / (m + h)) treated each
  allele alone and missed this interaction.
- **For PPG:** recombination alone is not enough at these population sizes
  in the toy. The levers this explanation points to are a larger effective
  population (migration between islands, bigger worlds) and fewer, larger
  hazard effects (a smaller genomic mutation rate, 0.2 per birth here). Each
  would be a new design needing your decision and a new screen.

## Step 2b-pool: theory screen at pooled population size (2026-12-04)

Pre-registration in [DESIGN.md](DESIGN.md) (0e2bf3f8), committed before
the runs. As step 2b (asexual), but with K = 88 (PRED) and 192 (PREY), the
size of all 8 islands fully mixed. Data:
[results/step2b_pool/summary.json](results/step2b_pool/summary.json), plot
[results/step2b_pool/step2b_screen.png](results/step2b_pool/step2b_screen.png).

### Verdict: screen passed

| criterion | result |
| --- | --- |
| (a) valid endpoint, finite A50, Spearman ρ > 0 with p < 0.01, all 16 runs | **met** 16/16 (ρ 0.14-0.23 PRED, 0.11-0.21 PREY; first-bin ratio 0.0005-0.0018 PRED, 0.001-0.042 PREY) |
| (b) A50(PREY) < A50(PRED) in 8/8 seed pairs | **met** 8/8 |
| (c) larger between-seed SD below half the mean difference | **met**: SD 164 (PRED) vs half-difference 367 |

| arm | A50 per seed | mean age at death | senescence share of deaths |
| --- | --- | --- | --- |
| PRED (K 88) | 933, 779, 682, 817, 1120, 990, 616, 828 (mean 846) | 383-487 | 0.17-0.35 |
| PREY (K 192) | 119, 105, 120, 115, 125, 93, 117, 94 (mean 111) | 69-77 | 0.24-0.32 |

### What this shows

- At 8× the per-island population, the toy passes the registered screen.
  Early-bin frequencies are low and frequency rises with activation age,
  consistent with selection against early-acting alleles, and onset is much
  earlier for the prey-like arm than for the predator-like one, with room
  to spare against seed-to-seed spread.
- Senescence still causes 17-35% of deaths, more than at K = 1000 in step
  1b, so some load appears to remain at these sizes. PRED control
  frequencies (0.29-0.40) were below the 0.5 expected at mutation-drift
  equilibrium.
- This is a best case: real migration between PPG islands mixes them less
  than full pooling, so it is an upper bound on what migration could do.
  Step 2c with migration would need its own pre-registration (including a
  check of how strongly islands mix) and your go.

## Step 2d: Hamilton's force of selection measured in PPG (2026-12-04)

Pre-registration in [DESIGN.md](DESIGN.md) (0e2bf3f8; the dataset check
added after Codex review, 80799de2 and 31eb3b1e, before the analysis ran).
CT-05 final checkpoint, policies and gene pool frozen, 200 episodes (seeds
2000-2199). Data: [results/step2d/force_of_selection.json](results/step2d/force_of_selection.json),
plot [results/step2d/step2d_force_of_selection.png](results/step2d/step2d_force_of_selection.png).

### Verdict: T2d met

| | predators | prey | prey − predators (95% bootstrap interval) |
| --- | --- | --- | --- |
| a50 (half of lifetime reproduction behind) | 341 | 85 | −256 (−268 to −243) |
| a10 (90% behind) | 930 | 254 | −676 (−703 to −642) |
| births observed | 7 091 | 90 927 | |
| mean parent age at birth | 333 | 108 | |
| youngest births (5th percentile of parent age) | 42 | 8 | |

### What this shows

- In PPG's measured demography, the force of selection against an
  age-specific hazard fades about four times faster for prey than for
  predators (a50 85 vs 341; a10 254 vs 930). Under Hamilton's model this
  supports the module's main hypothesis, earlier senescence in prey, for
  this checkpoint's ecology. It is a statement about the age pattern of
  selection; no aging genome evolved here.
- m(x) is roughly flat with age in both species (plot, middle panel). PPG
  has no reproductive aging, so the decline of S(a) comes from survival.
  For prey the late-age m(x) is noisy because few prey live that long.
- The predator values are biased low: no animal is observed past the
  episode length (1283 decisions), and the Kaplan-Meier estimate puts 13% of
  predators still alive then (L(1283) = 0.132, force_of_selection.npz). Their later reproduction is missed, so
  predators' true a10 is probably later than 930. This bias works against
  the test, so the direction is, if anything, understated. With founders
  excluded (exploratory) predators give a50 377 and a10 1052, prey 87 and
  257.
- R0 (Σ L·m) was 1.17 for predators and 1.05 for prey rather than 1:
  populations grow from the founders within each episode. The registered
  r = 0 ignores this.
- Starvation of predators is condition-dependent (step 2a) and predation on
  prey is not. Both causes enter S(a) through survival L(x), but S(a)
  assumes a hazard gene that does not change an animal's risk of starving
  or being caught. Whether condition dependence would delay predator
  senescence further, as in step 1's T4, needs aging that lowers
  performance.
- The step-2d ages are roughly in line with the A50 ranges of the pooled
  toy screen (PRED 616-1120, PREY 93-125), but these are different
  quantities from different models, so this is not a check of either.

### Where step 2 stands

PPG's demography predicts that selection against an age-specific hazard
fades earlier in prey than in predators (2d). Evolving it directly in PPG fails at the current 11 and 24 animals
per island (2b, 2b-sex) but works in the toy when all 8 islands are fully
mixed (2b-pool). A step 2c would therefore need migration between islands
and ages carried across episode resets; proposed activation ranges (a
design suggestion from 2d's a10 values, not a result) are about 0-2000
decisions for predators and 0-500 for prey. That is a new
pre-registration and your decision.

## Step 2e: toy with PPG's islands and episode resets (2026-12-04)

[island_sim.py](island_sim.py), [run_step2e.py](run_step2e.py), design in
DESIGN.md (step 2e, with the founder-order amendment made before any
result). 8 islands; every 1243 steps each island is reset to F founders
that keep genome and age (PRED K 13, F 6; PREY K 34, F 8); each founder
comes from the pooled survivors with probability d, else from its own
island. Same genome, bins and pass rules (a)-(c) as step 2b; 8 seeds per
arm; migration d = 0.25 and 1.0.

### Verdict: screen passed at both migration rates

| d | PRED A50 mean (range) | PREY A50 mean (range) | (a) | (b) prey earlier | (c) max SD vs half difference |
| --- | --- | --- | --- | --- | --- |
| 0.25 | 659 (536-774) | 98 (79-117) | 16/16 | 8/8 | 91 < 280 |
| 1.0 | 718 (590-832) | 118 (99-132) | 16/16 | 8/8 | 77 < 300 |

Registered decision: smallest passing migration d = 0.25, so a step 2c
with resets and ages carried across them is supported by the toy.

- Senescence caused 18-31% of predator and 25-37% of prey deaths (for
  comparison, a separate result: in the step-2b per-island runs senescence
  caused 80-91% of predator deaths). Reset culls caused about
  15% of predator and 4% of prey deaths. No run went extinct.
- Neutral control loci sat at mean frequency 0.31-0.44 (PRED) and
  0.45-0.56 (PREY); hazard loci were compared against these controls by
  the registered first-bin rule (a).

### What this shows

Within this toy, episode resets with ages carried over, plus a quarter of
founders drawn from all islands, were enough for an onset pattern like the
fully mixed pool (2b-pool: PRED 846, PREY 111). Prey onset is close to
2b-pool; predator onset is earlier, which may reflect the reset culls
removing some old animals; this was not tested. The toy has no behaviour,
energy or space, so it says that 2c is feasible, not what 2c will show.

## Step T1: transfers and aging, race from the start (2026-12-04)

Design: [TRANSFERS_PREREG_DRAFT.md](TRANSFERS_PREREG_DRAFT.md) (v3, race
from the start; theory screen passed, duration 20, cost 0.001);
[transfer_sim.py](transfer_sim.py), [run_transfers.py](run_transfers.py).
Imposed end of fertility at 600 (gradual 300-900 in KIN_G, none in
NO_STOP), death at 1500, sexual reproduction, one heritable helping
locus (starts at 5%): old carriers protect a young descendant (KIN) or a
young island member (SHUFFLED); OFF carries the locus without effect.
8 paired seeds per arm, 2M steps.

### Verdict: not met, step T1 closes (hard stop)

| hypothesis | pairs won | mean difference | met |
| --- | --- | --- | --- |
| futility check at 1M: KIN > OFF | 6/8 | +0.16 | passed (runs continue) |
| H1 KIN > OFF | 3/8 | -0.08 | no |
| H2 KIN > SHUFFLED | 3/8 | -0.06 | no |
| H5 KIN > KIN_G (not interpreted) | 5/8 | +0.15 | no |
| H3 KIN > NO_STOP (not interpreted) | 3/8 | -0.12 | no |
| H4 Lee (not interpreted) | 5/8 | 0.00 | no |

- Final helping-allele frequencies spread widely within every arm (KIN
  0.07-0.89, OFF 0.16-0.84, SHUFFLED 0.08-0.92), and the per-100k-step
  series move up and down in all arms, OFF included. This pattern looks
  like drift of a single locus in about 100 animals; selection on the
  helping allele was not detected.
- Old age disappeared in every arm with an end of fertility. Mean share
  of newborns reaching 600, first 100k steps to the end: KIN 0.23 → about
  0.001 by 900k; OFF 0.22 → about 0.001 by 900k; SHUFFLED and KIN_G the
  same pattern. Only NO_STOP (fertility never ends) kept old animals
  (0.35 → 0.26).
- H4 was uninformative: post-fertility intrinsic survival of newborns
  (ages 601-1499, late hazard loci only) was about 0 in every run of KIN
  and OFF, so there was no room for a difference.
- The halfway futility check passed (6/8, +0.16) and the sign then
  reversed by 2M, which also fits drift.

### What this shows

In this toy, with these registered values, helping descendants after the
end of fertility did not spread detectably, and old age did not persist
any better than in OFF: the share of newborns reaching 600 fell sharply in
all end-of-fertility arms, to about 0.001 by roughly 900k steps,
consistent with the post-fertile stage becoming rare as aging evolved. The screen's positive cost-benefit ratio did not translate into a
detectable effect; a likely reason, not tested, is that the selection on
one locus was weak relative to drift in about 100 animals, with few
givers for a short time. The race from the start was not won here. Open
threads (each would be a new pre-registration, only with the user):
islands that compete (group selection), a larger population, or
protecting old age by hand (option 2 of the design change).

## Step 2c: aging evolves in continuous PPG (2026-12-04)

Design: [STEP2C_PREREG_DRAFT.md](STEP2C_PREREG_DRAFT.md);
[ppg_aging.py](ppg_aging.py), [run_step2c.py](run_step2c.py). CT-05
frozen policies, traits drawn from CT-05's fixed pool, one AgingGenome
architecture for both species (activation 0-2000), 8 islands, migration
d = 0.25, 4 runs registered for 2M decisions per island.

Toy gate (required first): passed 4/4. PRED A50 297 (228-342), PREY 126
(123-133), max SD 49 < half-difference 86
([results/step2c/gate/summary.json](results/step2c/gate/summary.json)).

### Verdict: not met, step 2c closes (hard stop)

Seeds 1-3 became invalid: predators went extinct across all islands.
Under the registered rule any invalid run fails H2c-a, so the step is not
met; H2c-b and H2c-c were not evaluated (no endpoint).
Seed 0 was still running (from its run log: episode about 680, about
730k of 2M decisions per island, about 6-8 predators per island) and was stopped by the user's
decision once the verdict was fixed; it left no result file.

| run | end | decisions per island | predators per island, first → last 20 episodes | predator deaths by aging | predator mean age at death | prey deaths by aging | prey mean age at death |
| --- | --- | --- | --- | --- | --- | --- | --- |
| s1 | predators extinct, episode 412 | 455k | 12.3 → 5.3 | 42% | 369 | 20% | 128 |
| s2 | predators extinct, episode 581 | 627k | 12.4 → 4.8 | 42% | 369 | 22% | 128 |
| s3 | predators extinct, episode 505 | 582k | 12.5 → 5.1 | 33% | 391 | 18% | 118 |

Deaths summed over the whole run; shares are of all deaths including reset
culls ([results/step2c/ppg/summary.json](results/step2c/ppg/summary.json)).
The demographic stop (below 4 predators per island for 50 episodes) never
triggered; the runs ended by extinction instead.

### What this shows

Senescent deaths became a large share of predator deaths (a third or
more over the run) while predator numbers fell by more than half and the
predators then died out, in all three runs that ended. One possible
explanation is that aging load accumulated in the predator population
faster than selection removed it, lowering predator survival in a
population of roughly 40-100 animals in total; the runs do not measure
this mechanism.
The toy gate passed with the same genome but has no such feedback: its
population sizes are held fixed, whereas in PPG lower survival shrinks the
predator population, which may further weaken selection against aging
loci. In the three invalid runs, prey mean age at death was lower than
predator mean age at death; no valid endpoint exists to test the
registered onset pattern. 
Not run: the descriptive offspring-skew add-on (measure_skew.py, built
2026-12-04) needs evolved predator genomes, which do not exist after
extinction; it is parked, with Codex's review findings unfixed.
Per the registration, steps 3-4 are not built on 2c without the user.
Open threads (each a new pre-registration, only with the user): larger
predator populations, or a demographic floor that keeps predators alive.
