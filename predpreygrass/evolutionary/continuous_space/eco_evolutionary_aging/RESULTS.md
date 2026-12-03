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
