# Draft pre-registration: transfers and aging (step T1, toy)

Status: REGISTERED and RUN 2026-12-04 (verdict: not met, RESULTS.md step T1). DRAFT v3 (race from the start, see Design change v3); v2 was 2026-12-04, rewritten after Codex's review of v1 (v1:
clonal inheritance and zero post-fertile cost made H1/H2 near-certain;
arms differed in more than one thing). Nothing built or run. Next:
targeted Codex re-review done (fixes applied in v2.1); then move into
DESIGN.md.

## Question

Fertility ends and lifespan is capped by imposed world rules. Does a
heritable habit of helping young relatives spread more when there is a
true post-fertile stage (abrupt end of fertility, as in humans and
toothed whales) than under ordinary gradual decline or no end at all? And
does helping, once it has spread, select for slower aging after fertility
ends (Lee 2003)?

## Model (extends island_sim.py, predator-like arm only)

- Islands as in step 2e, PRED arm: 8 islands, K 13, 6 founders per reset,
  episode 1243 steps, founder migration d = 0.25, extrinsic hazard
  m = 0.0017, birth_prob 0.1, maturity 5, AgingGenome unchanged (2000
  loci, mu 1e-4), 2M steps, burn-in 1M.
- Sexual reproduction with free recombination (genes.recombine, as in
  step 2b-sex). Father: an animal of the mother's island other than
  herself, drawn with probability proportional to its age-specific
  fertility multiplier (below); none with multiplier > 0, no birth. Births only
  into vacancies of the mother's island (as in step 2e). No sexes.
- Every animal dies on reaching age L_max = 1500 (oldest age lived 1499).
- Fertility schedules (birth_prob multiplier by age a):
  - STOP: 1 up to age 600, 0 after.
  - GRADUAL: 1 up to 300, falling linearly to 0 at 900. Same expected
    lifetime fertility (summed multiplier, which sets both maternal
    attempts and paternal weight) as STOP for an animal that lives to 900.
  - NONE: 1 up to L_max.
- Transfer locus: one extra haploid locus, inherited by recombination
  like the others, symmetric mutation 1e-3 per birth. At the start 5% of
  animals (drawn per seed) carry it.
- Transfers: a carrier aged 600 or older, in every arm, gives with
  probability 0.1 per step, if it has at least one living eligible
  descendant (child or grandchild through either parent) on its own
  island. Eligible recipients: age below 600, not the giver.
  - recipient: KIN arms a uniform eligible descendant; SHUFFLED a uniform
    eligible animal of the giver's island (same opportunity rule and the
    same conditional giving probability; realized rates may still differ).
  - benefit: the recipient's extrinsic hazard is halved for 50 steps; a
    new transfer to a protected animal resets the timer to 50 (no
    stacking). Timers survive episode resets.
  - cost: the giver's extrinsic hazard rises by c = 0.002 in that step.
    The same cost in every arm; transfers never cost birth chances. A
    giver that is itself protected has extrinsic hazard m/2 + c.
  - protection timers count down by 1 at the end of each step.
- Event order per step: episode reset (if due) → ages +1 → transfers →
  deaths (L_max, senescence, extrinsic with modifiers) → births.
- Reset culls (random founder draw, not age-dependent) are treated as
  censoring in survival measures.
- Benefit duration 50 and c 0.002 are first guesses; the theory screen
  fixes them (ranges: duration 20-100, c 0.001-0.005) before any run.

## Arms (paired seeds 0-7, arch_seed 0)

| arm | fertility | recipients | transfer effect |
| --- | --- | --- | --- |
| KIN | STOP | descendants | on |
| SHUFFLED | STOP | anyone on own island (same opportunities) | on |
| KIN_G | GRADUAL | descendants | on |
| NO_STOP | NONE | descendants | on |
| OFF | STOP | none | locus carried, no effect (neutral comparison) |

## Design change v3 (2026-12-04, after the first pilot, before any registered run)

The first OFF pilot (seeds 100-101, fertility stop at 600) had no animal
reach age 600 once aging had evolved (share alive: 58% at 300, 46% at
400, 7% at 500, 0% at 600): an imposed end of fertility pulled evolved
death forward to it (Williams 1957), so there were no old animals and
the screen was not evaluable. The user chose option 1, the race from the
start: all arms start without aging (all-normal genomes, as before), and
the transfer locus and the aging genome evolve together from step 0. The
question is whether helping can establish while old animals still exist
and then hold back aging after fertility ends. Changes:

- the theory screen uses the pilot's early phase: per seed, the
  consecutive 100k-step blocks from step 0 in which period life-table
  survival through age 600 is at least 0.10 and every age 0-600 has a
  risk set; the early blocks of both pilot seeds are pooled. If either
  seed has no early phase: STOP (not evaluable). Pilot extinction after
  its early phase does not invalidate it (blocks after extinction are
  empty and never qualify);
- demography is logged per 100k-step block from step 0; per-block
  transfer-locus frequency and share reaching 600 are reported for every
  arm (descriptive: when, if at all, old age disappears);
- hypotheses, windows and arms unchanged. They are sustained-endpoint
  tests (arm differences over the last 200k steps), not tests of
  transient establishment, which is described separately from the
  per-block series. H4 tests whether late-acting hazard loci are held
  back; it does not show that animals still reach post-fertile ages if
  earlier hazards kill them (the per-block share reaching 600 shows
  that, descriptively).

## Theory screen (hard gate, before the registered runs)

Under births regulation on islands of fixed size, saving a relative also
takes a vacancy that another relative could have filled (kin competition;
Taylor 1992). Help to kin pays only through relatedness above that of the
local competitors: r_eff = (r − r_local) / (1 − r_local), with r and
r_local both estimated in a 2-seed OFF pilot (pilot data used only for
the screen, never for verdicts) with one allele-frequency-normalized
estimator (Queller-Goodnight) at the neutral control loci of the
AgingGenome: r over giver-descendant pairs as defined above (not the
outbred 0.5/0.25, since local mating and overlapping pedigrees change
them), r_local over random pairs within an island.

Per arm, B = recipient's gain in expected accepted births (survival gain
from the protection times its expected future accepted births, from the
pilot's life table); C = c × V, the giver's death risk per transfer times
its remaining relatedness-weighted value: V = r_eff·B × expected number
of its future transfers (life table) + in KIN_G and NO_STOP its expected
remaining own accepted births. If C = 0 the ratio is reported as
infinite. Selection rule: among pairs on the grid (duration 20, 50, 100;
c 0.001, 0.002, 0.005) take the one with the largest finite KIN ratio
≥ 2, ties to the smaller c.

- Pass: some parameter pair in the ranges gives r_eff·B/C ≥ 2 for KIN.
- STOP if no pair passes (predicted null, no runs).
- If the chosen pair predicts H3 and H5 with ratios differing by less than
  a factor 1.5 between arms, report that to the user before running (the
  answer would be close to known in advance).

## Theory screen result and chosen parameters (2026-12-04, before the main runs)

Screen passed (results/transfers/pilot/screen.json): r_desc 0.74,
r_local 0.66, r_eff 0.24; early phase 2 blocks per seed. The KIN ratio
does not depend on duration (STOP: 1/(c·T)); duration tie broken to the
shorter (conservative, agreed with the user): duration 20, c 0.001.
Ratios KIN 69, KIN_G 24, NO_STOP 5.8, SHUFFLED 0 (factors 2.9 and 12,
above 1.5). The futility rule is evaluated first in the analysis (all
runs finish, ~40 min, so it saves no compute); if it triggers, no 2M
verdicts are given.

## Hypotheses (frequency = carrier share among newborns over the last 200k steps)

Pairs are same-seed comparisons; a tie, extinction or invalid run counts
as a failed pair. Mean differences are over the valid pairs only (a
failed pair still counts in the 7/8 count).

- H1 spread: KIN above OFF in ≥ 7/8 pairs, mean difference ≥ 0.10.
- H2 kin: KIN above SHUFFLED in ≥ 7/8 pairs, mean difference ≥ 0.10.
- H5 abrupt vs gradual: KIN above KIN_G in ≥ 7/8 pairs, mean difference
  ≥ 0.05.
- H3 abrupt vs none: KIN above NO_STOP in ≥ 7/8 pairs, mean difference
  ≥ 0.05.
- H4 Lee (assay, transfers off): for every newborn of the last 20k
  steps (stored genomes; newborns, so not shaped by who survived), the
  post-fertility intrinsic survival = product over ages 601-1499 of the
  survival probability from hazard loci with activation age above 600
  only (so it measures aging after fertility ends; no extrinsic risk, no
  transfers; deterministic). KIN's seed mean above OFF's in ≥ 7/8 pairs.
  Loci activating at 1500 or later never act. A50 and full 601-1500 survival
  descriptive only.

H1 and H2 must both be met for H3, H4 and H5 to be interpreted. H5 and H3
are the new questions; H1 and H2 check the mechanism works at all.

## Futility check and hard stop

- At 1M steps (newborns 800k-1M): if KIN is not above OFF in ≥ 6/8 pairs,
  stop and report "futility at halfway" (not a verdict on the 2M
  hypotheses).
- One run of the registered design, no retuning after results. Failure of
  H1 or H2 closes step T1. Later rung (only with the user): the end of
  fertility as an evolving gene.

## Cost

Pilot: 2 OFF runs, ~20 min. Main: 40 runs on 16 cores via systemd-run,
about 1 hour (pedigree tracking makes it slower than step 2e).
