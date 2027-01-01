# Darwin/Baldwin Search — Cross-Module Trial Log

Cross-module trial log for the search described in **[README.md](README.md)** — see
that file for the goal, the three success criteria, and the module catalog. This file
tracks the sequence of attempts against that goal: what was tried, why each pivot
happened, and the current state of the search. Each module below (`eco_evolutionary_*`)
also has its own detailed RESULTS.md with full data. Read top to bottom.

## Where things stand (documentation update 2026-11-13)

**Trial 15: learning steers body evolution, reproduced within one trajectory.**
The predator-learning contrast on predator-speed genes is +0.18 at CT-05 iteration
1,500 (95% CI +0.14 to +0.22) and +0.19 at iteration 2,500 (95% CI +0.09 to +0.28),
exact p = 0.005 at each branch, three seeds per arm. Both branch points come from
one training run, so this is not independent replication across training histories.
Learning is shared PPO per species, not private lifetime learning. The mechanism is
partly tested; the decline when only predators were frozen remains unexplained.
No body arms race is shown. See
[continuous_traits/RESULTS.md §§5–8](continuous_space/eco_evolutionary_continuous_traits/RESULTS.md).

**Visual-field follow-up: divergence without demonstrated body coevolution.**
Species' eyes diverged, but freezing late-adapted prey preserved coexistence in
200/200 checks at each of two branches. This weakens the interpretation of earlier
frozen-prey collapse as evidence that prey must keep evolving; the mirror
follow-up was stopped and has no verdict. See
[continuous_fov/RESULTS.md §§5–7](continuous_space/eco_evolutionary_continuous_fov/RESULTS.md).

**Evolutionary deer hunting: no final comparative verdict recorded.**
Two pilot designs failed; a third, with deer learning alongside hunters, passed.
The latest entry records interrupted/restarted main runs on 2026-11-12.
The innate-bias versus learned-strategy reading remains exploratory. See
[deer_stag_hunt/RESULTS.md §§1.5, 2.5, 3.6–3.7](continuous_space/eco_evolutionary_deer_stag_hunt/RESULTS.md).

The dated historical account below is retained. Current results do not establish
open-ended evolution or continuing novelty; the root [README](../../README.md#main-findings)
also separates the fixed-body learning arms race and cooperative-hunting evidence
from these evolutionary claims.

### As of 2026-10-03

One thing is established with real statistical power: **nature and nurture combined
beats either alone.** Trial 11 (`eco_evolutionary_erl_baldwin`) found ERL agents (genome
+ individual lifetime learning) significantly outsurvive evolution-alone, learning-alone,
and no-adaptation controls (p<0.00001, n=100/condition) — the strongest result in this
project's history, and the one still standing.

Everything built on top of or alongside that result has come back null or unresolved:

- **Single-continuous-scalar traits** (`metabolic_rate`, `offspring_investment_fraction`,
  `cooperation_rate` — Trials 2/3/5/6): real fitness landscapes exist, but no
  selection-driven drift beyond neutral noise in properly-replicated tests. Trial 6's
  population-scaling pilot initially showed a directional, n=3-ceiling signal for prey
  investment; a follow-up extension to n=6 (2026-10-03) found it didn't hold — retracted,
  settled null, closing out this whole trait family with no exceptions.
- **Combinatorial genome** (`loci`, Trial 7): also null, reversed on the headline metric.
- **Dual-inheritance / cultural learning** (Trials 8-9): flat so far, both the
  static-coordination and seasonal-target versions.
- **Positive control** (Trial 10): confirms the pipeline *can* detect a real signal given
  an extreme (16x) gradient — population size, not mutation rate, is the likelier reason
  subtler traits above show nothing.
- **Cooperation, kin selection, and alarm-call communication** (built on top of Trial
  11's ERL architecture — see
  `predpreygrass/evolutionary/discrete_space/eco_evolutionary_erl_baldwin/RESULTS.md` §10-16): all
  three closed as dead ends, each for a specific, understood reason, not an ambiguous
  null.
- **Genetic-assimilation timing**
  (`predpreygrass/evolutionary/discrete_space/eco_evolutionary_erl_baldwin/RESULTS.md` §15): the
  paper's specific crossover signature wasn't found; genuinely open whether that's a
  real absence or a metric problem.

- **Trial 14 closed (2026-10-02): the new work replicates "nature + nurture beats nature
  alone" robustly** (ERL vs. E with prey-regulated carnivores: 1/20 vs. 10/20 prey
  extinct, p=0.003). Against nurture alone the advantage is conditional (prey survival in
  a harsh world, ecosystem stability in an easier one). Details below.
- **Toward predator–prey coevolution** (Trial 14, 2026-09-30,
  `eco_evolutionary_erl_coevolution`): Trial 11's ERL advantage extends to a world where
  carnivores are regulated by prey (robust coexistence on 150×150). There, ERL's observed
  edge over learning-alone is lower carnivore loss, not prey survival. The one strategy
  found to beat the hand-coded carnivore rule (persistent search) appears to sit behind a
  fitness plateau, and paper-style lifetime learning did not bridge it in exploratory
  smokes. No arms race yet.

Read the trial-by-trial log below for how each conclusion was reached.

---

## Trial 1 — `eco_evolutionary_cadence` — rejected

**Trait:** movement-frequency ("speed") genome — an agent only gets a real move on roughly
1-in-6 steps depending on its evolved cadence value.

**Result:** structurally prevents predators from sustaining a population regardless of policy
quality — confirmed directly, predators went extinct in 30/30 sampled seeds under a trained
policy. The speed-as-movement-frequency mechanic itself was the problem, not tunable away.

**Verdict:** abandoned. Moved to `eco_evolutionary_metabolic_rate`, which already had partial
documented evidence of a working loop, as the more promising base.

---

## Trial 2 — `eco_evolutionary_investment` (R1-R3) — early signal, paused on an unrelated bug

**Trait:** `offspring_investment_fraction` — the share of a parent's energy transferred to each
offspring at birth.

**Result (R1, 59 iterations):** clean Baldwinian (RL) learning, and directional genome drift in
both species (predator −0.0055, prey −0.0061) self-reported as "confirmed" — but **never checked
against a neutral-drift control**. R2 and R3 (checkpoint-resume runs) revealed a severe,
unrelated engineering problem: the trained policy collapses catastrophically when resumed under
new random seeds, because training never encountered cold-start population states.

**Verdict:** paused, not concluded. The genome-drift claim is unverified by the standards later
established in Trial 3 (see below) — it's exactly the kind of premature "confirmed" read that
turned out to be noise for `metabolic_rate`. Mitigations were drafted (randomized initial
population, entropy warmup on resume) but never carried through to a full run. See
`eco_evolutionary_investment/RESULTS.md`.

---

## Trial 3 — `eco_evolutionary_metabolic_rate` (Iterations 0-6) — methodology built here, null result

**Trait:** `metabolic_rate` — sub-linear energy gain (`food^alpha`) vs. linear energy cost,
creating a policy-dependent interior optimum.

This is where the actual rigorous methodology got built, iteration by iteration:
- **Iterations 0-1:** baseline crashes constantly; a population-ratio reproduction cap fixes
  sustainability but isn't biologically motivated (no individual can sense a population ratio)
  and dilutes the selection signal — rejected despite better raw numbers.
- **Iteration 2-3:** individual-level satiation throttle (cooldown + per-catch energy cap, a
  Holling-type handling-time mechanism) — biologically grounded, sustainability much improved,
  and produces a real-looking predator genome cycle, replicated (with noisy magnitude) across two
  seeds.
- **Iteration 4:** neutral-drift control introduced — same config, genome inheritance severed
  from reproductive success — to test whether that drift exceeds what pure mutation +
  finite-population sampling produces on its own. Single-run result: ambiguous for predator,
  encouraging for prey.
- **Iteration 5:** the "encouraging" single-run prey read doesn't survive a proper 3-seed-each
  real-vs-control replication (Mann-Whitney U) — **null for both species**, direction doesn't
  even consistently favor real over control.
- **Iteration 6:** sharpened the fitness gradient (`metabolic_rate_alpha` 0.7 → 0.4) to test
  whether the signal was real-but-weak. Still null. Pulled the individual-level
  `mr_repro_spearman` metric (a more direct test than population-mean drift) — also flat and
  indistinguishable between real and control.

**Verdict:** null for criterion 3 (selection-driven drift), specifically for this trait's
implementation. Criteria 1 and 2 (sustainability, coexistence) are solved and unaffected. Not
proof no trait could show the loop here — but two independent lines of evidence (population-mean
drift, individual-level correlation) across two fitness-gradient steepnesses both came back flat,
which points at the trait's fitness leverage being too indirect rather than a tuning problem.
Full detail, data, and statistics in `eco_evolutionary_metabolic_rate/RESULTS.md`.

---

## Trial 4 — `eco_evolutionary_investment`, resumed (R4+) — in progress

**Why here:** `offspring_investment_fraction`'s R1 showed a *bigger* raw drift signal in far
fewer iterations (59) than `metabolic_rate` ever did, and — unlike `metabolic_rate` — it was
never actually tested rigorously; it was abandoned for an unrelated bug, not disproven. It also
plausibly has more direct fitness leverage (investment directly affects offspring survival odds
in one step, vs. `metabolic_rate`'s multi-step indirect energy-accounting chain).

**Numbering:** this trial continues `eco_evolutionary_investment`'s own R-numbering (R1-R3 are
the original 2026-06-27 runs; R4 onward is the resumed work), one R-number per distinct
trial/run/config — same flat convention as `metabolic_rate`'s "Iteration N". See
`eco_evolutionary_investment/RESULTS.md` for the live, detailed version of everything below.

**Plan and progress:**
1. Port the satiation-throttle sustainability fix from `metabolic_rate`. **Done** — validated by
   R4 (100-iter pilot, inconclusive) and R5 (400-iter pilot, confirmed: predator:prey ratio
   oscillates in a healthy band rather than climbing toward collapse).
2. **Test the reverse leg early and cheap:** freeze the genome at several fixed values
   (`genome_enabled: False`, varying `founder_genome` mean), no new instrumentation needed, and
   check whether fitness outcomes vary across values at all. This is the check `metabolic_rate`
   skipped from Iteration 0 onward (its own original next-steps list named it "Priority 1" and it
   was never done, only ever approximated by the `mr_repro_spearman` proxy — which turned out to
   carry no signal anyway). If outcomes are flat here too, stop before spending the compute on a
   full replication. **R6, in progress** (5 fixed values × 100 iterations).
3. If R6 shows a real gradient (→ R7, planned): port the neutral-drift control setup, run the
   same 3-seed real-vs-control replication that just ran for `metabolic_rate`.
4. If that looks promising (→ R8, planned): the expensive step — train under different frozen
   genome regimes and
   compare *learned behavior*, not just outcomes, for the strongest version of the reverse-leg
   claim.

**Status:** R4-R7 complete. R4/R5: throttle validated. R6: fitness outcomes are not flat across
fixed `offspring_investment_fraction` values — a real landscape exists. **R7 (the actual
selection test): null** — real vs. neutral-control drift magnitude statistically
indistinguishable for both species (Mann-Whitney U ≈ chance midpoint, p=0.5-0.65), same pattern
as `metabolic_rate`. R8 (contingent on a real R7 signal) does not apply. See
`eco_evolutionary_investment/RESULTS.md` for full data.

## Where this leaves the search

Two independent traits (`metabolic_rate`, `offspring_investment_fraction`), two independent
properly-powered multi-seed replications (Mann-Whitney U, real vs. neutral-drift control), both
null on criterion 3 (selection-driven genome drift beyond neutral noise). Criteria 1
(sustainability) and 2 (coexistence) are solved for both traits and unaffected by this — the
loop's forward-and-back mechanics work, the population dynamics are stable and realistic, but
neither trait shows detectable selection acting on it.

Notably, `offspring_investment_fraction` was the more promising candidate going in — a bigger
raw drift signal in far fewer iterations than `metabolic_rate` (R1, pre-rigor), a more direct
fitness mechanism (one-step energy transfer vs. `metabolic_rate`'s multi-step accounting chain),
and R6 confirmed real fitness leverage exists. It still came back null on the actual selection
test. That two differently-mechanised traits both show a real-fitness-landscape-but-no-detectable-
selection pattern is more informative than either result alone — it points at something more
structural than "wrong trait," which is exactly what the Hinton & Nowlan theoretical note above
anticipated: a single continuous scalar trait with a smooth fitness landscape may not be the
right shape of problem for the Baldwin effect to produce a detectable signal, almost regardless
of which scalar is chosen — and PPO's population-level policy optimization is a looser fit to
the classical individual-lifetime-learning mechanism than assumed going in.

**Next step is a design decision, not another replication of the same shape:** either (a) scale
population size to shrink the neutral-drift noise floor (previously deprioritized for
`metabolic_rate`, now worth reconsidering given two traits agree), or (b) attempt the
combinatorial/multi-gene trait design sketched in the theoretical note — a bigger pivot, but one
now supported by two converging null results rather than one. Not scoped or started; needs its
own discussion before committing more compute.

---

## Trial 5 — `eco_evolutionary_cooperation` — paused after Pilot 1 (likely null)

**Trait:** `cooperation_rate` — fraction of *this step's* catch/graze energy donated to
same-species neighbors within `cooperation_range` (meal-sharing, not a tax on standing
energy). Founder mean is 0.0 (identical to no-genome baseline), so any positive drift is a
direct selection signal.

**Why here:** unlike `metabolic_rate` and `offspring_investment_fraction` (both single
scalars with a smooth interior optimum reachable by ordinary selection alone — see the
Hinton & Nowlan note below), `cooperation_rate`'s payoff structure depends on an emergent,
policy-dependent quantity: local relatedness, set by RL-learned dispersal behavior
(offspring spawn adjacent to parent → population viscosity → kin-biased donation without
explicit kin recognition). This is also a direct empirical test of the literature link
between the Baldwin effect and cooperation (Suzuki & Arita; Taylor 1992's kin-competition
cancellation result), which motivated this module in the first place. It's a cleaner,
single-mechanism instrument for the same question an earlier, richer environment
(`stag_hunt_forward_view_nature_nurture`) left unresolved — that module got a solid
*behavioral* (nurture-side) cooperation result, but its heritable `coop_trait` (nature side)
was wired in and never actually evaluated (the nature-weight ablation script was written but
never run).

**Design note (documented in `eco_evolutionary_cooperation/README.md`):** `cooperation_rate`
is currently invisible to the policy's observation space (own or neighbors') — donation is
a mechanical multiplier, not a learned action. This means the current design tests only
**unconditional, viscosity-based kin selection**, not a plasticity/reputation-based
conditional-cooperation mechanism. A follow-up making a neighbor's trait observable would
open a second pathway — trait-based assortment / the **green-beard effect** (Dawkins;
Riolo, Cohen & Axelrod 2001) — but that's scoped as a separate variant, not a change to this
run, to keep this one a clean single-mechanism test.

**Status:** Pilot 1 complete — a real run and a `genome_neutral_drift_control` run (250
iterations each, single seed, GPU config), the latter added 2026-07-17 using the same
neutral-control mechanism ported from `investment`. **Preliminary result: likely null.**
The control drifted as much as or more than the real run in both species (predator: real
↓ to 0.010 vs. control ↑ to 0.023; prey: real ↑ to 0.023 vs. control ↑ to 0.035, an even
bigger move) — the same red-flag pattern that turned out to be noise for `metabolic_rate`
and `investment` before proper replication. Not yet confirmed: this is a single-seed
pilot, not the 3-seed Mann-Whitney replication those traits were held to, and the
`local_relatedness_proxy`/`coop_repro_spearman` metrics needed to distinguish "no
selection pressure" from "Taylor's-cancellation-cancelled selection pressure" are not yet
implemented. See `eco_evolutionary_cooperation/RESULTS.md` for full detail.

**Decision (2026-07-18): paused, not replicated further.** With `metabolic_rate` and
`investment` both already confirmed null via proper 3-seed replication, a full
replication of `cooperation`'s pilot would most likely just be a third data point
confirming a pattern already reasonably well established, not new information — see
"Where this leaves the search" below. Compute is better spent on the structural
decision that pattern points to (Trial 6) than on replicating a third single-scalar
trait. The missing-metrics instrumentation work is still worth doing at some point
(cheap, and needed for interpretability if this module is revisited), but is not
currently prioritized.

---

## Where this leaves the search, updated after Trial 5

Three single-continuous-scalar traits (`metabolic_rate`, `offspring_investment_fraction`,
now `cooperation_rate`) have each shown sustainability/coexistence solved but no
detectable selection-driven drift — two confirmed by proper replication, the third
(`cooperation_rate`) only at pilot/preliminary strength but pointing the same way. Three
different fitness mechanisms (energy-accounting asymmetry, one-step offspring transfer,
emergent-relatedness-mediated donation) converging on the same pattern is a stronger
signal than any one result alone that the shared property — *smooth, continuous, single-
scalar fitness landscape* — is the structural issue, not the specific trait chosen. See
the Hinton & Nowlan note below.

**Decision: pursue (a) before (b).** Two directions were on the table — (a) scale
population size to shrink the neutral-drift noise floor, or (b) the combinatorial/
multi-gene trait design the Hinton & Nowlan paper actually demonstrates. Going with (a)
first: it's a config-level change to an already-validated trait/pipeline, not a new
mechanism design, so it's cheap to falsify or confirm before committing to (b)'s much
larger scoping effort. If (a) still comes back null at larger scale, that rules out
"just noise" more convincingly and makes the case for (b) much stronger.

## Trial 6 — population scaling on `offspring_investment_fraction` — complete, null

**Why `investment`, not `metabolic_rate` or `cooperation`:** R6 already confirmed a real
fitness landscape exists for `offspring_investment_fraction` (fitness outcomes are not
flat across fixed values) — of the three traits tried, it's the one where "a real signal
exists but selection can't detect it at this population scale" is the most plausible
reading of the null R7 result, rather than "there is no signal to detect." Re-testing at
larger population scale validates directly against a trait already known to have real
fitness leverage.

**Plan:** increase population size (~2x grid/agent scale — an initial 4x attempt was
abandoned as too expensive, ~2.75 days/seed and GPU memory at the edge) and re-run the
same 3-seed real-vs-neutral-control replication methodology used for R7. Executed as R9
in `eco_evolutionary_investment` — see that module's RESULTS.md for full config, timing,
and per-seed data.

**Result:** species-asymmetric. **Predator: still null**, direction if anything reversed
from R7 (real final |dev| 0.0187 vs. control 0.0290, p=0.900). **Prey: directionally
positive, at the maximum separation a 3-vs-3 Mann-Whitney U can show** — all three real
seeds' final deviation from founder exceed all three control seeds' (U=9, p=0.050,
mean real=0.0233 vs. control=0.0084) — a materially different outcome than R7's flat
unscaled prey result (real=0.0397 vs. control=0.0351, p=0.500). p=0.050 at n=3 is exactly
the statistical floor of this design, not a result that clears conventional significance
with room to spare.

**R9 verdict (superseded below):** first data point in the whole search pointing toward "a
real selection signal exists but was below the unscaled noise floor" — but only for one
species, at the edge of what n=3 can demonstrate. Genuinely inconclusive at the time;
the honest next step was more prey-focused seeds (45/46/47) to see if the separation held
past n=3.

**R10 (2026-10-03): the n=3 separation did not hold — retracted, settled null.** Three
more real + 3 more control seeds (45/46/47), pooled with R9's original three for n=6 per
arm: prey's p-value moved from R9's n=3-floor value of 0.050 *up* to 0.120 — the opposite
of what a real, merely-underpowered effect would do as n grows. Predator stays null
(p=0.910, unchanged in substance from R9's 0.900). An independent cross-check (Hunt 2006
model-fit on the full 1000-generation trajectory, both methods now agreeing) finds every
one of the 24 seed/species trajectories (12 real + 12 control, both trials) best-fit as a
pure unbiased random walk — no directional selection detected anywhere. Full data,
per-seed table, and timing in `eco_evolutionary_investment/RESULTS.md` R9 and R10.

**Status:** Trial 6 complete and closed (2026-10-03). `offspring_investment_fraction` is a
confirmed null, joining `metabolic_rate`, `cooperation_rate`, `metabolic_code`,
`cultural_plasticity` (×2), and `nuptial_gift`. No further replication planned.

---

## Trial 7 — `eco_evolutionary_metabolic_code` — complete, null (reversed on headline metric)

**Trait:** `loci` — a length-10 combinatorial genome, each locus CORRECT/WRONG/
PLASTIC relative to an implicit fixed target (Hinton & Nowlan, 1987
needle-in-haystack design), rather than another smooth continuous scalar. An
agent can only achieve a full match if it carries zero WRONG loci (permanently
unfixable within a lifetime); PLASTIC loci are searched fresh every step
within that agent's own lifetime via a joint guess across all of them at once.
A solved genome multiplies energy gain from that step onward.

**Why this trait, why now:** Trial 6 was the last data point on the
single-continuous-scalar line of attack — inconclusive rather than a clean
confirmation (see above), and not worth pursuing further before trying the
structurally different design this file's theoretical note (below) already
pointed at. Per that note, the Baldwin effect specifically needs a landscape
"hard to search without an adaptive process to restructure the space" — a
smooth 1-D scalar, which is what all three traits tried so far (`metabolic_rate`,
`offspring_investment_fraction`, `cooperation_rate`) are, doesn't qualify.
This trait is shaped like the one the source paper actually demonstrates the
effect with.

**What's new here relative to every prior module:** a genuine **per-individual
lifetime search**, decoupled from the shared PPO policy. PPO continues to
learn movement/hunting/foraging behavior exactly as before; a separate, cheap,
per-agent stochastic process (one joint guess per step over that agent's
unresolved loci) resolves this trait within that same individual's lifetime.
This directly addresses structural gap #2 in the theoretical note below (PPO
being population-level optimization, not individual-lifetime search) — for
this one trait, not as a change to how PPO itself works elsewhere.

**Implementation:** its own directory (`eco_evolutionary_metabolic_code/`),
smoke-tested and covered by a 32-test unit suite (genome sampling/mutation,
the per-step solving mechanism, fixed-genome-independent offspring investment,
neutral-drift-control template selection, live/episode metrics builders)
before any real run. No separate throwaway pilot was run — a real seed
(42, real+control) was launched directly and monitored through its early
iterations instead, on the reasoning that a dedicated pilot brings nothing a
real run's early iterations don't also show, while staying usable data if
healthy rather than being discarded.

**Result: 3-seed real-vs-control replication (42/43/44), same Mann-Whitney
methodology as `investment`'s R7 — null, and reversed on the headline metric,
in both species.**

| species | metric | real (n=3) | control (n=3) | p |
|---|---|---|---|---|
| predator | mean_wrong_loci | 3.12 | 2.92 | p(real<control)=0.900 |
| predator | fraction_solved | 0.0080 | 0.0070 | p(real>control)=0.350 |
| prey | mean_wrong_loci | 3.92 | 3.27 | p(real<control)=0.800 |
| prey | fraction_solved | 0.0087 | 0.0059 | p(real>control)=0.500 |

Both species show real *higher* than control on the headline metric
(mean WRONG-loci count) — the opposite of the hypothesized direction, since
selection should push this down, not up. The secondary metric
(fraction_solved) trends the predicted direction in both species but far too
weakly to matter at n=3. One data-quality caveat: seed 44's prey values are a
clear outlier in both groups simultaneously (real and control both ~4-5.6 vs.
~2.7-4.0 for every other seed/species), and that same seed also showed
meaningfully more predator-reproduction capacity-blocking than seeds 42/43 —
both point at seed 44 having produced atypical population dynamics that add
noise to the n=3 aggregate, not at a mechanism bug. Full data, per-seed table,
and timing in `eco_evolutionary_metabolic_code/RESULTS.md`.

**Verdict:** the fourth trait design in this project to fail this test, and
the cleanest null yet in one sense — unlike Trial 6's species-split result,
both predator and prey agree here. Purpose-built to fix both gaps the
theoretical note below identifies (a true needle-in-a-haystack landscape, and
a genuine per-individual lifetime search independent of PPO), and it still
didn't produce a detectable selection signal beyond neutral drift at this
scale. Not proof the combinatorial-genome category can't work — the founder/
mutation/bonus parameters were calculated starting guesses never tuned
against real data, and the seed-44 outlier suggests more noise than ideal in
this particular pass — but it's a real, disappointing data point, not
grounds to declare victory prematurely.

**Status:** replication complete (2026-07-26). Decision on next step (more
seeds, parameter retuning, or stepping back to reconsider the search
direction) not yet made.

---

## Trial 8 — `eco_evolutionary_cultural_plasticity` — stopped early, likely null

**Mechanism, not just another trait.** Trials 1-7 all share one structural
property regardless of trait shape: a single heritable channel feeding a
shared per-species PPO policy. This trial adds a **second, independent
inheritance channel** instead — gene-culture coevolution / dual inheritance
(Boyd & Richerson, 1985; Cavalli-Sforza & Feldman, 1981), not a variant of
the same single-channel design tried seven times so far.

**The two channels:** `dialect` (categorical, one of 4 arbitrary same-species
coordination codes) is a *live, mutable* per-agent state — seeded from a
heritable founder value at birth, but free to change many times within one
agent's own lifetime via social learning from neighbors within
`culture_range`. `plasticity` (continuous, `[0,1]`, standard Gaussian-mutation
genome trait) is the actual gene under test: it sets how readily an agent's
live dialect updates toward the local same-species majority. The gene does
not encode behavior directly — it encodes capacity to adopt culture, which is
the literal Baldwin/dual-inheritance mechanism.

**Why this targets the diagnosis in the theoretical note below more directly
than Trial 7 did.** A catch/graze event grants an energy bonus when an
agent's live dialect matches its local majority at that moment — a
coordination game, not a gradient. Unlike Trial 7's combinatorial
needle-in-a-haystack (still null, both species, reversed on the headline
metric), which fixes gap #1 (a rugged landscape) but only partially addresses
gap #2 (genuine individual-lifetime search), this design's social-learning
update is frequency-dependent and history-dependent by construction, and the
gene being tested (`plasticity`) has direct, continuously-measurable leverage
over how fast that individual-level process runs — a tighter version of gap
#2 than Trial 7's per-step joint-guess mechanism, which the genome could not
influence at all (only zero-vs-nonzero WRONG-loci viability gated it).

**Reverse leg, addressed directly instead of left unconfirmed.** Every prior
module kept the genome invisible to the policy's observation space. This
module deliberately breaks that convention (`include_culture_in_obs`): the
policy observes its own live dialect and local-majority-match status, so PPO
can learn to condition movement/hunting on cultural state — a plausible route
to the "genome/culture shift feeds back into learned behavior" leg no prior
trial confirmed.

**What's ported unchanged:** satiation-throttle sustainability mechanism,
reproduction/energy dynamics, and the `genome_neutral_drift_control` /
Mann-Whitney multi-seed replication methodology — all directly from
`eco_evolutionary_metabolic_code`. `plasticity` uses the |deviation from
founder| test (à la `metabolic_rate`/`investment`), not Trial 7's directional
one, since plasticity has no a-priori predicted drift direction.

**Status:** implemented, 27 unit tests passing, 300-step random-policy smoke
run clean. A 300-iteration single-seed pilot (seed=1) confirmed
sustainability/coexistence under real PPO training and a genuinely active
cultural-learning mechanism (`dialect_match_rate` up to 0.82, far above the
0.25 chance baseline). The full replication was launched but **stopped
early, after all 3 real seeds finished and before any neutral-control
seed**: `plasticity_mean` stayed within roughly one founder-std of its 0.1
starting value in all 3 real seeds with no consistent direction, and
individual-level plasticity-vs-reproduction correlation was essentially
zero in every seed, both species — the same flat, no-fitness-correlation
pattern as Trials 1-7, despite this trial's dual-inheritance,
frequency-dependent design being specifically intended to route around
that failure mode. No control-seed data was collected, so this isn't a
Mann-Whitney-confirmed null, but the descriptive real-seed signal was
judged too weak to justify the remaining ~21h of control-seed compute.
See `eco_evolutionary_cultural_plasticity/RESULTS.md` (§3-4) for the full
real-seed numbers, the stop rationale, and candidate next steps.

---

## Trial 9 — `eco_evolutionary_cultural_plasticity_seasonal` — closed, null (archived)

**Correction (2027-01-01):** the account of Rogers' paradox in this entry is wrong, checked against the paper. In Rogers
(1988) copying spreads from rare, more so the slower the environment changes, until copiers do no better than individual
learners; the population then does no better than one of
individual learners only, but the trait is not flat. Trials 8 and 9 had no individual learning, so they do
not test it. Why the trait stayed flat is open.

**Targets the actual diagnosis behind Trial 8's null result, not just the trait shape again.**
Trial 8's postmortem pointed to Rogers' Paradox (Rogers, 1988): a gene for social-vs-individual
learning has no fitness advantage in a *static* environment, because Trial 8's coordination bonus
rewards matching the *local majority* dialect — a self-referential game with no external
"correct answer" that ever changes. A separate exploration this session
(`base_environment_seasonal`, a 6-regime resource-abundance sweep on the plain, non-evolutionary
base env) confirmed a simple on/off timer keyed on the env's own per-episode step counter works
cleanly, but scaling *how much* food exists doesn't test the right thing for Rogers' Paradox
either — what's needed is a change to *which behavior is correct*.

**The change, on top of Trial 8's dual-inheritance design (unchanged):** a new
`_current_target_dialect()` (same square-wave-on-`current_step` pattern as
`base_environment_seasonal`'s `_current_season_multiplier`, cycling through all `n_dialects`
every `dialect_season_length_steps` instead of high/low) replaces `_local_majority_dialect` as
what `_dialect_match_bonus` checks against. `_apply_cultural_learning` (how dialects spread via
copying) is untouched. After each flip, the population is briefly stuck matching the old target;
only fast adopters (high `plasticity`) recover the bonus quickly — a concrete, repeated
opportunity for `plasticity` to pay off that Trial 8's static coordination game never had.

**Status:** implemented, 29 unit tests passing (27 ported from Trial 8, 2 new for
`_current_target_dialect()`'s phase-cycling, and Trial 8's 2 coordination-bonus tests rewritten
as the regression guard for this module's one behavioral change). Smoke run, an extra short run,
a single-seed pilot, and the first real replication seed (42) have all completed
(2026-08-08, full 1000/1000 iterations). `plasticity_mean` and `plasticity_repro_spearman`
bounced with no consistent direction the whole run, the same flat shape as Trial 8 — not yet
a formal real-vs-control comparison (seeds 43/44 and the neutral-control replication not
started), but discouraging on this one seed. (Earlier progress notes here cited "833/1000
iterations" — that number came from a CSV-parsing bug on the reporting side, not an actual
pause; corrected.) See `eco_evolutionary_cultural_plasticity_seasonal/RESULTS.md` for full run
inventory.

**Verdict:** closed as null after the completed seed; seeds 43/44 and the neutral-control
replication were not run. The flat result matches Trial 8's; Rogers' paradox does not
explain them (correction above). The module now lives in
[PredPreyGrass-archive](https://github.com/doesburg11/PredPreyGrass-archive/tree/main/eco_evolutionary_cultural_plasticity_seasonal).

---

## Trial 10 — `eco_evolutionary_metabolic_rate_positive_control` — pipeline sanity check, weak-but-real signal, mutation ruled out as bottleneck

**Not a new trait — a diagnostic.** After Trials 1-9, the project had never confirmed the
training pipeline (genome inheritance + mutation + differential reproduction + population-level
metric aggregation) could detect selection *at all*, independent of any trait's design. This
module clones Trial 3 (`eco_evolutionary_metabolic_rate`) and pushes `metabolic_rate_alpha`
from the parent's subtle sub-linear 0.4-0.7 range to a deliberately extreme super-linear 3.0 —
a 16x efficiency gap between the trait's bounds, an overwhelming advantage with no interior
optimum and no dependence on policy quality (unlike the parent module's design).

**Pilot 1** (mutation std=0.04, same as everything else): weak partial signal, not a clean
pass. `metabolic_rate_mean` climbed from 1.0 to only ~1.05-1.06 then plateaued (bound is 2.0).
`predator_mr_repro_spearman` (individual-level: does higher trait value actually predict
reproduction?) stayed consistently positive through the run's second half (last-quarter mean
+0.046) — real, but small. `prey_mr_repro_spearman` showed no direction. Rules out "the
pipeline can't detect selection at all" but also rules out "effect size alone was the
bottleneck," since a 16x gradient should dominate fast and cleanly if effect size were the only
constraint.

**Pilot 2** (mutation std lowered 0.04→0.01, alpha unchanged): isolated the mutation-rate
hypothesis directly. No improvement over Pilot 1 — predator's correlation was weaker (+0.021 vs.
+0.046), population mean did not climb further (1.041 vs. 1.054), std did not narrow. Mutation
rate is not the dominant bottleneck, at least across this range.

**Verdict:** population size, not mutation rate, is the better-supported explanation for why
Trials 1-9's much subtler trait effects never showed up — consistent with Trial 6's own earlier
finding (above) that scaling population produced the strongest directional signal seen anywhere
in this project, for a different trait. A population-size isolation pilot is the logical next
step for this module, not yet run. Also surfaced and partially fixed a real infrastructure bug
along the way: Ray Tune's CSV logger silently drops any metric key not present in the first
reported iteration's result, which had hidden `mr_repro_spearman` from `progress.csv` in this
module (recovered via the TensorBoard event file) and, checked retroactively, in Trial 3's
original real-seed runs too (though Trial 3's documented "flat" conclusion held up against the
recovered data — nothing to revise there). Full detail in
`eco_evolutionary_metabolic_rate_positive_control/RESULTS.md`.

---

## Trial 11 — `eco_evolutionary_erl_baldwin` — different architecture, not a new trait or a retune

**The one thing Trials 1-10 structurally cannot test.** Every trial so far uses a single PPO
policy shared across each species, with genome as a side-channel scalar that never touches the
policy itself. This module replaces that architecture entirely for a parallel experiment: each
agent gets its own genome-initialized network and its own lifetime of local reinforcement
learning, following **Ackley & Littman (1991), "Interactions Between Learning and Evolution,"**
*Artificial Life II* — the paper that coined "Evolutionary Reinforcement Learning" (ERL) and
computationally demonstrated the Baldwin Effect in almost exactly this architecture (predator-
prey-food agents, GA-evolved genome, individually-learning behavior). No RLlib, no PPO, no GPU —
plain Python/NumPy, ~240 steps/sec single-threaded, since each agent's network is a single
layer.

**Critical design property, explicitly tested:** reproduction copies an agent's *genome*
record, never its live, post-learning network weights — Darwinian, not Lamarckian, by
construction, not convention. Unit-tested directly
(`test_offspring_genome_does_not_inherit_parents_learned_weights`).

Detects genetic assimilation via **functional-constraint analysis** (tracking how much each
genome site's value survives mutation across generations) rather than the population-
mean-drift / individual-correlation approach used in every other trial — a method that doesn't
compete with the population-size noise floor Trial 10 diagnosed, since it measures whether
mutations at a site are purged by selection at all, at any population size.

**Status: the comparative-study claim is confirmed, with real statistical power.** The world
was rebuilt to match the paper's actual World AL mechanics (100×100 grid, carnivores as a
separate non-adaptive hard-coded species, trees/walls/corpses/health — not the simpler
predator-prey-grass ecology this project uses elsewhere), retuned once to fix a boom-bust
collapse, then run as a full 5-condition × 100-seed × 1,000,000-step comparative study,
matching the paper's own scale. Result: **ERL (nature + nurture combined) significantly beats
evolution alone, learning alone, neither, and pure luck — p<0.00001 against all four** — the
strongest, most statistically legitimate result in this project's entire trial history (1-11).
The internal structure substantially reproduces the paper's own findings too (learning-alone
significantly beats evolution-alone; no-adaptation is statistically indistinguishable from
luck). One honest discrepancy remains (evolution-alone beats luck here; the paper found the
reverse), and overall survival difficulty isn't calibrated to their reported rate (83% of ERL
runs reach the step ceiling here vs. their ~7%) — the *ranking* matches, the *absolute
difficulty* doesn't. This is a new, parallel avenue, not a replacement for the PPO-based trial
family — it tests a different architectural hypothesis than Trial 10 (which pointed at
population size for the *existing* shared-policy architecture): whether genome can causally
shape behavior at all via individually-owned, genome-initialized networks. It can, and
combining it with learning measurably outperforms either alone. Full detail and significance
tables in `eco_evolutionary_erl_baldwin/RESULTS.md` §9. The paper's deeper single-population
longitudinal genetic-assimilation study was run later (one seed, 3M steps, analyzed
2026-08-26): the paper's crossover signature was not found (§15 there).

---

## Trial 12 — `eco_evolutionary_erl_baldwin` §17 — proximate vs. ultimate reward

Numbering stub. This entry stands for erl_baldwin's §17 analysis: evolution's innate
reward (`eval_weights`) diverges from the fitness it is selected for (Singh, Lewis, Barto &
Sorg 2010 pattern, confirmed at n=30). This log reports it under Trial 11 above and in
`eco_evolutionary_erl_baldwin/RESULTS.md` §17. Renumbered 2026-10-02 so that Trials 13 and
later match the rest of the project. Until then, this log called erl_flagship "Trial 12"
and erl_coevolution "Trial 13".

**Trials 8 to 11 of this log are Trials 9 to 12 on the website** (corrected 2026-12-17), and
the website's Trial 12 covers both Trial 11 and Trial 12 of this log.
The [trial log on the website](https://humanbehaviorpatterns.org/learning-selection-interaction/darwin-baldwin-trial-log)
counts the nuptial-gift module as its Trial 8; this log has no entry for it. Check this
table before copying a trial number from one to the other:

| This log | Website | Module |
| --- | --- | --- |
| 1 to 7 | 1 to 7 | the same |
| no entry | 8 | `eco_evolutionary_nuptial_gift` |
| 8 | 9 | `eco_evolutionary_cultural_plasticity` |
| 9 | 10 | `eco_evolutionary_cultural_plasticity_seasonal` |
| 10 | 11 | `eco_evolutionary_metabolic_rate_positive_control` |
| 11 | 12 | `eco_evolutionary_erl_baldwin`, the 500-run comparative study (§9) |
| 12 (this stub) | 12 | `eco_evolutionary_erl_baldwin`, the reward analysis (§17) |
| 13 to 15 | 13 to 15 | the same |

The README of `eco_evolutionary_erl_flagship` uses "Trial 12" for erl_baldwin, as the website does.

---

## Trial 13 — `eco_evolutionary_erl_flagship` — Trial 11's reward-divergence question, in the richer ecology

**Archived 2026-10-03.** Stronger pooled learning and population scaling found no dependable route to evolutionary reward discovery. Code, tests, and the detailed [module README](https://github.com/doesburg11/PredPreyGrass-archive/tree/main/eco_evolutionary_erl_flagship/README.md) are preserved in PredPreyGrass-archive; this cross-trial narrative remains here.

**Key message: caution beats recklessness, decisively, once they actually have to compete — and
beats the project's own literal fitness signal too.** A reward that makes prey reckless around
predators can look fine, even thrive, when it never has to share space with more cautious prey —
tested alone, it produced more total offspring and far deeper lineages than a predator-avoiding
strategy, by benefiting from the extra food its own predation losses freed up. But put the two
side by side, competing for the same food and space, and caution wins outright in 9 of 10
evolutionary runs. The same cautious strategy (`avoider`) even beats flagship's own original
"+10 on reproduction, nothing else" reward — the fitness criterion itself — 27 of 30 times
(p=0.000008), because a sparse signal gives this module's weak, one-step learning rule almost
nothing to work with between rare reproduction events.

**One precision worth stating plainly, not a footnote: `avoider` was hand-designed by a human,
not evolved.** This module's own mutation-and-selection process does NOT reliably discover
anything like it (see the Hunt-test drift finding below) — so this shows a good dense reward has
real power once supplied, not that evolution here is the mechanism that supplies it. There is no
single abstract "optimal reward" for evolution to converge on in this ecology — not because
reward-shaping is arbitrary, but because a strategy's value isn't fixed in isolation (it only
resolves once the actual competition is run), and because this trial's own evolutionary search
doesn't reliably find a good answer even when one demonstrably exists. Why it mostly can't stays
open: a much stronger, pooled learner unlocks the extreme region in ~10% of populations rather
than 0% (real, n=30-confirmed, but rare, and itself only a partly-cultural, not purely Darwinian,
learning channel — not a clean fix). Population-size scaling — the cheapest, most theoretically
motivated lever left (larger populations should weaken genetic drift) — was tested directly and
showed no evidence of helping either (0/10 vs. baseline's 3/30). A small, consistent minority of
populations finding real divergence while the majority don't, under every architecture and scale
tested, looks like founder-effect/early-stochastic-luck — not a bottleneck this investigation
found an accessible fix for. Full evidence-by-evidence path below, including the overclaims made
and corrected along the way.

**Status: resolved — sharper than Trial 11's original finding, not just a replication.** Ports Trial 11's genome/REINFORCE architecture onto the project's
flagship predator/prey/grass ecology (`non_evolutionary/discrete_space/base_environment_discrete`) instead of the small
abstract World AL rebuild, to test whether the same proximate-vs-ultimate reward divergence
Trial 11 confirmed at n=30 (evolution weights `health_norm`/`energy_norm` ~2.5-3× more heavily
than their near-zero correlation with realized fitness would predict) also shows up in a richer,
spatial-image-observation ecology. Only prey get an evolved reward genome (8 hand-reduced
features echoing Trial 11's channel design); predators are a real, adapting threat but not
themselves a subject of reward-discovery.

**Three predator designs were tried and diagnosed in sequence, not guessed at.** A frozen,
pretrained PPO checkpoint (reused from the flagship's own tournament runs) always led to
predator extinction — root-caused by directly measuring action-distribution entropy: genome-
prey's randomly initialized linear policy is close to uniform-random movement, while even the
earliest available real `prey_policy` checkpoint is already noticeably more structured — a
predator's learned pursuit strategy is calibrated to exploit structure in movement and has no
grip on genuine randomness, regardless of training iteration. A rule-based hunter (move toward
nearest visible prey) fixed the transfer problem but, being unable to adapt, swung between
predator extinction and prey extinction depending on seed. The current design — proposed by the
user — is a single, centrally-updated policy shared by every predator and learned online via
REINFORCE from real per-agent energy-change experience; two real reward-design bugs were found
and fixed along the way (ambient per-step drain dominating the signal; reproduction's own energy
cost being misattributed as a bad action), each confirmed via direct multi-seed measurement, not
assumed. A literal sparse reproduction-only reward — mirroring both this project's own
reward-density finding and fitness directly — was tested and found to perform *worse* here,
because that finding depends on PPO's `gamma`+GAE credit assignment, which this predator's
1-step REINFORCE has no equivalent of.

**Two systematic sweeps, plus a real shared-code bug fix, replaced guessed calibration.** A
150-run population-size sweep found prey abundance, not predator count, is the dominant lever
for predator survival time. A second, generation-depth-targeted sweep found
`prey_creation_energy_threshold` controls reproduction cadence independently of population size
— raising generational depth roughly 4-5×, after a real n=30 pooled batch at the
population-tuned config alone still showed no divergence signal (evolved weights statistically
indistinguishable from random init, traced directly to a median lineage depth of only 1
generation). Chasing down a discrepancy between sweep predictions and real CLI runs also
surfaced and fixed a genuine bug in shared flagship code: `predpreygrass_rllib_env.py`'s
spawn-position fallback drew from the unseeded global `np.random` instead of the environment's
own seeded `self.rng`, silently breaking `--seed` reproducibility at higher population densities
(reviewed with Codex, verified fixed).

**A real n=30 batch at the tuned config still showed no stable "winning channel" — three
independent scale/depth attempts each found a real, growing divergence of `eval_weights` from
random initialization, but a *different* channel led each time** (energy_norm at n=15/94
generations; local_grass_density at n=30/94 generations; food_proximity at n=30/222 generations),
while every individual channel's correlation with realized `offspring_count` stayed robustly ~0
throughout. Resolved with the project's existing Hunt (2006)/Lande (1976) drift-vs-selection
model-fitting tool (`model_selection.py`), applied to per-generation `eval_weights` trajectories.
A single very deep seed (520 generations) initially looked decisive — Stasis rejected for all 8
channels, one channel (`predator_dx`) showing strong apparent directional selection — but this did
**not** replicate: refit across all 30 seeds reaching ≥50 generations (mean depth 439) found Stasis
still rejected 0/30 everywhere (genomes always move), but URW (drift) vs. GRW (directional
selection) splits close to 50/50 per channel, and — decisively — even where GRW is favored, the
*sign* of the fitted trend is itself a near-coin-flip across independent seeds (43-57% positive,
every channel). Independent drift trajectories routinely look directional over any one finite
window, which is exactly what produced both the single-seed illusion and the shifting
"winning channel" across earlier batches; real selection would have independent seeds agreeing on
direction far more often than that. **Conclusion: no, there is no optimal reward function being
found here for this feature set** — sharper than Trial 11's original result. Trial 11 showed
evolution's chosen weights don't correlate with fitness (an imperfect proxy). This shows the
*process* generating those weights is statistically indistinguishable from neutral drift for
essentially all 8 channels, not selection converging on an imperfect-but-real answer.

**Checked, not assumed: is 439-generation mean depth actually enough to detect real but weak
selection?** A power simulation using the same fitting code and the real 30-seed
generation-depth/sample-size/drift-noise structure found a population-invariant selection
pressure as small as 10-20% of the natural per-generation drift step already produces 85-100%
cross-seed sign agreement — far above the ~50% actually observed for every channel. The null
result is well-powered, not underpowered, for a universal (same-direction-everywhere) selection
pressure. It does not rule out a founder-contingent landscape (different populations converging
on different local optima) — a distinct claim from "no optimum exists at all."

**Follow-up: does reward-genome content have ANY fitness leverage in this architecture, or is
the search space flat regardless of what evolution could find?** A positive-control check
(`positive_control.py`) ran 5 hand-picked, EXTREME, FIXED `eval_weights` vectors — including a
deliberately adversarial one rewarded for approaching predators and avoiding food — with
mutation disabled (no evolution in the loop at all), n=10 seeds each. Zero significant
differences in survival, reproduction, or generational depth anywhere (Kruskal-Wallis p=0.33-0.95);
even the starkest contrast (predator-avoider vs. predator-seeker) showed no fitness difference
(p=0.91). A behavioral follow-up (`behavior_diagnostic.py`) measured which direction a prey's chosen action
points relative to a visible predator/food at decision time (a Codex review caught and fixed two
real bugs in an earlier, realized-post-step-distance version — survivorship bias from excluding
agents that died that same step, and confounding with the predator's own simultaneous movement):
agents rewarded for fleeing predators pointed toward a visible predator at the same rate (36.0%)
as agents rewarded for approaching them (36.6%, p=0.45) at n=5 — read at the time as "behavior
itself never differentiates by genome."

**Correction: this was an overclaim, itself a false negative from insufficient power, not a
genuine null.** `lr_sweep.py` tested the same contrast with a properly paired design (Wilcoxon
signed-rank on matched seeds, Holm-corrected across learning-rate multipliers — a Codex review
caught the first version used the wrong, unpaired test and an uncorrected p-value). At n=5,
nothing reached significance, matching the claim above — but n=5 is too few for this test to
ever pass Holm correction regardless of true effect size. Rescaled to n=30: the DEFAULT learning
rate already shows a real, significant difference (37.1% vs. 37.9%, p_holm=0.0155), growing
sharply with learning rate (29.6% vs. 41.5% at 20x, p_holm<0.0001). **The reward genome does
reach behavior, even at baseline** — the effect is just small enough (~1 percentage point at
default settings) to need n=30 and a matched-pair test to detect reliably. Whether this
behavioral effect is large enough to move realized fitness (the `positive_control.py` null above
was only tested at n=10, default LR) is the next open question, not yet answered at matching
rigor — not "evolution failing to find a good answer" or "a broken pipeline," but a real,
measurable, if currently small, effect whose downstream consequences aren't fully characterized
yet.

**Answered: rechecked at matching rigor (n=30, paired Wilcoxon + Holm correction).** At baseline
LR, still no significant fitness difference (offspring p=0.13, population p=0.89). At 20x LR,
where the behavioral gap is large, fitness moves decisively — but not as a simple "good genome
wins": `anti_adaptive` (rewarded for approaching predators, avoiding food) produces 53% MORE
total offspring (12,070 vs. 8,615, p<0.0001) and 2.5x deeper lineages (544 vs. 214 generations),
while dying 38% faster (mean lifespan 108.8 vs. 175.5 steps) and ending with a 10% SMALLER
standing population (68.5 vs. 75.4, p<0.001) than `avoider`. Confirmed mechanism directly from
lineage data, not inference: higher predation mortality culls the population faster, relieving
food competition among survivors and letting them reproduce more often per unit time —
density-release/compensatory dynamics. Whether reward genome "wins" depends on which fitness
currency is used (standing population size vs. total reproductive throughput), and this
ambiguity plausibly helps explain why the Hunt test found no clean directional selection signal
in the first place: opposite-pointing fitness measures for the same genome can look driftlike
under a single scalar view of selection even when the genome does something real.

**Pushed further: does a REAL, competing, evolving population maintain BOTH strategies at once,
rather than one driving the other extinct?** The comparison above used two segregated
single-genotype populations; `polymorphism_check.py` tests a real, mixed, evolving population
(mutation on, neutral random init, 20x LR, ~260 mean generations, n=10 seeds) for whether its
`predator_proximity` weight distribution becomes and stays bimodal, via a null-calibrated
1-vs-2-component Gaussian mixture BIC comparison (Codex-reviewed, mirroring the `lr_sweep.py`
false-positive lesson). **Partially confirmed, much more modestly than hoped**: the population
maintains real, non-noise internal structure (0% null-calibrated false-positive rate; 6/10 seeds
sustained across their last 3 checkpoints) rather than collapsing to one point, but the gap
between the two detected modes stays small (~0.1-0.2 units) and does not grow over ~260
generations — nowhere near the 4.0-unit separation between the two fitness-consequential
strategies found above. Likely reason: that earlier result depended on each strategy
monopolizing an entire segregated population's resource release from its own predation losses; a
rare mutant of one strategy inside a population dominated by the other doesn't get that same
benefit. Whether a polymorphism is evolutionarily stable depends on rare-strategy (invasion)
fitness, not performance in isolation — a different question, and this check answers it directly
at this depth: no, not yet.

**Tested that different question directly: seed the split already-established (50/50 founders
from `avoider`/`anti_adaptive` directly), does it then stay?** No — decisively. Across n=10 seeds,
20,000 steps, every live agent in 9/10 seeds classified to `avoider`'s side and every live agent
in the remaining seed to `anti_adaptive`'s, at every one of 10 checkpoints — zero intermediate
values in 100 checkpoint-seed combinations. Resolves to complete exclusion by the first checkpoint
(~27 generations) and never reverses. Verified not a founder-count artifact: `avoider` won even
when it started as a clear founder minority (e.g. 7/24 vs. 17/24 in one seed). `avoider` has a
real, substantial competitive edge once both strategies share the same resources — the
`anti_adaptive` density-release advantage found in the segregated comparison depended on
monopolizing an entire population's own predation losses, a benefit a competing, less-predated
`avoider` population ends up capturing instead. Closing picture: the reward genome is real and
moves fitness, but that doesn't make a trade-off into a stable polymorphism — `avoider` and
`anti_adaptive` aren't two co-viable strategies, one wins once they actually compete, for an
identifiable ecological reason invisible from segregated comparisons alone.

**Does that mean the project's own original reward design (flagship's literal `+10` on
reproduction, the fitness criterion itself, no proxy) can't be beaten?** No — tested via the
same mixed-competition methodology (a genome can't literally represent this reward, since
reproduction isn't an observed feature; the faithful implementation bypasses `eval_weights`
entirely and feeds the environment's own reproduction signal directly into the REINFORCE
update). `avoider` beats it decisively: 27/30 seeds, 90% mean population share, binomial
p=0.000008, winning BOTH population share and total offspring (7,402 vs. 1,595) — unlike the
`anti_adaptive` result, no trade-off this time. Mechanism: sparse reward gives this module's
one-step reinforcement rule (not REINFORCE in general, which uses full-trajectory returns and
handles sparse reward fine — specifically this module's `e_now - prev_eval` one-step
simplification) almost nothing to learn from between rare reproduction events. This completes
the algorithm × reward-density comparison as a genuine 2×2 (flagged directly by the user as a
potential confound in comparing two single-algorithm studies): sparse wins under PPO+GAE
(project's reward-density initiative), dense/shaped wins under this module's one-step rule
(`avoider` beats both `anti_adaptive` and sparse reproduction). Reward density's effect isn't
context-free — it's a property of the algorithm × reward-density pair, not either factor alone.
Worth being explicit: BOTH "dense/shaped" cells are hand-designed, not evolved — the reward-density
initiative's dense reward was a single a priori formula an experimenter wrote (n=1, never tuned),
and `avoider` was hand-picked the same way, not discovered by this module's own evolutionary
process. PPO has no mechanism to search over reward functions at all, so that's simply how PPO
always works; this module DOES have such a mechanism (mutation/selection over `eval_weights`),
and it was tested directly and found not to discover a reward like `avoider` on its own. The table
shows a good dense reward has real power once supplied — not that either system's own
optimization finds one unaided.

**Follow-up: could a genuinely stronger inner-lifetime learner let evolution discover something
like `avoider` on its own?** Individual prey lifetimes (~100-500 steps) are too short for any
learner to build a low-noise fitness signal per genotype — the same bottleneck the existing
Wang2019 replication (`/home/doesburg/Projects/Wang2019`) diagnosed for its own null result
(~20 RL episodes per genotype, far too few). Built `centralized_prey.py`: one shared, pooled
action network for all living prey (mirroring the predator's already-proven design), still
letting each individual's own `eval_weights` shape its behavior via the network's input. Getting
this stable took three sequential fixes (a bilinear feature-genome interaction term, since plain
concatenation can only shift a constant offset with a linear model; empirically-calibrated
weight-init scale, since 80 input dims at the default scale gave ~20x too much initial logit
variance; and batched, not sequential, updates, since dozens of individuals' full-strength
updates landing on the same shared weights every step was unstable regardless of learning rate)
— each confirmed by direct debugging, not guessed. Calibrated to 0.02-0.05x the base learning
rate (5/5 seeds healthy, matching the default architecture's own ~70-90 population plateau).

**Result: a genuinely mixed picture, not a clean confirmation — and it needed n=30, not n=10, to
characterize properly.** A first n=10 pass found 2 seeds reaching separations (~0.85-1.1) never
seen anywhere in the default architecture's own test — looked like a ~20% rate. Rescaled to n=30
(this investigation's now-repeated lesson: don't trust a rate from a small sample): classifying
every seed's full trajectory, 2/30 never showed bimodality, 22/30 stayed within the default
architecture's own small-gap ceiling, 3/30 showed a brief single-checkpoint spike that collapsed
immediately (likely noise), and **3/30 (10.0%, Wilson 95% CI 3.5-25.6%) showed SUSTAINED large
separation** (>=0.5 held across >=2 consecutive checkpoints) — confirmed real and reproducible
(bit-for-bit identical trajectories for the original 2 seeds), just rarer than the small sample
suggested. None of the 30 reach anywhere near `avoider`'s full separation (magnitude 4.0). That a
small minority of populations reach real divergence while 73% stay flat, using the identical
architecture and calibration, points toward the remaining constraint being closer to founder-
effect/early-stochastic-luck than a systematic pathway the pooling fix reliably opens.
Training-volume-per-individual was a real bottleneck — fixing it reproducibly unlocks new
territory — but it's a rare, not a reliable, unlock.

**Scope caveat, raised directly by the user: this is NOT a clean test of "more individual
training volume helps," and shouldn't be read as one.** Every other result in this trial family
depends on each new individual's action network starting from a fresh, never-learned copy of its
genome's stored weights every generation — Darwinian, not Lamarckian, deliberately. The pooled
policy breaks that: the shared network is never reset, so competence accumulates across the
entire run's history, not within one individual's lifetime — a cross-generational transfer
channel that isn't genetic at all, closer to population-level cultural/social learning than to
"each generation learns alone." Individual genome-driven behavioral diversity survives this
(confirmed directly), but the "~10% of seeds reach new territory" finding is honestly a test of
whether a partly-cultural learning mechanism helps, not whether more individual training volume
does — a different, less clean claim than the rest of this module's framing.

**Last check: population-size scaling — the cheapest, most theoretically motivated remaining
lever (drift strength scales roughly as 1/N_e) — showed no evidence of helping.** Scaled grid
area, grass, and founders together (density unchanged, carrying capacity ~300 vs. baseline's
~70-90). Using the SAME strict criterion as the n=30 baseline (a Codex review caught that the
live script's looser "any bimodality" figure isn't comparable): n=10 seeds, ~125 mean
generations (shorter than the baseline's ~220, since throughput drops sharply at this scale) —
**0/10 sustained large separations, vs. the baseline's 3/30.** The point estimate went down, not
up, though n=10 doesn't distinguish this confidently from the baseline rate either. The
baseline's own successful seeds all emerged early (generation 29-36), well within the depth
reached here, so a depth shortfall doesn't obviously explain the null away. The single most
promising remaining lever, tested directly, did not pan out — closing this investigation's
search for an accessible fix.

Full architecture, the complete diagnostic history for all of the above, and current status:
[archived module README](https://github.com/doesburg11/PredPreyGrass-archive/tree/main/eco_evolutionary_erl_flagship/README.md).

---

## Trial 14 — `eco_evolutionary_erl_coevolution` — Trial 11 extended step by step toward predator–prey coevolution

**Status: CLOSED (2026-10-02), POSITIVE result. Not a null; stays in this repo, unlike the archived null-result trials.**

**Key message: the new work replicates "nature + nurture beats nature alone" robustly.**
With prey-regulated carnivores (150×150), ERL prey went extinct in 1/20 runs vs. 10/20 for
evolution alone (E), p=0.003, and ERL also beats F and B. Against nurture alone (L) the
advantage is conditional: it shows up as prey survival in a harsh world (100×100: 3/20 vs.
13/20, p=0.003), and as ecosystem stability in an easier one (150×150: prey survival not
detectably different, but carnivores die out with L prey and never with ERL prey, 16/229
vs. 0/230, p≈1e-5). How the two combine (whether learning steers genetic evolution, i.e.
a Baldwin effect proper) is not shown.

**Earlier status (2026-09-30): steps 0–2 complete; step 3 paused after exploratory smokes.** Full
results in `eco_evolutionary_erl_coevolution/RESULTS.md`; dated log in its README.md.

Forks Trial 11 (left untouched) and changes one thing per step:

- **Step 0.** Reproduces Trial 11's §9 study run-for-run (100/100). Trial 11's current HEAD
  does not, because later kin/alarm genes shift its RNG stream (noted in its RESULTS.md).
- **Step 1: carnivores regulated by prey** (20k warm-up with immigration, then none).
  Coexistence is robust on 150×150 (60/63 established populations keep their carnivores)
  but not on 100×100, where carnivores go extinct by chance at cycle lows. ERL beats E, F
  and B on prey survival (p≤0.003). Against learning-alone, prey survival was not
  detectably different in the larger world (5/60 vs. 8/60, p=0.56), but L systems lost
  their carnivores 7/52 vs. ERL 0/55 (p=0.005), consistent with greater ecosystem stability.
- **Step 2: carnivores with a genome.** An exploratory whole-trajectory analysis found
  selection purging a variant without obstacle avoidance, but no better reactive behavior
  among the variants tested, even with richer senses. That is consistent with the seed rule
  lying on or near a local fitness peak, and the evolving carnivores' seeded traits
  showed no consistent direction. A memory-based strategy, persistent search, does beat it
  (p=1.6e-5, pre-registered). Starting near zero with small variation, evolution did not
  raise persistence (exploratory selection gradient ≈ 0, consistent with a plateau). From
  wide founder variation it rose in 18/20 seeds (p=0.0002), meeting two of three
  pre-registered conditions.
- **Step 3: ERL carnivores.** Lifetime learning with the paper's one-step rule, and with
  baseline or eligibility-trace variants, learned persistence slightly *down* in 18/18
  exploratory smoke seed-runs. The signal scale and credit horizon suggest learning may
  be too weak and short-horizon for a search strategy, which makes a Baldwin test on this
  trait unpromising as designed. The full comparison was not run.

- **ERL vs. L prey against evolving vs. fixed carnivores (n=100 per cell, 2026-10-01).**
  Pre-registered primary passes: any collapse against evolving carnivores is ERL 3/100
  vs. L 17/100 (p=0.0015). But it isn't specific to evolving predators. The
  interaction is n.s. (p=0.12). All prey extinctions happen in the opening, and after
  the switch only L systems lose their carnivores, against fixed carnivores too (pooled
  ERL 0/170 vs. L 11/166, p=0.0004). The "fixed" carnivores (noise-free seed network)
  also start more competent, which confounds the contrast.

- **Retest with a competence-matched fixed control (n=100, 2026-10-01): the moving-target
  prediction is not supported** (interaction p=0.18; post-switch p=0.77). Robust in every
  setting tested: after the switch carnivores die out only with L prey (ERL 0/230 vs.
  L 16/229 pooled over three n=100 carnivore settings; step 1 adds 0/55 vs. 7/52). New and unexplained: carnivores whose behavior is heritable are far less
  destructive in the opening than identical non-heritable ones (prey extinction 3/100
  vs. 40/100).

Against the three criteria: sustainability met; Darwin/Baldwin loop met for the prey;
coevolution not reached. Predators can evolve and headroom exists, but neither
evolution from near zero nor paper-style learning got them there in these tests. Open: whether a stronger,
long-horizon learner produces a predator-side Baldwin effect on exactly this plateau.

---

## Trial 15 — `eco_evolutionary_continuous_traits` — heritable bodies, learned behaviour, continuous world

**Status: replication COMPLETE (2026-10-24), POSITIVE on its pre-specified test; module
stays in this repo, not an archive candidate.** Full results in
`eco_evolutionary_continuous_traits/RESULTS.md` (key message at the top, sections 1–5);
site write-up: [Learning Steers Body Evolution](https://humanbehaviorpatterns.org/learning-selection-interaction/predpreygrass-continuous/evolving-bodies).

**Key message: learning changes how bodies evolve, and the effect replicates.** Branching
one run (CT-05 at iteration 1,500) into four arms (both species learning, both frozen,
predators frozen, prey frozen), 3 seeds each, predator speed rose in all six runs with
learning predators and fell in all six with frozen ones. The learning-versus-frozen
contrast is +0.18 on the log-ratio scale (95% CI +0.14 to +0.22; exact stratified
randomization p = 0.005, the smallest the design allows). A single exploratory run per
arm (+0.29) had suggested it; the contrast was fixed as the test before the replication.

Design: a copy of `non_evolutionary/continuous_space/base_environment_continuous` (the
continuous world whose shared PPO produced a learning arms race in five runs) with three
genes per animal (top speed, view distance, field of view, as log-ratios ×0.5 to ×2), a
resting-cost penalty for capacity, asexual inheritance with mutation, founders drawn
from the previous episode's survivors, and a policy that sees the animal's own genes.

- **Pilot (CT-01 vs. neutral CT-02).** Expensive capacity: selection (one-sign
  differentials, 5–30× the neutral control) into cheap, slow, short-sighted predators;
  coexistence fell to 13/50 test episodes (control 46/50) and the learning arms race
  disappeared. One run per condition.
- **Cheaper capacity (CT-04, CT-05; neutral CT-03).** Coexistence 50/50 in both; both
  species traded view distance for a wide field of view (selection one-signed in 84–100%
  of iterations); speed rose and then fell; no escalation in body traits.
- **Behaviour or bodies (crossing policies × gene pools).** Prey gains came from
  behaviour; CT-04's predator decline mostly from evolved bodies, CT-05's slightly from
  behaviour.
- **Baldwin-style branches and replication.** As above. Exploratory: prey learning
  lowered the prey-speed change (−0.15). A neutral arm (genes switched off) drifted far
  more than the expressed arms (base bodies, smaller populations) and was not usable as
  a drift yardstick.

Against the three criteria: sustainability and coexistence met with cheaper capacity
(not in the expensive pilot); Darwin/Baldwin loop met for the learning → evolution leg
(selection-driven gene change, and its course set by whether the shared policy learns),
with the reverse leg partly shown (evolved predator bodies changed catch risk in CT-04).
Coevolution in bodies not reached: no predator–prey escalation of traits. Open: why the
speed effect arises (does speed pay only once behaviour adapts, or do learning and frozen
arms differ in demography?) and whether it holds from other branch points; both are in
the module README's TODO.

---

## Theoretical note — Hinton & Nowlan (1987), a candidate future trait direction

This motivated the Trial 7 pivot above (`eco_evolutionary_metabolic_code`) — recorded here in full since it's the theoretical basis for that module's design, not just a historical note anymore.

Hinton & Nowlan, "How Learning Can Guide Evolution" (1987) — the paper that formalized the
Baldwin effect computationally — offers a plausible theoretical account for why both traits
tried so far (`metabolic_rate`, `offspring_investment_fraction`, `cooperation_rate`) have shown
weak-to-null Darwin/Baldwin coupling, and a concrete direction for a trait design that might not.

**1. The Baldwin effect needs a "needle in a haystack," and none of the traits tried so far is one.**
The paper is explicit about its own limitation: *"The main limitation of the Baldwin effect is
that it is only effective in spaces that would be hard to search without an adaptive process to
restructure the space."* Their demonstration uses a combinatorial genome (20 genes × 3 alleles,
2²⁰ combinations) with a single narrow fitness spike that pure evolution can't find unassisted —
learning's role is to carve out a detectable "zone of increased fitness" around near-miss
genotypes. `metabolic_rate`, `offspring_investment_fraction`, and `cooperation_rate` are all
single continuous scalars with a smooth interior optimum (sub-linear gain vs. linear cost; an
investment tradeoff curve; a donation-rate tradeoff mediated by relatedness). Ordinary selection
can climb a smooth 1-D gradient without any help from learning — there is no haystack for
learning to rescue you from. By the paper's own logic, a strong, clearly measurable Baldwin
effect isn't expected in any of the three traits as designed.

**Plain-language version:** a smooth hill vs. a combination lock. On a smooth hill, wherever
you stand you can feel which direction is slightly better — a mutant that's a little closer to
the optimum is a little fitter, every generation, so blind mutation-and-selection climbs it
fine on its own. Add learning on top and you learn nothing new: evolution would have gotten
there anyway, so you can't tell learning's contribution apart from plain selection's. A
combination lock is different: with 10 dials, 9-out-of-10 correct pays off exactly as badly as
0-out-of-10 — there's no "getting warmer," so blind mutation-and-selection can wander forever
without a signal to climb. Individual lifetime learning changes that: an organism born with
9 correct dials can search nearby combinations within its own lifetime and often find the 10th,
while one born with only 3 correct can't search far enough to compensate. That converts "close
genotype" into "usually successful phenotype" — manufacturing a slope where genetically none
existed — and now evolution has something to climb: individuals close to the answer
out-reproduce individuals far away, generation after generation fixing a few more correct
dials, needing less learning each time (genetic assimilation). The Baldwin effect is this
learning-manufactures-a-gradient phenomenon specifically — it's only visible on a
needle-in-a-haystack landscape, not a smooth one, which is exactly what all three traits tried
so far lack.

**2. The paper's "learning" is individual-lifetime search; PPO here is population-level policy
optimization.** In the simulation, each of 1000 organisms performs its own random-search learning
trials within its own lifetime, and that individual's discovery determines that same
individual's fitness. In this project's environments, "learning" is a shared PPO policy trained
across the whole population over many iterations — an agent born late in training inherits an
already-mostly-trained policy; it doesn't independently search anything itself. This is a real
structural gap from the classical Baldwin effect, and plausibly part of why the reverse leg
specifically (genome shaping what gets learned) has been hard to detect — there isn't genuine
individual-lifetime search for the genome to interact with.

**Option (b), now executed as Trial 7 (`eco_evolutionary_metabolic_code`):** a trait design
closer to what the paper actually demonstrates — a combinatorial locus code with a narrow
joint fitness optimum (zero-WRONG-loci requirement) rather than a single smooth scalar, plus
a genuine per-individual lifetime search decoupled from PPO (addressing gap #2 above directly
for this one trait). Option (a) — population scaling on `investment` (Trial 6 / R9) — came back
inconclusive rather than cleanly null or cleanly confirmed (predator showed no signal at 2x
scale, prey showed the strongest possible directional real-vs-control separation for n=3, but
not enough to settle the question either way). Rather than spend more compute extending that
single-scalar line further, the decision was to move to option (b) — see the Trial 7 entry
above for its design and current status.
