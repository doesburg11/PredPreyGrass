# A design whose refusal pays the refuser: help with a neighbour's chase of passing prey (2026-12-25)

**CLOSED (2026-12-25, the user's decision).** Both grid steps stopped at their pilots, and no level was reached or tested.
- In the chase world's own economy (rung 19a), helping never became established. The diagnostic traced this to the food
  economy, not to the way of helping.
- On the grid's food on cells (rung 19b), most runs died out, and helping rose without reputation too.

A further version would have to change the energy rules: more carried energy or smaller catches so that the world
persists, and births limited by energy instead of free space so that helping costs something. That would be tuning rather
than a test of this design. No chase design goes to PredPreyGrass. Reopening needs the user's approval.

**Outcome of the grid step (2026-12-25, approved by the user the same day):** the chase rule was built in the grid model
(EvolvedCooperation `ecological_models/nowak_mechanisms/indirect_reciprocity/ladder/rung19a_chase_help`). It gave the
grid's gain in pure worlds (+235%, help worth 3.5 times its cost), but in the evolving pilot helping became established in 0 of 27 runs
over 150,000 states, against 6 of 12 in the same harness with the chase rule off. The rung stopped before registration, and
no level was tested. A diagnostic the same day put rung 17c's own fixed help into the chase world's food economy: it also
never became established (0 of 12). In these small comparisons the suppression went with that economy (prey met by random living
individuals, little food stored on empty cells); helping without joining a chase did not rescue it ([RESULTS.md there](https://github.com/doesburg11/EvolvedCooperation/blob/main/ecological_models/nowak_mechanisms/indirect_reciprocity/ladder/rung19a_chase_help/RESULTS.md)).
Prediction ~30% (section 6); outcome: not passed. A second grid step the same day (rung 19b, approved) put the chase on the grid's
own food on cells: 13 of 18 pilot runs died out, and in the 5 survivors helping rose with standing shuffled too, to values not far
from those with it intact, so the pilot gave no evidence of a dilemma (few runs); stopped before registration ([RESULTS.md there](https://github.com/doesburg11/EvolvedCooperation/blob/main/ecological_models/nowak_mechanisms/indirect_reciprocity/ladder/rung19b_chase_located_food/RESULTS.md)).

**Status (before closing): a paper design.** Asked for by the user on 2026-12-25 ("do the design with paying refusal
note"). Follows [`../refusal_saving_recheck/README.md`](../refusal_saving_recheck/README.md) (the four refusal features) and
[`../large_gain_aimed_help/README.md`](../large_gain_aimed_help/README.md) (layout and the eight entry checks). Building
anything needs the user's approval; new cooperation lines are on hold (PredPreyGrass `CLAUDE.md` section 6).

**Question.** Is there a forager design for predators that has, on paper, everything the one model with helping by reputation
at level 1 had? That is: the four refusal features of the recheck, help worth about three times its cost, a large gain to the
population (the grid model's +231% worked; +16 to +87% fell short in stage 34), a dilemma, a benefit produced by the ecology,
and help that one helper gives one receiver (so that it can arise from rare).

**Short answer.**
- **Candidate: help with a neighbour's chase of passing prey.** Prey arrive from outside (a migrating herd, a fish run) and
  are lost if not caught before they leave. A predator chasing one succeeds alone with a low chance p1; a neighbour that
  joins (blocks, drives) raises it to p2. Only the chaser eats. The helper gives up its own foraging for that step.
- **It may remove the earlier objection to catch help.** With prey that regrow, catching more need not mean more predators
  (the textbook model in the targeted-help note). With prey that pass through, predator numbers at equilibrium are
  proportional to the share of the passing prey that is caught (section 2, a textbook calculation, not PPG). In that model, a
  higher effective catch rate raises the population: about doubling it if the catch rate rises about threefold, tripling it at
  about sevenfold. The effective rise is less than p2 / p1, because helping takes the helper's own time (section 2).
- **The four refusal features are intended by its rules (to be checked, not established):** refusing keeps the helper's own
  foraging step (it saves the immediate cost), costs no search (the refuser simply goes on foraging), is excused by a standing
  rule (observers who see the chaser as bad do not mark the refuser bad, apart from errors), and comes at every chase with a
  neighbour near, many times per life if prey pass often.
- **The ratio:** about (p2 − p1) / (ρ p1) for one act, with ρ the chance that the helper would have had a chase of its own in
  that step (move costs and later effects through standing left out). At p2 = 3 p1 the ratio is 2 / ρ, so at least 3 when ρ is
  at most about two thirds. **The main tension:** at equilibrium prey are scarce per predator, so ρ may be small; each act is
  then cheap, which makes the ratio high but the saving from refusing small (feature 1 weak).
- **Open risks:** (a) the gain and the ratio are set by the rules we choose (how many prey are lost uncaught, how much help
  raises success), so whether they count as produced by the ecology is the user's decision, as for the camp fire's warmth;
  (b) help goes to neighbours, so relatives may keep it without reputation (the PPG reputation port failed exactly there;
  entry check 8); (c) enough observers must see enough acts (in the grid model helping was lost when neighbours saw 2% of acts
  or less); (d) a chase is one larger act, not ten small ones (in the grid model one large act per step instead of ten small
  ones lost helping).
- **Chances (my judgement):** passes the eight entry checks on paper ~30%; if so, a first screen outside PPG reaches level 1
  with a dilemma ~20%, and a PPG port from there ~25%; level 1 in PPG overall about 1.5%.
- **Cheapest informative step (not proposed as approved):** in the grid model itself, replace the fixed value of help
  (b = 3) by this chase rule with passing prey, so the value and the gain come from p1, p2 and the share of prey lost.

This is a design on paper with numbers chosen by hand; nothing was run.

## 1. The design (sketch)

- **Prey:** rule-based, not learning. They enter the world at a fixed rate I, move through it, and leave (or die) at rate δ
  if not caught. Predators do not eat the prey's food, so there is no feedback through regrowth: the supply is set from
  outside. (PredPreyGrass `CLAUDE.md` section 1 allows prey kept as a fixed, rule-based food source.)
- **Chases:** a predator next to a prey may chase it; alone it succeeds with p1. Each predator within reach decides whether to
  join; with one helper success is p2 (more helpers add little). The chaser eats the whole prey; helpers get nothing (a share
  for helpers would move the design toward mutual benefit, as in the earlier joint hunts).
- **Cost of helping:** the helper spends the step on the chase instead of its own foraging (and pays the move cost). This is a
  real cost only while there is something else to do: ρ, the chance that it would have had a chase of its own, must not be
  near zero. The design must also keep assisted catches additional: prey that another predator would have caught later are
  moved, not produced.
- **Standing:** as in the grid model. Each predator within sight observes a helping decision with some chance; it marks the
  helper good after help, and bad after a refusal only if it saw the chaser as good. Errors of judgement as in the grid model.
- **Traits:** G (chance to help a chaser seen as good, or when not consulting) and Bg (chance to help a chaser seen as bad),
  evolving with mutation; consulting standing with chance q; offspring placed away from the parent as one arm (to weaken
  help among relatives).
- **Invaders:** unconditional defectors (G = Bg = 0) and half-helpers arriving throughout, mutation on G and Bg; also
  unconditional helpers (Bg high), which let defectors back in by drift.
- **Controls:** standing shuffled; offspring placed next to the parent against away from it; help that raises success not at
  all (p2 = p1) for "arises".

## 2. Why the population can gain much here (textbook calculation, not PPG)

Prey enter at rate I and leave at rate δ; predators catch at rate a per predator and prey; each catch gives e units; a
predator needs m per unit time. At equilibrium the prey present are N* = I / (δ + a P) and the predators break even at
N* = m / (e a). Solving:

- predators P* = (I e / m) × f, where f = a P / (δ + a P) is the share of passing prey that is caught, and
- 1 − f = δ m / (I e a), so the share missed falls in proportion to 1 / a.

So predator numbers are proportional to the share caught, up to the ceiling I e / m when all are caught. If help raises the
effective attack rate by a factor r, the share missed falls by r. **r is less than p2 / p1:** a predator that helps does not
search in that step, so with h the share of its time spent helping, roughly r ≈ (1 − h) p2 / p1 (and only chases that find a
helper get p2). h grows with how often chases happen and how long help takes, so a large gain needs help that is rare per
predator but decisive per chase, which pulls against feature (4) (many acts per life). This is the main open number.

| Share caught alone | Effective catch rate raised by r | Share caught with help | Predator numbers, world of helpers / world of defectors |
|---|---|---|---|
| 0.4 | 3 | 0.8 | 2.0 (+100%) |
| 0.3 | 3 | 0.77 | 2.56 (+156%) |
| 0.3 | 7 | 0.9 | 3.0 (+200%) |
| 0.6 | 3 | 0.87 | 1.4 (+44%) |

The gain is large only where lone hunters miss most passing prey. In stage 34's terms, the first three rows lie between the
+87% that fell short and the +231% that worked (no grid run tested that range), the last row inside the range that fell short.
With prey that regrow (the targeted-help note), the same help would not raise predator numbers in part of the range; the
difference comes from the supply being set from outside.

## 3. The four refusal features and the other requirements

| Requirement | This design |
|---|---|
| (1) Refusing saves the whole cost | intended: the refuser keeps its foraging step; small if ρ is small (see the tension above); later effects through standing not included |
| (2) No search or lost turn | intended: refusing is going on foraging |
| (3) Justified refusal not held against the refuser | intended, by the standing rule, apart from errors of judgement (as the grid model); errors probably start fewer echoes than between fixed partners, since the next chase is usually with someone else (judgement) |
| (4) Acts many times per life; cheaters keep arriving | possible if prey pass often, but in tension with a small h (section 2) and predators are close enough (to be checked in the numbers chosen); invaders by design |
| Value about three times the cost | ratio about (p2 − p1) / (ρ p1): 2 / ρ at p2 = 3 p1; at least 3 for ρ at most about 2/3 |
| Large gain to the population | +100% to +200% in the textbook calculation for the rows above; set by the share of prey lost uncaught |
| Dilemma | intended while helping costs a foraging step: a chaser that never helps saves the cost and is still helped while in good standing; depends on how fast standing is updated |
| Benefit produced, not moved | intended: prey that would leave uncaught are eaten, if assisted catches are additional |
| One helper helps one receiver (can arise from rare) | intended: a single helper raises a single chaser's success; no team needed (unlike the team hunt) |

## 4. The eight entry checks (PredPreyGrass `CLAUDE.md` section 3)

| Check | Help with a neighbour's chase |
|---|---|
| 1 Cheating pays at the level reached | intended while ρ is clearly above zero; unknown at the help level the population reaches |
| 2 Benefit above the cost, rare and common | partly supported on paper when rare (one helper, one chaser); unresolved when common, while prey are not all caught already (at a share caught near 1 extra help adds little, so the ratio falls as helping spreads; to be checked) |
| 3 More food, not moved food | intended: prey that would be lost are eaten, if assisted catches are additional |
| 4 Protection acts often | possible if prey pass often (a choice of rate), in tension with a small h; before a cheater has reproduced: unknown |
| 5 Strict at least as good as lenient | intended through features (1) to (3), the point of the design; an evolutionary outcome, unknown until a screen compares them with errors and standing |
| 6 Evolving traits, half-helpers, mutation | can be built in from the first screen (as the grid model) |
| 7 Protection can recover | unknown; in the grid model strictness came back above the floor in some runs after a fall (stage 37) |
| 8 Control loses helping, tests finish | **main risk**: help goes to neighbours, and with offspring next to the parent relatives may keep helping without reputation (as in the PPG reputation port); offspring placed away is the planned arm; whether neutral trials finish is unknown |

Two further risks from the grid model's diagnostics: helping was lost there when neighbours saw 2% of acts or less, and with
one large act per step instead of ten small ones. A chase is one act whose value is a whole prey; the numbers would have to
keep each act small next to a predator's reserves (small prey, or a large store), which may conflict with "a whole prey".

## 5. Chances (judgement, for the user's decision only)

- Passes the eight checks on paper: **~30%** (checks 2 at high help, 4, 5 and 8 are open, and the helper-time tension of
  section 2; better than the team hunt's ~15%, because one helper helps one chaser and refusing keeps the helper's own step).
- If so, a first screen outside PPG reaches level 1 with a dilemma (cooperation starting rare arises and lasts while defectors
  keep arising; inside a mixed group a defector does better): ~20%; a port to PPG from there: ~25%.
- Overall, level 1 in PPG **about 1.5%** (0.3 x 0.2 x 0.25). Conditional judgements multiplied as a rough guide, not a calibrated
  probability.

## 6. The cheapest informative step (not proposed as approved)

Before any PPG world, a rung of the indirect-reciprocity ladder: in the grid model where everything else is known to work,
replace the fixed value of help (b = 3, c = 1) by the chase rule with passing prey. Each cell's food would arrive as prey that
a lone individual catches with p1 and, with a neighbour's help, with p2, and uncaught prey would be lost. The value of help and
the gain to the population would then come from p1, p2, ρ and the share of prey lost, not from a fixed b. If helping by
reputation still arises and lasts there, the design is worth a PPG screen; if it does not, the chase design is unlikely to work
in PPG either. Where: a new rung `EvolvedCooperation/ecological_models/nowak_mechanisms/indirect_reciprocity/ladder/rung19a_chase_help`,
cloned from `EvolvedCooperation/ecological_models/nowak_mechanisms/indirect_reciprocity/ladder/rung17c_emergence` (the
registered level-1 run from no helping). It needs the user's approval under the stop. My chance that helping arises and lasts
there at settings with a gain of +100% or more: ~30% (judgement; stage 34, the untested range between +87% and +231%, and the
helper-time tension). The grid step would also measure h, ρ and the effective gain instead of assuming them.

## 7. Sources

The research notes linked above; EvolvedCooperation rungs 17c (`rung17c_emergence`), 17f (stage 34) and 17i (stage 37) of the
indirect-reciprocity ladder; the diagnostic `diag_decisions_per_life`; PPG `eco_evolutionary_ir_sharing` (the reputation port).
The prey model in section 2 is a standard calculation with prey supplied from outside, written here, not taken from a source.

## Review

Codex (gpt-reserve, medium, 2026-12-25), of this note: the algebra and the four table rows of section 2 are correct.
Fixed: the gain calculation now accounts for the helper's own time (r ≈ (1 − h) p2 / p1, not p2 / p1), named as the main open
number; the tension that a small ρ makes each act cheap and the saving from refusing small is stated; the refusal features
and the entry checks are marked "intended" or "unknown" instead of "yes" or "met"; assisted catches must be additional; the
table header names worlds, not helper counts; causal wording in the short answer softened; chances lowered (on paper ~30%,
overall about 1.5%).
