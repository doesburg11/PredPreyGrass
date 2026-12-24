# Benefit needed against benefit found (2026-12-23)

**Status: a paper comparison, no runs.** Asked for by the user on 2026-12-23 ("do the benefit needed vs found comparison"),
after stage 32 of the indirect-reciprocity ladder (EvolvedCooperation
`ecological_models/nowak_mechanisms/indirect_reciprocity/ladder/rung17d_benefit_threshold`). Building anything needs the
user's approval; new cooperation lines are on hold (PredPreyGrass `CLAUDE.md` section 6). **Updated 2026-12-24** with
stage 33 (rung 17e), the test that separates the two meanings of benefit (section 6). Follow-up across all closed lines:
[`../gain_and_dilemma_across_lines/README.md`](../gain_and_dilemma_across_lines/README.md) (2026-12-24).

**Question.** Stage 32 measured how large the benefit of help must be for helping by reputation to arise and to last in
the one model where it reached level 1. Did any of the giving designs tried for predator-prey-grass (PPG) produce a benefit
that large?

**Short answer.** It depends on what "benefit" means, and stage 32 cannot say which meaning its bar is about.

- In the grid model a helping act **creates** energy: the receiver gains 3 units for each unit the helper gives up. Lowering
  b / c there lowers both the ratio between the two individuals and the energy the act adds to the population, so stage 32
  changed both at once and cannot tell which of them its bar is about.
- In PPG gifts mostly **move** energy. Two designs reach the grid model's bar for the two individuals when giving is common:
  rescue gifts (4.4 to 5.1 times the cost in a simulation with competition) and partly rotting meat (at least 3 times, in
  a calculation). By the gain to the population, no measured design comes near the bar. The best, rotting meat, gave
  about +25% more foragers on paper; rescue gifts gave about +1% more predators. As a rough guide only (the measures
  differ, and the grid model's gain is capped by its size): a world of helpers in the grid model was 15% larger than a
  world of defectors at 1.5, where helping never lasted, 136% at 2 and 1.4% at 1.25.
- A third difference counts against every PPG design where it was measured: the grid model gives about 70 decisions to
  help per life, the PPG screens about 1.3 to 3.6 (rotting meat 25 to 43 with lives 11 times as long).

So no PPG design is shown to clear the bar on every yardstick. Whether the two candidates clear it depended on a question
that was then untested: is what helping by reputation needs a large ratio between receiver and helper, or a large gain to
the group? **Stage 33 (2026-12-24, section 6) probed it in the grid model.** With the ratio kept at 3 and the energy that help
creates collected again from bystanders (the measured gain to the population bounded at about 15 individuals), helping
became established from none in 12 of 100 runs (190 of 200 in stage 31 without the charge, an earlier batch) and established helping lasted in 56 of 100 (99 of 100 on the same starts). In that
model this is consistent with arising, and partly lasting, needing the gain as well as the ratio; it does not show it.

## 1. The bar, from stage 32

Grid of 320 cells, unconditional defectors or half-helpers arriving every 200 states, 100 runs per setting (stage 31 for
b / c = 3). "b / c" is the benefit to the receiver over the cost to the helper, in energy.

| b / c | 3 | 2.5 | 2 | 1.5 | 1.25 |
|---|---|---|---|---|---|
| Arises: established from no helping within 600,000 states | 190 of 200 (stage 31) | 39 of 100 | 5 of 100 | not run | not run |
| Lasts: established helping holds 200,000 states after the cut | 99 of 100 | 87 of 100 | 37 of 100 | 0 of 100 | 0 of 100 |
| Gain to the population: world of all helpers against all defectors (97) | 320 (+230%, grid full) | 320 (+230%, grid full) | 229 (+136%) | 112 (+15%) | 98 (+1.4%) |

By the registered classification (at least 80 of 100), helping arose only at 3 and lasted at 3 and 2.5. Working bar for
this note: **about 3 to arise from none, about 2.5 to last.** These are the tested points, not thresholds.

## 2. What the grid model's b / c is

In the grid model's code (`ladder/level2_lasts/model.py`, help paid from the store since rung 13) a helping act takes
c / k from the helper's store and adds b / k to the receiver's, and births are funded at a fixed energy per birth
(budget floor(E / kappa)). So, to first order:

- **(i) Ratio between the two individuals, in births:** about b / c, because births are about linear in energy. Starvation
  and background death make it differ somewhat; it was never measured in births in this model.
- **(ii) Gain to the population:** each act creates (b − c) / k energy that did not exist before: 2 units per unit given at
  b / c = 3, 0.25 at 1.25. Part B's population gain (row 3 above) is the outcome of this.

At the stage 32 settings, (i) and (ii) are the same knob.

## 3. What the PPG screens found

All numbers from the screens' own RESULTS.md (paths in section 7). "Rare" means where nobody else gives, "common" where
everybody gives. The ratio is births gained by the receiver over births lost by the giver, unless stated.

| Design | (i) Ratio, rare | (i) Ratio, common | (ii) Gain to the population | Gifts per life | Dilemma (cost to giver) |
|---|---|---|---|---|---|
| IR rung 18b: help from surplus above a store cap (grid family, energy) | 1.2-1.33 | 1.2-1.33 | 0.2-0.33 energy per unit of real cost (spoilage avoided; derived here as b / c_eff − 1) | - | yes, or free help |
| DR rung 9b: 1:1 transfer (as summarised in PredPreyGrass `CLAUDE.md` section 1) | about 1 | about 1 | none (energy only moved) | - | yes |
| `time_limited_births_screen` | 1.67 (0.88 without the time limit) | - | not measured | - (givers eligible 1.3% of the time) | yes |
| `rescue_gift_screen` (one predator at a time, no competition) | world B2: 4.03 for the registered rule, 441 of 587 rules at 5 or more (smaller effects, stability not tested); world as today: at most 1.02 | - | not modelled | - | yes |
| `rescue_gift_simulation` (competition for food) | 2.3-3.1 | **4.4-5.1** | +0.7 to +1.2% predators; others lost 0.20-0.33 births per gift, sum over all not distinguishable from 0 | - | yes |
| `direct_reciprocity_two_foods` | 2.05-2.62 | 1.28-1.56 | +2.3 to 3.5% predators (populations of givers against never-givers) | - | yes |
| `specialist_exchange` (hunters and gatherers) | - | 2.20-2.42 (equal predators 1.34-1.46) | none seen: 946-958 predators against 963-970 for equal predators | 2.1-2.2 requests | yes |
| `specialist_exchange` with a 200-step wait, `seasonal_exchange` | - | not defined (cost not distinguishable from 0) | - | 3.4 requests | **not shown** |
| `complementary_gift_screen` | - | meat: no cost shown; fruit: about 7, not stable | - | - | meat: **not shown** |
| Kin branch (KS, gifts to young) | 2.9 newborns, 1.7 helpless infants, 1.0 hungry infants (descendants) | - | - | - | yes |
| Rotting meat (calculation, `research_notes/forager_nonlinear_food_value` section 9) | **at least 3** in a band of settings | **at least 3** | **+25%** foragers from the same carcasses (middle 90%: 12 to 51%) | 2.5-3.6 (screen, fixed types); 25-43 with lives 11 times as long | yes |

Not in the table because they measure something else: `stag_hunt_sharing` (how much richer a stag must be, 1.2 to 1.75
times), the camp fire screen (help that saves energy, between relatives: r times b over c of 0.6 to 0.9), joint harvest
(no gifts).

## 4. Which designs clear the bar

| Yardstick | Bar (section 1) | Clears it | Close | Below |
|---|---|---|---|---|
| (i) ratio, common (to last) | about 2.5 | rescue simulation 4.4-5.1; rotting meat at least 3 (calculation) | specialists 2.2-2.4 | rung 18b, 9b, two foods (1.3-1.6) |
| (i) ratio, rare (to arise from none) | about 3 | rotting meat at least 3 (calculation) | rescue simulation 2.3-3.1; two foods 2.05-2.62 | time-limited births 1.67, rung 18b, 9b |
| (ii) gain to the population (rough guide, measures differ) | +230% (the grid model at 2.5 and 3, grid full); at 2 +136% lasted in 37 of 100 | none measured | none measured | rotting meat +25%, two foods +2-3.5%, rescue +1%, specialists none seen; not measured for the others |
| Decisions per life | about 70 in the grid model; a diagnostic found helping kept when at least 5% of acts are seen | none measured | rotting meat with long lives (25-43) | where measured, 1.3-3.6 |

**Caveats on the conversion.**
- Percent gains are a rough common yardstick. The grid model's gain is capped by its 320 cells. The PPG gains were measured
  in different ways (populations of givers against never-givers, foragers per carcass, or predators with and without gifts).
- The grid model's ratio in births (i) is inferred from its code (births linear in energy), not measured.
- The rotting-meat numbers come from a calculation in births with fixed types. The ratio was not measured in the evolving
  screens, where givers became stingy.
- The bar holds for the grid model's other settings: observation q = 0.8, about 70 decisions per life, a grid of 320
  cells. A PPG design differs in all of these.

## 5. What this means

- **No PPG design is shown to clear the bar on every yardstick.** Every design where the gain to the population or the
  decisions per life were measured falls short on them; for the others they were not measured.
- **Two candidates clear the ratio between the two individuals:** rescue gifts when giving is common, and gifts of partly
  rotting meat. Rotting meat is the only design that does so also when rare and that brings in clearly more food (+25%).
  Its own screen did not pass on other grounds: never-givers came back, givers became stingy, and memory of the partner did
  not keep cheaters out (2 to 4 gifts per life with generous givers).
- **The decisive open question** (as written on 2026-12-23; partly answered by stage 33, section 6): in the grid model,
  does helping by reputation need a large ratio between the two individuals, a large gain to the population, or both?
  Stage 32 changed both together. If the ratio is what matters, the
  two candidates are worth a test with reputation. If the gain to the population matters, no measured, roughly comparable PPG result
  comes close, and the "moved energy" reading on the site (`human-cooperation-site/docs/evidence-so-far.md`) is strengthened.
- This is consistent with the evidence page's reading that cooperation must bring in more food instead of moving it
  (entry check 3), but it does not show it.

## 6. Stage 33: the ratio kept, the gain removed (added 2026-12-24)

EvolvedCooperation `ecological_models/nowak_mechanisms/indirect_reciprocity/ladder/rung17e_moved_benefit` (rung 17e),
pre-registered after a disclosed pilot, run once, hard stop after it. Stage 31's model at b / c = 3, with one change: after
each act of help the energy it created, (b − c) / k, is collected from bystanders (everyone else alive, drawn at random).
The receiver still gains three times what the helper gives up; in pure worlds without mutation (Part B), a world of helpers was then no larger than one of defectors (95 against 97).

| | Without the charge | With the charge |
|---|---|---|
| Part B, pure worlds: all helpers against all defectors (mean population; bound ±15 registered) | 320 against 97 | 95 against 97 |
| Established helping lasts 200,000 states (same 100 starts and seeds) | 99 of 100 | **56 of 100** |
| From no helping, established within 600,000 states | 190 of 200 (stage 31, earlier batch) | **12 of 100** (shuffled reputations: 0) |
| Mean population while running | 319 | 95 |

Both registered claims were supported: the charge lowered lasting by 43 runs (bar: 20; paired sign test p = 1.3 × 10⁻¹²),
and helping was established from none in at most 20 of 100 runs. No run died out; nothing went unpaid.

**What it changes in this note.**
- **With the ratio at 3 but the gain removed by the charge, helping rarely arose from none in the grid model** (12 of 100
  against 190 of 200 in stage 31, an earlier batch), and established helping lasted in 56 of 100 runs. So in that model,
  under this charge, clearing the ratio between the two individuals (section 4, first two rows) was not enough for these
  outcomes; the charge also changes stores and encounters, so this does not isolate the gain. As registered: a reputation test in a
  PPG design that only moves energy (rescue gifts) is not proposed on the strength of its ratio between giver and receiver.
- **The gain to the population now weighs as a yardstick** (section 4, third row): consistent with it mattering in the
  grid model, not shown, because the charge also changes the helpers' stores and who meets whom. On it, no measured PPG
  design comes near the grid model (rough guide only; the measures differ).
- **Rotting meat** is the one candidate that clears the ratio and also brings in clearly more food (+25% foragers on
  paper), but that is far below the grid model's gain (+230% at b / c 2.5 and 3, where helping lasted in most runs; +136% at 2, where it lasted in 37 of 100), and its
  evolving screens did not pass on other grounds (section 5).
- **Not settled:** the ratio still counted for a lot. With the measured gain bounded at about 15 individuals, established
  helping lasted in 56 of 100 runs; in stage 32 at b / c = 1.5 (gain about 15) it lasted in none. One plausible reading is
  that both the ratio and the gain contribute; this is speculative (across experiments, more than one thing changed).
  The test says nothing about other ways of moving a benefit (for example, payment by neighbours), and under the charge
  defectors were not shown to do better than helpers inside mixed groups (no dilemma shown in that setting).
- **For entry check 3** (cooperation brings in more food instead of moving it; PredPreyGrass `CLAUDE.md` section 3): the
  grid-model result is consistent with it for helping by reputation; it remains a screening priority, not a proven
  condition.

## 7. Sources

- Bar: EvolvedCooperation `ecological_models/nowak_mechanisms/indirect_reciprocity/ladder/rung17d_benefit_threshold/RESULTS.md`
  (stage 32) and `.../rung17c_emergence/RESULTS.md` (stage 31); help mechanics in `.../ladder/level2_lasts/model.py` (docstring, rung 13).
- Decisions per life: human-cooperation-site `docs/evidence-so-far.md` (comparison table); diagnostic in EvolvedCooperation
  `.../ladder/diag_decisions_per_life/RESULTS.md`.
- Screens: EvolvedCooperation `.../ladder/rung18b_surplus_benefit/THEORY_SCREEN.md`;
  `.../direct_reciprocity/ladder/rung9b_conserved_transfer/` (site page, direct reciprocity);
  PredPreyGrass `predpreygrass/non_evolutionary/continuous_space/time_limited_births_screen/RESULTS.md`,
  `.../non_evolutionary/continuous_space/rescue_gift_screen/RESULTS.md`,
  `.../evolutionary/continuous_space/rescue_gift_simulation/RESULTS.md`,
  `.../evolutionary/discrete_space/direct_reciprocity_two_foods/RESULTS.md`,
  `.../evolutionary/discrete_space/specialist_exchange/RESULTS.md`,
  `.../evolutionary/discrete_space/seasonal_exchange/RESULTS.md`,
  `.../non_evolutionary/discrete_space/complementary_gift_screen/RESULTS.md`;
  kin branch `research/kin-selection-ks00-02`, `GOALS_KIN.md` (as summarised in PredPreyGrass `CLAUDE.md` section 6);
  `research_notes/forager_nonlinear_food_value/README.md` section 9; EvolvedCooperation `ecological_models/rotting_meat_exchange/RESULTS.md`.
- Stage 33: EvolvedCooperation `ecological_models/nowak_mechanisms/indirect_reciprocity/ladder/rung17e_moved_benefit/RESULTS.md`
  (numbers from its `data/analysis.json`, commit `64c578e`).

## Review

Codex (gpt-reserve, medium, 2026-12-23) checked the numbers against source excerpts and the wording. Fixed: the grid model's
two measures are no longer said to move together in general (only that stage 32 changed both); cross-model population
gains are labelled a rough guide instead of "matches" or "lies between"; "none" became "none measured" where a quantity was
not measured; the rotting-meat screen's failure is stated as observed, without a cause; derived and secondary numbers are
marked as such. A targeted re-review saw only the note, so it could not check four numbers taken from sources
outside its excerpts (441 of 587 rules: `rescue_gift_screen/RESULTS.md` section 1; lives 11 times as long, and never-givers
coming back: `research_notes/forager_nonlinear_food_value/README.md`; rung 9b: PredPreyGrass `CLAUDE.md` section 1); they were
checked there by hand.

**Update of 2026-12-24 (section 6):** Codex (gpt-reserve, medium) checked the stage 33 additions against rung 17e's
RESULTS.md. Fixed: "tested" softened to "probed", and the ratio-alone sentence limited to this charge, which also changes
stores and encounters; the +15 stated as a bound, not as the gain; the stage 31 comparison labelled as an earlier batch;
"about half" replaced by 56 of 100. Its point that 95 against 97 did not match was a mix-up of two comparisons (Part B's pure
worlds, not M against X); the row is now labelled as Part B.
