# PredPreyGrass's base rules against the ten entry checks (2026-12-25)

**Status: a reading of code and earlier results, no runs, no new code.** Asked for by the user on 2026-12-25 ("write the base
rules vs entry checks note"). Building anything needs the user's approval; new cooperation lines are on hold (PredPreyGrass
`CLAUDE.md` section 6). Follows [`../refusal_saving_recheck/README.md`](../refusal_saving_recheck/README.md) and
[`../design_with_paying_refusal/README.md`](../design_with_paying_refusal/README.md).

**Question.** The entry checks in PredPreyGrass `CLAUDE.md` section 3 (ten since 2026-12-25) were drawn from lines that
failed. Many of those failures look the same: help worth too little, energy moved rather than produced, no dilemma, controls
blurred by relatives, tests too slow. The chase pilots of 2026-12-25 (EvolvedCooperation rungs 19a and 19b) suggested
that the world's own rules (how food reaches individuals, how births are paid and capped) can decide the outcome before the
help rule matters. So which of PredPreyGrass's base rules work against which checks? And what would have to change for a
design to pass them?

**Short answer.**
- **The main candidate in this reading is that energy is conserved and paid out in fixed lumps per birth.** Food goes into
  one additive store; at a threshold a birth costs the parent exactly the energy the child receives; a starved predator
  dies with nothing left. Over a life, births then grow in proportion to the energy gathered. So a gift of energy is
  expected to be worth about as much to the receiver as to the giver. On paper this works against checks 2 and 3 (the
  benefit clearly above the cost; food brought in rather than moved). The gift and insurance screens fit this reading:
  they found help worth 0.9 to 3 times its cost, with almost no gain to the population (section 2, rule E1). They do not
  show that this rule caused their outcomes.
- **The grid model where helping reached level 1 shares PredPreyGrass's other hard rules:** an energy store, starvation,
  births paid in lumps and capped by free cells, and newborns placed nearby. What it adds is that help *creates* energy by
  assumption: the receiver gains 3 times what the helper pays. So, in this reading, the lumpy, space-capped births did not
  block level 1 there. The step from the grid to PredPreyGrass is the step from assumed value to value the ecology would
  have to produce (section 3).
- **The ecology of PredPreyGrass can produce value in four ways:** catches one predator alone cannot make, food that would
  otherwise be lost, lower upkeep, and energy made worth more at some moments (births made scarcer, food that spoils, dependent young). Each was tried at least once. Each
  failed on a different check: no dilemma (pair hunting), the protection gave the refuser nothing (camp fire gate), too
  rare (fruit gifts, rescue with a long wait between births), or no cost shown (specialists with a birth wait). The
  combination no screen has had is **production plus a refusal that pays the refuser** (section 4).
- **Three base rules work against checks the user added for testability and realism:**
  - newborns next to their parent blur the controls (check 8);
  - small populations with long generations make neutral trials too slow (check 8);
  - the continuous base world caps predators at 50, a top-down rule that `CLAUDE.md` section 2 excludes, which can make a
    birth cost nothing when the cap binds (check 10). **Update (2026-12-25):** a count found it never reached in trained
    play (predators peaked at 19 of 50 in 100 episodes; other modules' end counts and means far below it), so it is
    unlikely to explain past results; it would matter only in a design that makes predators much more numerous.
- **This is a reading made after the results, of screens that differ in many ways; no rule here was isolated by an
  intervention in PredPreyGrass.** It narrows where a design would have to change the world. It does not show that such a
  design exists.
- **Update (2026-12-26):** a probe of the grid worlds ([`../why_arising_fails/README.md`](../why_arising_fails/README.md))
  found that weak help, given to everyone in a world of defectors, was neutral or favoured only where neighbours were
  close relatives, and selected against elsewhere; help worth 3 times its cost did not make up for unrelated neighbours
  there. How related PredPreyGrass predators' neighbours are has not been measured.

## 1. The base rules

Read from the two base worlds every later module was cloned from:

- discrete: `PredPreyGrass/predpreygrass/non_evolutionary/discrete_space/base_environment_discrete`, file
  `predpreygrass_rllib_env.py` and `config_env.py`;
- continuous: `PredPreyGrass/predpreygrass/non_evolutionary/continuous_space/base_environment_continuous`, files `SPEC.md`
  sections 4-6 and `config/config_env.py`.

Modules change some of these rules. The cooperation screens kept most of them; where one changed a rule, the table in
section 2 says so.

| | Rule | Discrete base | Continuous base |
|---|---|---|---|
| E1 | **One additive energy store; each birth a fixed lump, at a threshold** (births proportional to energy gathered over a life) | Upkeep each step (line 273; 0.15 in `config_env.py`). At the threshold (12 in `config_env.py`, checked at line 423) the parent pays 5, which the child receives (lines 435-436) | Same threshold (12) and birth cost (5) (`config/config_env.py`). Store capped at 24 |
| E2 | **Death at zero energy, nothing left over** | Removed at energy ≤ 0 (line 311) | Same (SPEC section 5, step 4) |
| F1 | **Food is caught alone, by touch** | The predator gains all of the prey's stored energy (line 353; no store cap in `config_env.py`) | 0.5 of the prey's energy, capped (SPEC section 5) |
| F2 | **Grass regrows by a fixed rule** | On fixed cells, up to a cap (lines 279-283; +0.04 per step to 2.0 in `config_env.py`) | Patches, unavailable for 400 steps after being eaten, regrow near their cluster; a cluster grazed bare collapses and moves (SPEC section 4) |
| B1 | **Births capped by space or by count** | Newborn on the first free neighbouring cell, else a random free cell, none if the grid is full (lines 781-816) | Newborn 2 radii from the parent; **no birth while the species has 50 predators** (100 prey) (SPEC section 6; also kept in `eco_evolutionary_continuous_traits` and `eco_evolutionary_continuous_fov`) |
| B2 | **Newborns start near their parent, independent** | Neighbouring cell first (line 800), with the newborn's energy 5 | 2 radii away in a random direction; acts from the next step |
| L1 | **No age, handling time or dependent young** | Lives end only by starvation (or capture, for prey) | Same (age limit disabled, SPEC section 3) |
| I1 | **No meetings between predators, no record of acts** | Predators see energy on nearby cells; they never meet as partners | Same, in a view cone |
| P1 | **Small populations** | 25 × 25 grid, 6 predators at the start | At most 50 predators |

## 2. Rule by rule against the checks

The ten checks, short form (full text in `CLAUDE.md` section 3):
1. cheating pays at the level of cooperation the population reaches;
2. a benefit from the ecology, clearly above the cost, when cooperators are rare and when common;
3. more food brought in, not moved;
4. the protection acts many times per life;
5. strict cooperators do at least as well as lenient ones;
6. evolving traits and mutation in the first screen;
7. protection that has run down can recover;
8. the control loses cooperation, also with newborns next to their parent, and the tests can finish;
9. refusing a cheater pays the refuser;
10. the cost of helping changes the number of births.

Checks 5, 6 and 7 concern the design of the protection and of the screen, not the world, so they are left out of this
table.

| Rule | Works against | Works for | Evidence (screens) |
|---|---|---|---|
| E1 lump births from conserved energy | **2, 3**: a unit of energy is worth about one fifth of a birth (minus upkeep) to whoever holds it, so a gift moves value without adding any | **10** in expectation: a cost in energy is a cost in births, on average, for helper and non-helper | Insurance screens b/c about 1 ("energy is worth about as much to the giver as to the receiver": `stag_hunt_sharing`, direct-reciprocity rung 9b, IR rung 18b). Time-limited births 0.9 to 1.7 (`time_limited_births_screen`). Two foods 1.3 to 1.6 where all give. Kin gifts 1 to 3 against 8.8 needed |
| E2 death with nothing left | **3**: saving a life frees almost no food; the starving predator's food was already eaten | **2** only for rare, well-timed gifts (a rescue is worth more when births are scarce) | Rescue simulation: with all giving, the same food fed only 0.7 to 1.2% more predators. Gifts worth 2.3 to 3.1 times the cost when rare, 4.4 to 5.1 when common, with a long birth wait set by hand |
| F1 catches alone, whole | **1**: when a catch needs two, each must be present to get a share, so there is nothing to free-ride on (mutual benefit) | **2, 3**: a catch only teams can make is new food, the clearest case of production | Deer in pairs: emerged, mutual benefit, no dilemma (prey only two could catch gave 3-10% of hunters' energy). Bystander share: cheating paid from a 30% share, with no protection |
| F2 grass to a cap | **1**: on small patches the over-grazer harms its own patch, so restraint pays the restrainer (closer to the easy case) | **2, 3**: restraint keeps more grass growing, so it produces food | Restrained grazing: over-grazing cost the forager 0.6 to 0.8 offspring (grid), 0.34 (PPG screen); a dilemma in one narrow setting only |
| B1 space or count cap | **10**: when space or the cap blocks a birth anyway, an act's cost costs nothing; when it does not, a small cost can cost a whole birth. Also section 2 realism (the 50-predator cap is top-down) | none found | Rung 19b (grid): helping rose without reputation too, one possible reason being costs that seldom cost a birth (not measured). The 50-predator cap never bound in trained continuous play (count of 2026-12-25: peak 19; PredPreyGrass `predpreygrass/non_evolutionary/continuous_space/base_environment_continuous/RESULTS.md` section 5) |
| B2 newborns next to parent | **8**: help lands on relatives, so shuffling reputation or memory leaves it in place | "arises" by place, as with kin on islands (the easy route to level 3, not reciprocity) | Two foods: about half of the giving turns were between close relatives. PPG reputation sharing: defectors lost as fast with shuffled standing. Two foods with random newborns: numbers fell below 50 |
| L1 no dependency | **2**: no stage of life in which food is worth more than its cost | none | Kin gifts to helpless infants 1.7 (a life history added for the screen); rotting meat: 3 times or more only in a calculation with spoiling and carrying added |
| I1 no meetings | **4, 9**: any protection needs a meeting rule added, and those added were rare | none | PPG reputation sharing: 0.02 decisions per carnivore-step. Rescue gifts: about 0.3 requests per birth |
| P1 small populations | **8**: neutral trials do not resolve in time; drift beats selection | none | Two grazing screens: neutral trials too slow (tests invalid). Kin pilot: about 21 prey, chance often beats a large advantage |

Sources: each module's RESULTS.md (named in section 7). The site's "Why the Lines Fell Short" and "Moved Energy" readings are
on human-cooperation-site `docs/evidence-so-far.md`.

## 3. What the grid model shares, and what it adds

EvolvedCooperation's indirect-reciprocity grid model (rung 17c, level 1 with a dilemma; rung 17i for the refusal saving) has:

- E1 in part: an energy store, births paid from it in lumps, starvation below a floor;
- B1: births capped by free cells;
- B2: newborns nearby;
- food located on cells.

So the rules that sections 1 and 2 mark as risks for check 10 and check 8 are present there, and helping still arose and
lasted. Three things differ, all by assumption:

- **Help creates energy:** a receiver gains 3 times what the helper pays (per act +0.3 against −0.1). This is check 2 met by
  assumption, and the source of the gain to the population: a world of helpers holds 320 against 97 for defectors
  (+231%).
- **Meetings come with the world:** a donor meets a neighbour every turn, 10 acts per state (I1 replaced: checks 4 and 9).
- **A large, fixed-size grid with fast turnover** (320 cells): the tests finish (P1 replaced: check 8).

Stage 33 (rung 17e) took back from bystanders the energy each act created, so a world of helpers was no larger than one of
defectors. That is E1's moved-energy case put into the grid model. Helping then became established in 12 of 100 runs and
lasted in 56 of 100 (99 of 100 without the take-back). Stage 34 (rung 17f) gave part of the gain (+16 to +87%): it
fell short of the bars. In that model, then, the moved-energy variant fell short where meetings and refusals were those of the
working model. This is compatible with production of energy mattering a great deal there. It does not identify E1 as
the obstacle, in the grid model or in PredPreyGrass: taking energy back also changes who holds how much, and who meets
whom.

## 4. What would have to change, rule by rule (paper)

Since energy is conserved in PredPreyGrass, a benefit clearly above its cost (check 2) would have to come from how the
ecology handles energy: more caught, less lost, less spent, or energy worth more at some moments than at others. Those
are the four ways listed here; it may not be a complete list. What happened when each was tried:

| Way the ecology produces value | Rule it changes | Tried in | What failed |
|---|---|---|---|
| A catch one predator alone cannot make | F1 | Deer in pairs; joint-harvest screens; bystander share | No dilemma where each must be present (481 of 513 joint-harvest settings that held); with a share for bystanders, cheating paid and nothing protected |
| Food that would otherwise be lost (rots, above a cap, escapes) | F1, E1 | Rotting meat; surplus gifts (IR rung 18b); chase of passing prey (rungs 19a, 19b) | Surplus above a cap costs nothing (no dilemma); rotting-meat giving wore down; the chase world's food economy held helping near zero (19a) or left the world fragile (19b) |
| Lower upkeep | E1 | Camp fire screen; camp fire gate | Helping held over a narrow band of costs only; turning a freeloader away gave the one who did it almost nothing (warmth is shared) |
| Energy worth more at some moments (non-linear value) | E1, L1 | Time-limited births; rescue with long waits; specialists with a birth wait; helpless infants | Too rare (surplus in about 1% of steps; fruit gifts); not stable (rescue, 63 of 100 resamples); no cost shown (specialists with a wait); worth 1.7 (infants) |

What each row lacked was a different check. Catches by teams had production (2, 3) but no dilemma (1). The camp fire had
production and a dilemma but no refusal that pays (9). Births with a wait had value but no cost (1, 10).

The one combination none of the screens had is **a catch only a team can make, divided among the team, with the team
formed afresh each time and free to turn away a predator in bad standing**. Turning one away would then raise every
member's share: refusing pays the refuser (check 9). In PredPreyGrass terms this changes three rules:
- F1: large prey that only teams can catch, making up most of the food;
- I1: teams formed from the predators present, so a refusal costs no search;
- a record of who did not chase, seen by others.

This is the design the large-gain note (`../large_gain_aimed_help/README.md`) put at about 0.7% for level 1 in
PredPreyGrass. It named two obstacles there that this note does not remove:
- no team of workers forms while workers are rare (an Allee effect, against "arises");
  a paper check (2026-12-25, large-gain note section 10) found unrelated rare workers arise with choice only if a lone
  hunt repays its effort; where only teams can catch, only with relatives at r about 0.1-0.2;
  a grid test of that band (2026-12-26, EvolvedCooperation rung 20a) found no arising inside it, and arising in the
  controls too at r about 0.25;
- teams must be large enough that one shirker barely lowers the catch, or there is no dilemma.

The other rule changes are needed for any design, not one in particular:

| Change | Checks | Cost and evidence |
|---|---|---|
| Remove the 50-predator cap in continuous worlds; let food alone limit numbers | 10; section 2 realism | Counted 2026-12-25: it never bound in trained play (peak 19 of 50), so removing it changes nothing in today's worlds; needed only in a design with many more predators |
| Newborns dispersed (at random, or some distance away) as a same-batch arm | 8 | In the two-foods world, random placement made numbers fall below 50 on the small grid; the 4× grid (`PREREG2.md`) ran but the screen failed at its own stage 2 |
| A larger world, or a screen outside PredPreyGrass under its rules, so neutral trials finish | 8 | Kin line M0: a smaller world with r 0.30 by place passed its own milestone; neutral trials in grazing screens did not finish |
| Count, in the first screen, how often an act's cost changes the number of births (helpers and non-helpers, rare and common) | 10 | Proposed by the recheck note, point 5; not yet done in any world |

## 5. What this note does not show

- **No rule is isolated as a cause in PredPreyGrass.** The rows of section 2 rest on screens that changed several
  things at once; the strongest evidence for E1 is from the grid model (stage 33), not from PredPreyGrass.
- **The list of four ways to produce value may not be complete.** It is the list of ways tried, read after the results.
- **"Works for" is on paper.** That a rule allows a check to pass does not mean any screen passed it.
- **Learning (training) was not compared here.** The base worlds are training worlds. The screens read here were mostly
  evolutionary or rule-based. Whether learning changes the reading (for instance by finding team hunts that rules did
  not) was not looked at.

## 6. Chances (judgement, for estimate tracking)

Predicted before writing (2026-12-25, in the proposal): a clear list of blocking rules about 60%; a design reaching
level 1 with a dilemma from it about 5%. Level 1 means cooperation starting rare arises and lasts while defectors keep
arising. A dilemma means that, inside a mixed group, a defector does better than a cooperator.

Outcome of the note itself: a list was found. On paper, one rule (E1, lump births from conserved energy) works against
checks 2 and 3, and three others (B1, B2, P1) against checks 8 and 10. Judged met, as a reading, not as shown causes.

From here, by judgement:
- That a design changing F1 and I1 as in section 4 passes the ten checks on paper: about 15% or less. The large-gain
  note gave about 15% for its eight checks. Checks 9 and 10 add no new obstacle for this design on paper (it was built
  to let refusal pay), but they add two more ways to fail; the Allee effect and the team size are still open.
- Level 1 with a dilemma in PredPreyGrass through it: about 0.7% (roughly 1% or less), as in the large-gain note. This
  note points to the same combination; it adds no evidence that it works.
- The earlier 5% for the whole note was too high: the F1 and I1 changes of section 4 are meant to address production and
  refusal, but the note found no evidence that they work, and the two obstacles named there stay open.

## 7. Sources

- Base rules: the files named in section 1.
- PredPreyGrass screens:
  - `predpreygrass/evolutionary/continuous_space/rescue_gift_simulation/RESULTS.md`
  - `predpreygrass/non_evolutionary/continuous_space/time_limited_births_screen/RESULTS.md`
  - `predpreygrass/evolutionary/discrete_space/direct_reciprocity_two_foods/RESULTS.md`
  - `predpreygrass/evolutionary/discrete_space/eco_evolutionary_ir_sharing/RESULTS.md`
  - `predpreygrass/evolutionary/discrete_space/stag_hunt_bystander_share/README.md`
  - `predpreygrass/evolutionary/continuous_space/restrained_grazing_screen/RESULTS.md`
  - `predpreygrass/evolutionary/continuous_space/restrained_grazing_map/RESULTS.md`
  - `predpreygrass/evolutionary/continuous_space/eco_evolutionary_deer_stag_hunt` and the deer modules
- EvolvedCooperation:
  - `ecological_models/nowak_mechanisms/indirect_reciprocity/ladder/` rungs 17c, 17e, 17f, 17i, 18b, 19a and 19b
  - `ecological_models/rotting_meat_exchange`
  - `ecological_models/camp_fire_screen`
  - `ecological_models/camp_fire_gate`
  - `ecological_models/joint_harvest_screen`
  - `ecological_models/restrained_grazing`
- Notes:
  - [`../refusal_saving_recheck/README.md`](../refusal_saving_recheck/README.md)
  - [`../large_gain_aimed_help/README.md`](../large_gain_aimed_help/README.md)
  - [`../gain_and_dilemma_across_lines/README.md`](../gain_and_dilemma_across_lines/README.md)
  - [`../forager_nonlinear_food_value/README.md`](../forager_nonlinear_food_value/README.md)
- Site: human-cooperation-site `docs/evidence-so-far.md` ("Why the Lines Fell Short", "Moved Energy", "What a Design Would
  Need").

## Review

Codex (gpt-reserve, medium, 2026-12-25), of this note with spot checks against the discrete base code, the continuous
SPEC, the rescue simulation's results and the large-gain note. Fixed: E1 is now named as lump births at a threshold
(proportional to energy only over a life), with config values cited from the config files; the continuous grass rule is
described on its own terms; the stage-33 reading no longer names E1 as the obstacle; "must come from production" now
includes timing and losses; the 15% figure is attributed to the large-gain note's eight checks; the level-1 chance is
kept at the large-gain note's 0.7%, since this note adds no evidence for that design. A targeted re-review found these
resolved; "most often in the way" was softened to "the main candidate in this reading", and the closing chance sentence
no longer says no rule change could remove the obstacles.
