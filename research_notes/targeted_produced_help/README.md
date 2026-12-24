# Help that is both produced by the ecology and aimed at one receiver (2026-12-24)

**Status: a paper comparison, no runs, no code.** Asked for by the user on 2026-12-24 ("do the targeted produced help note"),
after the camp fire gate trial (EvolvedCooperation `ecological_models/camp_fire_gate`, STOP) and the update of
[`../gain_and_dilemma_across_lines/README.md`](../gain_and_dilemma_across_lines/README.md). Building anything needs the
user's approval; new cooperation lines are on hold (PredPreyGrass `CLAUDE.md` section 6).

**Outcome of the grid-model step (2026-12-24): NO-GO, candidate A dropped.** The partial charge of section 4 was run as
rung 17f (EvolvedCooperation `ecological_models/nowak_mechanisms/indirect_reciprocity/ladder/rung17f_partial_charge`,
stage 34 on the site). At gains of +16, +30 and +51% helping became established from none in 11, 17 and 31 of 100 runs
(51 needed) and lasted in 73, 78 and 75 of 100 (80 needed); at +87% (reported only) 31 and 68. Consistent with reputation
in that model needing a larger gain than an upkeep rule plausibly gives; not shown, since the charge also changes stores
and encounters. The step's chance in section 6 (~25%) and its registered GO chance (~20%) were too optimistic. Details in
section 4.

**Question.** In the closed lines, help that the ecology produced was mostly shared by everyone nearby (warmth, a restrained
patch, a called food source), so it could be withheld only by keeping someone away; help that could be aimed at one
receiver (gifts) mostly moved energy. Is there help that is both **produced** (the receiver gains clearly more than the
helper loses, and the population gains, not only the receiver) and **aimed** (the helper chooses the receiver, so a
reputation or memory can decide who is helped)? Keep only candidates with a ratio of benefit to cost of at least 3.

**Short answer.**
- **A correction first.** The updated gain-and-dilemma note said that no line in its table had help both produced and
  aimed. That is too strong: **gifts of partly rotting meat** are aimed, and part of their value is produced (meat that would
  rot is eaten). On paper the ratio was at least 3 and the same carcasses fed about 25% more foragers. That line did not pass on
  its protection (givers became stingy, memory did not keep cheaters out; best result with long lives, still STOP). The
  correction is made in that note too.
- **The trade-off seen in the spoilage designs.** Where the produced part comes from food that would otherwise be lost, the
  same spoilage also lowers what the giver loses, down to nothing at the extreme (rung 18b: giving from a surplus is free,
  no dilemma). Rotting meat worked on paper only in a band (food that rots neither at once nor never).
- **One new candidate clears the ratio of 3, but by a rule we set: help that lowers one receiver's upkeep** (for example
  removing parasites, "grooming"). The cost is paid in the helper's own time or energy, so it does not fall with the
  benefit, unlike spoilage. It acts at every rest, many times per life. It is the aimed counterpart of the camp fire.
  Its ratio is set by the rule, as in the indirect-reciprocity grid model, and its gain to the population is bounded by the
  extra upkeep we let parasites cause.
- **Stage 33 warns about that gain.** In the grid model, with the ratio at 3 and the gain to the population bounded at about
  15 individuals, helping arose from none in 12 of 100 runs and lasted in 56 of 100. A plausible parasite burden might give
  a gain far below the grid model's +230% (a rough hand estimate, section 3A); nothing was tested in between (section 4),
  so it may well miss "arises".
- **The other candidates fall short or need an assumed danger:** help in a partner's catch (ratio at most 8, guess 2 to 6;
  more catching need not mean more predators, section 3), aimed information about food (reduces to the rotting-meat case),
  teaching (few acts per life, gain to the population unclear), guarding (needs an added danger), shared shelter (free or
  rival).
- **Recommendation (for the user's decision only):** no new world. If anything, one cheap step in the grid model first:
  return only part of the created energy (stage 33 removed all of it) to find what gain to the population helping needs at a
  ratio of 3. Only if that gain is within what an upkeep-saving rule can give would the grooming candidate be worth a
  design note.

## 1. The bar

From [`../benefit_needed_vs_found/README.md`](../benefit_needed_vs_found/README.md) (stages 31 to 33 of the
indirect-reciprocity grid model, 320 cells, about 70 decisions per life):

| Yardstick | Bar used here | Source |
|---|---|---|
| Ratio: receiver's gain over helper's loss | at least 3 to arise from none, about 2.5 to last (the tested points, not thresholds) | stage 32 |
| Gain to the population (world of helpers against world of defectors) | not known; at a ratio of 3, a gain bounded at about 15 individuals (95 against 97) gave arising in 12 of 100 and lasting in 56 of 100; the unbounded gain (+230%, grid full) gave 190 of 200 and 99 of 100 | stage 33, stage 31 |
| Decisions per life | many; about 70 in the grid model, a diagnostic kept helping with at least 5% of acts seen | benefit note, section 4 |
| Dilemma | the helper pays a cost at the level of helping reached | framework |

"Produced" here means the population gains, not only the receiver: the help brings in more food or lowers upkeep
([`../kin_help_that_saves_energy/README.md`](../kin_help_that_saves_energy/README.md) section 2: in PPG nearly all energy eaten
goes to upkeep, so these are the two routes). "Aimed" means the helper chooses one receiver, so standing can decide it.

## 2. Earlier designs, sorted by both properties

| Design | Aimed? | Produced? | Ratio | Gain to the population | Acts per life | Outcome |
|---|---|---|---|---|---|---|
| Gifts of energy (rescue, two foods, specialists, kin gifts) | yes | no (moved) | 1 to 3; rescue 4.4 to 5.1 when common | about 0 to +3.5% | 1.3 to 3.6 | not passed |
| Surplus above a store cap (IR rung 18b) | yes | partly (spoilage avoided) | 1.2 to 1.33, or free help | 0.2 to 0.33 energy per unit of real cost | - | not passed at the screen |
| **Partly rotting meat** (calculation; evolving screens) | **yes** | **partly** (meat that would rot is eaten) | **at least 3** in a band | **+25%** foragers, on paper | 2 to 4; 25 to 43 with long lives | not passed: givers stingy, never-givers back; long lives held 94 to 105% of the start at 60-day partnerships but came and went, about a third cheaters |
| Camp fire | no (all at the fire) | yes (upkeep saved) | r x b over c 0.6 to 0.9 (between relatives) | +26 to 27% predators | every rest | arose and lasted over a 1.36-fold range of cost (1.5 needed) |
| Camp fire gate | partly (by exclusion) | yes | as the camp fire | not measured separately | every rest | STOP; refusing gave the judge almost nothing on paper |
| Food calls | no (all in hearing range) | yes (food never runs out in that model) | - | 14.2 times the food eaten | many | calling stayed a minority of about 6% |
| Restrained grazing | no (the patch) | yes | - | restrainers alone 137 against 28 to 30 (PPG map) | every step | not stable against milder over-grazers |

Numbers from the benefit note (sections 3 and 6), the gain-and-dilemma note (section 2) and the lines' RESULTS.md files named
there.

So the only earlier design that was both aimed and partly produced is rotting meat, and its produced part came from
spoilage. Its failure was in the protection, with few acts per life (2 to 4); with 25 to 43 acts it held far better but
not by the bar.

## 3. New candidates

### A. Help that lowers one receiver's upkeep ("grooming", parasite removal)

- **Ecology:** predators carry a load (for example parasites) that raises upkeep by a share φ while not removed. A helper
  spends time or energy k on one chosen receiver; the receiver's extra upkeep is removed for T steps. Removing one's own load
  is not possible (or costs more), so the help is aimed and has a cost.
- **Ratio:** b = φ × 0.15 × T energy (PPG upkeep 0.15 per step). With φ = 0.3 (the camp fire's saving, within the 6 to 53%
  reported for huddling animals) and T = 10, b = 0.45, so the ratio is at least 3 if k is at most 0.15 (one step of upkeep).
  **The ratio is set by φ, T and k, that is, by us**, as in the grid model. The ecology decides only what follows from it.
- **Saturation:** a receiver already groomed gains nothing, so the ratio is high for an ungroomed receiver and falls to 0
  for a groomed one. Helpers that choose receivers who need it keep the ratio; helpers that groom at random waste help.
  This is a second thing to aim, besides standing.
- **Gain to the population:** if all groom, upkeep falls by at most φ / (1 + φ), about 23% at φ = 0.3, before the cost of
  grooming. At a ratio of 3 each act costs a third of what it saves, so the net saving depends on how often predators groom
  and how well they cover those who need it. As a rough hand estimate only, using the camp fire's +26 to 27% predators at a
  30% saving (gain-and-dilemma note, section 2) as a guide, perhaps +15 to 20% predators. A gain like the grid model's would need a load that
  doubles upkeep or more (φ at least 1), which is a large effect set by hand.
- **Why the route matters, in a textbook model (not PPG):** in a Lotka-Volterra model with logistic prey, predator numbers at
  equilibrium are P* = (r / a)(1 − m / (e a K)) (r: prey growth rate, K: prey capacity, a: attack rate, e: conversion, m:
  predator upkeep or death rate). Where predators persist (m < e a K), lowering m raises P*. Raising a (help with catching)
  raises P* only while the equilibrium prey level is above half the capacity, and lowers it otherwise. So, in this model,
  saving upkeep raises predator numbers without condition, while raising the catch does so only in part of the range.
  Whether PPG behaves the same was not checked.
- **Acts per life:** every rest, many per life; the protection can act before a cheater has reproduced (entry check 4).
- **Dilemma:** a predator that is groomed but does not groom saves k: yes, as long as k is a real cost (time taken from
  foraging, not rest time that has no other use; otherwise it is free help, no dilemma).
- **Status:** clears the ratio of 3 by design. The open question is the gain: at about +15 to 20% it is close to stage 33's
  bounded gain, where helping rarely arose.

### B. Help in a partner's catch

From [`../kin_help_that_saves_energy/README.md`](../kin_help_that_saves_energy/README.md) section 4: a neighbour that joins
makes a catch certain, pays k and gets no share. Ratio at most 8 (q = 0.5, prey worth 5, k = 0.3), lower if the missed prey
would have been caught later by someone else; 2 to 6 was the guess. Aimed: yes, if the helper chooses whose hunt to join. By
the textbook model above, more catching need not mean more predators. Earlier joint hunts in PPG were reported as consistent with
mutual benefit (pair hunting of deer; in the GIF hunt, refusing would have paid in 0.09% of encounters; PredPreyGrass
`CLAUDE.md` section 1). **Below
or near the bar; not kept.**

### C. Aimed information about food

Telling one partner where food is. Produced only if the food is more than the finder can eat before it is lost (a large,
perishable carcass); then it is the rotting-meat case without the carrying, with the same trade-off: the more surely the
surplus would rot, the less the finder loses by telling, down to free help. If the food is not a surplus, telling moves it.
Broadcast calls (`food_calls`) stayed a minority of about 6%. **Not a new candidate; it reduces to rotting meat.**

### D. Teaching a skill to one pupil

Produced (the teacher keeps the skill) and aimed (one pupil). But acts per life are few (a pupil is taught once or a few
times), so a protection by standing has few chances to act (entry check 4); the gain to the population runs through the
catch rate, which by the textbook model above need not raise predator numbers; and the size of the skill gain would be set by
us. **Not kept.**

### E. Guarding a resting or eating partner

Needs an added danger to predators whose size we would set: the assumed survival benefit of Kanwal & Gardner again (as
dropped in the kin note, section 6). PPG predators have no danger besides starvation. **Not kept.**

### F. Sharing a shelter with one partner

If the shelter has room for two, letting one partner in costs nothing once it is built: free help, no dilemma. If room is
short, the place is moved, not produced. Shelter for many is the camp fire again. **Not kept.**

## 4. The decisive unknown: how large a gain helping needs at a ratio of 3

Candidate A gives the grid model's ratio by design but a gain to the population that we set through φ. What the grid
model shows so far, all at 320 cells:

| Ratio | Gain to the population (helpers against defectors) | Arises from none | Lasts |
|---|---|---|---|
| 3 | +230% (grid full; stage 31) | 190 of 200 | 99 of 100 |
| 3 | bounded at about 15 individuals (95 against 97; stage 33) | 12 of 100 | 56 of 100 |
| 2 | +136% (stage 32) | 5 of 100 | 37 of 100 |
| 1.5 | +15% (stage 32) | not run | 0 of 100 |

Between a bounded gain and +230% at a ratio of 3 nothing was tested. If helping needs most of that gain to arise, no
upkeep-saving rule with a plausible load gets there (+15 to 20% at φ = 0.3; about +100% only if parasites double upkeep).
If a gain of +20 to 50% is enough, candidate A is worth a design note. One cheap way to find out, in the grid model itself:
return a share of the created energy (stage 33 collected all of it from bystanders; collect half, a quarter, ...) and
record arising and lasting against the measured gain. This would be a rung of the indirect-reciprocity ladder, not a new
line, but it still needs the user's approval under the stop.

**Done (2026-12-24, rung 17f, approved by the user, registered, run once): NO-GO.**

| Ratio | Gain to the population | Arises from none | Lasts |
|---|---|---|---|
| 3 | +87% (share 0.5, reported only) | 31 of 100 | 68 of 100 |
| 3 | +51% (share 0.6) | 31 of 100 | 75 of 100 |
| 3 | +30% (share 0.7) | 17 of 100 | 78 of 100 |
| 3 | +16% (share 0.8) | 11 of 100 | 73 of 100 |

Arising rose with the gain but stayed far from most runs even at +87%; lasting stayed at 68 to 78 of 100 at every partial
share (not registered: it did not rise with the gain; one plausible reading is that the charge itself, not the size of the
remaining gain, wears helping down, untested because share and gain change together). As registered, candidate A is
dropped and the search stays closed. Details: EvolvedCooperation
`ecological_models/nowak_mechanisms/indirect_reciprocity/ladder/rung17f_partial_charge/RESULTS.md`.

## 5. The eight entry checks for candidate A

| Check | Candidate A: aimed upkeep-saving help |
|---|---|
| 1 Cheating pays at the level reached | met while k is a real cost; unknown at the level reached |
| 2 Ecology produces a benefit above the cost, rare and common | **partly**: the size (φ, T) is set by a rule, as the camp fire's warmth; saturation lowers it when common and grooming is not aimed at need |
| 3 More food, not moved food | would be met in the proposed model if lowering upkeep lets the same prey support more predators (size bounded by φ); untested |
| 4 Protection acts often | met: every rest |
| 5 Strict at least as good as lenient | unknown |
| 6 Evolving traits, half-helpers, mutation | must be in any first screen (grooming effort and strictness evolving) |
| 7 Protection can recover | unknown; in the rescue-gift check a design flaw left standing unable to recover once nobody was in good standing (repaired in a pilot: 1 of 28 runs) |
| 8 Control loses helping, tests finish | unknown; the shuffled-standing control must lose helping also with newborns next to their parent |

## 6. Chances (my judgement, for the user's decision only)

- A candidate that clears the ratio of 3 on paper: **met for A, but only by a rule we set**. Whether the user counts a load
  rule as "produced by the ecology" is the same decision as for the camp fire's warmth rule (accepted on 2026-12-22).
- The grid-model step of section 4 shows that a gain of +50% or less is enough for helping to arise in most runs at a ratio
  of 3: **~25%**. This is a guess about an interpolation the results do not cover: the bounded gain gave 12 of 100, the
  unbounded +230% gave 190 of 200, nothing is known in between.
- If so, a design for A passes the eight checks on paper ~40%; a screen reaches level 1 with a dilemma (cooperation starting
  rare arises and lasts while defectors keep arising; inside a mixed group a defector does better) ~25%; a port to PPG
  reaches it ~30%. Overall, level 1 in PPG **about 1%** (0.25 x 0.40 x 0.25 x 0.30, about 0.75%). These are conditional
  judgements multiplied along the chain, not an estimated joint probability.
- The likeliest outcome of the grid-model step is that a gain much larger than an upkeep rule plausibly gives is needed.
  That would still be informative: it would say that in this model reputation needs help that creates a lot, and that
  aimed help in a prey-regulated world is unlikely to provide it.

## 7. Limits

- The ratios and gains for candidate A are hand calculations on PPG's upkeep (0.15) and the camp fire's measured gain; nothing
  was run. The Lotka-Volterra argument is a textbook model, not PPG; PPG's regulation by energy, starvation and births may
  behave differently.
- The bar comes from one grid model; its gain to the population is capped by its 320 cells, and its measures are not on the
  same scale as PPG's.
- Grooming and parasites are a label for "aimed help that lowers upkeep"; no figure for their energy value in foragers was
  looked up here. Social grooming in primates is commonly linked to hygiene and to bonds, but its energy value is not used.
- The search for candidates was a reading of this project's notes, not a literature search.

## Review

Codex (gpt-reserve, medium, 2026-12-24) checked the numbers against the benefit note and the kin note, the arithmetic of
section 3A and the wording. The arithmetic was right (b = 0.45, about 23%, the equilibrium formula and the half-capacity
condition). Fixed: the net gain from grooming now depends on how often it happens; the Lotka-Volterra claim is limited to that
model and to persisting predators; the +15 to 20% is marked as a hand estimate with its source; check 3 made conditional;
the 25% labelled as a guess about an untested interpolation; the overall chance shown as a product of conditional
judgements; the joint-hunt claims attributed to their source.

## 8. Sources

- [`../benefit_needed_vs_found/README.md`](../benefit_needed_vs_found/README.md) (sections 1, 3, 4, 6): the bar and the
  earlier designs.
- [`../gain_and_dilemma_across_lines/README.md`](../gain_and_dilemma_across_lines/README.md) (section 2, section 4 after the
  gate trial).
- [`../kin_help_that_saves_energy/README.md`](../kin_help_that_saves_energy/README.md) (sections 2, 4, 6): routes to a gain,
  help in catching, dropped ideas.
- [`../forager_nonlinear_food_value/README.md`](../forager_nonlinear_food_value/README.md) (section 9 and the spoilage
  findings): rotting meat, rung 18b.
- EvolvedCooperation `ecological_models/camp_fire_screen/world.py` (UPKEEP 0.15, SAVE 0.30) and `RESULTS.md`;
  `ecological_models/camp_fire_gate/RESULTS.md`; `ecological_models/rotting_meat_exchange/RESULTS.md`;
  `.../indirect_reciprocity/ladder/rung17d_benefit_threshold/RESULTS.md`, `.../rung17e_moved_benefit/RESULTS.md`.
- PredPreyGrass `CLAUDE.md` section 1 (joint harvest, inherited cheaters) and section 6 (rotting meat with long lives).
