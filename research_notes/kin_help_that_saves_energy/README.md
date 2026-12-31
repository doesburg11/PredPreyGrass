# Can help produced by the ecology pay among fertile predators? A paper design note (2026-12-22)

**Status: paper only.** No code was written and nothing was run; the numbers are hand calculations on stored results. The kin line stays closed
(2026-12-16). Reopening it needs the user's approval; this note only proposes.

**Outcome (2026-12-22):** the user accepted the warmth rule and approved the screen of candidate A. **Not passed, closed**: helping arose, stayed and was lost in
both controls at fuel costs over a factor 1.36 (1.5 needed). Predators that follow warm camps went with the narrow range. Closure confirmed by the user on 2026-12-22. Details: EvolvedCooperation
`ecological_models/camp_fire_screen/RESULTS.md` (branch `claude/wonderful-keller-7qkkp9`). The text below is as written before the screen.

**Later (2026-12-31):** the framework's full level test at one fuel cost passed (level 1 with a dilemma at cost 1.90; EvolvedCooperation
`ecological_models/camp_fire_level_test/RESULTS.md`). Whether the rule could work in PredPreyGrass was then checked on paper:
[`../camp_fire_in_predpreygrass/README.md`](../camp_fire_in_predpreygrass/README.md) (not as it is; with camps added, not shown).

## Short answer

- **Two candidates, one worth a cheap screen.** Candidate A is a **shared camp fire**: a predator pays energy for fuel, and everyone resting in
  its camp loses less energy. On paper r x b is 3.6 times c, and 2.7 times after counting competition between relatives. Two inputs carry this
  and are assumed, not measured: about six camp-mates, and competition that spreads wider than the camp.
- **Candidate B, help in catching prey,** is at best near the bar. Not recommended.
- **Why A differs from the failed gifts.** A gift moves energy to one receiver, so it was worth 1 to 3 times its cost. Warmth saves energy, and
  one contribution serves everyone in the camp.
- **Recommendation:** keep the kin line closed and approve at most one theory screen of A, outside PredPreyGrass, with a hard stop. Chance that
  it passes: about 20%. Chance of level 2 in PredPreyGrass in the end: about 3%; of level 1: about 1 to 2%.
- **A decision for the user comes first.** How much warmth a unit of fuel gives would be set by us, like PPG's upkeep. If that counts as an
  assumed benefit, A fails entry check 2 and this note has no candidate.

## 1. What help has to reach

b is the summed gain of all receivers, c the helper's net loss, r the relatedness of receivers, r_c the relatedness of those who compete for the
same prey. As in `PAPER_M1.md` (kin branch), help pays if **b (r - r_c) > c (1 - r_c)**.

| Situation | r | r_c | b/c needed | with a 1.5 margin |
|---|---|---|---|---|
| Neighbours within 3 cells, competition ignored | 0.30 (measured, M0) | 0 | 3.3 | 5 |
| The same, competition counted | 0.30 | 0.21 (measured in the larger KS-03 world) | 8.8 | 13 |
| Neighbours within 5 cells, competition counted | 0.24 (KS-03) | 0.21 | 26 | 40 |
| Camp, wide foraging (candidate A) | 0.30 (**assumed**) | 0.10 (**assumed**) | 4.5 | 6.8 |

The third row matters: **reaching more neighbours by reaching further does not work**, because relatedness falls to that of the competitors.

## 2. Why gifts failed, and what is left

In PPG a birth costs the parent what the child receives, and a starved predator has almost nothing left. So nearly all energy that predators
eat goes to **upkeep** (0.15 per step). This is a reading of the rules, not a test. Help can then raise the number of predators in two ways:
**bring in more prey** or **lower upkeep**. Gifts do neither, which fits the 0.7 to 1.2% more predators in `rescue_gift_simulation`.

The literature points the same way. By their abstract, Van Dyken & Wade (2012) find that help that adds resources or uses them more
efficiently is favoured most under **strong** local competition, and help with survival or fecundity under **weak** competition. Lehmann (2007)
finds that help to relatives in later generations escapes competition with the helper. Kanwal & Gardner's help is survival help, by a set rule.

**No earlier line tested lower upkeep for neighbours.** A word search of the notes in PredPreyGrass, the archive, EvolvedCooperation and
human-cooperation-site (fire, hearth, shelter, burrow, huddling, upkeep) found only refuges for prey, trees as hiding places, and energy-saving
genes that help their bearer.

### The catch: the helper warms itself too

Let one contribution cost k and save g for each camp member, helper included, with n others in the camp. Then **c = k - g** and **b = n g**.

- Below k = g, helping pays the helper: mutual benefit, no dilemma.
- Above k = g x [1 + n (r - r_c) / (1 - r_c)], relatedness is too weak.
- **Only the band in between is costly help that can spread.** Near its lower edge b/c is large only because c is almost nothing.

| Setting | n | r, r_c | Band of k/g |
|---|---|---|---|
| M0 world | about 2.5 (guess; 1.1 to 1.6 adult-newborn pairs per animal within 3 cells) | 0.30, 0.21 | 1 to 1.3 |
| Camp, competition as local as in KS-03 | 6 | 0.30, 0.21 | 1 to 1.7 |
| **Camp, competition over a wider range** | 6 | 0.30, 0.10 | **1 to 2.3** |
| Camp, camp-mates less related | 6 | 0.15, 0.10 | 1 to 1.3 |

This is also the main warning. `joint_harvest_screen` had the same structure: where joint work held, 481 of 513 settings had no dilemma, and the
rest lay in bands too narrow to be robust (0 of 1,350).

## 3. Candidate A: a camp fire, with wide foraging

- **Goal:** level 2 with a dilemma first, then level 1. Relevant because it would be the first benefit in this project that comes from saving
  energy, not moving it.
- **How:** predators rest at a camp part of the time and hunt over a wide range. Resting in the cold costs extra upkeep. Each predator has an
  inherited, continuous amount of fuel it brings, at a cost in energy. Fuel warms everyone in camp, with a ceiling. No recognition: newborns
  start in the mother's camp and sometimes move. Regulation stays with prey and starvation.
- **Invaders:** predators that bring nothing, half-helpers, and movers that go to warm camps.
- **Controls:** the same fuel warms a random camp; newborns start in a random camp.
- **Chance:** theory screen passes ~20%; if so, a PPG port shows r x b clearly above c ~40%; then level 2 ~35% and level 1 ~20%. Overall level
  2 ~3%, level 1 ~1 to 2%.
- **Where:** screen in EvolvedCooperation (`ecological_models/camp_fire_screen`, CPU only). A port here only after a separate approval.

**Estimates** (upkeep 0.15; warmth saves at most 30%, a choice that falls within the 6 to 53% reported for huddling animals, not a figure for
fire; n = 6; k = 1.5 g):

| Quantity | Per step of full help | Source |
|---|---|---|
| g, saving per camp member | 0.0064 | 0.30 x 0.15 / 7 |
| **c**, net cost to the helper | **0.0032** (2.1% of upkeep) | k - g, with k set by hand |
| **b**, summed over 6 others | **0.039** | n g |
| b/c | **12** (4.5 needed, 6.8 with margin) | |
| **r** | **0.30** (r_c 0.10) | assumed for a camp |
| r x b against c | 3.6 times | |
| the same with competition counted | 2.7 times; 1.4 times if r_c is 0.21 | section 1 |
| predators on the same prey if all help | about +31% | net upkeep 24% lower |

These are in energy, assuming that a unit of energy is worth the same to helper and receiver. That is roughly what the gift screens suggest.

**Would such a small cost be visible?** Probably. In the 200 x 200 world, a gene that saved its bearer 2% of energy rose from about 0.50 to 0.66 in
2,000 steps. A cost of about 2% should therefore be selected against measurably there. In M0's world of 75 predators this is unknown.

**What would sink it:**
1. The band is too narrow once k varies, as in joint harvest.
2. Relatives who share a camp also hunt the same prey, so r_c rises towards r.
3. Movers follow warm camps and lower r.
4. One fire is enough: past the ceiling extra fuel saves nothing, and helping settles low.

## 4. Candidate B: help in catching prey

- **Goal:** level 2 with a dilemma, from more prey caught.
- **How:** a predator alone catches with chance q; a neighbour that joins makes the catch certain, pays k and gets no share.
- **Estimates:** r 0.33 for next-door neighbours, r_c 0.21, so b/c must be 6.6 (10 with margin). With q = 0.5 and a prey worth 5, b is at most
  2.5 energy. With k = 0.3, c is at least 0.3 and **b/c at most 8**. It is lower if the missed prey would have been caught later, by the helper
  or by a neighbour; 2 to 6 is my guess.
- **Chance:** screen passes ~7%; level 2 overall ~1%.
- **Where:** same place as A. Not recommended: the extra food is doubtful, one helper is enough (so help saturates), and earlier joint hunts
  were consistent with mutual benefit.

## 5. The eight entry checks

| Check | A: camp fire | B: catch help |
|---|---|---|
| 1 Cheating pays at the level reached | met inside the band only (k > g); unknown at the level reached | likely (k paid, no share); unknown at the level reached |
| 2 Ecology produces a benefit above the cost, rare and common | **partly**: number of receivers, r and births from the world, heat per unit of fuel set by us; falls once the fire is at its ceiling | partly; falls when common |
| 3 More food, not moved food | met in effect: the same prey feeds more predators | unknown: perhaps only an earlier catch |
| 4 Protection acts often | by place, every rest period | by place, every hunt |
| 5 Strict at least as good as lenient | not applicable: help is unconditional | not applicable |
| 6 Evolving traits, half-helpers, mutation | must be in the first screen, camp-leaving included | must be in the first screen |
| 7 Protection can recover | unknown; relatedness by birth place renews itself, help must come back by mutation | the same |
| 8 Control loses help, tests finish | unknown; growth of a rare lineage over 5 generations was feasible in M0 | unknown |

## 6. Considered and dropped

| Idea | Why |
|---|---|
| More energy gifts (infants, hungry, starving) | b/c 1.0 to 2.9 against 8.8; a rescue gained about 2.3 descendants per extra infant weaned, about 15 needed |
| Guarding young or adults against a danger | needs an added danger whose size we would set: the assumed survival benefit of Kanwal & Gardner again |
| Tending grass so that prey increase | the gain spreads over many cells, where r (0.24) is close to r_c (0.21): b/c of about 26 needed |
| Calling others to food | `food_calls`: callers stayed a minority of about 6% |
| A lasting shelter instead of a fire | the same calculation as A; the builder uses it most, so closer to mutual benefit. A later variant, not a separate candidate |

## 7. Recommendation

1. **Decide first** whether a fixed rule for heat per unit of fuel is acceptable as "produced by the ecology". If not, stop here.
2. **If yes, approve one theory screen of A only**, hard stop after it. It must have evolving fuel and evolving camp-leaving from the start, and
   **measure** r, r_c and n. Proposed bar, to be fixed in a registration: r x b at least 1.5 times c after competition, with c above 0, over at
   least a **1.5-fold range of k**, and help lost in both controls. (With that margin the estimates in section 3 give a 1.9-fold range, so there
   is little room: with r_c at 0.21 it would be 1.46-fold, just below the bar.)
3. **If it misses that range, close it without tuning.** Then neither moving nor saving energy by place would have given a robust dilemma here.

The likeliest outcome is a miss. The screen is still informative: it tests whether a benefit shared by many can do what gifts could not.

## 8. Limits

- r, r_c and n for a camp are assumptions; r_c comes from another world than r, and the formula is a simplification (weak effects, additive).
- The main papers could not be opened from this session. Van Dyken & Wade, Lehmann, Twomey, Henry and Gilbert are cited from abstracts and search
  extracts only; read them in full before any registration.
- No usable figure for the energy cost of firewood was found, so k is not tied to human data. In one study, metabolic rate in a cold night
  with too little cover was 129 to 132% (reference level as given in a search extract, not checked). Aboriginal Australians sleeping in the
  cold did not raise theirs.
- The chances are my judgement. The Codex second opinion has not been done.

## Sources

**Project.** On branch `research/kin-selection-ks00-02`, under `predpreygrass/evolutionary/discrete_space/`: `eco_evolutionary_kin_selection/`
(`GOALS_KIN.md`, `PORT_KIN_MODELS.md`, `RESULTS.md`), `kin_selection_small_world/` (`PAPER_M1.md`, `RESULTS.md`, `data/nv`),
`kin_selection_helpless_young/RESULTS.md`. On main: [forager comparison](../forager_nonlinear_food_value/README.md),
[Hamilton calculation](../kin_selection_hamilton/README.md). EvolvedCooperation: `ecological_models/level1_kg`, `joint_harvest_screen`,
`food_calls`. human-cooperation-site: `docs/evidence-so-far.md`.

**Literature.**
- Van Dyken & Wade 2012, [Origins of altruism diversity I](https://pubmed.ncbi.nlm.nih.gov/22834747/)
- Lehmann 2007, [The evolution of trans-generational altruism](https://serval.unil.ch/notice/serval:BIB_F5C8E7D1A2F3)
- Twomey 2014, [How domesticating fire facilitated the evolution of human cooperation](https://philpapers.org/rec/TWOHDF): treats the camp fire as
  costly to maintain and open to free riders
- Henry and others, [Towards an understanding of the costs of fire](https://www.sciencedirect.com/science/article/abs/pii/S1040618218301538): fuel
  is very costly where wood is scarce
- Gilbert and others 2010, [One for all and all for one](https://eprints.gla.ac.uk/44896): huddling saves 6 to 53% of energy
- [Metabolism and temperature of Arctic Indian men during a cold night](https://scilit.com/publications/3a0d13fb3649f85fa424416840e3a634);
  [Cold adaptation in Australian Aborigines](https://scilit.com/publications/7d227c6c98b95d2ccc8576f747819cc7)
- Taylor 1992, on competition between relatives cancelling the gain from local help: cited through the project notes
