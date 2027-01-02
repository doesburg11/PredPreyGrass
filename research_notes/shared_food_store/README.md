# Could a shared food store for lean seasons carry cooperation in PredPreyGrass? A paper check (2027-01-02)

**Paper note with a small sum (`check.py`); no world was simulated.** Asked for by the user on 2027-01-02, as an exception to the stop on new cooperation lines. Building anything needs a new decision.

## Conclusion: not as proposed

- **In PredPreyGrass the body is already a very good store.** In the base worlds energy in the body does not spoil, cannot be stolen and costs nothing extra to carry. A predator that stops breeding in time gets through most lean seasons of the
  sum on its own. A store outside the body added nothing until the lean season costs about 20 units of energy (some 130 steps without any food; a birth costs 5), or unless the body can hold only 12.
- **Where a store outside the body does help, sharing it adds little by itself.** If nothing is lost, a store of one's own does slightly better (1.26 against 1.24; 1 is the best predator without a store). If both lose 30%, sharing is 4% better (1.18
  against 1.14), and about 12% in a harsher season, because bad luck is pooled.
- **The clearest gain comes when shared food is better protected than one's own.** With half of an own store stolen or spoiled and nothing of a shared one, sharing gave 16% more (descendants, weighted as below). What the group would then produce
  is mostly *protection*, not food.
- **The dilemma is there on paper, and so is a way to keep cheaters out.** In a group of 5 a cheater reached 1.62 and the storers beside it 1.05, against 1.24 where all store. Barred from the store, a cheater can do no better than 1.
  But one guard gains little: what it uses in 5 to 10 steps.

## The question in four parts

| Question of the proposal | Answer | |
| --- | --- | --- |
| Is stored food worth clearly more than it costs? | **Not by sharing it**: 0 to 4% more than the same food kept by oneself, 12% in a harsh season | the clearest gain comes when own stores are robbed or spoil more than shared ones |
| Does a cheater do better inside a group? | Yes, in nearly all settings in which the store matters | it eats from the store while breeding on, or keeps its surplus |
| Does guarding pay the guard? | Only if guarding is very cheap | what guarding costs was not worked out |
| Can it start when rare? | Not shown: one storer among predators without a store gains at most 3% in one season and loses 11 to 14% where the body has no maximum and the season costs 20; mostly less than with a store of its own | no relatives counted |

The proposal said to stop if any answer is clearly no. None is a proven no. I advise against building it because the first gain is small in most settings and the third and fourth answers are weak.

## The sum

Groups of 5 or 10 go through one autumn and one lean season. Energy numbers are those of the base worlds: birth at 12, the child gets 5, the parent keeps 7. Each predator chooses when to stop breeding, how much to keep in its body, and
whether the rest goes into the store. Whoever is empty eats from the store until that is empty. Everybody, the cheater too, gets its best timing from a small grid. The table shows descendants, weighted by how close they are to their next births.

Groups of 5; the best predator without any store = 1 (rows marked *: no predator without a store survives there, so these are plain values, to be compared within the row only):

| Body holds at most | Lean season costs | Shared food that stays good | All store together | Best cheater among storers | Storers beside it | That cheater, barred | Own store, same loss | Own store, half lost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| no maximum | 10 or 14 | 100% | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| no maximum | 20 | 100% | 0.98 | **1.11** | 0.96 | 1.00 | 1.00 | 0.92 |
| 24 | 10 or 14 | 100% | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 24 | 20 | 100% | 1.14 | **1.23** | 1.08 | 0.78 | 1.16 | 1.07 |
| 12 | 6 | 100% | 1.03 | 1.03 | 1.02 | 0.96 | 1.04 | 1.02 |
| 12 | 10 | 100% | 1.24 | **1.62** | 1.05 | 0.42 | 1.26 | 1.07 |
| 12 | 10 | 70% | 1.18 | 1.18 | 1.13 | 0.82 | 1.14 | 1.07 |
| 12 * | 14 | 100% | 0.53 | **0.98** | 0.32 | 0.00 | 0.54 | 0.32 |
| 12 * | 14 | 70% | 0.45 | 0.42 | 0.35 | 0.00 | 0.40 | 0.32 |

- **The discrete base world has no maximum; the continuous one has 24.** A maximum of 12 would be a change to the world. Upkeep is 0.15 per step, so a cost of 10 is a lean season of 67 steps without any food, or longer with some.
- **Bold:** the cheater does better than a storer in a group where all store. In most other rows it still does better than the storers beside it. Barred, it is shown with the timing it chose for eating from the store; with its best timing it gets 1 (or dies out in the rows with *).
- **An "own store"** is that of one founder and the young it gets during that autumn.
- **Groups of 10** give the same picture, with more room for cheaters (1.83 instead of 1.62 in the row with 10 and 100%).
- **What one guard gains** by barring one cheater, body at most 12, lean season costing 10: 1.6 units of energy in a group of 5, 0.8 in a group of 10 (10 and 5 steps of upkeep; an estimate for small gains, without the cost of guarding). If others guard, a storer gets the same for nothing, so guarding is itself
  something to cheat on.
- **A second run with other random numbers** gave the same picture; most values moved by 0.02 or less. In the rows with * the best cheater moved more where groups are large or the season is harshest.
- **Left out, in favour of storing:** carrying energy may cost something; some predators may be unlucky in the good season (pooling then helps more); leaving the store's food to relatives. **Left out, against it:** filling the store takes trips;
  finding out who stored; who sits at the store cannot hunt; extra survivors compete for the same food in spring. Every predator is assumed to know that the lean season is coming.
- **Scope:** one season, one cheater in one group of storers. Not repeated invasions, half-hearted cheaters or evolution, so no level of cooperation is tested.

## How energy is stored now

| Where | How | A store for later? |
| --- | --- | --- |
| Body | all worlds; no maximum in the discrete base world, 24 in the continuous one | yes, private |
| Prey | eaten at the catch; the hunter gets all of its energy (discrete) or half (continuous) | no |
| Carcasses (`eco_evolutionary_erl_coevolution` and its offshoots, `lineage_rewards`) | lie where the prey fell, eaten in bites, lose energy | hardly |
| Grass | regrows to a maximum; in the grazing worlds what is left standing grows on | the nearest thing; nobody owns it |
| Fruit (`seasonal_exchange`) | gathered ahead of the lean season, carried by each predator | yes, private; giving from it was not shown to cost anything |

A search for words such as store, cache and larder found no world with a store outside the body that predators fill, share or defend. Not every module was read in full.

## What others found

| Source | Finding | Read |
| --- | --- | --- |
| Angourakis, Santos, Galán & Balbo 2015, *Food for all* ([abstract](https://ideas.repec.org/a/taf/yenvxx/v20y2015i4p349-363.html), [model](https://www.comses.net/codebases/4191/)) | The closest model: households store in a common or a private stock. Common storing needs "a significant dependency on the stored food and some degree of external pressure"; some control over who may use it helps, too much harms | abstract and model page only |
| Vander Wall & Jenkins 2003, *Reciprocal pilferage* ([abstract](https://econpapers.repec.org/RePEc:oup:beheco:v:14:y:2003:i:5:p:656-667)) | Animals that hoard and steal from each other look cooperative, but are "driven by the selfish interests of individuals" | abstract only |
| Andersson & Krebs 1978, *On the evolution of hoarding behaviour* ([record](https://scilit.com/publications/0ca4b76936ac180fd0fccd12d5722b7e)) | According to later reviews: hoarding needs the hoarder to have a better chance than others of getting its food back | search summaries only |
| Bowles & Choi 2013, *Coevolution of farming and private property* ([paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC3670368)) | According to summaries: food that is easy to possess and defend went together with *private* property, not sharing | not accessible; search summaries only |

These are consistent with the sum: where food can be stored, keeping one's own is the first thing that pays. None was found to test what this project calls lasting (rare cheaters, introduced again and again, doing worse than neutral newcomers); the full texts may differ.

## What it means

- **Do not build the shared store.** Chance for the proposal as it stood: below 3% (it was given about 5%: the paper check passes 30%, then level 1, which is helping that starts rare, spreads, and lasts while cheaters keep arising, 15%).
- **Forecast against outcome:** passes ~30%; outcome: **not passed**, as a judgement on four weak answers, not as proof that it cannot work.
- **Review** (Codex, gpt-6.2-sol): bookkeeping confirmed. Taken over: "perfect store" and "no better" were too strong, the plain values were misread, and the storers beside the cheater were missing.
- **What is left of the idea is defending food together.** It needs predators that rob each other, a body that holds little, and a guard that gains from guarding. PredPreyGrass has none of the three now.
- **A lesson for the other open idea, defended grazing:** grass left standing *grows*, food in a store or a body does not. Leaving it can therefore bring in more food; a store here only moves food to a later time.

```bash
.conda/bin/python research_notes/shared_food_store/check.py      # numpy only; about 45 seconds on 12 cores; add a number for other random draws
```
