# Kin selection that worked elsewhere, and what a port into PredPreyGrass would need (paper only, 2026-12-15)

Asked by the user: compare the two ecological models in which costly help spread in EvolvedCooperation with PredPreyGrass, using Hamilton's
definitions (`KS04_HAMILTON.md`). No code, no runs. Revised after a Codex review the same day.

## The two models

| | Kanwal & Gardner (2022) | Alizon & Taylor (2008) |
| --- | --- | --- |
| Where in EvolvedCooperation | `ecological_models/density_dependent_dispersal` | `ecological_models/nowak_mechanisms/kin_selection/ladder` (step 5) |
| Result there | from a start with no helping, under recurrent mutation (about 1% of offspring get a new value each generation): endpoint reached in 10/10 runs in two settings; shuffle control 0/10. Read there as *consistent with* kin selection | from a low-helping start with standing variation: 20/20 runs at b/c 14; control 0/20. Read there as *consistent with* kin selection |
| What the control changes | all juveniles shuffled over patches: removes patch relatedness, but also changes genotype mix, competition and dispersal evolution | gifts spread over the whole population: removes relatedness of recipients, but also the local fecundity boost of a helping patch |
| From rare? | not a single rare lineage (the write-up says so) | not a single rare lineage |
| Help act | a juvenile's z lowers its own survival and raises patch-mates': survival chance 0.5 + 0.5 (1 - z) x zbar (patch mean of z, self included), times a patch factor U(0.5, 1) | a breeder pays c x h of its own birth rate and gives b x h, shared equally among its patch-mates |
| Size of the act | depends on the resident helping level and the patch's make-up | **b = 0.07, c = 0.005: b/c 14**; at b/c 3.5 help was disfavoured, as the theory predicted |
| Genes | helping z and **two dispersal genes**, all evolving; clonal | helping h; clonal; a neutral marker for relatedness |
| Why relatives meet | limited dispersal | offspring stay home while the patch is at most half full |
| How competition is handled | a fixed number of breeders per patch, recruited from residents and immigrants (no empty sites); dispersal evolves. Fixed dispersal also reached the endpoint in every run, so density-dependent dispersal is not shown to be needed | **empty sites**: a helped patch fills free sites |
| r | not recorded in that module's outputs | about 0.15 (patch, from the neutral marker; theory 0.1466) |
| Ecology | no food, no energy, no movement | no food, no energy, no movement |

## What can be taken from them, and what not

- **Common to both:** a help gene (one number), clonal inheritance with recurrent mutation, help to whoever shares the patch (no recognition), offspring
  that often stay near relatives, and a control that removes relatedness of recipients (each also changing other things).
- **Not common:** the size of the act (b/c 14 is Alizon & Taylor's; Kanwal & Gardner's effect depends on the population state) and the way competition
  between relatives is handled (empty sites in one, fixed breeders with evolving dispersal in the other). So there is no single shared recipe for
  avoiding cancellation; there are two different routes.
- **What neither shows:** spread of a single rare lineage, or a control that changes relatedness only. A port cannot inherit evidence for the
  stronger target (level 1 as defined in CLAUDE.md) from them.
- In both, the act's size is a parameter of the act; Hamilton's b and c would follow from it and the ecology. The user's rule (b and c from the
  ecology, not set by hand) can be met in that sense: the act is fixed, b and c are measured as regressions.

## A port: candidates, all open

| ingredient | from | in PredPreyGrass |
| --- | --- | --- |
| help gene h, clonal, recurrent mutation both ways | both | a new inherited number per predator, next to its network |
| help reaches whoever is near, no recognition | both | predators on the 8 surrounding cells |
| an act that creates value | Alizon & Taylor's b/c 14 is a parameter | **open.** An assisted catch: a catch succeeds with chance q alone and always with an assisting neighbour, who pays some energy and gets nothing of the prey. Its mechanics depend on q and the cost (q = 0.5 and a cost of 0.2-0.5 energy give about 5-12 for a 5-energy prey; q = 0.9 gives 1-2.5). Prey energy varies (the predator gains the prey's current energy), always succeeding with help and the cost are further choices, and a saved catch may only be one made earlier. So neither the ratio nor extra food is established |
| relatives' extra offspring are not just at relatives' cost | either model's route | **open.** In PredPreyGrass space is plentiful (about 1,250 predators on 40,000 cells) and prey is what is limited; KS-03 begins to describe how local that competition is |
| controls | both, KS-02 | help to a random predator anywhere; newborns on a random free cell. Each also changes other things, so a separation would again be *consistent with*, not proof |
| measures | Price / Queller | the gene's frequency over time, plus -c, b and r as regressions at every census |

Departures from Codex's plan this would bring: the catch rule (or another value-creating act) changes the original ecology, and the help gene is a new
trait outside the network.

## Entry checks (CLAUDE.md section 3), on paper

1. Cheating pays at the level reached: **unknown** (a non-assister avoids the cost of assisting, but its lifetime advantage must be measured as -c < 0).
2. Benefit clearly above cost when rare and when common: **unknown** (one assist per catch is enough, so help may saturate when common).
3. More food, not moved food: **unknown** (a saved catch may only be an earlier catch).
4. Acts many times per life: **unknown** (opportunities arise at every nearby catch; how many paid acts per life is not known).
5. Strict helpers do at least as well as lenient ones: **applicable and unknown** (h is continuous; high and low h compared with errors).
6. Evolving trait, half-hearted cheaters and mutation from the first screen: **met by design** (h continuous and mutating).
7. Protection that ran down can recover: **unknown** (mutation restores variation; whether help spreads again is the test itself).
8. Control loses help and tests finish in time: **unknown**.

## Forecasts

These are subjective forecasts, not results, based on how earlier lines went (most failed at checks 2 and 3, or on competition between relatives).
- A port with an assisted catch passes a screen in which Hamilton's b and c are measured as regressions and r x b is at least twice c: about 25%.
- If it does, level 1 (help starts rare, spreads and lasts while non-helpers keep arising): about 10%; level 2 (once common, rare non-helpers are
  selected out): about 20%.
