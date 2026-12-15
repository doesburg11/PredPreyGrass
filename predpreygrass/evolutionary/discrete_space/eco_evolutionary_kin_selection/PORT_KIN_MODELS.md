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

## A second candidate: help by predators whose fertility fades (grandmother help; added 2026-12-15 at the user's suggestion)

**Idea (Williams 1957; Hamilton 1966; Hawkes et al. 1998).** When an animal's own chance of more children is low, energy it keeps is worth little to
it, and the same energy given to a fertile relative is worth a child sooner. The user asked for fertility to fade gradually, with a random element,
not stop abruptly: then an old predator still has some chance of its own child, so giving **may** cost it something (c small but above 0), and a helping
and a non-helping predator of the same age **may** differ in own children. Whether it does is a hypothesis to measure: with stores that are not capped and
births held back by waiting, energy given away could have no effect on the giver's own children. If it does, there is a dilemma, unlike an abrupt end (where an old helper and an old non-helper
both have no own children, close to the easy case).

**Where the value comes from.** Not from more food (check 3 is not met in that sense) but from moving energy from an animal that turns it into
children slowly (old, rarely fertile) to one that turns it into children fast (young, fertile). In the plain energy gift both convert at about the
same rate; here they do not, which is what can lift b above c.

**Rules (all open, choices for a screen). Superseded in part by the later paragraphs: help to newborns rather than to fertile adults (a hypothesis),
recognition through a cue with two help amounts, a shuffled-cue control, and humanlike ageing; those later decisions hold where they differ.**
- Ageing in the KS world: after each birth a predator waits before it can give birth again; the mean wait grows with its age, and each wait is drawn
  at random (for example exponential), so the last birth is never known in advance. Energy above 12 during a wait is kept (no cap in these rules), so
  older predators store energy. Possibly also death of old age, so that stores do not grow without limit.
- Help gene: an onset age (or a threshold on the predator's own expected wait) from which a predator gives a share of its stored energy to predators on
  the 8 surrounding cells that are not waiting; both numbers inherited with mutation both ways. No recognition of relatives.
- Controls: the same giving to a random predator anywhere; newborns on a random free cell; a neutral marker gene.

**Hamilton on paper (heuristic, not the regression b and c).** If a stored unit of energy is worth roughly f(a) times as much to an old predator as to a
fertile one, where f(a) is its own remaining rate of births relative to a young predator, then help pays when r x 1 > f(a), that is once f(a) falls
below r. With ancestry clustering of next-door neighbours near 0.35 (a proxy for r), help would pay from the age at which own fertility has fallen
to about a third, less once relatives' competition is counted. An evolving onset age can be checked against that prediction: a sharper test than
spread alone.

**Lessons from `PredPreyGrass/predpreygrass/non_evolutionary/continuous_space/aging_family_provisioning`** (sections 3-8; fertility there already fell
gradually, from 35 to 50 in human years, with a wait after a failed attempt): post-fertile predators had little surplus to give under frozen policies,
39% of what was offered found no living descendant nearby, and the best gains (+5.6% to +11.5% more children raised) did not replicate. That line used
fixed giving rules and trained behaviour, no help gene and no Hamilton accounting. In the KS world old predators do not slow down and give to whoever
is next to them, which addresses the second problem; whether they store enough is the first thing a screen must show.

**Entry checks, on paper:** 1 cheating pays (old non-helpers keep their small chance of own children): plausible, to be measured as -c < 0; 2 benefit
above cost when rare and common: unknown (if all old predators give, fertile neighbours may already be near 12 and gain less); 3 more food: not met as
such, energy is moved to a better converter; 4 many acts per life: yes once past the onset; 5 strict versus lenient: applicable (onset age and share
evolve); 6 evolving traits and mutation: yes by design; 7 recovery: unknown; 8 control loses help, tests finish: unknown.

**Forecast (subjective):** a screen in which old predators store enough and Hamilton's b and c, measured as regressions, give r x b at least twice c:
about 30%. If it passes, level 1 about 15%, level 2 about 25%. Main risks: too little stored energy, and relatives' competition for prey.

**Newborn survival (measured 2026-12-15 with `explore_life_history.py`: keyed world 100 x 100, trained start, sigma 0.03, newborns of steps 300-1,000
followed to death; policy 43 seed 31 and policy 45 seed 32, one run each, a description only).** About a third of newborns (36%, 35%) die within 35 steps
without ever catching a prey (5 start energy at 0.15 per step lasts about 33 steps); 45% and 44% die within 70 steps; 37% and 36% ever have a child; 1.0
child per newborn on average, 2.7 among those that reproduce. Those that reproduce first give birth at a median of 49-50 steps, have a median of 28-33 steps
between births, and live a median of 206-212 steps (90% die before 417-452). So a newborn's first steps **may** be the largest lever for help (the original grandmother hypothesis: feeding weaned young), but high early death alone does not show
that extra energy there raises reproduction more than it would in fertile adults; it may only postpone death. Hypothesis, to be measured. A first measurement: how a newborn's chance of reaching its first catch,
and of ever reproducing, rises with extra start energy.

**Quantity or quality (the user's question).** If the energy a mother gives each child evolved instead of being fixed at 5, mothers would trade
number against survival of children (Smith & Fretwell 1974). That trade-off alone is within the mother's own offspring (direct fitness), not a dilemma
between relatives. It becomes one when others' help can stand in for the mother's investment: helpers pay, the mother and her young gain, and a
non-helper does better than a helper. Parent-offspring conflict (Trivers 1974) is a kin-selection conflict too, but small in an asexual world where
siblings are near-clones; it would matter with sexual reproduction.

**Recognition (the user's decision, 2026-12-15).** Relatives are recognisable, with no built-in preference: an imperfect cue (for example own children
and grandchildren while near, with errors) is an extra channel the network sees and an input to the help decision. Help to neighbours with the cue and
to neighbours without it are two inherited amounts that start equal; selection decides whether recognition is used, for help or for movement. Control:
the cue shuffled at random. Invaders include non-givers and givers that ignore the cue. As in humans, recognition comes from context (who was born to
whom), not from a genetic tag.
