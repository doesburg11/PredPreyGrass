# Does copying the majority help cooperation? Three papers that seem to disagree (2027-01-01)

**Paper note: nothing was simulated.** Asked for by the user on 2027-01-01, after a search for cultural-learning simulations
this project had not read.

**Conclusion: no-go for PredPreyGrass; a test in the simple model is worth doing** (the second half changed the same day, see below).

- The papers hardly contradict each other. Copying the majority (conformism) helps cooperation when a cooperative group
  already exists **and** whole groups replace each other. It hinders cooperation that has to start without such a group.
- So it is a candidate for "lasts" (level 2: once cooperation is common, defectors do not spread), and it works against
  "arises" (level 3: cooperation rises from rare).
- In these papers the help depends on one group taking another's place. PredPreyGrass has no such groups, and adding them by
  hand would put in the benefit of cooperation that the project wants the ecology to produce.

## The papers

| | Guzmán, Rodríguez-Sickert & Rowthorn 2007 | Molleman, Quiñones & Weissing 2013 | Molleman, Pen & Weissing 2013 |
| --- | --- | --- | --- |
| Journal | *Evol. Hum. Behav.* 28:112-117 | *Evol. Hum. Behav.* 34:342-349 | *PLoS ONE* 8:e68153 |
| Strategies | cooperate, defect, cooperate and punish | cooperate, defect | cooperate, defect |
| Punishment | yes, can be switched off | no | no |
| Who copies the majority | some individuals, always; the learning rule is inherited and evolves | everyone, in a fixed share of learning events | everyone, in a fixed share of learning events |
| Majority of what | the whole group | three sampled members | the frequency in the group |
| How groups compete | war: the winner splits and takes the loser's place | replacement, or contagion (single individuals copied from a better group) | contagion only |
| Start | **one whole group** of punishers who copy the majority, 127 groups of defectors | **one whole group** of cooperators; separately, **no** cooperators, with innovation | **one** cooperator |
| Groups | 128 groups of 4 to 1,024 | 50 groups of 20 | 10 to 200 groups, 1,000 individuals |
| Comparison | conformism off, punishment off, both off | random copying and leader copying in the same share | random copying in the same share |

Guzmán's model is Boyd, Gintis, Bowles & Richerson (2003) with inherited learning rules, births and deaths added. This project
rebuilt Boyd's model in `EvolvedCooperation/ecological_models/altruistic_punishment`.

## What they found

**Guzmán 2007.** Share cooperating, read by eye from Figure 1A (about ±0.02; mean of 20 runs, years 1,001-2,000):

| Group size | 4 | 8 | 16 | 32 | 64 | 128 | 256 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Conformism and punishment | 0.88 | 0.88 | 0.88 | 0.94 | 0.90 | 0.93 | 0.98 |
| Punishment only | 0.85 | 0.85 | 0.80 | 0.73 | 0.39 | 0.33 | 0.20 |
| Conformism only | 0.82 | 0.71 | 0.64 | 0.51 | 0.39 | 0.21 | 0.03 |
| Neither | 0.60 | 0.23 | 0.07 | 0.05 | 0.05 | 0.05 | 0.05 |

Neither is enough in large groups; together they keep cooperation at about 0.88 or higher. With half the conflict or five times
the migration it stays at about 0.7 or higher (Figure 3A).

**Molleman, Quiñones & Weissing 2013.**

- From one cooperative group, with replacement: conformism helps, if groups interact rarely. At the one setting of Figure 3,
  read by eye, cooperation was mostly between 0.75 and 1 when up to a tenth of events were between groups, and near 0 from three tenths; random copying
  gave about 0.
- From one cooperative group, with contagion: conformism hinders.
- From no cooperators at all: with conformism the panels of Figure 4 show practically no cooperation, **with
  replacement too** (a reading of the colours).
- Copying one fixed, randomly chosen leader helped in all four cases; in the panels mainly where copying by payoff, the other
  part of learning, was rare.

**Molleman, Pen & Weissing 2013.** Conformism can make cooperation stable once it is common in a group. But from a single
cooperator, cooperation took over less often with conformism than with random copying, over the whole range shown.

## Why they seem to disagree

| Start | Groups replace each other | Single individuals copied from better groups |
| --- | --- | --- |
| One whole cooperative group | helps (Guzmán; Molleman, Quiñones & Weissing) | hinders (Molleman, Quiñones & Weissing) |
| No cooperative group yet | hinders, from no cooperators with innovation (Molleman, Quiñones & Weissing) | hinders, from no cooperators (same paper) and from one cooperator (Molleman, Pen & Weissing) |

Guzmán tested only the top left cell, and there Molleman, Quiñones & Weissing agree. The opposite conclusions come from the
other three cells. The authors give the same reason in each case: conformism protects whatever is common, so it protects
defection in a group of defectors.

One difference remains open. Molleman's two papers compare conformism with **random copying in the same share**, because any rule
that ignores success also weakens the pull towards defection. Guzmán has no such comparison, so it cannot tell how
much of its gain comes from copying the majority and how much from fewer individuals copying the successful.

## What Guzmán does not show

- **That cooperation arises.** It starts from a whole cooperative group: in this project's terms spread from a foothold, not a level.
- **That conformism would spread from rare by itself.** Conformists reached about 24-43% in the full model, and about 17-20% in large groups without
  punishment, where cooperation was almost absent. There is no neutral comparison in the paper. Our own
  estimate, not the paper's, is that a learning rule without any effect would average about 8-13% (start 1 group of 128, mutation 0.001 per
  birth, a tenth replaced per year, equal chances for both rules in births, migration and war). The excess is consistent with an
  advantage, but without a neutral run that is not shown; in the large groups it went without cooperation.
- **That it resists rare invaders, compared with neutral markers.** Defectors and non-punishing cooperators do keep arising,
  which makes it a partial test of "lasts".
- **That group conflict is needed.** There is no run in which the winner of a war is decided by chance.

There is a dilemma: without punishment a defector always earns more than a cooperator in the same group.

## Against the eleven entry checks

The checks are in `CLAUDE.md`, section 3. "Commons" is this project's grass version of Boyd's model (step 2, groups of 32, no
conformism).

| Check | Guzmán's design | Why |
| --- | --- | --- |
| 1. Cheating pays at the real level of cooperation | met | with punishment off, a defector always saves the cost |
| 2. The ecology produces the benefit | **missing** | the only benefit that counts is a better chance in war, by an assumed rule; the commons improves this only in part (better grass wins wars) |
| 3. Cooperation brings in more food | **missing** | there is no food; met in the commons (0.25 against 0.09 per head) |
| 4. Protection acts many times per life | met | punishment and copying every year, about 10 years of life |
| 5. Strict does as well as lenient | **missing** | punishers earn less than cooperators who do not punish whenever someone defects, also by error |
| 6. Evolving traits, half-hearted cheaters, mutation | partly | the learning rule evolves and mutation continues; no degrees of cooperation or half-hearted cheaters |
| 7. Worn-out protection can recover | unknown | the commons recovered from all defectors without conformism; conformism may make that harder |
| 8. The control loses cooperation, tests finish | partly | 0.05 with both off, but 0.51 in groups of 32 with conformism alone; no random copying, no chance-decided wars |
| 9. Refusing a cheater pays the refuser | **missing** | punishing costs the punisher and brings nothing back to the punisher directly; the gain goes to the whole group |
| 10. The cost changes births | partly | births follow payoff by rule; not counted in the paper |
| 11. Helping can spread while rare | **missing** | not tested here; Molleman's results point the other way |

Two met, three partly, one unknown, five missing.

## What it means for this project

- **PredPreyGrass: no-go.** It has no groups that replace each other, and predators there do not copy each other's strategies.
  Both would have to be added by hand, and check 2 would then still be missing.
- **The simple model: first "possible, not proposed", then changed.** I had advised against it because majority copying works against
  cooperation that starts rare. The user's objection: a test of an advanced mechanism may take basic cooperation as given. That is right;
  lasting (level 2) is a result of its own. The user made an exception to the stop for one test, and it is pre-registered in
  [`EvolvedCooperation/ecological_models/conformist_punishment`](https://github.com/doesburg11/EvolvedCooperation/tree/main/ecological_models/conformist_punishment).
  The reasoning at the time: the commons missed level 2 narrowly (9 of 20 runs, 15 needed; defectors 0.23). In
  Guzmán's figure conformism lowered defectors in groups of 32 from about 0.27 to about 0.06, so conformists might carry the
  commons over the old bar. That would answer a smaller question (does a habit of copying the majority keep an existing norm in
  place?) and would leave "arises" open.
- **What was written here before the exception:** if the user ever reopens this, the test needs at least: random copiers in the same share as control; conformists that
  innovate as often as others; wars decided by chance as control; starts from all punishers **and** from all defectors; milder
  over-grazers; rare invaders against neutral markers. Place: a new module
  `EvolvedCooperation/ecological_models/conformist_punishment`, cloned from
  `EvolvedCooperation/ecological_models/altruistic_punishment`. Rough chances, judged from the numbers above: old bar met ~60%;
  level 2 in full ~30%; level 1 (arises and lasts) ~10%.

**Outcome of that test (2027-01-01): level 2 passed, arises assumed.** Cooperation held in 60 of 60 runs with majority copiers and 34 of 60 with random
copiers. It also held in 60 of 60 runs without punishment, and without any gain from cheating; started from all defectors, 0 of 60 runs
met the bar. That agrees with this note's reading: majority copying protects whatever is common. The old bar had been given ~60% here, level 2 ~30%.
Details: [RESULTS](https://github.com/doesburg11/EvolvedCooperation/blob/main/ecological_models/conformist_punishment/RESULTS.md).

**Second test, from cheaters only (2027-01-01): level 1 passed**, in one setting. Here the habit could appear only by mutation and was inherited. Cooperation rose and held in 59 of 60
long runs, with random copying in none. A lone punisher's lineage spread among cheaters, and lone cheaters did not spread afterwards. So a majority habit did not stand in the way of cooperation
that starts rare when it was itself rare at first, and mostly not when it was common. With everybody a majority copier at the start, 57 of 60 runs held, though three stayed
at 99% cheaters for 10,000 periods or more. Keeping cheaters out may still be mostly habit: a defector was not shown to be kept out more
strongly than a harmless newcomer. The no-go for PredPreyGrass stands.
Details: [RESULTS](https://github.com/doesburg11/EvolvedCooperation/blob/main/ecological_models/conformity_after_cooperation/RESULTS.md).

A related note on copying a hunting partner: [`copying_and_cooperative_hunting`](../copying_and_cooperative_hunting/README.md).

New cooperation lines stay stopped (2026-12-14); each exception was for one test. The user closed both lines on
2027-01-01.

## A by-product: a second rebuild of Boyd 2003

Guzmán's "punishment only" and "neither" models correspond to Boyd's model at the same stated conflict rate (0.015). Our rebuild gave less
cooperation than Boyd's printed figure at that rate, and so does Guzmán's:

| Group size | 4 | 8 | 16 | 32 | 64 | 128 | 256 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Punishment: Boyd 2003, Figure 1 | 0.87 | 0.88 | 0.86 | 0.83 | 0.80 | 0.64 | 0.55 |
| Punishment: Guzmán 2007 | 0.85 | 0.85 | 0.80 | 0.73 | 0.39 | 0.33 | 0.20 |
| Punishment: our rebuild | 0.82 | 0.83 | 0.78 | 0.70 | 0.48 | 0.17 | 0.08 |
| None: Boyd 2003, Figure 1 | 0.76 | 0.57 | 0.20 | 0.10 | 0.08 | | |
| None: Guzmán 2007 | 0.60 | 0.23 | 0.07 | 0.05 | 0.05 | | |
| None: our rebuild | 0.61 | 0.35 | 0.14 | 0.10 | 0.09 | | |

Guzmán lies closer to our rebuild (mean difference 0.07 with punishment, 0.06 without) than to Boyd's figure (0.18 and 0.14). This is
consistent with Boyd's program having had more conflict than its text states. It does not establish it: Guzmán's model also
differs from Boyd's in births, deaths and base payoff. No verdict changes.

## Prediction and outcome

Predicted before reading: the note gives a clear go or no-go ~80%. Outcome: yes, a no-go for PredPreyGrass. The other prediction (if
go, level 2 ~25%) was not tested.

## Second opinion

Codex (gpt-reserve) checked the note against the three papers. Its points on the start conditions, the figure readings, the leader
result and the neutral estimate were taken over. Not taken over: that the count of the checks is wrong (2 + 3 + 1 + 5 = 11).

## Limits

- Values from figures were read by eye. The supplement of the PLoS paper was not read.
- The PLoS paper gives two values for the strength of conformism in its Figure 4 (1 in the caption, 5 in the text). Its
  conclusion is stated for the whole range shown.
- The search was short. Lehmann & Feldman 2008, Lehmann, Feldman & Foster 2008 and Henrich & Boyd 2001, which the authors cite
  on both sides, were not read.

## Sources

- Guzmán: <https://mpra.ub.uni-muenchen.de/2037/>
- Molleman, Quiñones & Weissing: <https://www.rug.nl/research/gelifes/tres/publications/_pdf/mo_ea_EHB13.pdf>
- Molleman, Pen & Weissing: <https://doi.org/10.1371/journal.pone.0068153>
- Our rebuild: [`altruistic_punishment/RESULTS.md`](https://github.com/doesburg11/EvolvedCooperation/blob/main/ecological_models/altruistic_punishment/RESULTS.md)
