# Help that creates a large gain and can be aimed: team hunting with choice by standing (2026-12-24)

**Status: a paper comparison, no runs, no code.** Asked for by the user on 2026-12-24 (option 1 after stage 34, "a paper
note on help that creates a large gain and can be aimed"). Building anything needs the user's approval; new cooperation
lines are on hold (PredPreyGrass `CLAUDE.md` section 6). Follows
[`../gain_and_dilemma_across_lines/README.md`](../gain_and_dilemma_across_lines/README.md) and
[`../targeted_produced_help/README.md`](../targeted_produced_help/README.md).

**Question.** In the one model where helping by reputation reached level 1 with a dilemma (EvolvedCooperation's
indirect-reciprocity grid model at 320 cells; level 1: cooperation starting rare arises and lasts while defectors keep
arising), helping met both registered bars only with a large gain to the population (+231%); at +16 to +87% it did not
(stage 34, rung 17f). Is there a form of help in a forager world that creates a gain of that order, has a dilemma, and can
be withheld from cheaters by choice based on what third parties saw? The candidate looked at here is hunting large prey in
teams, with teams formed by standing.

**Short answer.**
- **A large gain from team hunting is possible by design, but not shown in PPG.** In the deer world, prey only two could
  catch gave 3-10% of the hunters' energy; most food was still caught alone. A large gain needs a world where large prey,
  catchable only by teams, are most of the food. That is a design choice, as the camp fire's warmth was.
- **The failure that stands out in these screens is strictness** (whether the gain also fell short there was not
  separated). In every screen where both work and
  strictness could evolve, strictness fell: leaving a slacking partner (demand fell to 0.42-0.60 of its start where it
  failed), memory of the partner's last act (work lasted in 0 of 16,560 runs; in 63% when demand and forgiveness were
  frozen, at most 0.2% when either evolved), and the one screen with reputation seen by third parties (fair splitting of a
  catch: thresholds ended at about 0.04-0.06 at every observation rate).
- **In the grid model strictness held, and one plausible reason is visible in its rules:** a donor meets a neighbour every
  turn, so refusing costs no search time, and refusing someone in bad standing saves the donor the cost of helping. By these
  rules strictness would pay its holder directly whenever cheaters are present, and cheaters keep arriving. In the partner-choice screens refusing
  cost the refuser a round (a search) and saved nothing while everyone worked. This is a reading of the rules, not a tested
  cause.
- **A team-hunt design can copy that structure:** teams formed afresh for each hunt from the predators present, so turning
  away a shirker costs no search, and the catch is divided among the team, so a shirker taken on lowers every member's share
  (unlike warmth at a fire, which a freeloader takes from nobody). Refusing a shirker would then be intended to pay the
  refuser directly (a design hypothesis, untested).
- **Two obstacles remain on paper.** (1) Arising: when workers are rare no team of workers forms, so the benefit is expected to be near zero when
  rare (a predicted Allee effect), unlike the grid model, where one helper helps one receiver. (2) The dilemma needs teams large enough
  that one shirker barely lowers success; in small teams each member is needed and shirking does not pay (the joint-harvest
  screen: 481 of 513 settings where work held had no dilemma).
- **Allee check (2026-12-25, section 10):** on paper, unrelated rare workers arise with choice only if a lone hunt of large
  prey repays its effort (1 < P(1)V ≤ n); where only teams can catch, arising needs relatives at r about 0.1-0.2, and at
  PredPreyGrass's 0.3 kin alone does it (the control would not lose).
- **Chances (my judgement):** a design that passes the eight entry checks on paper ~15%; level 1 in PPG about 0.7% (roughly 1% or less;
  section 5). Not recommended as a line now; the note records why the obvious large-gain route is still unlikely.

This is a reading of earlier results and of literature cited from memory (section 7); nothing was run.

## 1. What the earlier lines show about joint work and choice

| Line (repo) | Act | Gain | Dilemma | Protection | Outcome |
|---|---|---|---|---|---|
| Deer stag hunt (PPG `predpreygrass/non_evolutionary/continuous_space/deer_stag_hunt`) | two hunters touch an adult deer | adults 3-10% of hunters' energy; no population comparison | none (even split by rule, partner needed) | none (learned, shared policy) | pairs emerged, replicated 3 of 3 (PredPreyGrass `CLAUDE.md` section 1); mutual benefit |
| Inherited cheaters in the GIF hunt (PPG `predpreygrass/evolutionary/discrete_space/stag_hunt_inherited_defectors`) | joining a hunt | not measured | none: refusing paid in 0.09% of encounters | none | cheaters selected out; mutual benefit |
| Bystander share (PPG `predpreygrass/evolutionary/discrete_space/stag_hunt_bystander_share`) | joining a hunt, refusers beside the catch get a share | not measured | from a share of 0.30 (refusing paid in 25% of encounters) | none | cheaters that step back when not needed spread at shares of 0.50 and above |
| Joint harvest screen (EvolvedCooperation `ecological_models/joint_harvest_screen`) | effort in a shared patch, 2-8 gatherers | sigmoid harvest | in 25 of 1,350 ecologies, cheater gain at most 3% | kinship 0.2 | 0 robust (68 needed); few workers: each needed, no dilemma; many: kinship too weak |
| Partner choice (EvolvedCooperation `ecological_models/joint_harvest_partner_choice`) | pair harvest, leave a slacker | as above | in 1,044 of 1,296 | leaving (own experience) | 0 robust (65 needed); demand fell where it failed |
| Reciprocity (EvolvedCooperation `ecological_models/joint_harvest_reciprocity`) | pair harvest, work if the partner worked | working worth 1.5-27 times its cost to the partner | rarely clear (0.5% of checked moments where work was kept) | memory of the last act | work kept in 0 of 16,560 runs |
| Fair splitting (EvolvedCooperation `ecological_models/partner_choice_fairness`) | catcher's offer to the partner | catch of 1 per round | exploitation of the partner | leaving; then a public record of the last offer (third parties) | KILL twice; thresholds ended low at every observation rate |
| IR grid model (EvolvedCooperation `.../indirect_reciprocity/ladder`, stages 29-34) | help a neighbour, ratio 3 by rule | +231% (grid full) | yes | reputation (third parties), refusing saves the cost | level 1 with a dilemma; not at gains of +16 to +87% |

Numbers from each line's RESULTS.md (section 8). Among the lines compared here, none chose partners for joint work by reputation seen by third
parties; the one screen with such a record concerned splitting, not effort.

## 2. Why strictness may have held in the grid model and not in the partner screens

In the grid model (rung 17f's `model.py`, `play_sp`), each turn a donor is paired with a neighbour drawn at random; a
discriminator that sees the receiver in bad standing does not help and keeps the cost c. Three features follow from the rules:

1. **Refusing is free of search**: the donor loses no turn; it simply does not pay.
2. **Refusing pays when cheaters are present**: a lenient donor pays c to a defector; a strict one does not.
3. **Cheaters keep arriving** (unconditional defectors and half-helpers every 200 states, plus mutation), so the rules
   provide a continuing source of potential advantage for strictness when helping is common.

In the partner-choice screens, refusing meant losing rounds while searching (2) and earned nothing while everyone worked
(3 was present only through mutation). The reciprocity screen's own reading, not tested, was the same: while nearly everyone
works, strict and lenient partners earn almost the same, and lenient ones lose less after a failed round. In the fairness
screen with a public record, refusing also cost the refuser a round, and reputation went with lower thresholds than without
it at instant rematching (possibly for that reason; not tested). This is consistent with a theoretical result reported, from memory, by McNamara et al. (2008): choosiness can be
maintained when partners vary in how much they cooperate, for example through continuing mutation, and drifts without
such variation.

So the comparison suggests (does not show) a requirement for any design with choice by standing: **refusing a cheater
would likely need to pay the refuser directly and cost no search, and cheaters would need to keep appearing.** The camp fire gate failed the first
part: warmth is shared by everyone at the fire, so turning a freeloader away gave the judge almost nothing (camp fire gate,
STOP; `../gain_with_reputation_design/README.md`).

## 3. A team hunt built to that requirement (sketch, not approved)

- **Food:** large prey, rule-based (not learning), that only a team can catch, and that supply most of the energy; small
  food caught alone is scarce. This sets the gain: a world of non-hunters lives on scarce small food, a world of hunters on
  large prey. The size is set by the design (as the camp fire's warmth), so whether it counts as "produced by the ecology" is
  the user's decision, as on 2026-12-22 for warmth.
- **Teams:** at each hunt, predators present near a large prey form a team of up to n (for example 5). Each member brings an
  inherited effort e (evolving, by degrees); success rises with total effort, with little change from one member's effort
  when n is large. The catch is divided equally among the team.
- **Dilemma:** a shirker (low e) saves the cost of effort and still gets an equal share; with n large, one shirker lowers
  success only a little. A team of workers catches far more than a team of shirkers.
- **Choice by standing:** every predator present sees each member's effort with probability q (third parties); standing is
  the last effort seen. When a team forms, members with an inherited strictness s turn away candidates in bad standing;
  another candidate present takes the place (no search, no lost hunt), or the team hunts one short.
- **Why refusing is intended to pay the refuser (design hypothesis):** the catch is divided, so a shirker taken on lowers
  each member's share; turning one away would raise the refuser's expected share at once, while shirkers are present.
- **Invaders:** unconditional shirkers, half-shirkers (effort by degrees), predators that work only when seen (fake signals),
  lenient members (strictness 0) that let shirkers back in; mutation on e and s throughout.
- **Controls:** standing shuffled; refusal at random at the same rate; no teams (large prey not catchable).

## 4. The eight entry checks (PredPreyGrass `CLAUDE.md` section 3)

| Check | Team hunt with choice by standing |
|---|---|
| 1 Cheating pays at the level reached | met by design only with teams large enough (n about 4-6 or more); in pairs or with a steep success curve each member is needed and shirking does not pay (joint-harvest screen); unknown at the effort the population reaches |
| 2 Benefit above the cost, rare and common | **missing when rare**: with few workers no team succeeds, so the benefit is near zero (an Allee effect); when common, large by design |
| 3 More food, not moved food | met if large prey are energy that non-hunters cannot reach at all |
| 4 Protection acts often | met: at every hunt, before a shirker has fed |
| 5 Strict at least as good as lenient | met on paper while shirkers are present (refusing raises the share, no search); neutral when none are, so strictness may drift (as in the partner screens); continuing mutation may keep it, untested |
| 6 Evolving traits, half-shirkers, mutation | can be built in from the first screen |
| 7 Protection can recover | unknown; if strictness drifts low, shirkers entering might restore its advantage (untested), but work may collapse first (reciprocity screen: median collapse at 226 generations) |
| 8 Control loses work, tests finish | unknown; with newborns next to their parent, teams of relatives may keep work without standing (as in the PPG reputation port, where helping lasted with shuffled reputations; site, indirect-reciprocity page) |

Checks 2 and 8 are the main risks. Check 2 bears on "arises": in the grid model one helper benefits one receiver, so helping
can rise from a single discriminator; in a team hunt little is expected to be gained until a team of workers forms (a
predicted obstacle, not tested). Place (offspring next
to the parent) would help arising but would also weaken check 8, as it did in the PPG reputation port.

## 5. Chances (my judgement, for the user's decision only)

- A design that passes the eight checks on paper: **~15%** (checks 2 and 8 are open; every earlier screen with evolving
  strictness lost it).
- If so, a first screen outside PPG reaches level 1 with a dilemma (arises and lasts while defectors keep arising; inside a
  mixed group a defector does better): ~15% (judgement); if that passes, a port to PPG reaches it: ~30% (judgement).
- Overall, level 1 in PPG **about 0.7%** (0.15 x 0.15 x 0.30). These are conditional judgements multiplied along the chain as a rough guide for the decision,
  not a calibrated joint probability.
- Level 2 alone (once common, shirkers do not pay or spread) is more likely than level 1, because check 2 bears only on
  arising: a screen outside PPG reaching level 2, given a design that passed the eight checks, ~30% (judgement).

## 6. What would be the cheapest informative step (not proposed now)

Before any PPG work, the requirement of section 2 could be tested in the grid model itself, where everything else is known
to work: make refusing cost the refuser a lost turn (as a search would) and see whether strictness and helping still last.
If they do not, the requirement is supported and the team-hunt design must meet it; if they do, the reading of section 2 is
wrong. This would be a rung of the indirect-reciprocity ladder and needs the user's approval under the stop. My chance that
a lost turn clearly lowers lasting: ~50% (a reading of the rules); it could help explain, not move toward a level.

**Outcome (2026-12-24, approved and run as rung 17g, site stage 35):** a refusal by standing was charged 0, half or all of
the cost of helping (a charge instead of a lost turn). The run was **invalid** by its registered check at half length: more
than 1% of the charges went unpaid (1.8%, 2.2%), so no reading applies. Descriptively, by state 100,000 helping had fallen
below the floor in 54 of 100 runs with the full charge, 5 with half, 1 without, and help to those in bad standing rose from
0.06 to 0.24. That fits the reading of section 2 but does not test it; the charge also took energy (about a fifth fewer
individuals). EvolvedCooperation
`ecological_models/nowak_mechanisms/indirect_reciprocity/ladder/rung17g_refusal_cost/RESULTS.md`.

**Repeat with debts (2026-12-25, rung 17h, site stage 36):** unpaid charges carried as debts, new seeds. Invalid again by
a small margin: with the full charge 1.025% of the charges went unpaid (1% allowed), mostly debt lost at death in runs whose
helping had fallen. Descriptively, established helping lasted in 100, 71 and 3 of 100 runs at charges 0, half and full.
Compatible with the reading of section 2; not tested. EvolvedCooperation
`ecological_models/nowak_mechanisms/indirect_reciprocity/ladder/rung17h_refusal_debt/RESULTS.md`.

**Third run, with an energy control (2026-12-25, rung 17i, site stage 37):** a fourth arm took the full cost of helping from
every meeting with someone seen in bad standing, whatever the donor did, so refusing still saved the cost; unpaid charges
counted only up to each run's first fall (a rule chosen after seeing rung 17h, disclosed). Valid; all three registered claims
supported: established helping lasted in 99, 78 and 4 of 100 runs at charges 0, half and full on refusals, and in 100 with the
control, which took about 30% more energy per state. Consistent with the reading of section 2 in the grid model; not shown to
be the only cause (the control also charged defectors and helpers). EvolvedCooperation
`ecological_models/nowak_mechanisms/indirect_reciprocity/ladder/rung17i_refusal_matched_drain/RESULTS.md`.

**Recheck of the earlier screens (2026-12-25):** [`../refusal_saving_recheck/README.md`](../refusal_saving_recheck/README.md)
reads eleven screens from their code against this section's reading and stage 37.

## 7. Forager evidence (cited from memory, not re-checked for this note)

- Large game is reportedly shared widely beyond the hunters among the Hadza, with the hunter's own family getting
  little more than others (as I recall Hawkes 1993; Hawkes, O'Connell & Blurton Jones 2001). Explanations that have been
  proposed include tolerated scrounging and signalling (for example Smith & Bliege Bird 2000, Meriam turtle hunting). Wide sharing makes the catch less of a reward that can be withheld,
  which works against choice by standing at the sharing stage; the sketch withholds at the team stage instead.
- Cooperative hunts with crews exist where large prey need many hunters, for example Lamalera whaling, with crews of about
  ten and shares divided by rule (Alvard & Nolin 2002). The cited study reportedly found higher returns per hunter in larger
  crews (to be checked: the measure may be per hunter or per unit of effort).
- Hadza camp members who give more tend to be linked to others who give more (Apicella et al. 2012), consistent with
  assortment by cooperativeness; not shown to come from choice by standing.
- Partner choice as a market (Noë & Hammerstein 1994) and competitive altruism, in which individuals compete to be chosen
  as partners by being seen to cooperate (Roberts 1998; experiment: Barclay & Willer 2007).

## 8. Limits

- The chances in section 5 are judgements, not estimates.

- A reading across lines designed for different questions, made after their results.
- The reason offered in section 2 for why strictness held in the grid model is read from its rules; no run isolated it.
- The team-hunt sketch is on paper; team size, success curve and the gain are free choices, and the dilemma and gain must be
  measured, not assumed, in any screen.
- Literature in section 7 is cited from memory and was not re-checked.

## 9. Sources

- PPG: `predpreygrass/non_evolutionary/continuous_space/deer_stag_hunt/RESULTS.md`;
  `predpreygrass/evolutionary/discrete_space/stag_hunt_inherited_defectors/RESULTS.md`;
  `predpreygrass/evolutionary/discrete_space/stag_hunt_bystander_share/RESULTS.md`.
- EvolvedCooperation: `ecological_models/joint_harvest_screen/RESULTS.md`; `ecological_models/joint_harvest_partner_choice/RESULTS.md`
  and `PREREG.md`; `ecological_models/joint_harvest_reciprocity/RESULTS.md` and `DIAGNOSTIC.md`;
  `ecological_models/partner_choice_fairness/RESULTS_SCREEN.md` and `RESULTS_REPUTATION.md`;
  `ecological_models/nowak_mechanisms/indirect_reciprocity/ladder/rung17f_partial_charge/model.py` (`play_sp`) and
  `RESULTS.md`; `ecological_models/camp_fire_gate/RESULTS.md`.
- Notes: `../gain_and_dilemma_across_lines/README.md`, `../targeted_produced_help/README.md`,
  `../gain_with_reputation_design/README.md`.
- Literature: section 7.

## 10. Paper check of the Allee effect (2026-12-25)

Asked for by the user on 2026-12-25 ("do the paper check of the Allee effect in the team hunt"), option 2 after
[`../base_rules_vs_entry_checks/README.md`](../base_rules_vs_entry_checks/README.md). A payoff calculation, no simulation:
[`allee_check.py`](allee_check.py), output `allee_check.json`. Predicted before (in the proposal): a clear answer ~70%;
that it shows arising possible ~25%.

**Model.** One large prey per hunt, m predators present (m = n or 2n). Success depends on the number of workers k in the
team, P(k) = k^a / (k^a + h^a), so P(0) = 0. The catch V (in units of a worker's cost of effort per hunt) is divided
equally among the team. Without choice, the team is n predators drawn at random. With choice by standing (perfect
information, no search or turn-away cost: the best case for arising), the team is at most n of the workers present, and
shirkers are turned away. The comparison is between two rare mutants in a population of shirkers: a worker, each of
whose companions at the hunt is a worker with probability r (relatives), and a shirker, whose companions are shirkers.
Payoffs are per hunt; small food caught alone is the same for both and cancels. Grid: 900 settings (n 2-8, h 0.5-4,
a 1-4, V 3-40, m n or 2n), r 0, 0.1, 0.2, 0.3 (0.30 is the relatedness by place measured in PredPreyGrass's kin line, M0).

**Criteria, fixed before computing.** D: dilemma with the protection off (in a full team of workers, a shirker does better
than a worker). G: a team of workers earns each member at least its cost of effort, net. A: with choice, a rare worker earns
more from the hunt than a rare shirker. C: without choice, at the same r, it does not (the control loses). A setting allows
arising if all four hold.

**Results.**

| | r = 0 | r = 0.1 | r = 0.2 | r = 0.3 |
|---|---|---|---|---|
| Settings with D and G (of 900) | 296 | 296 | 296 | 296 |
| ... with all four | 70 | 52 | 30 | 13 |
| ... of which a lone worker's hunt loses (P(1)V ≤ 1; 22 settings) | 0 | 14 | 16 | 5 |
| ... where, in those 22, the control without choice also arises | 0 | 0 | 4 | 16 |

- **Without relatives the answer is exact for this model:** among the 296 settings with a dilemma and a gain, all four
  criteria hold exactly when **1 < P(1)V ≤ n** (296 of 296). A rare worker with choice hunts alone and keeps the lone
  catch, P(1)V. Without choice it shares that catch with n − 1 shirkers, P(1)V / n. So arising among unrelated
  predators needs a lone hunt of large prey that repays its effort, but not by more than n times.
- **Where only teams can catch large prey** (a lone hunt does not repay its effort; 22 settings), workers gain only above a
  threshold share of workers: 1.3% to 33%, median 7.7% (r = 0, choice on; on a grid of 0.001, no loss of the gain above the threshold was found). From a
  single mutant, arising then needs relatives at the hunt: all four held in 14 of 22 at r = 0.1 and 16 at r = 0.2. At
  r = 0.3, the PredPreyGrass value, kin alone made workers gain without choice in 16 of 22, so the control would not lose
  (check 8).
- **Reading.**
  - The Allee effect is not fatal on paper, but it is avoided in only two ways. Either the large prey are not strictly
    team-only (a lone worker repays its effort), or relatives are present in a narrow band (r about 0.1-0.2): enough to
    form teams of workers, not so many that kin alone does the work.
  - In the first way, the rare worker's act is individually profitable and needs no partners at rarity. That is not
    mutual benefit: no partner gains, and a full team still has a dilemma (D). But it means "arises" there would rest on
    lone hunting, and teams become a dilemma only once workers are common.
  - In this model, the design premise of section 3, "large prey that only a team can catch", is exactly the case where unrelated rare
    workers cannot arise.

**What the calculation leaves out**, any of which could change it:
- imperfect recognition of standing, and the cost of searching for or turning away partners;
- effort by degrees and half-shirkers (here effort is 0 or 1);
- repeated hunts and memory;
- competition for prey and for places in teams;
- the step from per-hunt payoffs to births. Per-hunt profit need not mean more births once handling time, starvation,
  birth thresholds and crowding apply (entry check 10).

So it is an optimistic bound for arising, not a prediction.

**Prediction against outcome.** Clear answer (predicted ~70%): yes, exact for this model. Arising possible (~25%): yes on
paper, but only in the two windows above, and not where large prey are team-only among unrelated predators.

**Chances after this check (judgement).** The level-1 chance in PredPreyGrass for this design stays about 0.7% (roughly
1% or less). The check removes neither obstacle; it shows where each could be avoided. Level 1 means cooperation starting
rare arises and lasts while defectors keep arising. A first screen would have to test one of the two windows, with
imperfect information and births, before any port.

**Review.** Codex (gpt-reserve, medium, 2026-12-25), of the script and the reading. It found that the threshold bisection
assumed a single crossing; this was replaced by a scan, and none of the 22 settings has a second crossing. It also found
that the team cap gave every worker a full team when more than n were present; there is now one team per hunt, with
inclusion probability n / (1 + K). Neither fix changed a rare-state result. A targeted re-review confirmed both fixes and the reported numbers. The window was stated as exact only under the
model's own assumptions. The rare-stage reading now says "individually profitable, not mutual benefit". The left-out
mechanisms are listed.

**Outcome of the grid test (2026-12-26, EvolvedCooperation rung 20a, approved 2026-12-25).** The band was tested in the
grid model where helping by reputation reached level 1, with team hunting (this section's setting: n 4, h 2, a 4, V 10)
and newborn dispersal tuned to the relatedness at the hunt. It was stopped before registration:
- inside the band (r 0.10-0.16 measured in the runs) no run rose, in 54 pilot runs of any arm;
- at r about 0.25 work rose in 3 of 6 runs in every arm, both controls included;
- while workers were rare, a hunt had only 2.1-2.3 members (a sparse world of shirkers), not the 4 to 8 assumed here.
  With two present, the same payoff model puts break-even near r 0.21, roughly where work started rising. That reading
  was made after the fact.

So in that world the band was not found. EvolvedCooperation
`ecological_models/nowak_mechanisms/indirect_reciprocity/ladder/rung20a_team_hunt/RESULTS.md`.

## Review

Codex (gpt-reserve, medium, 2026-12-24) checked the note against a list of verified source facts. The numbers matched and
the chance arithmetic was right. Fixed: "the repeated failure was not the gain but strictness" (now: the failure that stands
out is strictness, the gain was not separated); the team-hunt payoff and the Allee effect marked as design hypothesis and
predicted obstacle; "must pay" softened; the chances labelled as judgements, with their conditioning stated; "no earlier
line" limited to the lines compared; the deer replication and the PPG port given their sources; the literature, including
McNamara et al. 2008, marked as cited from memory, and the Lamalera crew-size claim marked as to be checked.
