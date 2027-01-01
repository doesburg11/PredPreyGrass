# Instructions for AI assistants (Claude Code, Codex)

These are my goals and working rules for this repository. They take precedence over
summaries in assistant memory. If memory and this file disagree, this file wins; tell me
about the conflict.

## 1. Ultimate goal

Let human behaviour emerge, above all **human cooperation**. In PredPreyGrass the
**predators stand for humans**. Every experiment is judged by one question:

> Does this help cooperation among predators (humans) emerge, or explain why it does not?

### Target and levels (framework adopted 2026-12-19; full definitions in [RESEARCH_FRAMEWORK.md](RESEARCH_FRAMEWORK.md))

The project's first question has two parts: **when does cooperation arise, and when does it last?** Every
cooperation experiment reports both parts separately (passed, failed, inconclusive or not tested) and is labelled
by the highest level reached:

- **Level 1, arises and lasts (the target):** both parts pass in the same setting against the same invaders, and
  cooperation starting rare keeps holding while defectors keep arising (by mutation or immigration in evolution;
  fixed defectors and trained exploiters introduced during training, while cooperation is still rising, in learning).
- **Level 2, lasts:** once cooperation is common, the tested defectors do not pay and do not spread (evolution: each
  named invader, introduced rare and repeatedly, grows no faster than neutral markers and fixes less often than
  they do; learning: a deviating policy earns no more than a cooperative one, and cooperation holds or recovers).
- **Level 3, arises:** cooperation rises from a rare or low start, clearly above a control (evolution: rare
  cooperators' lineages grow faster than neutral markers introduced the same way; learning: cooperation rises above
  a same-batch control in which cooperating gives no extra benefit); defectors may stay alongside it.
- **Initiation** (does the cooperative act occur at all?) is a precondition, not a level: free in evolution with
  fixed strategy types, a real question in learning.

Level 1 includes levels 2 and 3. Levels 2 and 3 are separate halves; level 2 ranks above level 3 by value to the
goal, not by difficulty. The target is level 1 for cooperation among predators, **by any process**.

A second label says whether there was a **dilemma** (measured with the protecting mechanism switched off: inside a
mixed group a defector does better than a cooperator, while a group of cooperators does better than a group of
defectors). Mutual benefit is "no dilemma": it counts, but it is the easy case, and it is a mark next to a level,
not a level. Report both labels, e.g. "level 2, no dilemma"; the target is "level 1, dilemma".

Not a level: spread from a foothold (only from a seeded group or cluster; reported by that name), and persistence
without defectors (cooperation lasts only because no defectors appear; retired as a target on 2026-12-11, reported
descriptively, never as progress). "Level 3" meant the latter before 2026-12-11; from 2026-12-19 it means "arises".
Records before 2026-12-19 keep their wording and verdicts; they were judged with the older criteria (rho_C > 1/N
and rho_C > rho_D, which do not by themselves imply "lasts"), and a re-grade is a separate, dated step. A part that passed only a weaker comparison (e.g. above chance in learning, above neutral markers without the mechanism-off control in evolution) is a partial test: reported as "partial tests point to level N", never as the level (my decision, 2026-12-19). Re-grade of 2026-12-19 (strict, my choice; [REGRADE_2026-12-19.md](REGRADE_2026-12-19.md)): none of the 55 cooperation entries (53 at the re-grade, 2 added the same day) reached a level by the framework's full test. Since the eleventh addendum (2026-12-31) **3 of 56 reach a level**, all outside PPG: Kanwal & Gardner **level 1, dilemma** (island model at 1,000 breeders, against unconditional defectors and half-helpers; lasts passed at the second attempt, EvolvedCooperation `level2_lasts_kg`; arises and a 200,000-generation run with these invaders arising passed in `level1_kg`), the indirect-reciprocity ladder **level 1, dilemma** since the ninth addendum (2026-12-22, at 320 cells, against unconditional defectors and half-helpers; lasts in `level2_lasts_ir`, arises and the run with invaders arising in `level1_ir`; since the tenth addendum (2026-12-23) also under the strict reading: from no helping at all, helping arose and held to state 600,000 in 177 of 200 runs, ladder rung 17c; help worth 3 times its cost by assumption) and the camp fire **level 1, dilemma** since the eleventh addendum (2026-12-31, at fuel cost 1.90 in a world of 144 camps, against never-helpers and half-helpers; EvolvedCooperation `camp_fire_level_test`: lasts among helpers that all bring the same fuel, arises from a single helper among non-helpers that follow warm camps, and from no helping mean fuel rose and held in 100 of 100 runs of 1,000,000 steps with these invaders arriving; warmth per unit of fuel set by hand, kinship not separated from following). Partial tests point to a level for 21 (1 to level 1: restrained grazing (Pepper & Smuts); 6 to level 2; 14 to level 3). A new line
starts only if its design has a dilemma and defectors that arise.

Requirements for every level (the full pre-registration checklist is in RESEARCH_FRAMEWORK.md section 5):

- **Controls** from the same batch and code version: with the mechanism removed or its information shuffled, the
  same invaders must take over ("lasts"); in learning also a control in which cooperating gives no extra benefit
  ("arises"). If invaders are also removed in the mechanism-off control, the removal comes from something else
  (e.g. ecology, spatial structure), not the mechanism.
- **Named invader set**, fixed in the pre-registration: at least unconditional defectors; where relevant also
  cheaters of the mechanism itself (free riders on punishment, fake tags or signals, unconditional cooperators that
  let defectors back in by drift); in learning also an exploiter trained against the cooperators.
- **Neutral baseline**: 1/N only in a fixed-size population where individuals are interchangeable; otherwise
  neutral markers introduced the same way.
- **Repeated invasions** over many seeds for "lasts" and level 1; one surviving run is not stability.

Means toward that goal, not ends in themselves:

- Gene-culture coevolution: genetic evolution x within-lifetime learning (Darwin/Baldwin).
- Porting known cooperation mechanisms (Nowak's five: kin selection, direct and indirect
  reciprocity, network reciprocity, group selection) from the simple models in
  EvolvedCooperation into the ecological PPG world, one ingredient at a time.
- Predator-prey coevolution is **not required** as a stepping stone. Prey may be
  dropped (a predator-grass world where humans gather), or kept as a simple
  rule-based food source, whichever gives cooperation a reason to pay.

### Why both conditions matter (the social dilemma)

Cooperation that raises reproduction shows it is **useful**; it does not show it
**lasts**. In a social dilemma a group of cooperators out-reproduces a group of
defectors, yet inside a mixed group defectors out-reproduce cooperators. A mechanism
(kinship, reciprocity, reputation, group structure, ...) is what can reverse the
within-group disadvantage. If cooperators gain directly at no net cost, it is mutual
benefit without a dilemma: it counts, but it is the easy case (the kin ladder found
that only this kind spread without a mechanism).

### Where cooperation can pay without prey (gatherer ecology)

Gatherers do not need cooperation on evenly spread, reliable grass. The ecology must
create the problem, for example:

- **Commons**: regrowing grass rewards each gatherer for grazing now and the group for
  restraint (tragedy of the commons). Known to be hard: restraint was never learned in
  the stag-hunt line (`stag_hunt_rule_prey`, `stag_hunt_continuous`, closed 2026-11-06,
  archived): hunters overran their prey. That was restraint with prey. Restraint in
  grazing regrowing grass was tested once, outside PPG, with punishment and group
  conflict (EvolvedCooperation `altruistic_punishment`, 2026-12-11): the Boyd et al.
  (2003) model replicated; in a grass commons, punishment cut defectors from about 0.7
  to about 0.2 (neutral drift 0.33), but level 2 was not met, with imitation (9/20
  seeds, 15 needed) or with births at an energy threshold (12/20). With births, spread
  from one cooperative group was met (16/20, control 0/20; not spread from rare
  mutants). Fixed group size, no starvation. A starvation step was stopped at design for
  futility (2026-12-12: level 2 predicted ~8%); line closed, more needs my approval.
  Restraint without punishment: Pepper & Smuts (2000), frequency patterns replicated
  (EvolvedCooperation `restrained_grazing`, 2026-12-12): on small, well-separated grass
  patches restraint fixes, also with offspring placed at random; in most such cells over-grazers also die
  out alone. Step 2 (2026-12-12, one patch setting, over-grazers arising by mutation): level 2 and level 1
  met, also with random offspring placement (single over-grazers 0/2000 fixed per placement; wide-patch
  control 98%). Step 3 (registered dilemma test): within-patch selection favours over-grazers short-run,
  but switching to over-grazing cost the forager 0.6-0.8 lifetime offspring (wide patches: it paid), so
  restraint pays the restrainer there: closer to the easy case. Step 4 (80 settings mapped, 2 confirmed): level 2
  WITH a dilemma met in one setting (patch 5, gap 6, offspring near the parent: over-grazing pays +0.64 lifetime
  offspring, yet 0/6000 over-grazers fixed; narrow band), but step 5 limits it: only against the 99% harvester and
  only with offspring in the parent's patch (kin); over-grazers taking 60-90% take over, evolved rate about 86%, so
  restraint is not stable. Later tests need a range of invaders or an evolving trait; level 1 with a dilemma not met
  (restraint pays the rare restrainer). Rule-based. First PPG
  screen (`restrained_grazing_screen`, 2026-12-12): not passed; level 1 and 2 tests invalid (neutral trials too
  slow), and over-grazing cost the over-grazer births, so no dilemma. A map of 32 layouts with an evolving
  trait (`restrained_grazing_map`, 2026-12-13): one layout had restraint and a dilemma; there restraint was
  kept in 18/20 runs (control 0/20), but the level 2 test was invalid (neutral trials too slow) and could not
  have passed: four of five over-grazers were not kept down (share at most 0.25 in 1-6 of 20 runs, 15 needed).
  Line closed (2026-12-13); more needs my approval.
- **Insurance**: patchy, variable food makes sharing pay as risk pooling (among real
  foragers, large unpredictable windfalls are shared widely, reliable plant food less).
  Screened three times, not passed: EvolvedCooperation `stag_hunt_sharing` (targeted
  sharing needs stags 1.2-1.75x richer), DR ladder rung 9b (1:1 gifts give b/c about 1)
  and IR ladder rung 18b (surplus above a cap gives b/c 1.2-1.33). The common reason:
  with births at an energy threshold, energy is worth about as much to the giver as to
  the receiver. Births limited by time, not store, were screened once
  (`time_limited_births_screen`, 2026-12-12, not passed): b/c rose from about 0.9 to
  1.7 (3 needed) and surplus to give arose in about 1% of predator-steps (5% needed).
  Gifts to predators close to starving (`rescue_gift_screen`, 2026-12-13, not passed): worth
  about their cost with births as today, and 4x but too rare with one birth per 1,120 steps;
  with one per 2,240 steps many rules met the bars, but the registered candidate was not
  stable (63/100 resamples, 95 needed); 492 other rules were (unregistered check). With shared, fixed food (`rescue_gift_simulation`,
  2026-12-13, not passed) gifts let the same food support only about 1% more predators: in PPG's energy rules births
  and deaths waste almost no energy, so saving a life frees almost none. A gift was worth 2.3-3.1x its cost when giving is
  rare, 4.4-5.1x when common. Giving only to those in good standing (second check, 2026-12-13, not passed): with standing
  inherited from the parent, single non-givers were kept out (0.6% took over, neutral 1.9%, shuffled control 9.8%), but giving
  lasted in 0/40 runs once non-givers kept arising; a design flaw (standing cannot recover once nobody is in good
  standing) was repaired in a pilot: 1/28 runs (14 needed), stopped for good. With personal standing non-givers took over. Closed; reopening this needs my approval.
- **Dependent children**: provisioning and pair bonding (family-provisioning and
  pair-bonding lines). Mostly not met: in `aging_family_provisioning` (sections 3-22)
  most screens for food passed to children or grandchildren missed their bars, more food
  handed over went with fewer surviving children, not more (section 21), and under
  hard-coded rules a father who stayed had fewer surviving children than one who left
  (section 22), so the fathers line closed
  (2026-12-10). `family_reward_continuous` (a birth's reward shared in the family):
  giving screens not passed, training without giving failed its halfway check (pair 2, outside the
  registration, also missed its bar); line closed (2026-12-11).
- **Joint harvest**: food only two can collect together (a stag hunt without prey).
  Tested only with prey. `deer_stag_hunt` (closed positive 2026-11-10): pairs hunting
  adult deer emerged and replicated 3/3, but as mutual benefit, without a dilemma.
  `stag_hunt_rule_prey` (fat rabbits only two can catch): coexistence, no partnering
  above chance. `deer_food_sharing` and `eco_evolutionary_deer_stag_hunt`: not met.
  World of the README GIF (`stag_hunt_inherited_defectors`, 2026-12-13): inherited cheaters were selected out, but
  refusing would have paid in only 0.09% of encounters, so consistent with mutual benefit, no dilemma found. Closed.
  Without prey: payoff screen only (EvolvedCooperation `joint_harvest_screen`, 2026-12-12), not
  passed: at kinship 0.2 with half of competition local (assumed), 0 of 1,350 ecologies were robust (68 needed); where joint work held
  (513), 481 had no dilemma. Closed. With the option to leave a slacker
  (`joint_harvest_partner_choice`, 2026-12-12, deterministic, choosiness evolving): not passed, 0 of
  1,296 robust (65 needed); 9 held in all eight variants but not at neighbouring costs too. Closed. With work that
  depends on the partner's last act (`joint_harvest_reciprocity`, 2026-12-13, finite populations, all traits evolving):
  not passed, 0 of 414 robust (83 needed), work kept in no run. Closed. Diagnostic: work lasted in 63% of runs when
  demand and forgiveness were both frozen, in at most 0.2% when either could evolve (241 selected settings).

Middle option: keep prey as a fixed, rule-based food source (as in
stag_hunt_rule_prey) to allow hunting without coevolution.

## 2. What counts as a meaningful result

- **Sustainable**: populations persist; most runs reach full length without extinction.
- **Realistic**: population regulation emerges from individual energy, starvation,
  reproduction and handling time. No top-down rules an individual could not sense
  (e.g. no predator:prey ratio caps). Realism wins over the easiest fix.
- **Selection, not drift**: a trait or behaviour change counts only against a control
  (neutral reproduction, shuffled labels, or a same-batch reference) and a
  pre-registered test.
- **Relevant**: statistical significance alone is not enough. Before a line starts, agree
  what result would matter for the cooperation goal.

## 3. How to choose and run a research line

1. **Check before building**: search EvolvedCooperation, human-cooperation-site and the
   PredPreyGrass-archive for an existing implementation first.
2. **Theory screen first**: a cheap CPU-only payoff or toy screen (no RL training) must
   show that cooperation can pay under the planned settings. If it fails, no training.
   Before building any new line, check the design against these eleven points (1-8 added 2026-12-13, from the comparison
   "What wore the protection away" on human-cooperation-site, `docs/costly-cooperation-in-predpreygrass.md`; 9-10 added 2026-12-25; 11 added 2026-12-26, route b added 2026-12-28). Say in the proposal which are met,
   unknown or missing. They are screening priorities, not proven conditions; a missing one needs a reason to go on.
   1. Cheating pays at the level of cooperation the population really reaches, not only at the best level.
   2. The ecology produces the benefit, clearly above the cost, both when cooperators are rare and when common.
   3. Cooperation brings in more food instead of moving it.
   4. The protection can act many times per life, if possible before a cheater has reproduced.
   5. Strict cooperators do at least as well as lenient ones, with errors included.
   6. The first screen already has evolving traits (cooperation by degrees and every part of the protection), half-hearted
      cheaters and continuing mutation. Before registering it, let the traits evolve in a few settings with the screen's own
      mutation, and see whether cooperation is left there (changed 2026-12-17). Following small steps by hand is not enough:
      tried in `rotting_meat_exchange`, it said go on for level 2 in 18 of 24 settings, and giving lasted in none.
   7. Protection that has run down can recover.
   8. The control loses cooperation, also when newborns start next to their parent, and the tests can finish (neutral
      trials resolve in time).
   9. Refusing a cheater pays the refuser: it saves the full cost of the act withheld, costs no search, lost turn or lost
      share, and a justified refusal is not held against the refuser (by third parties or the partner). Supported in one
      model (IR grid, rung 17i: with the saving removed helping lasted in 4 of 100 runs, with it in 99-100); a pattern in
      eleven earlier screens (`research_notes/refusal_saving_recheck`), not a tested cause elsewhere.
   10. The cost of helping changes the number of births, for helpers and non-helpers, when helping is rare and when
      common; count it in the first screen before any evolving run (births paid in lumps and capped by free space can
      make the same act cost a whole birth or nothing). A reading from the chase pilots (rungs 19a, 19b), not tested.
   11. Helping that first appears can spread while it is rare, by at least one of two routes seen so far, and a protection
      works once helping is there (in the controls run, helping did not arise with the protection's information shuffled,
      on either route). Route a, like sits next to like: neighbours share the helping trait often enough (relatedness of
      neighbours on that trait about 0.3 or more in the IR grid). Route b, individuals copy the traits of a neighbour who
      does better (in the grid: carries more energy). Measure the relatedness, and any copying with its rule and rate, in
      the first screen. Supported in one model (IR grid, rung 17c's world, `research_notes/why_arising_fails`). Route a:
      helping became established from none in 75, 43, 16 and 1 of 200 runs at relatedness 0.46, 0.35, 0.27 and 0.14, and
      in 80 when newborns were moved but traded cells only with their like; the bar of 0.3 belongs to that world. Route b
      (sections 3i-3j, one copy rule at one rate, newborns mixed): with copying of a richer neighbour, helping was
      established in 35 of 200 runs at a sampled relatedness of about 0.08 while helping was rare, against 0 of 200
      without copying, 0 with copying a random neighbour and 0 with standing shuffled. Caution (added 2026-12-28,
      sections 3l-3n): the copy rule must not reward paying the cost itself. In the grid it compared energy kept after
      births paid in lumps (4 per birth, food in lumps of 8), so the cost of helping could make a helper look richer by
      costing it a birth; 62% of the copying gain was credited to such payers (a correlation). With the rule comparing the
      store before births, helping was established in 13 of 200 runs at the same nominal copy probability and 0 of 200 at
      a quarter of it, against 35. The realised copy rates changed too. With the overall rate matched (section 3n, a
      follow-up check on the same seeds), at about 0.13 copies per individual-step the store-before-births rule gave 2 of
      200 against 35 for the old rule (paired p about 2e-9); at about 0.055, 0 against 2 (p 0.5, too few to tell them
      apart). Copy timing and who copies whom were not matched. Route b closed 2026-12-28 (note section 3o): in the grid
      it gives at most weak, model-specific evidence that helping itself pays. Check what the copy signal compares in
      the first screen. Not tested elsewhere. PredPreyGrass's trained base world measured 0.03-0.04 within 200 (continuous) and
      0.24-0.28 among Moore neighbours and 0.16-0.19 within 4 cells (discrete); neither has copying.
3. **Budget and hard stop up front**: agree a budget per line (e.g. at most 3 iterations
   or one night of compute) and a hard stop. At the budget, close the line unless the
   result is clearly positive.
4. **Build up from a working model**: one new ingredient per rung, each rung reproducing
   the effect against its control. On failure, take a smaller step from the last working
   rung; do not tune parameters or patch downward. About 2-3 attempts per rung.
5. **No endless tweaking**: if a series of changes is not converging, say so. Prefer
   removing complexity over adding it.
6. **Pre-register** hypotheses, arms, seeds, tests and pass bars before a run. Include an
   interim (halfway or later) check with an explicit kill rule; the reference for it
   must come from the same batch and code version.
7. **Stop futile runs**: stop at hard failure; stop for futility when the chance of
   meeting the registered tests is below ~20% and a miss would not change the next
   decision. I want results, not predictable nulls.
8. New lines, new rungs past a hard stop, and reopening closed lines need my approval.
9. **Every fix serves the goal; next steps likewise** (full rule, with the two chance
   numbers and estimate tracking, in the global instructions). Here "goal" means a
   target level in section 1 (1, 2 or 3) or a part of the core test in section 6.
10. **Designs from elsewhere pass the same entry checks** (added 2026-12-14). A design or branch from another chat or assistant is
    treated as a new line: before running it, search for earlier work (point 1), do the theory screen and the entry checks (point 2),
    and say which result would matter for the goal and whether the design can give it. If it cannot, say so first and let me decide.

## 4. Scientific standards

- Change one variable at a time between compared runs.
- Hedge causal wording: "consistent with", "associated with", "one plausible
  explanation". Use "real", "established", "the cause" only when an intervention isolates it.
  An intervention that changes two things at once isolates neither.
- Be honest about open puzzles; do not fit a tidy story to the hoped-for conclusion.
- Get a second opinion from the other assistant (Claude reviews Codex's work, Codex
  reviews Claude's) before calling nontrivial code or pre-registrations done. Commands
  and operational rules (branches, long runs, ETAs) are in the global instructions:
  ~/.claude/CLAUDE.md for Claude, ~/.codex/AGENTS.md for Codex.
- In long check-ins, tie each tactical step back to the goal in section 1.

## 5. Documentation

- Each module: `README.md` (method and a short results summary), `RESULTS.md` (detailed
  outcomes, from the first result on, with each round's reason recorded at the time),
  and `tests/`. See CONTRIBUTING.md and EXPERIMENTS.md.
- Closed lines get a closing decision in RESULTS.md and, where relevant, a page on
  human-cooperation-site.
- **Experiment names** (my decision, 2026-12-22): on human-cooperation-site an experiment gets a plain name a
  first-time reader understands. Ladder steps are "Stage N. Plain title" in reading order ("stage", because
  "step" means a model time step); items off the ladder are named for what they are ("side check", "screen",
  "external check"). Repo codes (rung 6d1, R1-R4, KS, M0) appear only as small grey tags with the GitHub icon
  (`<a className="repo-tag">`, `<p className="repo-tag-line">`) linking to the repo folder; in the Experiment
  Map only through an entry's code links. Repo folders are not renamed; new ones get descriptive names.
  A repo folder the site documents but that has no README of its own gets a short stub README that only links
  to that site section (and to the RESULTS.md holding the detailed record), not a second write-up (my decision, 2026-12-22).
- Every experiment is documented and pushed without asking (rule in the global
  instructions). Parent READMEs here: `EXPERIMENTS.md`, and the family README
  (`predpreygrass/evolutionary/README.md` or the `non_evolutionary` equivalent).

## 6. Current priorities

<!-- Keep short. Detailed status lives in each module's RESULTS.md. -->
- **Core test**: predators reproduce more with cooperation than without it, *and*
  cooperators are not out-reproduced by defectors living among them (section 1; applies to every level
  claimed in PredPreyGrass). The first alone shows cooperation is useful; only both show it can last.
- **New cooperation lines: STOPPED** (2026-12-14, my decision): do not propose or start new ones until I reopen the
  search; any exception needs my approval and the entry checks in section 3. The goal in section 1 stands. The items
  below are closed; each module's RESULTS.md holds the figures, approvals and dates.
- **Search for costly cooperation in PredPreyGrass: closed 2026-12-13** (my decision): in every line cheating did not
  pay, cooperation did not last, or the test could not tell. Conclusion on human-cooperation-site,
  `docs/costly-cooperation-in-predpreygrass.md`.
- **Screens with a changed environment (2026-12-13 to 2026-12-15): all closed, none showed
  cooperation protected against cheaters.** In the gift screens the reasons were: a gift was worth too little against its cost, was not shown to be repaid, or was not
  shown to cost the giver anything (then no dilemma).
  - Two foods that cannot replace each other, gifts
    (`predpreygrass/non_evolutionary/discrete_space/complementary_gift_screen`): no cost shown for meat; fruit gifts too
    seldom or not stable.
  - Calls to short-lived food (EvolvedCooperation `food_calls`): calling lasted only as a minority of about 6%.
  - A larger share for non-helpers in the hunt of the README GIF
    (`predpreygrass/evolutionary/discrete_space/stag_hunt_bystander_share`): refusing pays from
    a share of 30%, cheaters that step back when not needed spread from 50%; no protection found.
  - Direct reciprocity with two necessary foods
    (`predpreygrass/evolutionary/discrete_space/direct_reciprocity_two_foods`, three runs, the last with a call for
    help): a gift was worth 1.3-2.6x its cost (3 needed), not shown to be repaid.
  - Hunters and gatherers (`predpreygrass/evolutionary/discrete_space/specialist_exchange`): 2.2-2.4x where all give,
    better than between equal predators (1.3-1.5x), repayment undecided; with a wait of 200 steps between births gifts
    were repaid by a rough guide, but no cost of giving was shown.
  - Seasons and stored fruit (`predpreygrass/evolutionary/discrete_space/seasonal_exchange`): as with that wait; seasons
    not shown to improve repayment.
- **Food value that is strongly non-linear: closed 2026-12-17** (confirmed by me). The paper comparison
  (`research_notes/forager_nonlinear_food_value`) found one candidate: gifts of carried meat that partly rots, worth 3
  times their cost or more in a band of settings. With giving and strictness both evolving (EvolvedCooperation
  `rotting_meat_exchange`) giving held in 0 of 24 settings, in the first run and again after a fault in its never-givers
  was repaired. With longer lives it held up far better but met the bar in 0 of 8 settings (4 needed): it came and went,
  with about a third cheaters. Not level 2 (cooperation, once common, lasts). More needs my approval.
- **Kin selection in PredPreyGrass: closed 2026-12-16** (my decision, goal not reached). Costly help between relatives,
  starting rare, with a benefit from the ecology, has not been shown in PPG. The last attempt (fertile adults helping by
  place only, in a smaller world) passed its first milestone (relatedness 0.30 by place) and not the second: gifts were
  worth 1.0-2.9x their cost (8.8 needed after competition between relatives), and a rescue about 2.3 descendants per
  extra infant weaned (about 15 needed). No help gene was built or tested. This closes energy gifts by place (and
  hunger), not every form of help. An earlier world of about 21 prey was too small: chance often beat even a large
  advantage. Details, and my design decisions of 2026-12-15: `GOALS_KIN.md`, `PORT_KIN_MODELS.md` and
  RESULTS.md on branch `research/kin-selection-ks00-02` (unmerged, stays so).
  Reopening needs my approval, and these rules then still hold: (1) before a world is built or run, a calculation on
  paper shows **r x b clearly above c** (r: relatedness of helper and receiver compared with the population; b: extra
  offspring of the receiver; c: offspring the helper loses), all three estimated from the ecology, not set by hand, with
  b and c counted after competition between relatives for food and space; meeting it allows a proposal, not a start; (2)
  the helpers are **predators** (they stand for humans), not prey; (3) levels 1 and 2 are tested by the growth of a rare
  lineage over about 5 generations against neutral markers, not by full takeover; (4) no waiting periods before a line
  is reopened.
  **One exception: the camp fire (2026-12-22 to 2027-01-01), CLOSED (my decision, 2027-01-01).** Help that saves energy instead of moving
  it, outside PPG (EvolvedCooperation `camp_fire_*`). The screen was not passed (graded partial level 1, my decision); the level test was
  passed: **level 1 with a dilemma** (cooperation starting rare arises and lasts while defectors keep arising) at one fuel cost (1.90),
  against never-helpers and half-helpers, with hunting on the 49 grounds around a camp; warmth per unit of fuel is set by hand. Thirteen
  follow-ups, none of which tested a level: with hunting on the 9 nearest grounds helping missed the bar, and on the camp's own ground
  (nearest to PPG) it was lost when predators could move to warmer camps and take their hunt along. What brought it back there (nobody
  moving, random moves, or hunting at home with following held fixed) is set by hand, so no design for PredPreyGrass follows, and no further
  step towards camps in PPG is proposed. Open: which part of moving to warmer camps does it, and how helping comes back after a fall.
  Closing summary and the record of each follow-up: `research_notes/camp_fire_in_predpreygrass`. The hard stop holds; more needs my
  approval.
