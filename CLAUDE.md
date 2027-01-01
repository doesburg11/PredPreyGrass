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
- **Search for costly cooperation in PredPreyGrass closed** (2026-12-13, my decision): in every line cheating did not
  pay, cooperation did not last, or the test could not tell. Conclusion on human-cooperation-site,
  `docs/costly-cooperation-in-predpreygrass.md`. The goal in section 1 stands. Work on it was paused and **reopened the same day**
  (2026-12-13, my decision: go on searching, with a changed environment). Three approved first screens are done and
  closed (2026-12-14; more needs my approval): `complementary_gift_screen` (gifts in the world with two foods that cannot
  replace each other: not passed; receivers gained 0.3 to 0.9 births, but meat showed no cost to the giver and fruit gifts
  were too seldom or not stable), EvolvedCooperation `food_calls` (calls to short-lived food: not passed; calling lasted
  only as a minority of about 6%, never-callers spread when all called) and `stag_hunt_bystander_share` (a larger share
  for non-helpers in the hunt of the README GIF: refusing pays from a share of 30%, cheaters that step back when not
  needed spread from 50%; a temptation and a control, no protection). Also approved (2026-12-13): `direct_reciprocity_two_foods` (two necessary foods, one screen of three stages, hard stop after it;
  2026-12-14 not passed at stage 1: without giving, numbers swung below 50 with newborns on a random cell; giving never tested). Any
  other new line needs my approval and the entry checks in section 3.
  **Stopped here** (2026-12-14, my decision): no follow-up to these screens; do not propose or start new cooperation lines
  until I reopen it. One exception, approved later that day: `direct_reciprocity_two_foods`, one second run of the same three stages on a grid
  four times as large (`PREREG2.md`), hard stop after it. Done 2026-12-14, not passed at stage 2: a gift was worth 1.3-1.6x its cost where all give,
  2.1-2.6x where nobody does (3 needed), and was not shown to be returned often enough. Reopened by me the same day
  for one more test only: a call for help heard from afar (`PREREG3.md`), hard stop after it. Done, not passed: more calls
  were followed by one the other way (53-55%), but not shown to repay the cost of giving. The stop holds again for everything,
  with one more exception approved that day: `specialist_exchange` (is a gift worth more between a hunter and a gatherer?), one screen, hard stop after it.
  Done, not passed: a gift was worth 2.2-2.4x its cost where all give, better than between equal predators (1.3-1.5x), but not
  shown to be repaid often enough (undecided, just above zero). Reopened by me the same day for one more test only: the same with a
  wait of 200 steps between births (`PREREG2.md`), with equal predators that also wait as a further comparison (`PREREG3.md`), hard stop after it. The wait: done 2026-12-15, not passed:
  gifts were repaid by the rough guide, but giving was not shown to cost anything (no dilemma shown); with the same wait specialists did better than equal predators, among whom giving
  cost and was not repaid by that guide. Line at its hard stop. A screen of
  `seasonal_exchange` (seasons, stored fruit, a wait of 100 steps) was queued behind it and cancelled by me the same evening before it
  ran (chance of passing about 8%); run after all at my request (2026-12-15), hard stop after it. Done, not passed: as with the 200-step wait, gifts were repaid by the rough guide, but
  giving was not shown to cost anything (no dilemma shown); seasons were not shown to improve repayment. The stop holds for everything else.
- **Forager model with non-linear food value (2026-12-16, my decision)**: after the gift lines (site: "Moved energy" on the page Costly Cooperation in PredPreyGrass) the
  linear conversion of energy into births looks like the obstacle. Approved: a **paper comparison** of forager models (literature, EvolvedCooperation,
  the archive) where food value is strongly non-linear (food that spoils, long childhood dependency, limited storage), aiming at a design with a clear
  dilemma and a benefit produced by the ecology. In a new chat. A design or any building needs my approval after the comparison. Predicted: a suitable
  design found ~30%; level 2 from there ~10-15%. Done 2026-12-17 (`research_notes/forager_nonlinear_food_value`): in a calculation, gifts of carried meat
  that partly rots are worth 3 times their cost or more in a band of settings. **Approved 2026-12-17 (my decision): one screen** in which giving and
  strictness both evolve (EvolvedCooperation `rotting_meat_exchange`), hard stop after it. Done the same day, not passed (level 1 and 2): giving held in 0 of 24
  settings (5 needed); givers became stingy. **Fault found the same day, after the verdict**: the "never-givers" in that screen paid back gifts they had
  received, so true never-givers were never tested; with them, rare givers have fewer births in all 24 settings (fixed types). **Repaired and run again the
  same day** (my decision), hard stop after it. Done, not passed (level 1 and 2): giving again held in 0 of 24 settings, at 2 to 53% of the generous start; never-givers came back
  (14 to 95%), givers were stingy, and memory of the partner did not keep cheaters out. The small-steps sentence in entry check 6 was tried before that run and failed: it said go on
  for level 2 in 18 of 24 settings (for level 1 it said stop, rightly). That sentence was replaced the same day (my decision). Reopened by me the same day for one short evolving trial only,
  with longer lives so that a life holds 25 to 43 gifts instead of 2 to 4 (`PREREG3.md`), hard stop after it. Done: STOP, giving lasted by the registered bar in 0 of 8 settings
  (4 needed). It held up far better, though: with partnerships of about 60 days it averaged 94 to 105% of the generous start (1 to 6% with shuffled memory), but it came and went and about a third
  were cheaters (25% allowed); with partnerships of 18 days 29 to 54%. Not level 2. Line closed (confirmed by me, 2026-12-17); more needs my approval.
- **Kin selection: CLOSED 2026-12-16** (my decision, goal not reached; closing at the end of this item). Earlier: **reopened, started afresh** (2026-12-14 late evening, my decision; the one-week wait was removed, I do not want
  waiting periods). **Plan (2026-12-15, my decision): Codex's KS-00 to KS-05 with the roles swapped**: predators inherit their policy (starting from the trained one), prey keep a
  fixed trained policy, original discrete rules in a scaled-up world, no built-in preference for relatives; on branch `research/kin-selection-ks00-02`. Also still asked: the calculation below. **Help for KS-04 (2026-12-15, my decision): help by predators whose fertility fades gradually, with a random element** (a wait between births that grows with age and is drawn at random), given to neighbours, with relatives **recognisable but no built-in preference** (2026-12-15, my decision: an imperfect cue such as own children and grandchildren, seen by the network and by the help decision; help to neighbours with and without the cue are separate inherited amounts that start equal, so selection decides whether recognition is used; control: the cue shuffled); asexual first, sexual later. This changes the original ecology (a departure from Codex's plan, accepted). b, c and r are measured as regressions on the help gene (`KS04_HAMILTON.md`, `PORT_KIN_MODELS.md` on the branch); first a screen of newborn value and stored energy, without help. History: costly help between
  relatives, starting rare, with a benefit that comes from the ecology, has not been shown in PPG, and in most screens help was worth too
  little. Before a world is built or run, a calculation on paper must show that Hamilton's rule holds with room to spare:
  **r x b clearly above c** (r: relatedness of helper and receiver compared with the population; b: extra offspring of the receiver;
  c: offspring the helper loses). All three are estimated from the ecology, not set by hand, and b and c are counted after
  competition between relatives for food and space. The helpers are **predators** (they stand for humans), not prey. This replaces the
  earlier "at least 3 times the cost", which ignored r. Meeting the condition allows a proposal, not a start: that still
  needs my approval and the entry checks in section 3. The pilot on branch `research/kin-selection-ks00-02` (unmerged) tested no helping;
  its world of about 21 prey is too small: chance often beats even a large advantage.
  **Restart (2026-12-15 evening, my decision)**: KS-04 (help by old predators) was not demonstrated and help past fertility showed no cost,
  so the goals were set afresh in `GOALS_KIN.md` on the branch: **costly help by fertile adults, given by place only (no recognition),
  in a smaller PPG world** so that the tests can finish. Milestones M0 (small world, tests finish), M1 (r x b > c measured there), M2
  (level 2), M3 (level 1); each needs my approval; if M1 fails the line stops. For this line, levels 1 and 2 are tested by the growth of a rare
  lineage over about 5 generations against neutral markers, not by full takeover (2026-12-15, my decision: takeovers take too long).
  **Closed (2026-12-16, my decision)** at the hard stop. M0 passed (r 0.30 by place). M1 was not reached, so no help gene was built or tested. A paper
  comparison and three gift screens (all stopped at halfway) fell short of the corrected bar of 8.8: b/c 2.9 for gifts to newborns, 1.7 to
  helpless infants (a new life history) and 1.0 to hungry infants. A measurement then put the value of a rescue at about 2.3 descendants per extra
  infant weaned; about 15 was needed. A cost to fertile helpers was shown, so a dilemma is possible, but the benefit was too small. This closes
  energy gifts by place (and hunger), not every form of help. Details: `GOALS_KIN.md` on branch `research/kin-selection-ks00-02` (unmerged).
  Reopening needs my approval. **One exception, approved 2026-12-22**: help that saves energy instead of moving it (`research_notes/kin_help_that_saves_energy`),
  a camp fire screen outside PPG (EvolvedCooperation `camp_fire_screen`), hard stop after it. Done, not passed: helping arose, lasted and was lost in both
  controls over fuel costs 1.36 apart (1.5 needed); graded partial level 1 (my decision). Line closed (confirmed by me, 2026-12-22); more needs my approval. **Approved 2026-12-31 (my decision): one test**, the framework's full level test at one fuel cost in that band (EvolvedCooperation `camp_fire_level_test`), hard stop after it. Done, passed: level 1 with a dilemma at cost 1.90, against never-helpers and half-helpers (re-grade eleventh addendum; limits there). **Approved 2026-12-31 (my decision): one step**, the screen's checks with hunting closer to home (EvolvedCooperation `camp_fire_hunting_range`), after a paper note (`research_notes/camp_fire_in_predpreygrass`: no room for the rule in PredPreyGrass as it is, with camps added not shown). Done, not passed: the checks held with hunting on 25 grounds and not on 9 (helping arose in 11 of 20 runs and stayed in 17 of 20, 18 needed) and helping was lost on the own ground only; without following it stayed at every range (reported). No level claimed there; level 1 stays a result with hunting on the 49 grounds around a camp. No further step towards camps in PredPreyGrass is proposed. **Approved 2026-12-31 (my decision): one check**, what following warm camps does when hunting is local (EvolvedCooperation `camp_fire_following_check`), hard stop after it. Done, passed: on 9 grounds and on the own ground the screen's checks held when nobody could follow (helping arose and stayed in 20 of 20 runs, both controls lost it), and the fuel brought was lower with following (0.35 against 0.55, and 0.006 against 0.51; with 49 grounds 0.48 against 0.55). Which part of following does it was not tested; predators that cannot move to a warmer camp are an assumption that favours helpers, so it is no design for PredPreyGrass. No level claimed. **Approved 2026-12-31 (my decision): one test**, a limit on joining a camp as a setting of its own, apart from the 14 places for newborns (EvolvedCooperation `camp_fire_join_limit`), hard stop after it. Done, not passed: with 9 grounds a limit of 7 or 10 met the screen's checks (helping arose and stayed in 20 of 20 runs each; fuel 0.54 against 0.36 with the limit of 14), and with the own ground only helping was lost at every limit, also where 85% of the looks at a warmer camp were turned away; with 49 grounds fuel was lower without a limit (0.32 against 0.48) but the checks still held. The reading "full camps keep followers out" is not confirmed as a whole; why helping is lost on the own ground was not tested; the limit is set by hand. No level claimed. **Approved 2026-12-31 (my decision): one test**, moves to camps drawn at random with hunting on the own ground (EvolvedCooperation `camp_fire_random_moves`), hard stop after it. Done, passed: with random moves at least as frequent as moves to warmer camps at their most, helping arose and stayed in 20 of 20 runs from each start (fuel 0.44, against 0.52 with no moves and 0.006 with moves to warmer camps, where it was lost again); random moves lowered fuel step by step, and at four times that rate helping missed the bars; helping was also lost when a predator that had seen a warmer camp left and landed at random (outside the verdict), so the choice of warm camps is not shown to be the cause, and which part of the rule for leaving does it was not isolated; the chance of a random move is set by hand. No level claimed. **Approved 2027-01-01 (my decision): one test**, a price in energy on a move to a warmer camp with hunting on the own ground (EvolvedCooperation `camp_fire_travel_cost`), hard stop after it. Done, not passed: no price among five (the upkeep of 1 to 16 steps) brought helping back; up to 8 steps helping was lost as with free moves (fuel at most 0.15 in at least 19 of 20 runs from each start) and the price lowered the rate of moves little (to 91 to 99% of the free rate); at 16 steps helping never arose from no helping (0 of 20 runs), and from full helping 9 of 20 runs met the bar (6 above it at the end); predators that could evolve a bar for the warmth a move must gain also missed the bars (2 and 16 of 20 runs at 16 steps, 18 needed); higher prices were not run, the price is flat and set by hand, and why it did so little was not tested. No level claimed. **Approved 2027-01-01 (my decision): one check**, a measurement of what goes together with a predator's own fuel where helping is lost on the own ground (EvolvedCooperation `camp_fire_crowding_check`; no new rule, seven earlier settings run again), hard stop after it. Done: the registered verdict step stopped at a check of the data over a margin of rounding and gave no verdict; an amended step, fixed and reviewed before it ran, gave passed on the same runs with the registered test and bars (a deviation, made after a limited look at the figures of that check). With moves to warmer camps helping was lost in 20 of 20 runs from each start, and in every run, among predators of the same step, those with more fuel sat in fuller camps where the hunt brought less and lost more in food than they got in warmth (per unit of fuel 2.65 and 2.75 times the fuel's cost against 1.45 and 1.36); with no moves and with random moves food and warmth together rose with own fuel. Limits: with no moves the hunt of those with more fuel also brought less; set against no moves the warmth differed by more than the food; helping was also lost in two settings where the food lost only about equalled the warmth. A pattern that goes together with the loss, not shown to be the cause; no design for PredPreyGrass follows. No level claimed. **Approved 2027-01-01 (my decision): one test**, a predator that moves to a warmer camp keeps hunting on the ground it started on, with hunting on the own ground (EvolvedCooperation `camp_fire_food_at_home`), hard stop after it. Done, not passed: with that rule the fuel brought was higher than where a mover's hunt goes along (0.20 from no helping and 0.44 from full helping, against 0.006) and predators moved more often, but helping arose in 5 of 20 runs and stayed in 16 of 20 (18 needed from each start; lost in 13 and 3), the outcome the registration calls in between; so in the model the rule raised the fuel without bringing helping back at the bars, and which of the things the rule changes raised it was not shown; where helping was rare, more own fuel still went with a lower balance of energy (food and warmth together 0.79 times the fuel's cost; predators compared, no test of a difference); where a newcomer's offspring in the camp kept her ground too, helping arose and stayed in 20 of 20 runs from each start (outside the verdict; that setting changes more, a lead and not a cause); the control with newborns in a random camp missed its bar in both settings; the rule is set by hand and is not one a predator could follow at no cost, so no design for PredPreyGrass follows. No level claimed. **Approved 2027-01-01 (my decision): one test**, on top of that rule the fire of a camp does not warm a predator that moved in, which is warmed by its own fuel only (EvolvedCooperation `camp_fire_warmth_at_home`), hard stop after it. Done, not passed: helping met the bar in 0 of 20 runs from no helping (lost in 19) and in 15 of 20 from full helping (18 needed from each start), and from no helping the fuel brought was lower than with the hunt at home alone (0.06 against 0.31), where the test asked whether it was higher; in no run was helping kept together with moves at the bar, and where following could evolve the runs with helping kept had few moves (a look after the verdict; not shown to be the reason); where a newcomer's offspring in the camp were not warmed either, helping arose and stayed in 20 of 20 runs from each start with few moves left (0.09 per 1,000 predator-steps, a fifth of the bar; outside the verdict); with following held fixed for every predator the hunt at home alone kept helping in 19 and 20 of 20 runs while predators kept moving (outside the verdict; the forecast was a miss; no controls run, not explained); which of the things the rule changes lowered the fuel was not shown; the rule is set by hand, so no design for PredPreyGrass follows. No level claimed. **Approved 2027-01-01 (my decision): one test**, the one setting of that test in which helping held while predators kept moving (following held fixed for every predator, with the hunt at home) run again with its two controls (EvolvedCooperation `camp_fire_fixed_following`), hard stop after it. Done, not passed: helping arose and stayed in 20 of 20 runs from each start while predators kept moving (2.27 and 2.15 moves per 1,000 predator-steps, bar 0.48), and it was lost in 20 of 20 runs from each start when the fire's warmth went to a random camp; but with newborns in a random camp it was lost in 3 and 2 of 20 runs only (18 needed from each start; kept in 8 and 11; fuel 0.26 and 0.27, against 0.51 and 0.55), so the run does not show that helping there needs newborns to start near their mother, and whether helping holds there for another reason or falls too slowly for runs of this length was not told apart; with following held fixed and the hunt going along with the mover helping was lost in 20 of 20 runs from each start, so with following held fixed helping met the bar with the hunt at home and not without it, in the model (outside the verdict; what about the rule for the ground makes that difference was not shown); with following held fixed a tenth lower, or evolving from the highest rate or from none, helping met the bar from full helping (20, 19 and 18 of 20 runs) and missed it from no helping (13, 14 and 15), and none of the three registered readings of why was made; following held fixed is set by hand and takes a trait away from evolution, so no design for PredPreyGrass follows. No level claimed. **Approved 2027-01-01 (my decision): one test**, the tested setting of that test and its two controls run five times as long (1,000,000 steps), with two outcomes registered beforehand for the control with newborns in a random camp, falls or holds (EvolvedCooperation `camp_fire_random_birth_length`), hard stop after it. Done, holds: over steps 500,001 to 1,000,000 helping stayed in the tested setting (20 of 20 runs from each start) and was lost with the fire's warmth sent to a random camp (20 of 20), and with newborns in a random camp it was lost in no run (fuel above 0.15 in 20 of 20 runs from each start, 0.27 and 0.26; over the last fifth -0.010 and +0.003 against its level at the length of the test before, where a fall of 0.05 would have failed; over the second half 0.21 and 0.19 above the random fire's); so by the registered bars the miss of the test before was not a matter of runs five times too short, and a slower fall stays possible; helping there was not kept at the bar either (13 and 8 of 20 runs, 18 needed) and stood at about half the level of the tested setting (that control also changes a newborn's hunting ground, so the difference is not shown to be kinship's); in every run of that control the fuel went both to 0.15 or less and to 0.25 or more (a look after the verdict), so 0.26 is a mean over swings; what holds helping there and what drives the swings was not tested; following held fixed is set by hand, so no design for PredPreyGrass follows. No level claimed. **Approved 2027-01-01 (my decision): one test**, that control with newborns in a random camp run again with one change each, fuel that mutates a tenth as often and nobody able to move, each with two outcomes registered beforehand, lost or holds (EvolvedCooperation `camp_fire_random_birth_cause`), hard stop after it. Done, moves (the registered name for lost without moves and holds with a tenth of the mutations): over steps 500,001 to 1,000,000 the three settings of the test before came back (helping stayed in 20 of 20 runs from each start, was lost in 20 of 20 with the fire's warmth sent to a random camp, and with newborns in a random camp the fuel was 0.27 and 0.29, above 0.15 in every run); with nobody able to move, helping with newborns in a random camp was lost in 20 of 20 runs from each start (fuel 0.04), while without moves and with newborns near their mother it stayed in 20 of 20; with a tenth of the fuel mutations from step 200,001 it was lost in 1 and 0 of 20 runs and the fuel stood higher, not lower (0.44 and 0.44, which is 0.17 and 0.15 above the usual rate; at the bar for kept in 19 and 18 of 20 runs, and with a tenth from the start of the runs in 20 and 18, counts outside the registered tests); with the fire's warmth sent to a random camp a tenth of the mutations did lower the fuel (0.008 against 0.06); so that level did not need the usual supply of fuel mutations and goes with moves to warmer camps, at a measured kinship among camp mates close to zero; what holds it, and what part the remaining mutations play, is not resolved; not shown: that moving makes fuel pay the predator that brings it (among predators of the same step more fuel still went with fewer births less deaths; predators compared), what about moving matters (taking all moves away also changes who shares a camp and how full camps are), and how the two changes work together (no moves with a tenth was not run); the forecast gave this outcome 6% and helping lost with either change 57%, a miss; following held fixed is set by hand, so no design for PredPreyGrass follows. No level claimed. **Approved 2027-01-01 (my decision): one measurement**, what a fall of helping is made of in that control with newborns in a random camp, at the usual rate of fuel mutations and a tenth of it (EvolvedCooperation `camp_fire_fall_trace`; no new rule, a record of descent that only watches), hard stop after it. Done, no excess found (the registered name): low-fuel newborns of helpers, born while helping was up and few predators brought low fuel, had 5,000 steps later 0.97 times the descendants of newborns of about the same moment whose fuel did not change (0.86 to 1.10) and with a tenth 0.87 times (0.78 to 0.97); the same count gave 4.90 with the fire's warmth sent to a random camp (the check that the method can see an excess) and 0.52 with newborns near their mother; of the falls 172 of 325 and 99 of 133 were made mostly of low-fuel lines that were new since helping last came up; so the reading that a fall starts with a low-fuel newborn that gains among helpers from the moment it is rare is not supported, and not excluded; helping is not shown to be protected there; not shown: what carries a low-fuel line from rare to common, why falls were rarer with a tenth of the mutations (0.48 against 3.83 per 100 rows with helping up), how helping comes back; the forecast gave this outcome 61%; following held fixed is set by hand, so no design for PredPreyGrass follows. No level claimed. **Approved 2027-01-01 (my decision): one last test and a closing summary.** The test set the share of low-fuel predators by hand in that control with newborns in a random camp (EvolvedCooperation `camp_fire_low_fuel_share`), hard stop after it. Done, grows at the higher tested shares: low fuel grew at 35% and 50% of the predators and changed little at 2% to 20% (it shrank at 5% and 10%); when nobody could move it grew at every share, with newborns near their mother it shrank at every share; camp-mates left low-fuel predators 1.3 to 1.4 times as often as helpers (counted, not tested as a cause); not shown: why, what happens between the tested shares, how helping comes back; the forecast gave this outcome 35%; following held fixed is set by hand, so no design for PredPreyGrass follows. No level claimed. **Camp fire follow-ups CLOSED 2027-01-01 (my decision)**; closing summary in `research_notes/camp_fire_in_predpreygrass` and on the site. The hard stop holds; more needs my approval.
