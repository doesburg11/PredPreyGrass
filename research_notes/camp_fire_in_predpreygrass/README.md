# Can the camp fire's rule work in PredPreyGrass? A paper note (2026-12-31)

**Status: paper only.** No code was written and nothing was run; the numbers are hand calculations on stored results. Asked for by the user on
2026-12-31 ("do the paper note on the camp fire in PredPreyGrass"), after the camp fire reached level 1 with a dilemma outside PredPreyGrass
(EvolvedCooperation `ecological_models/camp_fire_level_test`, 2026-12-31). The camp fire line is at its hard stop and the kin line is closed
(PredPreyGrass `CLAUDE.md` section 6). Building anything needs the user's approval; this note only reports. Follows
[`../kin_help_that_saves_energy/README.md`](../kin_help_that_saves_energy/README.md), where the camp fire was first proposed.

## Closing summary of the follow-ups (2027-01-01)

The camp fire follow-ups are closed (user's decision, 2027-01-01). Thirteen were run after the level test, all in EvolvedCooperation and
none in PredPreyGrass; none tested a level. Together:

- **What holds:** level 1 with a dilemma (cooperation starting rare arises and lasts while defectors keep arising) at one fuel cost, with
  hunting on the 49 grounds around a camp. The screen's checks also held with 25 grounds.
- **What is lost:** with moves to warmer camps as the model has them, helping missed the bar with hunting on 9 grounds. On the camp's own
  ground, the setting nearest to PredPreyGrass, with the hunt going along with a mover, it was lost.
- **What brought it back in the model:** nobody moving, moves to camps drawn at random (at the tested rate, not at four times that rate), or
  newcomers that keep hunting at home while everybody follows at one fixed rate. That last world still missed its control with newborns in a
  random camp. All are set by hand. A limit on joining helped with 9 grounds only; none of the five prices on a move brought helping back
  from both starts.
- **What moves do besides:** with newborns in a random camp, helping (under that last rule) keeps falling and coming back, and is lost
  without moves. With the share of low-fuel predators set by hand, low fuel changed little at 2% to 20% and grew at 35% and 50%; without
  moves it grew at every share, and faster.
- **What stays open:** which part of leaving for warmth destroys helping on the own ground, how helping comes back after a fall, and
  anything of this last world where following can evolve.
- **For PredPreyGrass:** no design follows. It has no camps, the room for the rule is too small as it is (short answer below), and every
  rule that kept helping with local hunting is an assumption in favour of helpers.

The dated records of each follow-up come next; the paper note itself starts at **Question**.

**Outcome (2026-12-31):** the user approved the step named in section 9 (hunting closer to home, in the camp fire's own model). **Not
passed, closed**: at fuel cost 1.90 the screen's four checks held with the hunting ground drawn among 49 and among 25, and not among 9
(helping arose in 11 of 20 runs and stayed in 17 of 20, 18 needed; mean fuel 0.29 to 0.36 against 0.47). With the own ground only, helping was
lost. The room measured there was 3.45, 3.40, 3.32 and 0, as section 3 expected, so the room did not tell the range that failed from the two
that held. In reported arms without following, helping stayed at every range, also on the own ground only. Registered decision: no further
step towards camps in PredPreyGrass is proposed. Details: EvolvedCooperation `ecological_models/camp_fire_hunting_range/RESULTS.md`. The text
below is as written before that step.

**Check after it (2026-12-31):** the user approved one check of what following does there (EvolvedCooperation
`ecological_models/camp_fire_following_check`). **Passed, closed**: every arm was run with following and without, both controls included. With 9
grounds and with the own ground only, all four checks held when nobody could follow, and the fuel brought was lower with following (0.35 against
0.55, and 0.006 against 0.51; with 49 grounds 0.48 against 0.55). No run died out and the arms differed in that one switch, so the lower fuel is
an effect of following in that model; which part of following does it was not tested. For this note it matters in two ways. First, on the own
ground the room is 0, yet helping stayed without following: the room alone does not tell the arm that kept helping from the one that lost it, so
the yardstick of section 1 is not the whole story there. Second, predators in PredPreyGrass eat where they walk and can move, which is the
setting in which helping was lost or unreliable in the camp fire; movement there is free and learned, not the rare look for a warmer camp of the
model, so this is a caution and not a test. No port and no further step is proposed. Details: that module's RESULTS.md.

**Test after that (2026-12-31):** the user approved one test of a reading the check had left open: a camp of 14 takes no newcomer, so full
camps keep followers out, and with local hunting camps stay open (EvolvedCooperation `ecological_models/camp_fire_join_limit`). The limit on
joining a camp became a setting of its own (no limit, 14, 10 or 7 members; newborns still by the 14 places). **Not passed, closed.** With 9
grounds a limit of 7 or 10 met the four checks (helping arose and stayed in 20 of 20 runs each; fuel 0.54 against 0.36 with the limit of 14);
those two limits turned away 97% and 90% of the looks at a warmer camp. With the own ground only helping was lost at every limit, also where
85% of the looks were turned away. With 49 grounds fuel was lower without a limit (0.32 against 0.48), but the checks still held. The reading
is not confirmed as a whole, and why helping is lost on the own ground at every limit was not tested. For this note: a limit on newcomers by
number alone, set by hand, did not protect helping in the setting nearest to PredPreyGrass, where predators eat where they walk. It is a
caution, not a test of PredPreyGrass. No port and no further step is proposed. Details: that module's RESULTS.md.

**Test after that, the second (2026-12-31):** the user approved one test of why helping is lost on the own ground: is the arrival of newcomers
enough, or does it take their arriving where it is warm (EvolvedCooperation `ecological_models/camp_fire_random_moves`)? With hunting on the
own ground only, predators moved to a camp drawn at random, at six fixed chances. **Passed, closed.** With random moves at least as frequent
as moves to warmer camps at their most, helping arose and stayed in 20 of 20 runs from each start (fuel 0.44, against 0.52 with no moves);
with moves to warmer camps it was lost again (0.006). Random moves lowered the fuel brought step by step, and at four times that rate helping
missed the bars. Outside the verdict, helping was also lost when a predator that had seen a warmer camp left and landed in a camp drawn at
random (0.018), in a world with more moves and a higher evolved tendency to move. So the verdict does not show that the choice of warm camps
is the cause; a reading that fits all the worlds run, and was not tested, is that the loss goes with predators leaving once a warmer camp is
in sight, wherever they land. For this note: the assumption under which helping held on the own ground weakens from "predators cannot move"
to "predators move without regard to warmth", which is still set by hand. In PredPreyGrass predators learn where to go; whether a design can
keep helping there while predators are free to leave for warmer places is an open obstacle. It is a caution, not a test of PredPreyGrass. No
port and no further step is proposed. Details: that module's RESULTS.md.

**Test after that, the third (2027-01-01):** the user approved one test of whether an ordinary cost of travel can stand in for those
assumptions (EvolvedCooperation `ecological_models/camp_fire_travel_cost`). With hunting on the own ground only, a move to a warmer camp cost
the mover energy, at five prices from the upkeep of 1 step to that of 16 steps. **Not passed, closed.** No price brought helping back. Up to
8 steps it was lost as with free moves (fuel at most 0.15 in at least 19 of 20 runs from each start); at 16 steps it never arose from nobody
helping, and from everybody helping 9 of 20 runs met the bar over the second half of the run (6 were above it at the end). Up to 8 steps
the price lowered the rate of moves little (to 91 to 99% of the free rate); at 16 steps to 82% and 63%. Followers that can evolve a bar for the
warmth a move must gain also missed the bars (2 and 16 of 20 runs at 16 steps, 18 needed). Why the price did so little was not tested; one
reading worked out after the run is that moves are rare in a life (about one per 17 lives with free moves), so the price is a small cost
averaged over a life. For this note: a flat price on travel, at the values run, does not remove the obstacle found on the own ground. Higher
prices were not run, and a price that grows with distance or takes time was not modelled. It is a caution, not a test of PredPreyGrass. No port
and no further step is proposed. Details: that module's RESULTS.md.

**Measurement after that (2027-01-01):** none of these tests showed why helping is lost on the own ground once predators can leave for a
warmer camp. The user approved one measurement of one explanation: predators pile up in the warmer camps, and on the own ground every extra
member takes food from the others, so that a helper loses in food what it saves in warmth (EvolvedCooperation
`ecological_models/camp_fire_crowding_check`). It adds no rule; seven earlier settings were run again and the world counted, for every
predator in every step, its fuel, the food its hunt could be expected to bring, its warmth, the members of its camp and the moves into and
out of its camp. **The registered verdict step gave no verdict** (it stopped at a check of the data: two sums of the same numbers, added in
another order, differed by 1.12 parts in a billion in one run, and 1 was allowed). **An amended step gave PASSED** on the same runs with the
registered test and bars; the amendment was fixed and reviewed before it ran, and was made after a limited look at the figures of that check,
so it is a deviation from the registration. With hunting on the own ground and moves to warmer camps helping was lost in 20 of 20 runs from
each start, and in every run, among predators of the same step, those with more fuel sat in camps with a higher balance of moves in over
moves out, with more members and a hunt that brought less, and they lost more in food than they got in warmth (per unit of fuel 2.65 and
2.75 times the fuel's cost in food, against 1.45 and 1.36 in warmth). With no moves and with random moves helping arose and stayed and food
and warmth together rose with own fuel (1.13 and 1.01 times the fuel's cost). Limits, from comparisons made after the run: with no moves the
hunt of a predator with more fuel also brought less (1.98 costs); set against no moves the warmth that goes with own fuel differed by more
(1.66 to 1.76 costs lower) than the food (0.67 to 0.77); helping was also lost with a random landing and with a limit of 7 on joining, where
the food lost only about equalled the warmth; and with 9 grounds helping was kept in 17 of 20 runs from each start although food and warmth
together fell short of the fuel's cost where helping was rare. For this note: the measurement describes where the return on fuel goes in the
model when predators follow warmth and hunt where they live. It is a pattern that goes together with the loss, not a shown cause, and it
gives no rule that would keep helping in a world where predators move freely, which is what PredPreyGrass is. No port and no further step is
proposed. Details: that module's RESULTS.md.

**Test after that, the fourth (2027-01-01):** the measurement could not show a cause, because no world had changed the food a newcomer takes.
The user approved one test that changes one rule by hand (EvolvedCooperation `ecological_models/camp_fire_food_at_home`): with hunting on
the own ground and moves to warmer camps, a predator keeps for life the hunting ground of the camp it started in, so a move adds no hunter
to the ground of the camp joined and takes none from the ground of the camp left. **Not passed, closed.** The reference held (no moves:
helping arose and stayed in 20 of 20 runs from each start; moves with the hunt going along: lost in 20 of 20, fuel 0.006). With the rule
the fuel was higher (0.20 from nobody helping and 0.44 from everybody helping, by the registered comparison from each start) and predators
moved more often (2.2 and 2.1 moves per 1,000 predator-steps against 0.5), but helping was kept in 5 and in 16 of 20 runs where 18 were
needed from each start (lost in 13 and 3): the outcome the registration calls "in between". So in the model the rule raised the mean fuel
without bringing helping back at the bars. Which of the things the rule changes raised it is not shown: besides the food a newcomer takes,
the relief of the camp left, places held by predators that hunt elsewhere, how predators are spread over the grounds, and who shares a fire
against who shares prey. Where helping was rare (predators of the same step compared, no test of a difference), one unit more of own fuel
went with 0.6 times the fuel's cost less food (2.7 with the hunt going along, 2.0 without any moves) and with 1.4 costs more warmth (1.4 to
1.5 with the hunt going along, 3.1 without moves): together 0.79, so more own fuel still went with a lower balance of energy. Outside the
verdict, where the offspring a newcomer has in the camp keep her ground too, helping arose and stayed in 20 of 20 runs from each start (fuel
0.58); that arm changes more, so it is a lead and not a cause. With the fire's warmth sent to a random camp both arms met the bar for
helping lost; with newborns in a random camp helping was kept in 1 of 80 runs, but the count of lost runs missed its bar (17 and 16, and 18
and 14, of 20), so the screen's four checks held in neither arm. A look after the verdict: 20 of the 40 runs of the test arm had fuel between
0.47 and 0.55 over their second half, 16 had 0.15 or less and 4 lay in between, and in some runs helping came and went. For this note: a hunting ground that a predator keeps wherever it warms
itself is set by hand and is not a rule a predator in PredPreyGrass could follow at no cost; there predators eat where they walk. The test
shows that the level of fuel in the model's own-ground world with free moves depends on where a mover hunts, and leaves open why helping
does not come back at the bars with that rule changed (the sharing of warmth with newcomers was changed in no world). It is a caution, not a test of PredPreyGrass.
No port and no further step is proposed. Details: that module's RESULTS.md.

**Test after that, the fifth (2027-01-01):** the test above left open what the sharing of warmth with newcomers does. The user approved one
test that changes a second rule by hand on top of the first (EvolvedCooperation `ecological_models/camp_fire_warmth_at_home`): the fire of a
camp warms only the predators that started there; a predator that moved in is warmed by its own fuel only (its fuel still burns in that fire,
and the children it has in the camp are members). **Not passed, closed.** The reference held (no moves: helping arose and stayed; moves: lost
in 20 of 20 runs from each start; the hunt at home alone: helping kept in 11 and 14 of 20 runs, 5 and 16 in the test above). With the rule
for warmth added, helping met the bar in 0 of 20 runs from nobody helping (lost in 19) and in 15 of 20 from everybody helping (18 needed
from each start). From nobody helping fuel was 0.06 against 0.31 with the hunt at home alone: the test asked whether it was higher, and it
was lower (two arms that differ in that rule only; which of the things the rule changes lowered it is not shown). In no run was helping
kept together with moves at the bar (at least the rate of the arm with moves): in the three arms where following evolves and the fire does
not warm newcomers, 0 of 120 runs. Outside the verdict: where a newcomer's offspring in the camp are not warmed either, helping arose and
stayed in 20 of 20 runs from each start (fuel 0.53), with few moves left (0.09 per 1,000 predator-steps, under a fifth of the bar; the trait
for following at 0.02). A look after the verdict found the same in the test arm from everybody helping: the 15 runs with helping kept had
0.23 moves per 1,000 predator-steps, the 5 with helping lost 1.74. The registration had named this possibility beforehand (the rule takes
away what a mover gains and can lower the moves); that fewer moves are the reason for the helping is not shown. With following held fixed
for every predator (outside the verdict), the hunt at home alone kept helping in 19 and 20 of 20 runs at 2.2 moves per 1,000 predator-steps,
where the forecast was a miss; with the rule for warmth added, 12 and 20. Those arms differ from the others in more than one way and had no
controls, so that is a lead and no more. For this note: keeping the fire's warmth from newcomers, in this one way, did not bring helping
back at the registered bars in the model, and, where following could evolve, the runs in which helping stayed under that rule had few
moves (with following held fixed that does not hold). Both rules for
newcomers are set by hand; whether a predator in PredPreyGrass could follow them, or a camp enforce them, and at what cost, was not looked
at. It is a caution, not a test of PredPreyGrass. No port and no further step is proposed. Details: that module's RESULTS.md.

**Test after that, the sixth (2027-01-01):** the test above had one arm, outside its verdict and without controls, in which helping met the
bar while predators kept moving: the hunt at home with following held fixed for every predator. The user approved one test that runs it
again on new seeds with its two control worlds (EvolvedCooperation `ecological_models/camp_fire_fixed_following`). **Not passed, closed.**
The reference held. With following held fixed at 1 and newcomers that hunt at home, helping arose and stayed in 20 of 20 runs from each
start (fuel 0.51 and 0.55) in runs with 2.27 and 2.15 moves per 1,000 predator-steps (the bar, the rate of the arm with moves, was 0.48),
and it was lost in 20 of 20 runs from each start with a random fire. The part that missed: with newborns in a random camp helping was lost
in 3 and 2 of 20 runs only (18 needed from each start; kept in 8 and 11, in between in 9 and 7; fuel 0.26 and 0.27). So the run does not
show that helping there needs newborns to start near their mother. Whether helping holds in that control for another reason, or falls too
slowly for runs of this length, the registered test does not tell apart, and a look after the verdict did not settle it (the mean fuel was
not lower in the fourth quarter of the runs than in the third, but in 7 and 10 of the 20 runs it was). Outside the verdict: with following
held fixed at 1 and the hunt going along, helping was lost in 20 of 20 runs from each start; the two arms differ in the rule for the ground
only, so with following held fixed at 1 helping met the bar with the hunt at home and not without it, in the model (what about
that rule makes the difference is not shown). Held fixed at 0.9, or evolving from a start at 1 or at 0, helping met the bar from everybody
helping (20, 19 and 18 of 20 runs) and missed it from nobody helping (13, 14 and 15); the three registered readings of why (the level, the
start, a trait that can change) each needed a registered difference in fuel from each start, and none is made. For this note: following
held fixed is an intervention set by hand that takes a trait away from evolution (a defector cannot follow more or less than a helper),
and the rule for the ground is set by hand too; whether a predator in PredPreyGrass could follow either, and at what cost, was not looked
at. It is a caution, not a test of PredPreyGrass. No port and no further step is proposed. Details: that module's RESULTS.md.

**Test after that, the seventh (2027-01-01):** the test above missed on its control with newborns in a random camp, and could not say
whether helping holds there for another reason or falls too slowly for runs of 200,000 steps. The user approved one test that runs the
tested arm and its two control worlds for 1,000,000 steps on new seeds, with two outcomes registered beforehand, falls or holds
(EvolvedCooperation `ecological_models/camp_fire_random_birth_length`). **HOLDS, closed.** The reference held: over the rows the test above
read, helping with random birth was again lost in 1 and 3 of 20 runs only (fuel 0.26 and 0.27). Over steps 500,001 to 1,000,000 the tested
arm kept helping in 20 of 20 runs from each start (fuel 0.55) and the random fire lost it in 20 of 20 (fuel 0.06). With newborns in a
random camp helping was lost in no run: fuel was above the bar for lost (0.15) in 20 of 20 runs from each start (0.27 and 0.26); over the
last fifth it differed by -0.010 and +0.003 from its level at the length of the test above (a fall of 0.05 would have failed); and over the
second half it was 0.21 and 0.19 above the random fire's. So by the registered bars the miss of the test above was not a matter of runs
five times too short; a fall slower than those bars can see stays possible. Helping there was not kept at the screen's bar either (13 and 8
of 20 runs, 18 needed) and stood 0.28 and 0.29 below the tested arm (outside the verdict; that control also changes a newborn's ground, so
the difference is not shown to be kinship's). A look after the verdict: in every run of that control the rows of the second half reached
both 0.15 or less and 0.25 or more, so 0.26 is a mean over swings. What holds helping there (the registration named fuel that keeps arising
by mutation against a small loss, and a return on fuel that the control leaves in place) was not tested, and what drives the swings was not
looked at. For this note: nothing new towards PredPreyGrass; following held fixed and the rule for the ground stay rules set by hand. No
port and no further step is proposed. Details: that module's RESULTS.md.

**Test after that, the eighth (2027-01-01):** the test above left open what holds helping in the control with newborns in a random camp; its
registration had named two readings, fuel that keeps arising by mutation against a small loss, and a return on fuel that the control leaves
in place. The user approved one test that changes one thing at a time in that control: fuel that mutates a tenth as often (from step 200,001
of 1,000,000), and nobody able to move. Each change was also made where newborns start near their mother, and each had two outcomes
registered beforehand, lost or holds (EvolvedCooperation `ecological_models/camp_fire_random_birth_cause`). **MOVES, closed** (the
registered name for lost without moves and holds with a tenth of the mutations; the name says which change lost helping, not that moving is
shown to be what holds it). Over steps 500,001 to 1,000,000 the three arms of the test above came back: the tested arm kept helping in 20 of
20 runs from each start (fuel 0.55), the random fire lost it in 20 of 20 (fuel 0.06), and with random birth the fuel was 0.27 and 0.29,
above 0.15 in every run. With nobody able to move, helping with random birth was lost in 20 of 20 runs from each start (fuel 0.04), while
without moves and with newborns near their mother it was kept in 20 of 20 (fuel 0.52). With a tenth of the fuel mutations helping with
random birth was lost in 1 and 0 of 20 runs and the fuel stood higher, not lower: 0.44 from each start, which is 0.17 and 0.15 above the
usual rate (at the bar for kept in 19 and 18 of 20 runs, and with a tenth from the start of the runs in 20 and 18; counts outside the
registered tests). With the random fire a tenth of the mutations did lower the fuel (0.008 against 0.06). So the level with random birth did
not need the usual supply of fuel mutations, and it goes with moves to warmer camps, at a measured kinship among camp mates close to zero
(-0.0002 to +0.0001). The forecast gave this outcome 6% and helping lost with either change 57%: a miss on the main point. What holds the
level, and what part the remaining mutations play, is not resolved. Not shown: that moving makes fuel pay the predator that brings it (among
predators of the same step more own fuel still went with a lower balance of energy and with fewer births less deaths; predators compared,
not a measured cost of helping); what about moving matters (taking all moves away also changes who shares a camp and how full camps are);
how the two changes work together (no moves with a tenth was not run). A look after the verdict: at the usual rate the fuel with random
birth fell from 0.25 or more to 0.15 or less 2.6 and 2.7 times per run over the second half, with a tenth 0.35 and 0.45 times; what starts a
fall was not looked at. For this note: nothing new towards PredPreyGrass; following held fixed is a rule set by hand, and where following
could evolve and the hunt went along with the mover, helping was lost on the own ground. No port and no further step is proposed. Details:
that module's RESULTS.md.

**Test after that, the ninth (2027-01-01):** the test above ended with falls of the fuel brought that were rarer with fewer fuel mutations,
and with one reading it could not check: a low-fuel newborn appears among helpers, gains, and its line takes over. The user approved one
measurement that changes no rule: the two random-birth settings (the usual rate of fuel mutations, and a tenth of it) run again with a
record of descent, in which every newborn whose fuel changed is set against a twin, a newborn of about the same moment whose fuel did not
(EvolvedCooperation `ecological_models/camp_fire_fall_trace`, 720 runs). **NO EXCESS FOUND, closed** (forecast 61%). Low-fuel newborns of
helpers, born while helping was up and at most 5% of predators brought low fuel, had 5,000 steps later 0.97 times the descendants of their
twins at the usual rate (95% interval 0.86 to 1.10) and 0.87 times with a tenth (0.78 to 0.97). The same count gave 4.90 (4.06 to 6.02) with
the fire's warmth sent to a random camp, the registered check that it can see a large excess, and 0.52 (0.48 to 0.56) with newborns near
their mother. Falls in which more than half of the low-fuel predators were of lines that came to low fuel after helping last came up: 172 of
325 (53%) and 99 of 133 (74%, just under the 75% asked for the outcome "new"). So that reading is not supported, and not excluded: the count
is taken at one moment, and the two questions look at different sets of lines. Helping is not shown to be protected there either: at the
usual rate the interval holds 1. Not shown: what carries a low-fuel line from rare to common, why falls were rarer with a tenth of the
mutations (0.48 against 3.83 per 100 rows with helping up), and how helping comes back. For this note: nothing new towards PredPreyGrass;
following held fixed stays a rule set by hand. No port and no further step is proposed. Details: that module's RESULTS.md.

**Final follow-up (2027-01-01):** the user approved one test of what carries low fuel from rare to common: the share of
low-fuel predators was set by hand in a settled world of helpers without mutation, newborns in a random camp (EvolvedCooperation
`ecological_models/camp_fire_low_fuel_share`, 78,000 short runs). **GROWS AT THE HIGHER TESTED SHARES, closed** (forecast 35%). Low fuel
grew at 35% and 50% of the predators, shrank at 5% and 10%, and at 2% and 20% the interval held 0; all changes at 2% to 20% were small. When
nobody could move it grew at every share; with newborns near their mother it shrank at every share. Camp-mates left low-fuel predators 1.3
to 1.4 times as often as helpers (counted, not tested as a cause). Not shown: why, what happens between the tested shares, whether the
share or the mean fuel does it, how helping comes back. Details: that module's RESULTS.md.

**Question.** In the camp fire model a predator pays energy for fuel, and everyone resting in its camp then loses less energy. In that model
helping reached level 1 (it arises from rare and lasts, in the same setting against the same invaders, while defectors keep arising), with a
dilemma, at one fuel cost. PredPreyGrass has no camps. Do the numbers already measured in PredPreyGrass's worlds leave room for the same rule
there, and what would a port have to add?

## Short answer

- **PredPreyGrass as it is (without camps): no.** The rule pays through the number of relatives that one fire warms. A camp fire predator
  has about 9 camp-mates. A PredPreyGrass predator has on average about 0.3 predators next to it, and 2 to 2.5 within 4 cells. Counted in
  units of the warmth one helper gives one camp-mate, the room for costly help is 3.4 in the camp fire and 0.08 to 0.4 in PredPreyGrass's
  base world, before competition between relatives is counted; with the competition measured in the large PredPreyGrass world, about 0.05 to
  0.15 (section 2).
- **PredPreyGrass with camps added: not shown on paper, and not ruled out.** For a camp of 9 the room would be about 1.0 to 2.0 with the
  relatedness and competition measured in PredPreyGrass's worlds without camps (0.3 to 2.0 over the interval of the competition measure), and up to
  about 3 if camps turn out to concentrate relatives as they do in the camp fire and several camps share each hunting ground. Which of these
  holds cannot be computed from stored results (section 3).
- **Predators that move to warm camps went with less usable room.** In the camp fire, with predators that could follow warmth, helping was
  kept only up to about two fifths of the room; trained PredPreyGrass predators would be expected to learn to follow (section 4).
- **A port is most of the camp fire model, not one new ingredient**: resting places, warmth, newborns in the mother's camp, a world of 1,000
  predators or more, and an inherited fuel trait (section 5).
- **The test that gave the camp fire its level could not finish in PredPreyGrass.** By a rough scaling of measured speed, its 300 long runs
  alone would take about 30 core-years (section 6).
- **Outcome against the prediction** (the note finds a design that meets the entry checks on paper, about 35%): **no.** Of the eleven
  checks, a port has 4 unknown and 2 missing. Two are expected to hold by the rule itself, 1 can be built in and 1 holds partly (none of
  these measured); 1 does not apply (section 7).
- **Recommendation:** no port now. If the question is taken further, the cheap step is the other way round: move the camp fire one step
  towards PredPreyGrass (hunting closer to home), in its own fast model. That needs the user's approval (section 9).

## 1. The yardstick: how much a fire may cost

Write g for the warmth one full helper gives each member of its camp, itself included (in the camp fire 0.0064 energy per step, 4.3% of the
upkeep of 0.15). Fuel costs the helper a multiple of g, called the cost. The helper gets g back from its own fire, so its net cost is
(cost − 1) g, and with n camp-mates the others gain n g together. With r the relatedness of camp-mates and r_c the relatedness of the predators
that compete for the same prey, help pays while it is rare if b (r − r_c) > c (1 − r_c), as in the earlier note. That gives

> cost − 1 < n (r − r_c) / (1 − r_c)

The right-hand side is called **the room** below: the largest net cost, in units of g, that kinship by place can repay. A dilemma needs a cost
above 1 (the fire costs the helper more than it warms the helper), so a design needs room clearly above 0.

**The camp fire's own numbers** (EvolvedCooperation `ecological_models/camp_fire_screen/data/verdict.json` and
`ecological_models/camp_fire_level_test/RESULTS.md`):

| | Value |
|---|---|
| Where nobody helps or follows: camp-mates, r, r_c | 9.15, 0.38, 0.015 |
| The room there | **3.4** (so costs up to 4.4 on paper) |
| Without following (reported arms, 5 seeds per start, not judged): mean fuel stayed at 0.46 to 0.58 at | every cost tested, up to 3.49 (net cost 2.5, 73% of the room) |
| With following evolving: all six checks of the screen held at | costs 1.71 to 2.32 (net cost 0.7 to 1.3, 21 to 39% of the room) |
| Below that band | the control with newborns in a random camp kept helping (cost 1.40 and 1.55) |
| Above that band | helping collapsed (from cost 2.57, net cost 46% of the room) |
| Level test at cost 1.90 (net cost 0.9): one helper's lineage against a neutral marker's | 9.9 times as large among residents that follow, 110 times among residents that stay |
| Where helping lasted with following: camp-mates, relatedness by ancestry | about 11, 0.09 |

Two things follow for a port.

- The paper rule is consistent with what was seen without following: in those reported arms fuel stayed high up to the highest cost tested,
  which lies inside the room. They were not judged against a bar, and no cost outside the room was tested.
- It does not describe the evolved state. With following, relatedness by ancestry fell to 0.09 and the measured r x b over c was 0.58 to 0.69
  at the four costs that passed, below 1, yet helping lasted. Helpers sat with helpers more than by chance (1.4 to 1.5 units of camp-mates'
  fuel per unit of own fuel). What keeps helping there has not been isolated, so a paper calculation can check a port only at the start.

## 2. PredPreyGrass as it is

**The base world** (`predpreygrass/non_evolutionary/discrete_space/base_environment_discrete`, 25 x 25 cells, trained policies, six runs;
[RESULTS.md section 1](../../predpreygrass/non_evolutionary/discrete_space/base_environment_discrete/RESULTS.md), stored outputs in
`analysis/results/neighbour_relatedness/`). The stored results give the neighbours of a predator that has any; the mean over all predator-steps
below was worked out from the stored row counts and is approximate.

| Reach | Predator-steps with any predator in reach | Predators in reach, mean (none counted as 0) | r | n x r |
|---|---|---|---|---|
| Next door (8 cells) | 25 to 29% | 0.28 to 0.35 | 0.24 to 0.28 | 0.08 to 0.09 |
| Within 2 cells | 52 to 59% | 0.77 to 0.93 | 0.20 to 0.23 | 0.17 to 0.19 |
| Within 4 cells | 85 to 88% | 2.15 to 2.49 | 0.16 to 0.19 | 0.39 to 0.42 |

n x r is the room if relatives did not compete at all (r_c = 0), the most favourable case; r_c was not measured in this world. It is 8 to 45
times smaller than the camp fire's 3.4. Reaching further adds neighbours but lowers their relatedness. The world also holds only about 16 to
18 predators, against 1,100 to 1,500 in the camp fire's tests; the kin pilot's world of about 21
prey was judged too small because chance often beat even a large advantage there (RESULTS.md on the kin branch; an earlier result, not rechecked
here).

**The large world** (kin branch `research/kin-selection-ks00-02`, `predpreygrass/evolutionary/discrete_space/eco_evolutionary_kin_selection`,
200 x 200 cells, about 1,250 predators, newborns next to the mother; the only PredPreyGrass world where competition between relatives was
measured, KS-03):

| | Value |
|---|---|
| Relatedness of next-door neighbours, r1 | 0.33 |
| Relatedness of all predators 1 to 5 cells away | 0.24 |
| r_c, relatedness of the local extra competition (1 to 5 cells) | 0.21 [0.14, 0.31]; 0.20 and 0.17 over 1 to 10 and 1 to 15 cells |
| r1 − r_c | 0.12 [0.02, 0.20] |

- Next door: (r1 − r_c) / (1 − r_c) is about 0.15 per neighbour. With about 0.3 neighbours (assumed from the base world, whose density is
  similar; not measured here) the room is about **0.05**.
- Within 5 cells: (0.24 − 0.21) / 0.79 is about 0.04 per neighbour. With about 4 neighbours (even spread; not measured) the room is about
  **0.15**.

So in PredPreyGrass as it is, a fire that warms the neighbours can cost the helper at most a few percent to a few tenths more than it gives the
helper back. The camp fire's level was shown at a net cost of 0.9.

**The continuous base world** measured a relatedness of 0.03 to 0.04 at about 2.5 neighbours within 200 units
([`../like_with_like_in_ppg/README.md`](../like_with_like_in_ppg/README.md)): no room.

## 3. PredPreyGrass with camps added

A camp would change the first number: about 9 predators around one fire instead of 0.3 next door. What r and r_c would be among camp-mates in
PredPreyGrass has not been measured. With the numbers that exist:

| Camp of 9.15, with | r | r_c | Room |
|---|---|---|---|
| Camp fire (measured there) | 0.38 | 0.015 | 3.4 |
| PredPreyGrass's next-door relatedness and competition | 0.33 | 0.21 | 1.4 |
| The same, r within 3 cells in the small world M0 | 0.30 | 0.21 | 1.0 |
| The camp fire's relatedness, PredPreyGrass's competition | 0.38 | 0.21 | 2.0 |
| Ends of the interval of r_c (r 0.33) | 0.33 | 0.14 and 0.31 | 2.0 and 0.3 |

So about 1.0 to 2.0 at the measured competition, 30 to 60% of the camp fire's room, and 0.3 to 2.0 over the interval of r_c.

**One plausible reason for the difference in competition.** In the camp fire each hunt is on a ground drawn at random among the 49 around
the camp, at no cost of travel. With camps of equal size, a predator's competitors would then be the predators of 49 camps, and its
camp-mates about one in 49 of them; the measured r_c of 0.015 is consistent with that. In PredPreyGrass a predator eats where it walks, and
relatives lie spread over the whole neighbourhood (0.24 within 5 cells), which is consistent with the higher r_c measured there (0.21).

**How much sharing of hunting grounds is needed** (a rough formula, not a measurement). If m camps share each ground equally and predators of
other camps are unrelated, r_c is about r/m, and the room for a camp of 9.15 with r 0.38 is:

| Camps sharing a ground, m | 1 | 2 | 3 | 5 | 49 |
|---|---|---|---|---|---|
| Room | 0 | 2.1 | 2.7 | 3.0 | 3.4 |

The formula is a little too favourable: neighbouring camps are somewhat related (at m = 49 it gives r_c 0.008; the camp fire measured 0.015).
Its point is the shape: the room is lost only when a camp hunts mostly on ground of its own. PredPreyGrass's measured r_c of 0.21 would
correspond to about half of a predator's competition falling on its own camp, but it was measured without camps.

Three numbers would decide it, and none can be computed from stored results:

1. how many predators a resting place holds, and what share of their steps they spend there;
2. r among camp-mates when newborns start in the mother's camp and predators walk out to hunt;
3. r_c with camps: whether hunters of several camps share the ground between them, or each camp hunts around itself.

Time at the camp and wide hunting pull against each other on a grid where walking takes steps and energy. The camp fire has no such cost.

## 4. Following

In the camp fire, the trait to move to a warmer camp evolved to 0.80 to 0.85 at the costs where helping was kept. It went with a narrower band of costs
(section 1): with following, helping collapsed between costs 2.32 and 2.57, while in the reported arms without following fuel stayed high
up to 3.49; and at low cost the random-birth control kept helping. Whether following caused this was not isolated.

In PredPreyGrass movement comes from a trained or inherited policy network. A predator that loses less energy at a warm camp has more births,
so a policy would be expected to learn to seek warm camps as far as it can sense them. This is an expectation, not a test. If the camp fire's
shares carried over (an assumption; they belong to that model), a room of 1.0 to 2.0 would leave net costs up to about 0.4 to 0.8 with
following. The camp fire's level was shown at 0.9, and the lowest tested cost at which both controls (random fire and random birth) lost helping by the screen's bar was 1.71 (net cost 0.7). That lower
edge probably depends on how strong selection is against mutation, so it may shift with the size of g and the mutation rate; if so, it is a
property of the test, not a fixed number.

## 5. What a port would add to PredPreyGrass

The rules from [`../base_rules_vs_entry_checks/README.md`](../base_rules_vs_entry_checks/README.md) that already fit: one energy store, upkeep
of 0.15 per step, births at a store of 12, starvation, newborns near the mother (the camp fire copied these numbers). Births per predator-step
are about 0.008 in both worlds. New for PredPreyGrass:

1. resting places that hold about 10 predators, with a limit on places (in the camp fire the limit of 14 places was added after its first trial);
2. warmth: fuel paid by a predator lowers the upkeep of everyone at its camp, up to a ceiling (set by hand, as in the camp fire);
3. newborns start in the mother's camp;
4. a world of 1,000 predators or more (the 200 x 200 world of the kin branch, unmerged);
5. an inherited fuel trait by degrees, with mutation, on top of trained or inherited policies;
6. policies that return to a camp to rest, which have to be trained or evolved first.

That is most of the camp fire model placed in PredPreyGrass, against the rule of one new ingredient per rung (`CLAUDE.md` section 3, point 4).

## 6. Could the tests finish?

The camp fire's level test took 41 CPU-hours; its model is a short loop compiled with numba. It needed fixations in populations of more than 1,000 (trials of up to
100,000 steps) and 300 long runs of 1,000,000 steps. Both worlds have about 0.008 births per predator-step, so a PredPreyGrass run needs
about as many steps for the same number of generations.

The small kin world (50 x 50, about 75 predators) ran at 5.6 steps per second per core. If time grows with the number of predators (assumed;
the 200 x 200 world's speed is not in the write-up), a world of 1,250 predators runs at about 0.3 steps per second per core. The 300 long runs
alone would then take about 30 core-years.

- The "arises" part is a comparison of growth against neutral markers over a short horizon (15,000 steps in the camp fire) and might finish.
- "Lasts" asks for fixations, and level 1 for a run in which defectors keep arising; by this scaling neither can finish in the camp fire's
  form. A cut-down version would give at most "partial tests point to a level".

## 7. The eleven entry checks, for a port with camps

| | Check | On paper |
|---|---|---|
| 1 | Cheating pays at the level really reached | expected: by the rule, fuel costs more than the helper's own warmth at any cost above 1. To be measured |
| 2 | The ecology produces the benefit, clearly above the cost, rare and common | **unknown**: the room is 1.0 to 2.0 with PredPreyGrass's measured numbers and cannot be measured without camps; warmth per fuel is set by hand (accepted for the screen, 2026-12-22) |
| 3 | More food, not moved food | expected: upkeep is saved (the camp fire held 26 to 27% more predators on the same prey). Whether PredPreyGrass's living prey can carry more predators is not known |
| 4 | The protection acts many times per life | partly: only on steps spent at the camp (every step in the camp fire) |
| 5 | Strict at least as good as lenient | does not apply: nobody refuses |
| 6 | Evolving traits, half-hearted cheaters, mutation in the first screen | can be built in for fuel; following would sit in the policy network, not in one trait |
| 7 | Protection that ran down can recover | **unknown**: depends on the room while helping is rare |
| 8 | The control loses cooperation, also with newborns next to the parent; tests finish | **missing** in the full form: fixations and long runs are out of reach (section 6). The random-fire control keeps newborns with the parent and would carry over |
| 9 | Refusing a cheater pays the refuser | **missing**: nobody can refuse (the gate trial of 2026-12-24 stopped) |
| 10 | The cost of helping changes the number of births | **unknown**: not counted in the camp fire either; in PredPreyGrass births come in lumps at 12 and need a free cell |
| 11 | Helping can spread while rare | **unknown**: by place PredPreyGrass gives 0.30 to 0.33 next to the mother (0.38 in the camp fire's camp), but r − r_c is 0.12 [0.02, 0.20] there against 0.37 in the camp fire (0.38 − 0.015); no copying |

Expected to hold 2, can be built in 1, partly 1, unknown 4, missing 2, does not apply 1.

## 8. Prediction against outcome

| Prediction (2026-12-31, in the proposal of this note) | Chance | Outcome |
|---|---|---|
| The note finds a design that meets the entry checks on paper | ~35% | **no**: as it is, PredPreyGrass falls short by a factor of 8 or more; with camps the room is 0.3 to 2.0 on borrowed numbers, four checks stay unknown and two are missing |
| If so, level 1 in PredPreyGrass | ~8% | does not apply; nothing was built |

Added 2026-12-31, the hunting range step proposed in section 9: predicted to hold at range 1 about 55%; it did not (see the outcome at the
top). Its registered forecasts and their outcomes are in that module's RESULTS.md. The same holds for the two steps after it: the following
check (PASSED predicted 70%; passed), the test of a limit on joining a camp (PASSED predicted 35%; not passed), the test with moves to
camps drawn at random (PASSED predicted 50%; passed) and the test of a price on moving (PASSED predicted 17%, against 45% when it was
proposed; not passed. Predicted at 78% that some price would bring helping back; none did). The measurement of what goes together with a
predator's own fuel: PASSED predicted 50%; the registered verdict step gave no verdict and an amended step gave PASSED. When it was proposed:
a clear pattern about 50% (found in the setting it was made for), and if so a design for PredPreyGrass about 10% (none follows).

New estimates, for the record (rough judgements, not calculations): a measurement in a PredPreyGrass world with camps and no helping finds a
room of 2 or more, about 20% (2 lies at the top of the range in section 3); level 1 in PredPreyGrass by the full test in the end, about 1 to
2% (by section 6 the tests cannot finish in that form); partial tests pointing to level 1, about 5%.

## 9. Recommendation

- **No port into PredPreyGrass now.** It needs six new parts at once, rests on three unmeasured numbers, and its level could not be tested in full.
- **If the question is taken further, go the other way round**, by the project's own rule of one ingredient per rung from a working model:
  move the camp fire one step towards PredPreyGrass in its own fast model. The first step would be hunting closer to home. The hunting range
  is a setting of that model (3 camps in every run so far; never varied). Section 3 predicts on paper that the room barely falls until a camp
  hunts mostly its own ground. A run at ranges 2, 1 and 0 would test the number that differs most between the two worlds, in about an hour.
  The camp fire line is at its hard stop, so this needs the user's approval.

## 10. What this note does not show

- That the rule fails in PredPreyGrass with camps: that case rests on numbers measured in worlds without camps.
- That the room decides the outcome: in the camp fire's evolved state helping lasted where the ancestry-based ratio was below 1.
- That the camp fire's shares with following (21 to 39% of the room) carry over to another world; they were seen in one model at one size.
- The speed of a large PredPreyGrass world with camps; the 30 core-years are a scaling from a smaller world.
- Anything about the camp fire's own result. Its limits stand: one fuel cost, one world size, two invaders, warmth per fuel set by hand,
  kinship not separated from following.
- The mean neighbour counts in section 2 are approximate, and the neighbour counts for the large world are assumed.

## Sources

- EvolvedCooperation `ecological_models/camp_fire_screen` (`world.py`, `RESULTS.md`, `data/verdict.json`) and
  `ecological_models/camp_fire_level_test` (`PREREG.md`, `RESULTS.md`).
- PredPreyGrass `predpreygrass/non_evolutionary/discrete_space/base_environment_discrete/RESULTS.md` section 1 and
  `analysis/results/neighbour_relatedness/SEED4x_W250.json`.
- Kin branch `research/kin-selection-ks00-02` (unmerged): `predpreygrass/evolutionary/discrete_space/eco_evolutionary_kin_selection/RESULTS.md`
  (KS-03) and `predpreygrass/evolutionary/discrete_space/kin_selection_small_world/RESULTS.md`, `PAPER_M1.md`.
- Notes [`../kin_help_that_saves_energy/README.md`](../kin_help_that_saves_energy/README.md),
  [`../like_with_like_in_ppg/README.md`](../like_with_like_in_ppg/README.md),
  [`../base_rules_vs_entry_checks/README.md`](../base_rules_vs_entry_checks/README.md).

## Review

Codex (gpt-reserve, medium, 2026-12-31) checked the numbers against a table of the source numbers and recomputed the room, the table for
shared grounds, the percentages and the core-years: all agreed. It judged the verdict fair as long as it is read as "no design meets all
eleven checks on paper", not as "the rule cannot work in PredPreyGrass". Fixed after it: the arms without following are described by their
fuel, not as "helping kept" (they were not judged); the 0.37 in check 11 is explained; the reason for the difference in competition and the
lower edge of the band are worded as readings; the new estimates are marked as judgements. A targeted re-review found the points resolved
except two it could not check from its table, both checked here against the source: both controls lost helping at cost 1.71
(`data/verdict.json`, checks 3 and 4), and the model's loop is compiled with numba (`world.py`).
