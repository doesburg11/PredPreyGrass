# Do inherited cheaters survive in the world of the README GIF? (registered 2026-12-13, before the run)

**Question (asked and approved by the user, 2026-12-13).** In `stag_hunt_defection` predators choose at every step to
join a hunt or refuse, but all share one learned policy, so no cheater *type* exists that could spread or be selected
out. What happens to rare predators that cheat by birth and pass this on? First of all: does cheating pay there?

**Goal.** Level 2 (once cooperation is common, rare cheaters are selected out). It counts as such only with a dilemma,
that is, if cheating pays the cheater at least in the short run. Otherwise it is mutual benefit, the easy case.

## Set-up

- World, configuration and trained model (checkpoint 49) of `stag_hunt_defection`; no training. Greedy actions, as in
  that module's own evaluation. Only the pools of agent names are larger (20,000), so births are never blocked.
- At step 300 a random 10% of the living predators (at least one) is marked. Offspring inherit the mark. 1,000 steps.
- Three arms per seed, identical up to step 300 and marking the same predators:
  - **refuse**: marked predators never join. They cannot catch anything themselves, rabbits included;
  - **opportunist**: marked predators follow the learned choice, but step back whenever the other joiners beside the prey
    can catch it without them. When needed, alone or in a group, they keep the learned choice. This uses exact
    knowledge no predator has, so it is a generous version of a free rider;
  - **label**: marked predators behave as before (neutral reference).
- 600 seeds (10000-10599) x 3 arms = 1,800 runs. Seeds in which the world ends before step 300 are not usable
  (decided before the mark, so the same in all arms).

## Measures

1. **Temptation**, label arm, unmarked predators: for every encounter in which either choice would yield food, the
   energy from joining and from refusing, given what the others did. Reported for those who joined. Immediate energy
   only.
2. **Offspring after step 300** per marked founder (until death or the end), as two ratios with 95% intervals from
   resampling whole seeds: (a) against the *same predators* in the label arm, (b) against the *unmarked predators alive
   at step 300 in the same world*. Ratio (b) catches the case where cheaters drag down the world but do better than others.
3. **Share of marked predators at the end**, cheater arm minus label arm, over seeds in which predators are alive at the
   end in both. Extinction of all predators is reported apart per arm and is never counted as selection.

## Readings

- **Invalid**: a run missing, fewer than 60 usable seeds, a blocked birth (predator or prey), marked founders
  that differ between arms, or labelled founders differing from the
  unmarked predators alive at step 300 (99% interval of the offspring ratio excludes 1).
- **Cheating pays**: for either cheater the interval of either ratio lies above 1. Then there is a temptation, and the next question (a longer invasion test) goes to the user.
- **No temptation found**: for both cheaters the upper ends of both intervals are below 1.10, *and* refusing would have paid
  more in at most 10% of the joiners' encounters, *and* its mean gain is negative. Then the line **stops**. These are practical bars: an advantage under 10% is not excluded. The
  result is then consistent with mutual benefit, and does not prove that no dilemma exists in any encounter.
- **Unclear**: anything else. Also a stop.

Separately, per cheater, and only in a valid run: **selected out** if both ratios have intervals below 1 and the share
difference has an interval below 0. With the reading "no temptation found" this is not level 2 with a dilemma, and will
not be called so. There is no mechanism-off control here, so no claim of evolutionary stability follows either way.

## Predictions

No temptation found ~85% (cheating pays ~5%, unclear ~7%, invalid ~3%). "Refuse" selected out ~95%, "opportunist" ~35%
(it has few chances to ride). Level 2 with a dilemma: ~3%.

## Looked at beforehand

- The module's README: 82% joining, 74% of catches joint, free riders 4% of those present at catches.
- One trial of the runner (seed 1, label arm): refusing would have paid more in 2 of 1,492 joiner encounters; the
  marked founders had no offspring. No cheater arm was run with the trained model.
- The saved configuration: a failed hunt costs nothing in this run; joiners pay 0.2 energy per successful catch; nearby
  refusers share 10% of the prey.

## Limits fixed now

One trained model; cheaters keep the movement learned by joiners and do not learn to cheat better; free riding is worth
10% of the prey by the world's rule. Cheating might pay under other payout rules: not tested here. The world booms and
crashes, so lineages are often lost by chance, which is why the comparison is against the same predators labelled.

## Entry checks for a new line (PredPreyGrass/CLAUDE.md section 3)

(1) cheating pays at the real level of cooperation: **unknown, this is what is tested**; (2) benefit from ecology:
yes when common, rare not tested; (3) more food, not moved: plausible, large prey are mostly caught jointly;
(4) protection acts many times per life: yes if it is the payout per catch; (5) strict vs lenient: not applicable;
(6) evolving traits with degrees and mutation: **missing**, accepted because this is a first check; (7) recovery: not
applicable; (8) control loses cooperation: **missing**; needed only if cheating pays.

**Budget:** one run (about 25 minutes on 28 cores). No other seeds, arms or settings afterwards without approval.
