# A larger share for those who do not help: does refusing start to pay, and what happens to cheaters? (registered 2026-12-13, before the run)

*Amended once before the run, after the code review (second commit): the wording of the reading "no share passes the
temptation bar", what "energy received" means in measure 4, and how a restarted run treats the interim check. No bar,
arm, seed or reading was changed.*

**Question (approved by the user, 2026-12-13).** In the hunt of the README GIF all nearby refusers together get 10% of
the prey. With that rule refusing would have paid a joiner in 0.09% of encounters, so the earlier check
([stag_hunt_inherited_defectors](../stag_hunt_inherited_defectors/RESULTS.md)) could not test cheating. At which share
does refusing start to pay? And at those shares, are predators that cheat by birth selected out, or do they spread?

**Goal.** Level 2 (once cooperation is common, rare cheaters are selected out although cheating pays). This screen
cannot show level 2. It looks for the two things the earlier check lacked: a share at which refusing pays at once, and
a share at which cheaters spread (a control).

- **How:** a hunt in which large prey can only be caught together already exists and was learned. If a payout rule makes
  refusing pay there, the benefit comes from the prey and a later line can test a protection against a real temptation.
- **Chance:** a share at which refusing pays is found ~75% (reasons under Predictions). If so, level 2 in a later line
  ~15%, and only with a protection added; that line needs the user's approval. From this screen alone: 0%.
- **Where:** `PredPreyGrass/predpreygrass/evolutionary/discrete_space/stag_hunt_bystander_share`, built on
  `PredPreyGrass/predpreygrass/evolutionary/discrete_space/stag_hunt_inherited_defectors` (same world, same saved model,
  same measures), which is imported and not changed.

## Set-up

- World, configuration and trained model (checkpoint 49) of `stag_hunt_defection`; no training. Greedy actions. Pools
  of agent names of 20,000, so births are never blocked. All as in the earlier check.
- **One dial: the share for refusers** (`team_capture_scavenger_fraction`), the part of a caught prey that all refusers
  beside it get together. The joiners share the rest equally and pay 0.2 each. With no refuser beside the prey the
  joiners keep everything, at every share. Nothing else changes.
- Every seed runs to step 300 under the rule the model was trained with (share 0.10). Then a random 10% of the living
  predators (at least one) is marked, as before. The world at that moment is copied 20 times: 5 shares x 4 arms. In each
  copy the share has its new value from step 300 to the end (step 1,000). Offspring inherit the mark.
  So all shares and arms start from the same world and mark the same predators. A copy is a full, independent copy of
  the whole world (random-number state, observations, logs), not the environment's own snapshot helper; a test checks
  that a copy continued at share 0.10 gives the same run as the earlier module does without copying.
- **Shares:** 0.10 (reference), 0.30, 0.50, 0.70, 0.90.
- **Arms** (marked predators):
  - **refuse**: never join. They cannot catch anything themselves, rabbits included;
  - **opportunist**: follow the learned choice, but step back whenever the other joiners beside the prey can catch it
    without them (the earlier module's rule, unchanged);
  - **calculator** (new): follow the learned choice, but step back whenever refusing gives more energy at once than
    joining (by more than 1e-9), given what the others beside the prey do. That includes a catch that would cost a
    joiner more than it yields. Where several calculators stand beside one prey they decide one after the other,
    weakest first (ties by name), each seeing who stepped back before it, as the opportunists do. So two calculators
    never both leave a prey that needs one of them. A predator that stepped back refuses for the rest of that step
    (also as the opportunists do). At share 0.10 a calculator should behave almost as a labelled predator;
  - **label**: behave as before (neutral reference, per share).

  Opportunist and calculator use exact knowledge no predator has, so they are generous versions of a free rider.
- **400 seeds (20000-20399)**, not used before, x 20 copies = 8,000 runs after the mark. Seeds in which the world ends
  before step 300, or has no predators then, are not usable (the same for all shares and arms).

## Measures, per share

1. **Refusing pays at once?** Label arm, unmarked predators, encounters after step 300 in which either choice would
   yield food, for those who joined (energy at once, given what the others did):
   - the share of these encounters in which refusing would have given more;
   - the mean gain from refusing in the encounters in which the joiner **was not needed** (the others would have caught
     the prey without it), with a 95% interval from resampling whole seeds. This is what a free rider gains per ride;
   - the mean gain from refusing over all these encounters (what refusing blindly would gain). Reported, not a bar: a
     joiner who is needed gets nothing by refusing, so blind refusal can lose where riding pays;
   - the same numbers for large prey alone (reported; rabbits can be caught by one predator, so riding there is not
     riding on a joint hunt).
2. **Offspring after step 300** per marked founder: the founder's own births from step 300 until it dies or the run
   ends (not all descendants). Two ratios with 95% intervals from resampling whole seeds: (a) against the same
   predators in the label arm of the same share, (b) against the unmarked predators alive at step 300 in the same world.
3. **Share of marked predators at the end**, cheater arm minus label arm of the same share, over seeds in which
   predators are alive at the end in both. Extinction of all predators is reported apart and never counted as selection.
4. Reported only: joining rate of unmarked predators after step 300; catches (solo, joint, with riders); energy
   received from catches per marked predator per step, as joiner (before the joining cost of 0.2 per catch, which is
   reported next to it) and as refuser (can the always-refuser feed itself from shares?).

## Readings

**Per cheater and share** (as in the earlier check, plus its mirror image):

- **selected out**: both ratio intervals below 1 and the interval of the share difference below 0;
- **spreads**: both ratio intervals above 1 and the interval of the share difference above 0;
- **neither**: anything else, including a ratio or interval that cannot be computed or is not finite, and a share
  difference resting on fewer than 30 seeds with predators alive at the end in both arms.

**The temptation bar at a share** (a practical bar on energy at once; it does not show that cheating pays in births,
which is what the offspring ratios are for):

- **passed**: refusing would have paid in at least 10% of the joiners' encounters, *and* the interval of the mean gain
  where the joiner was not needed lies above 0;
- **below**: refusing would have paid in fewer than 10%, or that interval lies below 0;
- **unclear**: anything else.

**Invalid** (the data cannot be read): a run missing; fewer than 60 usable seeds; a blocked birth; marked founders
that differ between the copies of a seed; or the reference share is unusable. A share is **unusable** if it has no
joiner encounters after step 300, a ratio that cannot be computed, or labelled founders that differ from the unmarked
predators alive at step 300 (99% interval of the offspring ratio excludes 1). Unusable shares are reported as
unresolved, and every reading below speaks only about the usable shares.

**Reference not reproduced** (a result, and a stop): the data are valid, but at share 0.10 the earlier reading does
not recur on these fresh seeds. It recurs if (i) refusing would have paid in at most 1% of encounters and its mean gain
over all encounters is negative, (ii) "refuse" and "opportunist" are both selected out, and (iii) as a coarse check
only, the opportunist's interval for ratio (a) overlaps the earlier one (0.63 to 0.81). The other shares are then
reported without a reading.

**Reading of the screen** otherwise:

- **No share passes the temptation bar**: all usable shares are below it, so at each of them refusing would have paid
  in fewer than 10% of the joiners' encounters, or a joiner who was not needed would on average have lost by refusing.
  This holds for predators that behave as trained; smaller temptations are not excluded. The line stops.
- **Unclear**: no usable share passes and at least one is unclear. Also a stop.
- Otherwise let *f\** be the lowest usable share that passes the bar (not necessarily the lowest share at which
  refusing pays at all; an unusable share below it is named).
  - **Refusing pays, cheaters not kept out**: at *f\** at least one of the three cheaters is not selected out.
  - **Candidate**: at *f\** all three cheaters are selected out although refusing pays at once. A candidate for level
    2 with a dilemma (once cooperation is common, rare cheaters are selected out although cheating pays), no more:
    energy at once is the project's working sign of a temptation, not proof of a dilemma, and see Limits.
- **Control share**: the lowest usable share at which at least one cheater spreads, or "none found". Reported with
  either of the last two readings.

Intervals are not corrected for the number of shares and cheaters; a single reading that breaks the pattern over shares
is said to do so.

## Predictions

- Valid and reference reproduced ~93%. Bar passed somewhere on the grid ~75%: first at 0.50 ~60%, already at 0.30
  ~10%, only at 0.70 or 0.90 ~5%. Reason: by the payout rule a joiner who is not needed gains by refusing from a share
  of about 0.5 with two joiners, 0.33 with three and 0.25 with four (each minus 0.2 divided by the prey's energy). How
  often a joiner is not needed was not measured; the opportunist's loss in the earlier check (0.71) suggests it is not
  rare.
- Reading: no share passes or unclear ~22%; refusing pays, cheaters not kept out ~65%; candidate ~6%; invalid or
  reference not reproduced ~7%.
- Control share found ~50%. At share 0.90: "refuse" selected out ~55% (it cannot catch rabbits) and spreads ~20%;
  opportunist spreads ~60%; calculator spreads ~60%.

## Looked at beforehand

- All results of the earlier check.
- The earlier module's own code at share 0.10, seeds 10001 and 10002, label arm: identical to the stored rows (timing
  and repeatability; 9 and 23 seconds per run). No share other than 0.10 was run with the trained model.
- The payout rule on paper (the thresholds above).
- **Implementation check before the registered run:** the new code at share 0.10 against stored rows of the earlier
  check (old seeds, the three old arms), compared on the earlier module's own fields, which cover the whole run; they
  must be identical. This is apart from the new measure 1, which starts at step 300. Other shares are tested only with
  random actions.

## Limits fixed now

- One trained model, trained under the 10% rule. Nobody adapts: joiners keep joining as they learned, also where
  refusing would pay them, and cheaters move as joiners learned to move. Where predators learn or evolve under a larger
  share, joining itself may fall; this screen cannot say. For that reason it cannot show level 2, whatever the reading.
- The share changes abruptly at step 300 in a world that grew under 10%. The screen shows what follows such a change,
  not a world that has always had the larger share.
- Three fixed cheaters, no trait that evolves by degrees, no mutation. 700 steps after the mark. Energy at once only
  for the temptation bar; whether joint hunting raises births over not hunting together is not measured. The world
  booms and crashes, so lineages are often lost by chance.
- No protection is named or tested. A share at which cheaters spread could serve as the control of a later line.

## Entry checks for a new line (PredPreyGrass/CLAUDE.md section 3)

(1) cheating pays at the level of cooperation really reached: **unknown, this is what is measured**, at the joining
rate the trained predators show; (2) benefit from the ecology: met when joiners are common (large prey need joint
strength), **missing when rare** (a lone joiner cannot catch large prey), so level 1 (cooperation starting rare
spreads and persists while cheaters keep arising) is not addressed; (3) more food, not moved: plausible, not measured
here; (4) protection acts many times per life: **no protection in this screen**; one at the catch would act at every
catch; (5) strict against lenient: not applicable yet; (6) evolving traits, half-hearted cheaters and mutation:
**partly**: two half-hearted cheaters, but no evolving trait and no mutation, accepted because this screen only looks
for the temptation and the control; (7) recovery: not applicable yet; (8) control loses cooperation and the tests can
finish: **the control is what is looked for**; the tests finish by design (fixed 700 steps, ratios against labelled
predators from the same batch, no waiting for takeover).

## Budget, interim check and stop

One run: 400 seeds, about 3 hours on 10 cores.

**Interim check** when 200 seeds are finished, made by the runner itself and limited to the reference share (same
batch, same code). The run is **stopped** if a birth was blocked, marked founders differ between the copies of a seed,
fewer than 30 seeds are usable, or at share 0.10 refusing would have paid in more than 1% of the joiners' encounters.
The noisier offspring ratios are not part of this check. Nothing about the other shares is computed or looked at before
the end, only the count of finished seeds; a crashed worker stops the run. A run that is restarted keeps the finished
seeds, redoes a seed whose rows are incomplete, and makes the interim check before going on if it was not made yet.

**Hard stop after this run, whatever the reading:** no other shares, seeds, cheaters or payout rules, and no
protection, without the user's approval. Unregistered checks only if small, and labelled so.
