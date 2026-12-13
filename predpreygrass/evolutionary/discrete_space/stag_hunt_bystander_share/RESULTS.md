# A larger share for those who do not help: results (2026-12-14)

**Verdict: from a share of 0.30 refusing would have gained a joiner energy at once, and cheaters are not kept out** (the
registered reading "refusing pays, cheaters not kept out"; "pays" means energy at once, the registered temptation bar).
When refusers get 30% of the prey or more, a joiner who is not needed would have gained energy at once by refusing. From
a share of 0.50 the two cheaters that step back only when they are not needed had 1.4 to 1.75 times the offspring of the
same predators when only labelled, and ended with a larger part of the population. At 0.30 they were neither selected
out nor shown to spread. Predators that always refuse were selected out up to a share of 0.50. This holds for one
trained model whose joiners do not adapt, three fixed cheaters, and a share that changes at step 300. No share was found
at which the bar is passed and all cheaters are selected out, so there is **no candidate for level 2 with a dilemma**
(once cooperation is common, rare cheaters are selected out although cheating pays). The screen did find the two things
the earlier check lacked: a temptation to cheat, and a control in which cheaters spread.

Registered in [PREREG.md](PREREG.md): commit 2beea0f7, amended in wording before the run in commit 9b20715c, which
also holds the code. Run: 400 of 400 seeds (20000 to 20399), 5,860 runs after the mark (293 usable seeds x 20), from
21:57 on 2026-12-13 to 00:17 on 2026-12-14 (140 minutes on 10 cores). The interim check at 200 seeds passed; it looks
at the reference share only. No other result was looked at before the end, only the count of finished seeds.

## Validity and the reference share

- Valid: all runs present; 293 of 400 seeds reached step 300 with predators (60 needed); no blocked births; the same
  predators marked in all 20 copies of each seed; no unusable share (labelled founders had 0.94 to 1.04 times the
  offspring of unmarked ones, every 99% interval includes 1).
- **The reference share 0.10 reproduced the earlier check** on fresh seeds: refusing would have paid in 0.07% of the
  joiners' encounters (earlier 0.09%), predators that always refuse had 0.005 times the offspring of the same predators
  when only labelled (0.001 to 0.010), opportunists 0.69 times (0.59 to 0.79; earlier 0.71, 0.63 to 0.81), and both
  were selected out. The calculator behaved as a labelled predator there, as expected (0.999 times, 0.997 to 1.000).
- Implementation check before the run: at share 0.10 the new code gave rows identical to the stored rows of the
  earlier check (seeds 10001, 10002 and 10005, the three old arms).

## Does refusing pay at once?

Label arm, unmarked predators, encounters after step 300 in which either choice would have given food, for those who
joined. Gains in energy, with 95% intervals from resampling seeds. For scale: a large prey starts with 10 energy and
breeds at 18, a rabbit starts with 1.5 and breeds at 2.7.

| Share | Joiner encounters | Refusing would have paid | Joiner not needed | Gain from refusing where not needed | Gain from refusing blindly | Bar |
| --- | --- | --- | --- | --- | --- | --- |
| 0.10 | 179,327 | 0.07% | 40.5% | -1.40 (-1.43 to -1.35) | -2.48 | below |
| 0.30 | 171,941 | 24.93% | 40.4% | +0.61 (+0.58 to +0.64) | -1.67 | passed |
| 0.50 | 175,743 | 41.28% | 41.3% | +2.65 (+2.54 to +2.74) | -0.78 | passed |
| 0.70 | 175,390 | 40.93% | 40.9% | +4.64 (+4.46 to +4.79) | +0.08 | passed |
| 0.90 | 176,980 | 41.07% | 40.9% | +6.70 (+6.47 to +6.92) | +0.94 | passed |

- A joiner was not needed in about 41% of its encounters at every share: the others beside the prey would have caught
  it anyway. That is where riding is possible, and it does not depend on the share (nobody adapts).
- At 0.30 riding paid in some of these encounters (25% of all), from 0.50 in practically all of them (41%).
- Refusing blindly loses up to a share of 0.50, because a joiner who is needed gets nothing by refusing; at 0.70 and
  0.90 even that gains on average.
- Large prey alone (reported): refusing would have paid in 0.02%, 31.3%, 46.4%, 46.6% and 46.2% of the joiners'
  encounters, and where the joiner was not needed it would have gained -1.55, +0.72, +2.99, +5.25 and +7.53. So the
  temptation does not come from rabbits, which one predator can catch alone.

The lowest share that passes the bar is **0.30**. It is the lowest share tested above 0.10, not necessarily the lowest
at which refusing pays.

## What happened to the cheaters?

Offspring after step 300 per marked founder (its own births until it dies or the run ends). Ratios below 1 mean the
cheater did worse; 95% intervals from resampling seeds. "Spreads" and "selected out" need both ratios and the end
share on the same side.

| Share | Cheater | Offspring per founder | Against the same predators when only labelled | Against unmarked predators in the same world | Part of the population at the end, minus labelled (points) | State |
| --- | --- | --- | --- | --- | --- | --- |
| 0.10 | always refuses | 0.01 | 0.005 (0.001 to 0.010) | 0.005 (0.001 to 0.010) | -7.5 (-10.2 to -5.2) | selected out |
| 0.10 | opportunist | 0.74 | 0.69 (0.59 to 0.79) | 0.67 (0.56 to 0.79) | -5.4 (-8.0 to -2.9) | selected out |
| 0.10 | calculator | 1.08 | 0.999 (0.997 to 1.000) | 1.04 (0.89 to 1.20) | -0.6 (-1.4 to 0.0) | neither |
| 0.30 | always refuses | 0.21 | 0.20 (0.16 to 0.24) | 0.19 (0.16 to 0.23) | -11.4 (-14.6 to -8.3) | selected out |
| 0.30 | opportunist | 1.03 | 0.97 (0.84 to 1.12) | 0.99 (0.86 to 1.13) | -3.2 (-6.3 to -0.2) | neither |
| 0.30 | calculator | 1.18 | 1.10 (0.96 to 1.26) | 1.14 (0.99 to 1.29) | +3.2 (-0.8 to +7.1) | neither |
| 0.50 | always refuses | 0.67 | 0.64 (0.52 to 0.76) | 0.62 (0.53 to 0.72) | -7.1 (-9.9 to -4.6) | selected out |
| 0.50 | opportunist | 1.45 | 1.39 (1.20 to 1.60) | 1.49 (1.32 to 1.68) | +26.2 (+21.4 to +31.2) | **spreads** |
| 0.50 | calculator | 1.44 | 1.38 (1.20 to 1.59) | 1.48 (1.31 to 1.68) | +26.4 (+21.4 to +31.4) | **spreads** |
| 0.70 | always refuses | 0.96 | 0.95 (0.81 to 1.12) | 0.99 (0.85 to 1.14) | -2.1 (-5.5 to +1.1) | neither |
| 0.70 | opportunist | 1.67 | 1.67 (1.47 to 1.89) | 1.94 (1.69 to 2.20) | +39.8 (+34.1 to +45.5) | **spreads** |
| 0.70 | calculator | 1.67 | 1.67 (1.47 to 1.89) | 1.94 (1.69 to 2.20) | +39.6 (+33.9 to +45.4) | **spreads** |
| 0.90 | always refuses | 1.08 | 1.03 (0.88 to 1.21) | 1.29 (1.10 to 1.49) | -5.5 (-8.9 to -2.4) | neither |
| 0.90 | opportunist | 1.83 | 1.75 (1.53 to 2.00) | 2.40 (2.08 to 2.74) | +41.7 (+35.5 to +47.8) | **spreads** |
| 0.90 | calculator | 1.79 | 1.71 (1.50 to 1.96) | 2.35 (2.04 to 2.68) | +42.0 (+35.6 to +48.2) | **spreads** |

Labelled founders had 1.00 to 1.08 offspring at every share. The end shares rest on 183 to 251 seeds in which
predators were alive at the end in both arms (30 needed).

## The registered readings

| Registered outcome | Result |
| --- | --- |
| Data valid, reference reproduced | Yes |
| Temptation bar | Below at 0.10; passed at 0.30, 0.50, 0.70 and 0.90 |
| Lowest share passing the bar | 0.30 |
| At that share | "Always refuses" selected out; opportunist and calculator neither selected out nor spreading |
| Reading | **Refusing pays, cheaters not kept out** (not "candidate") |
| Control share (lowest share at which a cheater spreads) | **0.50**: opportunist and calculator both spread |

The pattern over shares is regular: every cheater does better at each higher share, and no single reading breaks it.

## Reported only

Energy from catches per marked predator per step, after the joining cost (as joiner + as refuser = together). A
predator loses 0.08 per step, so about that much keeps it level.

| Share | Always refuses | Opportunist | Calculator | Labelled |
| --- | --- | --- | --- | --- |
| 0.10 | 0.000 + 0.013 = 0.013 | 0.067 + 0.006 = 0.073 | 0.079 + 0.001 = 0.080 | 0.079 + 0.001 = 0.080 |
| 0.30 | 0.000 + 0.041 = 0.041 | 0.059 + 0.021 = 0.081 | 0.070 + 0.013 = 0.083 | 0.081 + 0.002 = 0.083 |
| 0.50 | 0.000 + 0.065 = 0.065 | 0.057 + 0.031 = 0.087 | 0.057 + 0.030 = 0.088 | 0.078 + 0.003 = 0.080 |
| 0.70 | 0.000 + 0.077 = 0.077 | 0.049 + 0.039 = 0.087 | 0.049 + 0.039 = 0.087 | 0.076 + 0.004 = 0.080 |
| 0.90 | 0.000 + 0.073 = 0.073 | 0.040 + 0.047 = 0.087 | 0.041 + 0.046 = 0.087 | 0.076 + 0.005 = 0.082 |

The same before the joining cost, as registered (received as joiner / joining cost paid / received as refuser, per
marked predator per step):

| Share | Always refuses | Opportunist | Calculator | Labelled |
| --- | --- | --- | --- | --- |
| 0.10 | 0.000 / 0.000 / 0.013 | 0.073 / 0.006 / 0.006 | 0.086 / 0.007 / 0.001 | 0.086 / 0.007 / 0.001 |
| 0.30 | 0.000 / 0.000 / 0.041 | 0.064 / 0.004 / 0.021 | 0.075 / 0.005 / 0.013 | 0.088 / 0.007 / 0.002 |
| 0.50 | 0.000 / 0.000 / 0.065 | 0.061 / 0.004 / 0.031 | 0.061 / 0.004 / 0.030 | 0.084 / 0.006 / 0.003 |
| 0.70 | 0.000 / 0.000 / 0.077 | 0.052 / 0.004 / 0.039 | 0.052 / 0.004 / 0.039 | 0.082 / 0.006 / 0.004 |
| 0.90 | 0.000 / 0.000 / 0.073 | 0.043 / 0.004 / 0.047 | 0.044 / 0.004 / 0.046 | 0.083 / 0.006 / 0.005 |

Catches after step 300 in the label arm, all usable seeds together:

| Share | Solo | Joint | With a refuser beside the prey | Failed attempts |
| --- | --- | --- | --- | --- |
| 0.10 | 42,496 | 52,586 | 4,321 | 483,848 |
| 0.30 | 40,483 | 52,360 | 4,219 | 482,420 |
| 0.50 | 38,650 | 52,415 | 4,310 | 485,009 |
| 0.70 | 40,166 | 51,856 | 4,438 | 481,828 |
| 0.90 | 39,595 | 52,998 | 4,462 | 497,557 |

- **Can the always-refuser feed itself from shares?** Nearly, from a share of 0.70: it took in 0.073 to 0.077 per
  step against 0.08 lost, and had about as many offspring as the same predators when labelled (0.95 and 1.03 times).
  At 0.90 it had more offspring than its unmarked neighbours (1.29 times), yet a smaller part of the population at the
  end (-5.5 points), and all predators died out in 35% of its worlds, against 14% with labelled predators. One
  possible reading is that it drags its own world down; not tested.
- Unmarked predators joined in 84.0 to 84.8% of their steps at every share, in the label arm and in the cheater arms:
  as registered, nobody adapts.
- In the label arm a refuser stood beside 4.5 to 4.8% of the catches (4,200 to 4,500 of 91,000 to 95,000), so for
  predators that behave as trained the share itself changes little.
- Marked families still alive at the end: labelled 25 to 30% at every share; opportunist 12%, 28%, 49%, 54%, 55% and
  calculator 27%, 33%, 48%, 54%, 56% from the lowest share to the highest; always refuses 4%, 5%, 9%, 19%, 11%. All
  predators died out in 13 to 18% of worlds in every arm, except with always-refusers at 0.70 (22%) and 0.90 (35%).

## Reading

- **The payout rule decides whether refusing gains energy at once.** With 10% for refusers it practically never did;
  with 30% it did in a quarter of the joiners' encounters, and from 50% in practically all encounters in which the
  joiner was not needed. Joiners were not needed in two encounters out of five.
- **With joiners that behave as trained, the two half-hearted cheaters tested were not kept out once riding paid.** From
  a share of 0.50 they spread in this 700-step test. Their advantage in food was small (about 0.087 against 0.080 per
  step) and their advantage in offspring large (1.4 to 1.75 times); one plausible reading is that births, which need a
  store of 10, react strongly to a small surplus. This was not isolated.
- **At 0.30 the result is in between.** Riding paid at once, but the calculator's offspring (1.10 times, 0.96 to
  1.26) and end share were not clearly above the labelled predators', and the opportunist's were about equal. So 0.30
  shows neither protection nor spread; the screen cannot tell which with these numbers of seeds.
- **The earlier result fits in.** That cheaters lost at 10% is consistent with the payout rule leaving nothing to gain,
  as the earlier report suggested, and not with a protection against cheaters: the same cheaters spread when the rule
  let riding pay. Only the share was changed between these arms; the joiners did not adapt, so this says nothing yet
  about a population that has lived with such a rule.
- **For the goal:** the hunt now has a setting with a temptation (from 0.30) and a control in which cheaters spread
  (from 0.50). Level 2 (once cooperation is common, rare cheaters are selected out although cheating pays) was not
  shown and could not be shown by this screen.

## Limits

As registered: one trained model, trained under the 10% rule. Joiners keep joining as they learned, also where
refusing would pay them, and cheaters move as joiners learned to move; where predators learn or evolve under a larger
share, joining itself may fall, and that was not tested. The share changes abruptly at step 300 in a world that grew
under 10%. Three fixed cheaters that use knowledge no predator has, no evolving trait, no mutation, 700 steps, founders'
own births only. Energy at once is the project's working sign of a temptation, not proof of a dilemma; whether joint
hunting raises births over not hunting together was not measured. Intervals are not corrected for the number of shares
and cheaters. No protection was named or tested.

## Prediction and outcome

| Predicted | Outcome |
| --- | --- |
| Valid and reference reproduced, ~93% | Yes |
| Bar passed somewhere on the grid, ~75% (the proposal said ~80%) | Yes |
| First at 0.50, ~60%; already at 0.30, ~10%; only at 0.70 or 0.90, ~5% | At 0.30: the less likely case. More encounters than expected had enough joiners for riding to pay at 30% (the number of joiners per encounter was not stored, so this is inferred from the payout rule) |
| Reading "refusing pays, cheaters not kept out", ~65% | Yes |
| Candidate, ~6% | No |
| Control share found, ~50% | Yes, 0.50 |
| At 0.90: "always refuses" selected out ~55%, spreads ~20% | Neither |
| At 0.90: opportunist spreads ~60%, calculator spreads ~60% | Both spread |
| Level 2 from this screen alone, 0% | Not shown, as registered |
| Level 2 in a later line with a protection, ~15% | Open; that line needs the user's approval |

## Stop

Hard stop, as registered: no other shares, seeds, cheaters or payout rules, and no protection, without the user's
approval. No unregistered check was run.

## Reproduce

`python -m predpreygrass.evolutionary.discrete_space.stag_hunt_bystander_share.run --workers 10` (needs the local
checkpoint; started here as a user service with `systemd-run --user`). Raw output: `data/results.jsonl.gz` (one row per
seed, share and arm), `data/verdict.json`, `data/interim.json`.
