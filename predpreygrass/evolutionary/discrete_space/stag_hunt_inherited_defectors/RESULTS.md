# Inherited cheaters in the world of the README GIF: results (2026-12-13)

**Verdict: no temptation found; the line stops, as registered.** Rare predators that cheat by birth were selected out, both those that always refuse and those that step back only when not needed. But refusing would have paid a joiner more
in only 0.09% of encounters. So this is consistent with mutual benefit, the easy case. It is **not** level 2 with a dilemma (once cooperation is common, rare cheaters are selected out although cheating is tempting).

Registered in [PREREG.md](PREREG.md), commit 2b30bbf6, before the run. 1,800 of 1,800 runs, 19:01 to 19:27 on 2026-12-13. No results were looked at before the end, only the count of finished runs.

## Validity

Met: all runs present; 419 of 600 seeds reached step 300 (60 needed); no blocked births; the same predators marked in all arms; labelled founders had 1.05 times the offspring of unmarked ones (99% interval 0.89 to 1.22, includes 1).

## Does refusing pay?

Label arm, 461,583 encounters of joiners in which either choice would have given food:

| Measure | Result | Bar |
| --- | --- | --- |
| Refusing would have paid more | 0.09% (397) | at most 10% |
| Mean gain from refusing instead | -2.26 energy per encounter | below 0 |

## What happened to the cheaters?

1,332 marked founders per arm. Ratios below 1 mean the cheater did worse; 95% intervals from resampling seeds.

| | Always refuses | Opportunist | Labelled only |
| --- | --- | --- | --- |
| Offspring per founder after step 300 | 0.01 | 0.80 | 1.12 |
| Against the same predators when only labelled | 0.009 (0.004 to 0.014) | 0.71 (0.63 to 0.81) | |
| Against unmarked predators in the same world | 0.009 (0.004 to 0.014) | 0.75 (0.66 to 0.85) | |
| Share at the end minus the labelled share | -11.1 points (-13.9 to -8.6) | -6.8 points (-9.3 to -4.5) | |
| Runs in which the marked family was still alive | 3% | 12% | 25% |
| Runs in which all predators had died out | 15% | 14% | 13% |
| Selected out by the registered rule | yes | yes | |

## Reading

- **The payout rule leaves little to gain by cheating.** All nearby refusers together get 10% of the prey; the joiners share the rest and pay 0.2 each. In this saved configuration a failed hunt costs nothing. One plausible reading is that this
  rule, not a protection against cheaters, is why cheaters lose. No other payout rule was tried, so this was not isolated.
- **An always-refuser cannot feed itself.** It cannot catch rabbits either, so its loss says little about free riding. The opportunist is the more informative cheater, and it lost as well.
- **The earlier report was right in direction, for this model:** free riders reproduce less. Here that no longer rests on a label given afterwards to predators that may simply have died young.
- **Chance is strong here.** Three in four labelled families were gone by the end, without any disadvantage. A single run, or the GIF, cannot show selection.

## Limits

One trained model. Cheaters move as joiners learned to move and cannot learn to cheat better. No control in which cheaters take over, so no claim of evolutionary stability. Cheating may pay under another payout rule. Starting rare
(level 1: cooperation starting rare spreads and persists while cheaters keep arising) was not tested.

## Prediction and outcome

| Predicted | Outcome |
| --- | --- |
| No temptation found, ~85% | Yes |
| "Refuse" selected out, ~95% | Yes |
| "Opportunist" selected out, ~35% | Yes: its disadvantage was larger than expected |
| Level 2 with a dilemma, ~3% | No |

## Reproduce

`python -m predpreygrass.evolutionary.discrete_space.stag_hunt_inherited_defectors.run` (needs the local checkpoint). Raw output: `data/results.jsonl.gz`, `data/verdict.json`.
