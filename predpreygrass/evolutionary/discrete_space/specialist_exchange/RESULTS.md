# Results: hunters and gatherers (2026-12-14 and 15)

Two screens, both not passed: the [first](#first-screen-no-wait-2026-12-14), and one [with a wait between births](#second-screen-a-wait-of-200-steps-between-births-2026-12-15). A comparison group of
[equal predators with the same wait](#comparison-group-equal-predators-that-also-wait-2026-12-15): specialists did better. Line at its hard stop.

# First screen: no wait (2026-12-14)

**Verdict: NOT PASSED, stopped at the halfway check.** Where everybody gives, a gift between a hunter and a gatherer costs the giver births (mark 1 met there), but it was not shown to repay that cost through later requests the other way (mark 2 missed in both
placements). **Second question: yes, specialists did better than equal predators**, in both placements. The worlds where nobody gives were therefore not run. Nothing evolved; whether giving lasts against cheaters is untested.

Registered in [PREREG.md](PREREG.md), commit 15588dce, which also holds the code that ran. 2026-12-14, 16:39 to 18:20 on 28 workers (unit `specialist-exchange`). Output: [data/screen](data/screen/).
**Looked at during the run:** the result of step 1, and once, at the user's request, B, C and w of the first 63 of 400 populations (16:57). Nothing was changed because of it.

## Step 1: does the world last without giving? Passed

| | Specialists, near parent | Specialists, random cell | Equal, near parent | Equal, random cell |
| --- | --- | --- | --- | --- |
| Lowest number of predators in 20 runs (50 needed) | 621 | 685 | 690 | 263 |
| Mean number (150 needed) | 731 | 792 | 912 | 880 |
| Short of one food with spare of the other: spare is the own food | 27.0% | 25.5% | 18.4% | 18.8% |
| The same, spare is the other food | 3.0% | 4.3% | 18.5% | 18.8% |

The last two rows are shares of all predators at any moment. For "equal" own and other are only labels.

## Step 2: what is a gift worth, where everybody gives?

40,000 requests per column, in 100 populations, all complete. In brackets one-sided 95% limits.

| | Specialists, near parent | Specialists, random cell | Equal, near parent | Equal, random cell |
| --- | --- | --- | --- | --- |
| Extra births of the receiver (B) | 0.164 | 0.158 | 0.160 | 0.209 |
| Births the giver loses (C) | 0.068 (0.041 to 0.095) | 0.072 (0.039 to 0.106) | 0.110 (0.087 to 0.132) | 0.156 (0.126 to 0.186) |
| B / C | 2.42 | 2.20 | 1.46 | 1.34 |
| Requests followed by one the other way (w) | 50% | 49% | 37% | 38% |
| w x B / C (more than 1 needed) | 1.21 | 1.08 | 0.53 | 0.52 |
| w x B - C | +0.014 (-0.016 to +0.043) | +0.006 (-0.031 to +0.042) | -0.051 (-0.076 to -0.026) | -0.076 (-0.108 to -0.043) |
| Requests per life | 2.2 | 2.1 | 1.3 | 1.3 |
| Asked for the giver's own food | 92% | 93% | 50% | 50% |
| Between relatives | 21% | 0.3% | 21% | 0.3% |
| Mean number of predators | 946 | 958 | 970 | 963 |

| Mark (specialists) | Near parent | Random cell |
| --- | --- | --- |
| 1. Giving costs, where everybody gives | met | met |
| 1. Giving costs, where nobody gives | not run | not run |
| 2. Repaid often enough: w x B - C > 0 | **missed** | **missed** |
| 3. Populations complete | met | met |

**Specialists minus equal, w x B - C:** +0.065 (0.026 to 0.103) near the parent, +0.081 (0.032 to 0.129) on a random cell: higher in both, so the second question is answered yes. B - C alone is not shown to differ
(-0.003 to +0.095 and -0.027 to +0.093).

## How to read it

- **Mark 2 is undecided, not ruled out.** The estimates are just above zero, for the first time in this line of work, but the data also fit a value below zero.
- **The difference in skill is associated with about half the cost of giving (0.07 against 0.11 to 0.16) and with more requests the other way (50% against 37 to 38%).** It did not show a larger benefit to the receiver. One plausible reading: a hunter has
  less other use for spare meat, because it is held back by fruit. Not tested.
- **At best a narrow margin.** If the estimates were exact, a gift would repay 1.1 to 1.2 times its cost, by a rough guide that counts every later request the other way as a return.
- **The setting is extreme** (97.5% against 2.5%) and was chosen by hand; milder differences hardly separated what the two kinds need.

## Prediction and outcome

| | Registered | During the run (63 of 400 populations) | Outcome |
| --- | --- | --- | --- |
| Passes | ~30% | ~20% | **Missed** |
| Better than equal | ~50% | ~40% | **Met** |

## Decision

Hard stop, as registered. The general stop on cooperation lines (CLAUDE.md, 2026-12-14) applies again; any follow-up needs the user to reopen it.

# Second screen: a wait of 200 steps between births (2026-12-15)

**Verdict: NOT PASSED, stopped at the halfway check.** With the wait, a gift was repaid by the registered rough guide (mark 2 met in both placements), but **giving was not shown to cost the giver anything** (mark 1 missed in both). Without a clear cost no
dilemma is shown: as registered, this is read as the easy case. **Second question: not shown** that the wait helps. The worlds where nobody gives were therefore not run. Nothing evolved, and cheaters were not tested.

Registered in [PREREG2.md](PREREG2.md), commit 631d6af1, which also holds the code that ran. 2026-12-14 18:53 to 2026-12-15 00:42 on 28 workers (unit `specialist-wait`); run command in PREREG2.md. Output: [data/wait](data/wait/).
**Looked at during the run:** step 1, and twice, at the user's request, B, C and w: at 20:51 (195 of 600 populations) and 22:11 (329 of 600). Nothing in this screen was changed because of it; the second look was the reason to cancel
[seasonal_exchange](../seasonal_exchange/RESULTS.md).

## Step 1: does the world last without giving? Passed

| | Wait, near parent | Wait, random cell | No wait, near parent | No wait, random cell |
| --- | --- | --- | --- | --- |
| Lowest number of predators in 20 runs (50 needed) | 682 | 723 | 632 | 705 |
| Mean number (150 needed) | 772 | 823 | 733 | 792 |
| Short of one food with spare of the own food | 17.4% | 16.2% | 27.0% | 25.6% |

## Step 2: what is a gift worth, where everybody gives?

400 requests per population, all populations complete. In brackets one-sided 95% limits.

| | Wait, near parent | Wait, random cell | No wait, near parent | No wait, random cell |
| --- | --- | --- | --- | --- |
| Populations | 200 | 200 | 100 | 100 |
| Extra births of the receiver (B) | 0.103 (0.090 to 0.117) | 0.103 (0.087 to 0.118) | 0.161 (0.135 to 0.187) | 0.147 (0.119 to 0.173) |
| Births the giver loses (C) | 0.008 (-0.009 to 0.026) | 0.013 (-0.008 to 0.033) | 0.067 (0.039 to 0.095) | 0.058 (0.028 to 0.087) |
| Requests followed by one the other way (w) | 44% | 43% | 50% | 49% |
| w x B - C | +0.037 (+0.018 to +0.056) | +0.032 (+0.009 to +0.055) | +0.013 (-0.019 to +0.045) | +0.014 (-0.020 to +0.049) |
| Requests per life | 3.4 | 3.4 | 2.2 | 2.1 |
| Between relatives | 13% | 0.2% | 21% | 0.3% |
| Mean number of predators | 959 | 965 | 946 | 958 |

B / C is not given for the wait: C is not distinguishable from zero, so the ratio means little.

| Mark (with the wait) | Near parent | Random cell |
| --- | --- | --- |
| 1. Giving costs, where everybody gives | **missed** | **missed** |
| 1. Giving costs, where nobody gives | not run | not run |
| 2. Repaid often enough: w x B - C > 0 | met | met |
| 3. Populations complete | met | met |

**With the wait minus without it** (one-sided 95% limits):

| | Near parent | Random cell |
| --- | --- | --- |
| B | -0.087 to -0.029 | -0.075 to -0.013 |
| C | -0.091 to -0.026 | -0.080 to -0.009 |
| w x B - C (second question) | -0.013 to +0.061 | -0.024 to +0.059 |

## How to read it

- **The wait lowered the cost of a gift, and its benefit too**, in both placements; only the wait differed between the groups. The net effect on repayment is undecided.
- **Mark 2 was met mainly because the cost nearly vanished.** A plausible reading, not tested: a waiting predator cannot turn spare food into a child, so it gives away food it had little use for.
- **A small cost is not excluded** (up to about 0.03 births per gift), so this does not show that giving is free. C also includes what the giver later gets back, so refusing might still pay a little or not at all; this screen cannot tell.
- **This is a missed mark, not progress to level 2** (once cooperation is common, rare defectors are selected out).
- The group without a wait gave estimates like those of the first screen (w x B - C +0.013 and +0.014, then +0.014 and +0.006). The two are not pooled to reach a verdict, as registered.

## Prediction and outcome

| | Registered | During the run (22:11) | Outcome |
| --- | --- | --- | --- |
| Passes | ~30% | ~3% | **Missed** |
| The wait helps | ~40% | ~10% | **Not shown** |

The registered 30% was too high: PREREG2.md counted on a lower cost to reach mark 2, and did not weigh that the same change makes mark 1 harder.

## Decision

Hard stop, as registered. Only the comparison group of PREREG3.md, approved before, was still to run.

# Comparison group: equal predators that also wait (2026-12-15)

**Answer: yes, specialists did better than equal predators when both wait**, in both placements, by w x B - C. The difference was mainly a clearly lower cost to the giver; a larger benefit to the receiver was not established. Among equal predators that wait,
giving did cost the giver and was **not** repaid by the rough guide (w x B - C clearly below zero).

Registered in [PREREG3.md](PREREG3.md), commit 07d11111, which also holds the code that ran. 2026-12-15 00:42 to 03:29 on 28 workers (unit `specialist-equal-wait`); run command in PREREG3.md. Output: [data/equal_wait](data/equal_wait/).
Specialists: the group with the wait from the second screen above. **Looked at during the run:** only the progress lines; no partial results.

**Equal predators last without giving:** lowest number in 20 runs 941 near the parent and 936 on a random cell (50 needed), mean 1,035 and 1,038 (150 needed). Short of one food with spare of the other: about 16% for each label.

Where everybody gives, wait of 200 steps, 200 populations per column, all complete. In brackets one-sided 95% limits.

| | Specialists, near parent | Equal, near parent | Specialists, random cell | Equal, random cell |
| --- | --- | --- | --- | --- |
| Extra births of the receiver (B) | 0.103 | 0.086 (0.073 to 0.099) | 0.103 | 0.100 (0.089 to 0.112) |
| Births the giver loses (C) | 0.008 | 0.059 (0.048 to 0.070) | 0.013 | 0.072 (0.059 to 0.084) |
| Requests followed by one the other way (w) | 44% | 42% | 43% | 43% |
| w x B - C | +0.037 | -0.023 (-0.037 to -0.008) | +0.032 | -0.028 (-0.043 to -0.012) |
| Requests per life | 3.4 | 1.7 | 3.4 | 1.6 |
| Mean number of predators | 959 | 1,039 | 965 | 1,040 |

| Specialists minus equal | Near parent | Random cell |
| --- | --- | --- |
| w x B - C (the question) | **+0.036 to +0.085** | **+0.032 to +0.087** |
| B | -0.002 to +0.036 | -0.017 to +0.021 |
| C | -0.072 to -0.030 | -0.083 to -0.034 |

## How to read it

- **Consistent with specialization making exchange pay better also when everybody waits**, as in the first screen without a wait. It does not make up for the missed mark of the second screen.
- **The two worlds now show the two halves of the problem apart.** Among equal predators that wait, giving costs and is not repaid by the rough guide. Among specialists, it is repaid by that guide but is not shown to cost: that
  is closer to the easy case, where helping may pay the helper itself. Real repayment and resistance to cheaters were not tested in either.
- Requests between specialists were twice as frequent per life (3.4 against 1.6 to 1.7), but only 42 to 44% were later followed by one the other way in both groups.

## Prediction and outcome

| | Registered | During the run | Outcome |
| --- | --- | --- | --- |
| Specialists better | ~75% | ~40% (status at 00:45; no partial results seen) | **Met** |

## Decision

Hard stop for the line, as registered: all three approved screens are done. The general stop on cooperation lines (CLAUDE.md section 6) holds; any follow-up needs the user's approval.
