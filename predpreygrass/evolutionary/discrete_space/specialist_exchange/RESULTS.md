# Results: hunters and gatherers (2026-12-14)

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
