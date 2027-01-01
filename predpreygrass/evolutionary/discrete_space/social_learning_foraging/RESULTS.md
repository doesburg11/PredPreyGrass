# Results: social learning of where to hunt

## 1. First measurement (2027-01-01): STOP

Registration: [PREREG.md](PREREG.md), commit b360cf23. No training, no cooperation, so no level. Commands (about 15
minutes for the worlds, 2 for the recording, under 1 for the analysis):

```bash
.conda/bin/python -m predpreygrass.evolutionary.discrete_space.social_learning_foraging.warmup
.conda/bin/python -m predpreygrass.evolutionary.discrete_space.social_learning_foraging.record
.conda/bin/python -m predpreygrass.evolutionary.discrete_space.social_learning_foraging.analyze
```

Output per world: `data/results.json`. Worlds and tracks: `runs/` (not in git; the seeds grow them again).

**In short.** For a predator that saw no prey, the place where another predator had just made a kill was not a better
place to go: by the time it could arrive, there was on average 18% *less* food around it than around places equally far
away, and less in every one of the 22 worlds. So there is no sign that copying where others hunt would pay here, and
nothing is built on it. No predator copied; this is a measurement of places.

| Criterion | Bar | Outcome |
|---|---|---|
| Usable worlds | 16 of 24 | 22 (seeds 1002 and 1009 lost their prey in the warm-up) |
| 1. Still fresh on arrival | worth 1.25 or more, above 1.10 at p < 0.01 | **not met**: 0.82 (worlds 0.78 to 0.86), p = 1.0 |
| 2. Better than own memory | 1.10 or more, above 1 at p < 0.01 | **not met**: 1.02 (0.91 to 1.14), p = 0.09 |
| Verdict | | **STOP** |

### Outside the verdict

Means over 22 worlds.

**Food around a kill site after a while, against an average place at that moment (1 = average):**

| Steps after the kill | 5 | 10 | 25 | 50 | 100 | 200 | 400 | 800 | same place, 1,500 or more steps apart |
|---|---|---|---|---|---|---|---|---|---|
| Food | 0.71 | 0.69 | 0.65 | 0.63 | 0.62 | 0.67 | 0.74 | 0.82 | 0.85 |

- **Not news that goes out of date, but news with the other sign.** The places were already poorer 5 steps after the kill,
  poorest 50 to 100 steps after it, and still below their own long-run level after 400, longer than the 291
  steps a predator lived on average. This is consistent with predators thinning out the prey where they
  hunt; the measurement does not isolate that.
- **Places with kills were somewhat poor at other times too** (0.85). Why was not studied.
- **Rivals:** on arrival there were 1.6 times as many predators around the site as around places equally far away.
- **Distance:** 0.85 at 7 to 12 steps, 0.78 at 13 to 24, 0.72 at 25 to 60. The typical walk was 10 steps.
- **Own last kill site:** 0.85, about as poor as another's. 20% of the searching predators had no kill of their own yet.
- **Local food is a fair measure:** predators with the most food around them (top third) made 0.89 kills in the next 50
  steps, against 0.58 in the bottom third.

### Prediction against outcome

| | Forecast | Outcome |
|---|---|---|
| Invalid | 3% | no |
| Test 1, still fresh | 50% | no, and in the opposite direction |
| Test 2, better than own | 25% | no |
| GO / FRESH / STOP | 20 / 30 / 47% | STOP |

The forecast weighed patches of related prey against prey being removed at a kill site, and gave the patches too much weight.

### What it does not show

- **Avoiding recent kill sites** could be useful information: the shortage is large and lasts. That reading came after
  the data, was not registered, and says nothing yet about whether predators would eat more by avoiding them, or whether
  they would need others for it (their own kill sites were as poor).
- Other worlds: the trained PredPreyGrass base worlds have other movement and densities. In this one predators hunt by a
  fixed rule and walk at random when they see nothing.
- Other knowledge: learning *how* to hunt was not tested, and *what* to hunt cannot go out of date in this world.

### Record of the run

Two pilot worlds (seeds 901, 902) were recorded and analysed just before the registered ones to check that the code ran.
Their output was not read before the registered analysis, and nothing was changed.

## 2. Closing decision (2027-01-01)

**Line closed by the user** after the STOP verdict. Not run: a test of whether avoiding others' recent kill sites helps a
predator. It was suggested by the data, and was given about 15% to help beyond avoiding the own kill sites, which were
about as poor. Reopening needs the user's approval.

**Added 2027-01-01, from reading, no new run** ([paper note](../../../../research_notes/social_learning_under_competition/README.md)): the bar of test 1 counted
food and ignored rivals. With 1.6 times the predators at the site, food per predator was roughly half that of an average place (0.82 / 1.57 = 0.52, a
sum from averages). The verdict stays STOP; a later test should measure food per predator.
