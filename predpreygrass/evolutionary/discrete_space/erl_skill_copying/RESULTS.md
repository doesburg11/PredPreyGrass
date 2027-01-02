# Results: does skill at getting food build up when newborn predators copy experienced ones?

## 2027-01-02: GO, also at the world's own learning speed

All six registered comparisons were met. What predators learned in life, handed on to newborns for ten generations, added up. Registration:
[PREREG.md](PREREG.md) (commit b8dc0e83, before the run). Run 03:57 to 04:27, 30 minutes on 30 cores. 25 of 28 worlds were usable (20 needed); in seeds
2001, 2019 and 2026 the prey died out in the first 2,503 steps.

**No cooperation was tested, so this is no level.**

Ratio of food eaten by *Learned* to the other arm after ten cohorts (geometric mean over worlds, 95% bootstrap interval):

| Compared with | Fast learning (bar 1.25) | Worlds | Own speed (bar 1.10) | Worlds |
| --- | --- | --- | --- | --- |
| Birth: copy what the survivor was born with | **1.99** (1.85-2.15) | 25 of 25 | **1.28** (1.19-1.38) | 23 of 25 |
| Swapped: elders learned from other predators' rewards | **2.25** (2.06-2.49) | 25 of 25 | **1.30** (1.16-1.46) | 22 of 25 |
| Newborn: copy nothing | **3.12** (2.93-3.33) | 25 of 25 | **2.18** (1.99-2.38) | 25 of 25 |

All p below 0.0001 (bar 0.01).

Averages per predator in 150 steps, learning switched off:

| | Food | Kills | Births paid | Alive at the end |
| --- | --- | --- | --- | --- |
| Newborn, first newborns of the fast chains | 3.8 | 0.79 | 0.01 | 24% |
| Newborn, first newborns of the own-speed chains | 3.7 | 0.78 | 0.01 | 23% |
| Fast: Learned | 11.7 | 1.93 | 0.24 | 57% |
| Fast: Birth | 6.0 | 1.18 | 0.03 | 37% |
| Fast: Swapped | 5.4 | 0.99 | 0.05 | 33% |
| Own speed: Learned | 7.9 | 1.46 | 0.08 | 46% |
| Own speed: Birth | 6.2 | 1.23 | 0.04 | 38% |
| Own speed: Swapped | 6.3 | 1.22 | 0.04 | 38% |
| Built-in hunting rule (ceiling) | 17.5 | 2.72 | 0.58 | 66% |

**Outside the verdict**
- **It may be called hunting.** With fast learning, Learned made 1.66 times the kills of Birth and 2.03 times those of Swapped (25 of 25 worlds each);
  at the own speed 1.19 and 1.23 times.
- **One generation gives little.** Copying one elder gave 1.12 times the food with fast learning (p = 0.004) and 1.05 times at the own speed (p = 0.07, not shown).
- The networks came to chase prey and avoid obstacles more strongly, in the direction of the built-in rule but far weaker (chase 1.54 with fast learning,
  0.55 at the own speed, 7.5 for the rule).
- The share of each cohort that survived rose from 14% to 44% (fast, Learned) and to 26% (Birth). No cohort died out.

## In plain words

A predator learns very little in one life. Normally that is lost when it dies. If each newborn starts with what an older survivor had learned, the
small gains add up: after ten generations predators ate about twice as much as when only inborn behaviour was handed on, if they learned ten times faster
than normal in this world, and about 1.3 times as much at the normal speed. When the rewards were mixed up between predators, they did no better than with inborn behaviour alone, which
is consistent with learning from one's own success being what matters, not just random change.

## Limits

- **Copying was laid down by us:** free, perfect, always possible, and only from survivors. Nothing here shows that predators would come to copy.
- **These predators were made unskilled.** In this world predators are normally born as good hunters, and after ten generations the copiers still did worse than those
  (11.7 against 17.5).
- **Survival did part of the work.** At the own speed, copying only what survivors were born with already gave about 1.7 times the food of newborns (6.2 against 3.7); learning added 1.28 times on top.
- **Not compared with evolution.** With inherited behaviour and mutation, selection could find the same skill, perhaps better.
- Each chain was taught and tested in one saved world. The skill was not tried elsewhere.
- No young were placed, so it is not known whether such a population keeps itself going.
- Pilots had shown most of this; the question and the fast speed were chosen after them.

## Forecast against outcome

| | Forecast | Outcome |
| --- | --- | --- |
| INVALID | 3% | no |
| Fast learning passes | 95% | yes |
| Own speed passes too | 82% | yes |

**What it means for the goal.** Culture in PredPreyGrass has something worth handing on: a skill, unlike a place to hunt (`social_learning_foraging`). That is a
means, not cooperation. The registered next step is a proposal, for the user to decide: let willingness to copy be inherited, and see whether it spreads or vanishes.

## Record

- Commands: `python -m predpreygrass.evolutionary.discrete_space.erl_skill_copying.worlds`, then `....run`; systemd unit `skillcopy-run`, result success.
- Raw values: `data/result.json`. Saved worlds: `runs/worlds` (not in git).
- The verdict was recomputed from the raw values with separate code: same.

**Closed.** The follow-up ([erl_evolving_skill_copying](../erl_evolving_skill_copying/RESULTS.md)) passed, and the user closed the line on 2027-01-02.
