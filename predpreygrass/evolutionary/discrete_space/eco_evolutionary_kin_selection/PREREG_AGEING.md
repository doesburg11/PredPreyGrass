# Pre-registration: first screen for help by predators whose fertility fades (2026-12-15)

Branch `research/kin-selection-ks00-02`, module
`PredPreyGrass/predpreygrass/evolutionary/discrete_space/eco_evolutionary_kin_selection`.
Code: `ageing.py` (one run), `ageing_runs.py` (registered runs and judge), ageing in `fast_world.py` (`ageing=True`).
Written before the registered runs. A pilot was seen (below); the bars come from Hamilton's rule, not from it.

## Question

Before any help gene is built (KS-04): in this world, is energy worth clearly more to a young mother (20-30 years) than to a
predator whose fertility is fading (40-50 years)? If not, help from fading predators cannot pay through relatives, and KS-04 with
this kind of help is not worth building. This is the entry check "the ecology produces the benefit, clearly above the cost"
(PredPreyGrass/CLAUDE.md section 3, point 2).

- **Goal**: the core test of section 6 and, later, levels 1 and 2 (level 1: help starting rare spreads and lasts while non-helpers
  keep arising; level 2: once help is common, rare non-helpers are selected out). This screen does not test either level; it
  decides whether a help gene is worth building.
- **How**: if a gift is worth more than six times its cost in descendants, Hamilton's rule r·b > c can hold with room to spare
  (r about 1/3 between a predator and nearby young, KS-03), so a help gene has something to be selected on.
- **Chance**: S3 met ~45% (the loss of a 40-50-year-old was small in the pilot, 0.06 per gift, but the gain of a helped mother
  was not measured there, and a gift adds less than a loss of the same size takes away); if met, KS-04 reaches level 2 ~15%
  (all earlier gift screens in PPG found help worth too little once it had to last).

## World (departures from the original discrete PPG ecology)

Keyed world of KS-03 (200 × 200 cells, predators inherit their trained network with mutation sigma 0.03, prey frozen), plus
humanlike ageing for predators only. Prey are unchanged. These are departures, accepted by the user (2026-12-15: "as humanly
realistic as possible"):

- **Time scale**: 2.5 steps per year. Founders are 15-40 years old.
- **Fertility** (Coale & Trussell 1974, natural fertility, relative to its peak): 0 below 15 years, 0.5 at 17.5, 1 at 22.5,
  0.94, 0.86, 0.70, 0.36, 0.05 at 27.5 … 47.5 years, 0 from 50. A predator with enough energy to give birth succeeds with this
  chance; on a failure it waits a random time (exponential, mean 30 steps = 12 years) before the next try. So fertility fades
  gradually, with a random element (the user's decision).
- **Wait after a birth**: exponential, mean 3 years (7.5 steps) (Hadza and !Kung interbirth intervals are about 3-4 years).
- **Old-age death**: Gompertz hazard doubling every 8 years, mode of deaths at 72 years (Gurven & Kaplan 2007). Starvation and
  being caught remain as in PPG.
- Known differences from humans: births are still limited by energy (a birth at the original threshold, energy split with the
  child), first birth at about 25 years (exploration: median 61-63 steps), and the span after the last birth is short (median
  82-86 steps, about 33 years).

## Design

Policies 43-47 × 4 seeds (seeds 4000 + 100·policy index + i, i = 0..3; new range, not used before), scale 8, burn 1,500 steps,
then 15 forks per run, each with a window of 200 steps (80 years: enough for grandchildren). At each fork the world is copied twice:

- **gift copy**: a random half of the newborns (at most 5 steps old) and a random half of the mothers aged 20-30 get 2.5 energy
  (about half a birth's worth).
- **cost copy**: a random half of the predators in each age group (20-30, 30-40, 40-50, 50+) with more than 2.5 energy lose 2.5.

All three worlds run on with the same per-animal randomness (keyed world), so they differ only where the change reaches.
Outcome of a predator alive at the fork: all its descendants born in the window (children, grandchildren, ..., also through
children already born at the fork). Gain = gift copy minus original;
loss = original minus cost copy, per treated animal. These are effects of moving energy, counted in descendants after
competition in the shared world; they are **not** Hamilton's regression b and c, which need a help gene (KS04_HAMILTON.md).
The gift and the cost are measured in different copies, so effects of giving and taking at the same time are not measured.

## Tests (alpha 0.05, Holm over S3 and S3b)

- **S1 viable**: at least 18 of 20 runs keep both species to the end.
- **S2 storage**: on average at least 50% of predators aged 40+ hold more than two gifts of energy (so they have something to give).
- **S3 main (mothers)**: per run, margin = gain of a helped mother − 6 × loss of a treated 40-50-year-old. Met if the mean over
  runs is above 0 (sign-flip test over runs, p_holm < 0.05), the per-policy mean is above 0 in at least 4 of 5 policies, and at
  least 18 runs completed. Factor 6: r·b ≥ 2c at r = 1/3.
- **S3b (newborns)**: the same with the gain of a helped newborn.
- **S4 described, not tested**: the ratio b/c (mothers, 40-50) with a bootstrap interval; how many newborns (≤35 steps) and young
  mothers are within view (7 × 7) of a 40-50-year-old, and which share of them are its own descendants (opportunity and cue);
  median energy by age; loss by age group.
- **Screen passes** if S1, S2 and S3 are met. Then a help gene (KS-04) may be proposed; building it still needs the user's approval.

**Interim and kill rule**: after the first batch (2 seeds per policy, 10 runs), stop if a run died out or the mean S3 margin is
not above 0; the verdict is then "not met".

Averages per run are weighted by the animals treated (helped mothers, given newborns, treated predators) and, for S2, by all
predators aged 40+.

## Second opinion (Codex, gpt-6.1-sol medium, before the run)

Three defects found and fixed before any registered run: (1) a birth was credited only to its nearest ancestor alive at the fork,
so a grandmother got no credit for grandchildren through living daughters (this would have undercounted the cost of older
predators); now every living ancestor is credited; (2) the gain of mothers was weighted by eligible instead of helped mothers;
(3) S2 was weighted by 40-50-year-olds with energy instead of all predators of 40+. Tests added for all three. No defect found in
the keyed genome speed-up.

## Predictions

| Test | Prediction | Chance met |
|---|---|---|
| S1 | all 20 runs viable | ~95% |
| S2 | about 85% hold more than two gifts | ~90% |
| S3 | gain of a mother ~0.4, loss at 40-50 ~0.06, margin ~0.05 | ~45% |
| S3b | gain of a newborn about 0 | ~5% |

## Pilot seen before registering

Four runs on exploration seeds 41-44 (policies 43-46), burn 1,000, 5 forks, before the mothers were added: about 525 predators and
2,800 prey; 23.6 newborns per fork; gain per newborn −0.03 ± 0.36; loss per treated predator 0.70 ± 0.14 (20-30 years),
0.19 ± 0.14 (30-40), 0.06 ± 0.04 (40-50), 0 (50+); median energy 12.1 at 50+, about 8.5 below; 87% of 40+ hold more than two gifts;
about 18 young within view of 40-50-year-olds per fork, 42% their own descendants. This led to adding the mothers (S3) and to
making the newborn test secondary (S3b).

## Run

```
systemd-run --user --unit ageing-screen -p WorkingDirectory=/home/doesburg/Projects/PredPreyGrass-kin-ks00-02 \
  -E PYTHONPATH=/home/doesburg/Projects/PredPreyGrass-kin-ks00-02 -E OMP_NUM_THREADS=2 \
  /home/doesburg/Projects/PredPreyGrass/.conda/bin/python -u -m predpreygrass.evolutionary.discrete_space.eco_evolutionary_kin_selection.ageing_runs \
  --runs-dir /home/doesburg/Projects/PredPreyGrass/predpreygrass/non_evolutionary/discrete_space/base_environment_discrete/runs \
  --out predpreygrass/evolutionary/discrete_space/eco_evolutionary_kin_selection/data/ageing --workers 4
```
Expected: about 40-60 minutes (pilot speed with 4 GPU workers).
