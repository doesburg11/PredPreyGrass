# Proposal: KS-04, an inherited help gene with kin recognition (2026-12-15; not built, needs the user's approval)

Module `PredPreyGrass/predpreygrass/evolutionary/discrete_space/eco_evolutionary_kin_selection`, branch
`research/kin-selection-ks00-02`. Builds on the keyed world with humanlike ageing (`fast_world.py`, `ageing`) and on the
screens of PREREG_AGEING.md and PREREG_AGEING2.md.

## What the screens showed, and why it shapes this design

Energy given to a young mother (20-30 years) adds about 0.7 descendants. Taken from a predator of 50+ (or of 40-50 when fertility
ends at 45) it cost little (0.001 and 0.018, intervals including 0; not Hamilton's regression b and c). Help by such predators
would be cheap: even with these rough numbers r·b > c needs only a small r, and non-helpers would gain little by keeping their
energy, so at most a weak dilemma (close to the easy case of CLAUDE.md section 1). Help at younger ages is likely costlier (first
screen: 0.15 at 40-50 with fertility ending at 50, measured with mixed treatments).

So KS-04 should not fix the age at which help is given. **The age at which a predator starts to help is inherited and evolves.** Help
started early is expected to cost offspring; help started late is expected to be cheap. Kin selection makes a sharp prediction about where that age settles:
earlier (into costly ages) when help reaches relatives, later when it does not. That turns the easy case into a real test of
costly help.

## Design

Traits, all inherited with continuing mutation (asexual, as before):

- **onset**: age in years from which a predator helps (starts at 60: nobody helps at first);
- **g_kin**: energy given per gift to a young predator the helper recognises as its descendant;
- **g_other**: energy given per gift to other young predators. g_kin and g_other start equal (both 0), so selection decides
  whether recognition is used (the user's decision).
- Mutation (to be fixed in the registration): at birth, each trait mutates with a set chance by a normal step (e.g. onset sd 2
  years, gifts sd 0.1 energy), bounded (onset 15-60, gifts 0-5); traits mutate independently. The help phenotype used in the
  regressions is the energy a predator actually gave per year of life (one number), with the three traits also analysed jointly
  (multiple regression).

Help rule (rule-based, as in the screens; the trained network still only moves):
- each step, a predator at or above its onset age, with energy above a reserve (two gifts), gives one gift to one young
  predator (20-30 years) in its 7 × 7 view, chosen at random; the amount is g_kin if the cue says "my descendant", g_other if not.
- **Cue**: true descendants (children and grandchildren) are recognised with an error rate (e.g. 10% missed, 5% false alarms),
  as humans recognise kin by imperfect cues (Lieberman, Tooby & Cosmides 2007). The user's design also lets the moving network see
  the cue (a fifth view channel, weights starting at 0); proposed as a second step, so that the first run changes one thing.

Arms (same seeds, one change each):
1. **kin cue** (main);
2. **random cue**: at each gift the label "my descendant" is drawn at random with the same chance as in the kin-cue arm at that
   time (pooled over the population), independently of real kinship (mechanism-off control for recognition; shuffling within one
   view is not enough, since a view often holds one young predator). Checked: no association between label and real kinship;
3. **sham help**: the decision is made and recorded but no energy moves (control for drift in the traits);
4. **random birth places**: newborns on a random free cell, so relatives are not near (control for relatedness by place).

Measures:
- help traits over time;
- **Hamilton's regression** over one step at a time (census at t and t + 1, summed over steps), with each animal's fitness = its own
  reproductive value at t + 1 if alive + the reproductive value at birth of its children born in that step. With one step, no child
  can die or reproduce before the census, so each animal at t + 1 is counted exactly once (as itself or as a newborn of its mother). Reproductive values by age from the life table of the sham-help arm, held fixed across arms.
  An old predator past reproduction has value 0 itself, but its effect on relatives enters through their fitness, as b. b, c and
  r: regressions of fitness on own and partners' help phenotype, with partners = the young in view weighted by gifts received;
- **matched help-versus-withhold forks at real opportunities**: in evolved populations, at actual gift events, one copy where the
  gift is withheld. Separates the helper's own loss (its later children only) from the receiver's gain. This, not the evolved onset
  alone, shows whether help is costly.

## Tests (to be registered with bars after approval)

- **Persistence under mutation**: from nobody helping, help rises above the sham-help control and stays up while non-helpers keep
  arising by mutation. A mutation-selection test, not level 1 by itself; likely met in a cheap form if onset stays at late ages.
- **Costly help (the real test)**: in the kin-cue arm, the matched forks show a direct cost to evolved helpers at their real gift
  events (their own later children fall, interval above 0), help is given at those costly ages, and g_kin > g_other; none of this in
  the random-cue arm. The evolved onset age is reported, but is not enough alone.
- **Level 1 (rare cooperator)**: single helpers (evolved traits) introduced into a non-helper population fix more often than
  matched neutral markers (same age, energy and place, no change in behaviour) and more often than single non-helpers fix in a
  helper population. Fixation: the lineage of the introduced animal makes up all (or none) of the population.
- **Level 2 (invaders)**: once help is common, single invaders of each named kind are introduced, against matched neutral markers
  (not 1/N, since ages and prospects differ): unconditional non-helpers (g = 0); late starters (onset 50+, keep only the likely cheaper
  help); partial givers (half the gift); indiscriminate givers (g_kin = g_other). Selected out more than neutral markers in the
  kin-cue arm, not in the random-cue arm.
- A pilot first checks that the neutral trials resolve in the planned time (share of introductions fixed or lost).

## The eight entry checks (CLAUDE.md section 3)

| Check | Status | Note |
|---|---|---|
| 1 cheating pays at the level reached | unknown | at late ages it likely pays little (weak dilemma); at younger ages it may; the matched forks test this |
| 2 benefit clearly above cost, rare and common | unknown | the screens gave energy to half the young mothers at once and without a reachable donor; rare, local, reserve-limited help is not measured |
| 3 more food, not moved food | missing | energy is moved; it pays only because it is worth more to the young. A reason to go on: the value difference is measured, not assumed |
| 4 protection acts many times per life | unknown | the cue acts at every gift, but opportunities are rare (about 0.1 young mothers in view at a time) |
| 5 strict as good as lenient, errors included | unknown | cue errors included in the design |
| 6 evolving traits from the start | met in design | onset, g_kin, g_other, continuing mutation; half-hearted cheaters named as invaders (late starters, partial givers) |
| 7 run-down protection can recover | unknown | |
| 8 control loses cooperation; tests finish | unknown | random-cue and random-birth arms; a generation (mean age of mothers) is about 29 years = 73 steps; whether neutral trials resolve is checked in the pilot |

## Goal, how, chance, where

- **Goal**: level 1 (help starting rare spreads and lasts while non-helpers keep arising) and level 2 (once help is common, rare
  non-helpers are selected out), both with a dilemma: help that costs the helper.
- **How**: the screens show the ecology gives a large benefit; letting the onset age evolve lets selection show whether
  relatedness pays for help that costs.
- **Chance** (subjective): the build passes its own tests ~70%; help spreads at all ~50% (mostly the cheap, late form); the evolved
  onset moves into costly ages with the kin cue, not in controls, ~15%; level 2 with a dilemma ~10%.
- **Where**: same module; new `ks04.py` (runner), help step added to `fast_world.py` behind an option (off by default, so earlier
  runs stay identical), cloned from the ageing screen (`ageing.py`, `ageing_runs.py`).
- **Budget and hard stop**: one pilot (exploration seeds) and one registered run of the four arms; hard stop after it unless the
  costly-help test is clearly met.

## Second opinion (Codex, gpt-6.1-sol medium, 2026-12-15)

Revised after a review: the random cue replaces shuffling within a view; fitness over one step at a time (each animal at the
next census counted once) with reproductive values from a life table; costly help is shown by matched help-versus-withhold forks at real gift events, not by the
evolved onset alone; named half-hearted invaders added; level 1 and 2 use matched neutral markers instead of 1/N; entry checks 2
and 4 set to unknown; the claim that help by old predators is free softened to "cheap".
