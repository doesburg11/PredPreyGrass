# Restrained grazing over grass layouts: pre-registration

**Status: registered 2026-12-12; nothing run except the pilots described below.** Approved by the user on 2026-12-12
("go ahead with the second PredPreyGrass screen"). The design proposed then (two fixed types, as in EvolvedCooperation
step 4) was changed the same evening, before any run, because step 5 of that line found that restraint which holds
against an extreme over-grazer fell to every milder one tested. Here the stop level therefore evolves as a continuous
trait, and five over-grazers are tested, not one. Revised before the run after a Codex review (gpt-6.1-sol, medium): a
dilemma also needs a collective loss; level 1 needs single restrainers to invade; every tempting over-grazer must
invade the control; children count in the censoring check; validity covers all arms.

## Goal, how, chance, where

- **Goal (CLAUDE.md section 1):** level 2 (once cooperation is common, rare defectors are selected out) with a real
  dilemma, in PredPreyGrass's own grass; reported along the way, level 1 (cooperation starting rare spreads and
  persists while defectors keep arising).
- **Why a map:** in the grid model (EvolvedCooperation `restrained_grazing`, steps 4 and 5) costly restraint held only
  in a narrow band of patch layouts, against one invader. `restrained_grazing_screen` tests one PredPreyGrass layout and
  two fixed types. PredPreyGrass grass differs in one way that may matter: a patch kept below half its biomass for 400
  steps dies back, and a cluster without a mature patch collapses, so over-grazing has a threshold.
- **How:** rule-based gatherers, CPU only, no learning. The stop level is inherited: a gatherer bites a patch only while
  its biomass is above it. **Restraint** = a stop level of at least 0.5 (the patch stays mature and never dies back);
  a lower level is over-grazing.
- **Chance (estimate record):**
  - Restraint evolves and is kept in at least one layout ~85% (the pilot below showed it in the default layout).
  - At least one layout has both restraint kept and a dilemma ~30%. The likely failure: where restraint is kept, it
    pays the restrainer (the easy case, as in EvolvedCooperation step 3).
  - At least one candidate (also with a working control) ~20%; if so, level 2 with a dilemma confirmed ~35% (overall
    ~7%); level 1 with a dilemma ~2%.

  Overall this is below the ~20% futility guide. It is run because the user approved it, it costs one evening of CPU,
  and the outcome decides something: if restraint is kept only where it pays the restrainer, grazing restraint in
  PredPreyGrass is the easy case in every layout tested and the commons line can close.
- **Where:** this module, cloned from `restrained_grazing_screen` (same world and constants). `fast.py` is a compiled
  copy of its world (tested equal, draw by draw, in six worlds); `layout.py` runs and judges.

## World

As in `restrained_grazing_screen/PREREG.md` (grass in "grazed" mode; gatherers with deer energy constants, because the
predator's gave no viable population), with 120 patches and these layouts:

- **patches per cluster** k in {3, 5, 8, 12}, the spread of a cluster growing with √k so that its density is constant;
- **cluster spacing** s in {180, 270, 360, 540}: the arena's side is s × √(number of clusters), each centre jittered in
  its own grid cell (view distance is 267);
- **children** land 32 from the parent (PredPreyGrass's rule) or anywhere at random.

32 layouts. The default PredPreyGrass layout is about k = 5, s = 179, near. **Controls** keep the world's size and its
120 patches but change the clustering: "big" (4 clusters of 30) and "even" (no clusters, so no collapse or dispersal).

## Stage A: map (exploratory; picks layouts, gives no level verdict)

- **Evolution:** a mutation (5 in 100 births) adds a normal step of sd 0.05 to the stop level (bounds 0-0.95). 1,000,000
  steps (some 500 lifetimes), 6 runs from 0.6 and 6 from 0.2; controls 6 runs from 0.6. A run is **restrained** if its
  mean stop level over the second half is ≥ 0.5 and **lost** if it is below. The mean can hide a mixture, so the share of
  gatherers below 0.5 is reported with it.
- **Lifetime payoff:** residents at 0.55; one gatherer switched to 0.45, 0.35 or 0.2, against the same state and draws
  unswitched. 20 burn-ins (30,000 steps) × 20 trials each, until all gatherers alive at the switch and their children
  are dead. **self** (own births, switched minus unswitched), **relative** (own births minus its cluster-mates' mean),
  **harm** (cluster-mates' mean births, switched minus unswitched). Cluster-mates: gatherers whose nearest patch is in
  the same cluster, within two cluster spreads.
- **Population alone:** gatherers that all stop at 0.55, 0.45, 0.35 or 0.2; mean over steps 30,000-60,000; 20 runs each.
- **Dilemma** against an over-grazer: self > 0, relative > 0, harm < 0, and over-grazers alone are fewer than restrainers
  alone (95% bootstrap intervals over burn-ins or runs); every tracked gatherer and child followed to its death; ≥ 18 of
  20 burn-ins alive. Also reported: the change in the whole cluster's births in the trial.
- **Candidate** = restrained in ≥ 5 of 6 runs from 0.6; a dilemma against at least one of the three; and lost in ≥ 5 of 6
  runs in a control ("big" if it qualifies, otherwise "even").
- Candidates are ranked by restrained runs, then by the largest self payoff in a dilemma; at most three go on. None:
  the line ends as **NO CANDIDATE** and stage B is not run.

## Stage B: confirmation (fresh seeds)

For each of the k layouts, with five over-grazers u in {0.45, 0.4, 0.3, 0.2, 0.1} against residents at 0.55:

| Arm | Content | Size |
| --- | --- | --- |
| E_high, E_low, E_control | evolution from 0.6, from 0.2, and from 0.6 in the control | 20 runs, 2,000,000 steps |
| L_u | lifetime payoff | 40 burn-ins × 50 trials |
| D_u, N | one over-grazer, or one neutral label, into residents | 60 × 100, horizon 2,000,000 |
| C_u, N_control | the same in the control | 60 × 100 |
| M_u | two types, μ = 0.01, 36 residents and 4 over-grazers, 400,000 steps | 20 runs |
| L_rare | one gatherer at 0.55 among residents at 0.2, lifetime payoff | 40 × 50 |
| R, R_N | one gatherer at 0.55, or one neutral label, into residents at 0.2 | 60 × 100 |
| P_res, P_u | population alone, at 0.55 and at each u | 40 runs |

Fixation is compared with burn-in permutation tests at p < 0.01 / (5k), unresolved trials counting against each claim.
Lifetime and population measures use bootstrap intervals at 1 − 0.05 / (5k), no p-values.

- An over-grazer is **RESISTED** if it fixes less often than neutral and is kept down (share ≤ 0.25, as in the earlier
  screen) in ≥ 15 of 20 runs.
- **Level 2 MET** = E_high restrained in ≥ 15 of 20; all five over-grazers RESISTED; E_control lost in ≥ 15 of 20.
- **LEVEL 2 WITH A DILEMMA** (primary) = level 2 MET, a dilemma against at least one of the five, and every over-grazer
  that poses a dilemma fixes more often than neutral in the control.
- **LEVEL 1 WITH A DILEMMA** = the above; a single restrainer among over-grazers (R) fixes more often than neutral (R_N),
  than the mean of 1/N, and than an over-grazer at 0.2 among restrainers; E_low restrained in ≥ 15 of 20; and restraint
  costs the rare restrainer (L_rare self below 0).
- **Validity:** per introduction arm ≥ 45 of 60 burn-ins alive, ≤ 5% unresolved, ≤ 5% with everyone dead; neutral ρ
  between 0.25/N and 4/N; ≤ 5 of 20 runs extinct per evolving and M arm; lifetime arms uncensored with ≥ 30 of
  40 burn-ins alive. A failure makes the layout's verdicts INVALID; a failure in L_rare, R or R_N only its level 1.

## Reported, not judged

The whole map; in particular whether restraint is kept only where over-grazing does not pay the individual; evolved
stop level with children near against at random (kin effect); time spent restrained within runs; the three measures in
breeding offspring.

## Scope

A MET means resistance to the five named over-grazers within these horizons, for residents that all stop at 0.55; it is
not a proof of an ESS. The evolving runs are a separate test: their populations are mixtures around their mean.
Fixed rules, no learning; gatherers stand for humans in name only (a grazer's energy constants). The controls change the
geometry, not one isolated cause. A NO CANDIDATE does not cover layouts or constants outside the map.

## Pilots (disclosed)

Seeds from 900,100, not used again. (1) Viability, 3 runs of 60,000 steps per world, two fixed types (0.6 and 0.2): both
lived alone in every layout seen before the pilot was stopped (all 16 with children near and 8 of the 16
at random): 85-148 restrained, 13-43 over-grazers. (2) Evolution, default layout (k = 5, s = 180, near), 1,000,000 steps,
two runs from 0.6 and two from 0.2: three settled at about 0.55; one, from 0.2, rose to 0.57 and fell back to 0.3. This
set the length of the runs and the resident level 0.55. (3) Run time with a neutral label. No lifetime payoff of an
over-grazer and no control was seen. Results of `restrained_grazing_screen` were not known at registration.

## Budget and stops

Stage A about 2-3 hours, stage B at most about 4 hours, on 30 cores; each stops unjudged after 10 hours. Stage A is the
interim futility check. One batch per stage, no retuning. **Hard stop** afterwards: more needs the user.

Seeds: `a_seed` and `b_seed` in `layout.py`, frozen by this commit.

## Run

```
M=predpreygrass.evolutionary.continuous_space.restrained_grazing_map.layout
D=predpreygrass/evolutionary/continuous_space/restrained_grazing_map/data
.conda/bin/python -m $M map --out $D/map
.conda/bin/python -m $M confirm --map $D/map --out $D/confirm
```
