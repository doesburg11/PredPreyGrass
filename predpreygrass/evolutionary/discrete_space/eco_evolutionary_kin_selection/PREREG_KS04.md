# Pre-registration: KS-04 stage 1, help traits evolving with kin recognition (2026-12-15)

Branch `research/kin-selection-ks00-02`, module
`PredPreyGrass/predpreygrass/evolutionary/discrete_space/eco_evolutionary_kin_selection`. Code `ks04.py` (world and help step),
`ks04_runs.py` (registered runs and judge). Design: PROPOSAL_KS04.md, approved by the user ("do as you suggested", 2026-12-15).
Written before the registered run; a pilot was seen (below).

## Question

When predators inherit when to start helping and how much to give, to young predators they do or do not recognise as their
descendants, does help evolve beyond drift, is recognition used, and does the help that evolves cost the helper its own children?

- **Goal**: level 1 (help starting rare spreads and lasts while non-helpers keep arising) and level 2 (once help is common, rare
  non-helpers are selected out), both with a cost to the helper. Stage 1 does not test either level directly: it tests whether costly,
  kin-directed help evolves at all. The invasion trials of the proposal (rare helpers and named invaders against matched neutral
  markers) are stage 2, registered only if stage 1 meets T3.
- **How**: if help evolves beyond drift (T1), recognition is used (T2) and evolved helpers lose children by helping (T3), help is costly
  and directed at kin, which is what kin selection predicts and what the levels need.
- **Chance** (subjective): T1 ~45%, T2 ~30%, T3 ~25%; all three ~10%; if all three are met, level 2 in stage 2 ~25%.

## World and help (as built in `ks04.py`)

Keyed world with humanlike ageing (fertility ends at 50), scale 8 (about 480 predators, 3,000 prey), predators inherit their moving
network (sigma 0.03, trained start), prey frozen. Help traits per predator, inherited from the mother: onset (years), g_kin, g_other;
founders 60, 0, 0 (nobody helps). At each birth each trait mutates with chance 0.2 by a normal step (2 years; 0.1 energy), bounded to
15-60 years and 0-5 energy. After each world step, each predator at or above its onset with energy above 5 gives one gift to one young
predator (20-30 years) in its 7 × 7 view, chosen at random; g_kin if its cue marks the receiver as its descendant, else g_other, at
most its energy above 5. Cue: children and grandchildren marked with chance 0.9, others 0.05.

Arms (same seeds, so each arm starts from the same world): **kin** (cue as is); **random** (the applied label is one of the last 500
labels of earlier encounters in that world, drawn before the current label is added: about the same frequency, and checked to carry
almost no information on kinship, see T2); **sham** (gifts decided, nothing moves; control
for drift of the traits, which have bounds at their start values); **scatter** (cue as is, newborns on a random free cell).

**Withhold experiments** (at the end of each kin, random and scatter run): 3 times, up to 5 predators that gave in the last step,
more than 45 cells apart, each stop helping in **its own copy** for 200 steps while the base world runs on. Per focal, copy minus base:
own children born in the window and **alive at its end** (positive: helping cost surviving children; the T3 measure), own children born,
and all descendants born. The focal's last gift (before the fork) is in both copies. If a copy dies out, the run's status says so.

## Design

Policies 43-47 × 4 seeds (8000 + 100·policy index + i, i = 0..3; not used before) × 4 arms = 80 runs of 20,000 steps (about 270
generations of 29 years). Final value of a measure: its mean over the last 4,000 steps. CPU, 7 runs at a time.

## Tests (alpha 0.05, Holm over T1-T3; paired over the 20 policy-seed pairs, sign-flip test)

- **T1 help above drift**: mean gift size ((g_kin + g_other)/2), kin minus sham, > 0, in ≥ 4 of 5 policies.
- **T2 recognition used**: g_kin − g_other, kin arm minus random arm, > 0, in ≥ 4 of 5 policies; **and** within the kin arm,
  g_kin − g_other > 0 (95% interval over runs above 0). Valid only if the random cue carries almost no kinship: in the random arm,
  pooled over the last 4,000 steps, |P(mark | true kin) − P(mark | not kin)| < 0.10.
- **T3 help costs the helper**: in the kin arm, surviving own children lost per withheld helper (mean per run, then over runs) > 0.
  A run counts only if it reached the step limit and none of its withhold copies died out.
- A test is valid with at least 18 pairs (T3: 18 kin runs); a pair is dropped if either run died out.
- **Reading of T3, fixed in advance.** T3 measures the cost to recent givers of helping during the next 200 steps, not a lifetime cost.
  If T3 is not met and most focals are 50 or older, the reading is "help evolved mostly at ages where it is cheap" (no costly help
  shown), not "help costs nothing". T3 met reads "helping reduced the helper's surviving children", which is a direct cost; it does
  not by itself show a dilemma over the whole life.
- **Stage 1 passes** if T1, T2 and T3 are met. Then stage 2 (invasions) may be registered. Otherwise the line is at its hard stop.

**Described, not tested**: onset (kin minus sham, kin minus random, paired); g_kin − g_other kin minus scatter; share of withheld
focals younger than 50 and T3 for them alone; own children and descendants lost per focal; withhold copies that died out; populations.

**Halfway rule**: after seeds 0-1 (40 runs), stop if the mean paired difference of T1 and of T2 are both not above 0, or if so many
runs died out (or withhold copies, for T3) that a test can no longer reach 18 at the end; verdict "not met".

## Pilot seen before registering (exploration seed 41, policy 43, one run per arm, 20,000 steps)

From nobody helping, final onset / g_kin / g_other: kin 43 / 0.99 / 0.49; random 50 / 0.19 / 1.66; sham 56 / 0.19 / 0.65; scatter
52 / 0.95 / 0.29. Help rose in the sham arm too (drift from the bounds), and g_kin − g_other swung between −1.5 and +0.7 in arms where the
cue carries no information: single runs cannot separate selection from drift, so 20 pairs per arm are registered. From help at 40 (start
40, 1, 1): onset 35 with the kin cue, 51 with the random cue. The pilot's random arm had a defect (the current label could be its own
source), fixed before registration after Codex's review; the withhold experiment was added after the pilot.

## Predictions

| Test | Prediction | Chance met |
|---|---|---|
| T1 | gift size kin − sham about +0.2 | ~45% |
| T2 | g_kin − g_other kin − random about +0.4 | ~30% |
| T3 | own children lost per helper about +0.05 | ~25% |

## Run

```
systemd-run --user --unit ks04 -p WorkingDirectory=/home/doesburg/Projects/PredPreyGrass-kin-ks00-02 \
  -E PYTHONPATH=/home/doesburg/Projects/PredPreyGrass-kin-ks00-02 -E OMP_NUM_THREADS=4 \
  /home/doesburg/Projects/PredPreyGrass/.conda/bin/python -u -m predpreygrass.evolutionary.discrete_space.eco_evolutionary_kin_selection.ks04_runs \
  --runs-dir /home/doesburg/Projects/PredPreyGrass/predpreygrass/non_evolutionary/discrete_space/base_environment_discrete/runs \
  --out predpreygrass/evolutionary/discrete_space/eco_evolutionary_kin_selection/data/ks04 --workers 7
```
Expected: about 20-25 minutes per run, 80 runs with 7 at a time: about 4-5 hours.

## Second opinion (Codex, gpt-6.1-sol medium, before the run)

Seven findings, all addressed: T2 could pass with help aimed at non-kin (now also needs g_kin > g_other within the kin arm); T3 counted
all births (now surviving children); several focals withheld in one copy (now one copy per focal); a failed T3 could be misread when
focals are past fertility (reading fixed above, under-50 results described); extinct withhold copies were silently dropped (now
recorded, such runs excluded from T3); the random cue is not guaranteed uninformative (now a registered leak check); the halfway rule
ignored tests that could no longer reach 18 (now stops).
