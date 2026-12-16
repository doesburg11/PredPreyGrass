# Pre-registration: what is energy worth to a helpless infant of a neighbour? (2026-12-16)

**Why this screen:** in PPG every energy gift between predators was worth about 1 to 3 times its cost, because a newborn hunts for itself and
births come at an energy threshold, so energy is worth about the same to everyone. The newborn-value screen in the original world
([../kin_selection_small_world/RESULTS.md](../kin_selection_small_world/RESULTS.md)) stopped at halfway with an estimated b/c of 2.9 (bar about 9).
In foragers, food is worth far more to a dependent child than to an adult: children cannot feed themselves for years and about 40-60% reach age
15. The user chose (2026-12-16) to model this: **infants that cannot feed themselves for a while** (a change of life history, a departure from
the original PPG rules, approved by the user), and first a screen of what a neighbour's gift is worth, before any help gene.

- **Goal:** level 2 (once help is common, rare non-helpers are selected out), then level 1 (rare helpers spread while non-helpers keep arising),
  through M1 (Hamilton's rule measured for a costly help by place, here: allocare, feeding a neighbour's infant).
- **How:** if helplessness makes a neighbour's gift worth about 9 times its cost to a fertile adult, help by place can pay among relatives
  (r about 0.30), and M1 is built around an allocare gene. If not, energy help by place is not shown to pay even with helpless young.
- **Where:** new module `PredPreyGrass/predpreygrass/evolutionary/discrete_space/kin_selection_helpless_young`, cloned from
  `PredPreyGrass/predpreygrass/evolutionary/discrete_space/kin_selection_small_world` (M0 passed there); branch `research/kin-selection-ks00-02`.

## The world (`helpless_world.py`)

The keyed discrete world of `eco_evolutionary_kin_selection` (fast_world, imported unchanged), predators inheriting their network (sigma 0.03,
from the trained one), prey frozen, newborns next to their mother, no ageing. **One change of life history:** for DEPEND steps after birth a
predator is an infant:

- it cannot catch prey (the only change inside the step function, copied from fast_world and marked CHANGED);
- it does not move by itself; after each step it is carried: put on a free cell next to its mother if it is not next to her;
- its mother feeds it: before each step, if she is alive and has more than RESERVE (3) + 0.15 energy, she gives it its loss for the step (0.15),
  so it keeps its energy; otherwise it lives on its own energy (5 at birth) and starves when that runs out. An orphan always does.

With DEPEND = 0 the world is identical to the original (tested). Founders count as adults.

**Settings chosen by pilot, before registration** (seed 41, policies 43 and 45, not used again; DEPEND and scale were chosen to give an infant
death share before weaning within the forager range of about 25-50% with predators persisting):

| DEPEND, scale | Infants starved before weaning | Predators (at 1,000-step marks) | Persisted |
|---|---|---|---|
| 30, 2 | 0% (5 energy lasts 33 steps) | 55-76 | yes (6,000 steps) |
| 45, 2 | 6% | 45-66 | yes |
| 50, 2 | 17-18% | 26-55 | yes |
| 60, 2 | 34% | 12-47 | yes, low |
| 90, 2 | about 65% | under 10 | no (died out by 1,500-1,700 steps) |
| 60, 3 | 34-36% | 46-92 (policy 43), down to 11 (policy 45) | yes, one low |
| 55, 3 (9,000 steps) | 27% | 54-109 | yes |
| **60, 4** (9,000 steps) | **34-35%** | **98-166** | **yes** |

**Chosen: DEPEND = 60, scale 4 (100 x 100 cells, about 100-170 predators).** About a third of infants starve before weaning (forager-like),
predators persist with room to spare, about 1 step per millisecond per world (840 s for 9,000 steps). The 6,000-step pilots ran before the
fix of a bug in the first version of the change (dependent infants fell through to the prey's grazing rule; found because every world died
out); all numbers in this table are from the fixed code.

## Design (as the newborn-value screen, with infants)

After 1,500 steps, 10 forks per world, one after another. At each fork three copies run on for 750 steps: the original; a **gift copy**, in
which k eligible infants get 2.5 extra energy; a **cost copy**, in which k eligible adults lose 2.5 energy. Eligible infant: dependent, with an
eligible adult **other than its mother** within 3 cells. Eligible adult: not dependent, at least max(50, DEPEND) steps old, more than 2.5 energy,
with a dependent infant **not its own child** within 3 cells (a possible allocarer by place). k = min(4, max(1, eligible infants // 2)), at most
the eligible adults, equal in both copies, so gifts stay rare (at most 4 among about 100-170 predators; without the cap a smoke test gave up to
18). If no pair is eligible, the world steps on until one is.

Outcome: descendants born after the fork, for each predator alive at the fork. b per treated infant = gift copy minus original; c per treated
adult = original minus cost copy. Effects of moving energy, counted after competition with the others (not split by relatedness), not
regressions on a gene; a few sparse gifts per fork, not one matched transfer.

Expected run time about 2.5 hours (two halves of 20 worlds, about 1 hour 15 minutes each). Seeds: policies 43-47 x 8 seeds (seed 30000 + 100 x policy index + i), 40 worlds, two halves of 20.

## Checks (as PREREG_NV.md; pooled over all finished forks at 750 steps; intervals from 10,000 resamples of worlds; a resample with c ≤ 0 counts as failing N3)

| Check | Bar |
|---|---|
| N1 the cost is real | c > 0, interval wholly above 0 |
| N2 b/c reaches the corrected bar | b/c ≥ 8.8 (b (r - r_c) > c (1 - r_c), r 0.30 from M0, r_c 0.21 assumed from KS-03) |
| N3 b/c clearly above the bare bar | lower end of the b/c interval ≥ 3.3 |

Valid only with at least 36 of 40 worlds finished, at least 200 treated infants and 200 treated adults, and no fork lost because only a treated
copy died. **Passed** = N1, N2, N3.

**Halfway kill rule (after 20 worlds):** stop if more than 4 worlds can no longer finish, if c's interval lies wholly below 0, or if b/c (with c
above 0) is below 3.3.

Described: b, c, b/c at 200 steps; others' change per gift and per loss; for adult-infant pairs in view, share where the infant descends from the
adult and where both descend from one ancestor 500 steps back (r is not re-measured in this world); share of treated infants with a living
mother; infants that died before weaning (share, original copies); energies; k; predators.

## Reading fixed in advance

- Passed: M1 is designed around allocare (an inherited amount and threshold of feeding neighbours' infants, non-helpers arising by mutation,
  random-birth-place control); M1 needs the user's go.
- N1 not met: a cost is not shown; not a basis for M1.
- N2 or N3 not met with the upper end of the b/c interval below 8.8: even with helpless infants, a neighbour's gift is shown to be worth less
  than the corrected bar; the kin line stops at its agreed budget unless the user decides otherwise.
- N2 or N3 not met with the interval reaching 8.8: inconclusive (too noisy); not evidence against; a larger repeat needs the user's go.

## Limits

- r and r_c are not re-measured in this world (scale 4 instead of M0's 2, and infants stay next to their mother), so relatedness by place may
  differ from M0's 0.30.
- Adults near an infant are often its relatives (in the newborn screen 47% of nearby newborns were the adult's own descendants; here own
  children are excluded as receivers).
- Mothers feed by a fixed rule; a gift helps mainly infants of poor or dead mothers.
- Keyed copies diverge chaotically once a change reaches an animal; pooled means are noisy.
- A change of life history: infants are carried and cannot hunt; this is a departure from the original PPG ecology.

## Codex review (2026-12-16, before any run)

The copied step function differs only in the marked line; checks and kill rule match. Fixed: infants were carried one step too few (the last
dependent step; the pilots ran with this, a minor difference); the kin description counted mother-child pairs (now excluded, as in eligibility);
infant deaths of worlds that die out were not reported (now reported for every world). Noted as limits already: separate gift and cost
interventions and the assumed r and r_c do not establish Hamilton's rule for one actual transfer.

## Predictions

| Check | Chance met |
|---|---|
| N1 | ~55% |
| N2 | ~30% (a rescued infant is worth a whole offspring; but most infants have a mother who feeds them) |
| N3 | ~35% |
| Passed | ~20% |

The earlier "~35%" (proposal, 2026-12-16) is lowered after the newborn screen: with newborns that hunt, b/c was 2.9, and only infants of poor
or dead mothers gain much from a gift.

## Run

```
systemd-run --user --unit hi -p WorkingDirectory=/home/doesburg/Projects/PredPreyGrass-kin-ks00-02 \
  -E PYTHONPATH=/home/doesburg/Projects/PredPreyGrass-kin-ks00-02 -E OMP_NUM_THREADS=1 \
  /home/doesburg/Projects/PredPreyGrass/.conda/bin/python -u -m predpreygrass.evolutionary.discrete_space.kin_selection_helpless_young.hi_runs \
  --runs-dir /home/doesburg/Projects/PredPreyGrass/predpreygrass/non_evolutionary/discrete_space/base_environment_discrete/runs \
  --out predpreygrass/evolutionary/discrete_space/kin_selection_helpless_young/data/hi --workers 20
```
