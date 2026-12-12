# time_limited_births_screen: results

**Status (2026-12-12): not passed** (section 1.3): b/c 1.67 against 3 needed,
eligible givers 1.3% against 5%; the time limit raised b/c from 0.88 (P4 met).
Pre-registered 2026-12-11, revised after a Codex review and agreed by the user.

## 1. Theory screen: does a limit on how often a predator can give birth make giving surplus food pay? (pre-registered 2026-12-11)

**Goal** (PredPreyGrass/CLAUDE.md section 1): level 2, later level 1, in an
insurance ecology. Three screens of food sharing did not pass
(EvolvedCooperation `stag_hunt_sharing`, direct reciprocity rung 9b, indirect
reciprocity rung 18b). Their common reason: a birth follows when stored energy
crosses a threshold, so a unit of energy is worth about as much to the giver as
to the receiver, and a gift's benefit-to-cost ratio (b/c) is about 1. Rung 18b
added a cap on stored food and found either b/c about 1.2-1.33 or free help (no
dilemma). CLAUDE.md lists the untested variant: births limited by time, not by
the store, so that surplus energy is worth little, but not nothing, to its
holder.

**How:** a predator that must wait before its next birth can use extra energy
only as a buffer against starvation, up to the cap of 24. A hungry predator gains
survival, and with it its future births, from the same energy. If a gift is
then worth at least 3 times more to the receiver than to the giver, and still
costs the giver something, the world has a dilemma with a b/c in the range
where the mechanisms tested in the EvolvedCooperation ladders (which assumed
b/c = 3) beat defectors. P1 is a prerequisite for such a mechanism, not
evidence that it would work here. Only after a pass is a second screen, with
givers and non-givers arising by mutation and a mechanism-off control, worth
proposing.

**Chance** (rough, for the estimate record; revised when agreed): passes about 25%. A cap of 24
against catches of up to 8 energy means a fed predator often sits at the cap,
where a gift is nearly free (fails P2), and below the cap a long wait may make
the buffer valuable (fails P1); the model check can also fail (inconclusive,
perhaps 25% of that). If it passes, level 2 later about 15-20% (the next step, physical gifts in `eco_evolutionary_ir_sharing`, already held against defectors with local gifts when b/c = 3 was assumed).

**Where:** this module
(`predpreygrass/non_evolutionary/continuous_space/time_limited_births_screen`).
Step 0 plays the trained BE-01 checkpoint of
[base_environment_continuous](../base_environment_continuous/) unchanged. The
screen is a payoff model of one predator's energy; no copy of the environment,
no training.

### The model

One predator, in physics steps, following the base order (SPEC sections 5-6).
State: energy E (grid 0 to 24 in steps of 0.05; off-grid values are split
linearly between the two neighbouring grid points, which keeps expected
energy), the steps τ until it may give birth again (world B only), and the
steps left in the horizon. Each step:

1. With probability λ it catches prey and gains an amount drawn from G, the
   observed distribution of offered catch energy (0.5 × the prey's energy,
   before the cap); energy is capped at 24.
2. It pays the cost m (observed mean cost per living predator-step).
3. At or below 0 energy it starves (dies).
4. Birth: **world A (today's rule):** if E is at least 12, one offspring, E
   falls by 5. **World B:** the same, but only if τ = 0; then τ is set to T.
   In both worlds τ is counted and falls by 1 each step (in A it only marks
   time since the last birth and never blocks a birth). A newborn has E = 5 and
   τ = 0.

There is no other death: predators are not caught, and the episode end is a
horizon, not a death. The population cap (50) and the ID pool are not
modelled; step 0 reports how often they blocked a birth.

**Value.** V(E, τ) = expected own births within the next H = 4,000 physics
steps (half an episode), by backward induction over the H steps. T is fixed
before the model is solved: twice the median interval between successive
births of the same predator in step 0, in physics steps.

**Gift.** At the start of a step, a giver passes δ = 2 energy to a receiver.
Cost c = V(E_g, τ_g) - V(E_g - 2, τ_g); benefit b = V(min(E_r + 2, 24), τ_r) -
V(E_r, τ_r). Registered rule, identical in A and B: the giver has E at least 18
and τ above 0 (it gave birth within the last T steps); the receiver has E below
6. Weights: the expected number of steps a newborn spends in each state over
its first H steps (its occupation measure, computed forward from E = 5, τ = 0).
Givers and receivers are drawn independently from these weights restricted to
the eligible states. Effective ratio b/c = weighted mean b / weighted mean c.

### Step 0: calibration and model check (the interim check)

100 episodes of the BE-01 checkpoint, unchanged world, seeds 90000-90099. For
every predator and physics step: energy, offered and received catch energy,
cost paid, births, births blocked by the population cap or ID pool, starvation.
From these: λ, G, m, the birth intervals, and three reference values for
newborns whose episode lasted at least 4,000 steps after their birth (an
episode can end early when a species dies out; those newborns are excluded, and
the excluded share is reported): (i) the share that starve within 4,000 steps, (ii) births per newborn
within 4,000 steps, (iii) the quartiles of energy over their living steps.

**Model check (registered kill rule).** Model A, with the same horizon and a
newborn start, must match (i) and (ii) within a factor 1.5 and (iii) within 2
energy units at each quartile; and cap or pool must have blocked under 10% of
births in step 0. If model A fails, one pre-registered fallback is run, a
Monte Carlo version of the same model: each simulated predator's catch offers
and costs are a chain of 500-step blocks drawn at random from observed living
predator traces (a block bootstrap, which keeps clustering within 500 steps and
continues past the end of any one trace). Values are means over 10,000
simulations per state; gift and no-gift continuations of the same state share
the same blocks and random numbers (paired). The fallback model is used for the
check, the weights and the values alike. If it fails the check too, the screen
ends **inconclusive**; nothing is retuned.

**Numerical check.** The main model is solved on energy grids of 0.05 and
0.025. If b/c differs by more than 5% between them, or mean c by more than
0.0005 births, it is solved once more at 0.0125 and that result is used if it
agrees with 0.025 by the same limits; otherwise the screen ends inconclusive.
In the fallback, the Monte Carlo standard error of mean c must be below 0.0005
births.

### Pass criteria (all, in world B, with the model that passed the check)

- **P1, large enough:** b/c at least 3.
- **P2, costly:** b/c at most 20 (a gift costs the giver at least 5% of what
  it gives the receiver), and mean c at least 0.001 births per gift.
- **P3, gifts possible and worth something:** eligible givers at least 5% and
  eligible receivers at least 5% of living predator-steps in the occupation
  measure, and mean b at least 0.01 births per gift.
- **P4, due to the time limit:** b/c in B at least 1.5 times b/c in A, both
  computed with world B's eligible-state weights (same givers and receivers,
  only the value function differs).
- **P5, robust to calibration:** P1 and P2 also hold at the 2.5% and 97.5%
  points of a bootstrap of step 0 over episodes (200 resamples).
- **Reproduction check (reported, not a pass bar for sustainability):** births
  per newborn within H in world B, to see how much the limit costs.

**Reported beside the verdict, not part of it:** whether b/c in B is at least
1.5. Kin selection at the local relatedness measured in the indirect-reciprocity
port (`eco_evolutionary_ir_sharing`, r about 0.88 between neighbours, where helping
held against defectors only with local gifts and an assumed b/c of 3) may need
less than 3 (Hamilton's rule alone: above about 1.14, raised in practice by
competition among neighbours); a result between 1.5 and 3 is reported as such,
not as a plain failure, though the verdict stays not passed. Also b/c for unconditional gifts
(any giver above 2, any receiver), b/c in A with A's own weights, and P1-P4 at
λ × 0.5 and × 2, T × 0.5 and × 2, H = 2,000 and 8,000.

**Outcomes.** Inconclusive (model check failed: says nothing about the
question); not passed (says that this registered time-limited design does not
make surplus gifts pay, not that insurance cannot pay in any world); passed
(a second screen may be proposed, needing the user's agreement).

**Budget and hard stop:** one CPU day, one registered model plus the one
fallback, no sweep beyond the reported grid. After a not-passed or inconclusive
result, no new variant of this screen without the user.

**Limits known in advance.** One predator alone: no density dependence, and in
the main model catches do not depend on hunger (the fallback keeps the observed
sequences). The catch process comes from a policy trained in world A. Gifts are
assumed to reach a hungry predator; whether a giver can find one is not
modelled. The minimum interval between births is a rule set by hand; it stands
for the long birth intervals of humans, not an emerging cost of pregnancy or
care.

### 1.1 Built (2026-12-11), nothing measured yet

[step0.py](step0.py) records every predator's physics steps while BE-01 plays
unchanged (a wrapper on the energy and birth steps; tested to leave the episode
unchanged and to reproduce each next energy from the recorded catch, cap, cost
and birth). [model.py](model.py) is the chain of the registration on an energy
grid; values (backward) and the newborn's occupation measure (forward) use the
same step, and agree on expected births exactly; a separate loop version of the
chain on a coarse grid gives the same values. [screen.py](screen.py) computes
the calibration, the model check and the verdict. 18 tests pass.

Choices the registration left open, fixed here before any data: the main
result uses the 0.025 grid when 0.05 and 0.025 agree (the finer of the two), and
the 0.0125 grid if that was needed; the bootstrap (P5) uses the same grid. The
model check uses the 0.05 grid. The Monte Carlo fallback is not built; it is
built, as registered, only if model A fails the check.

Codex reviewed the code before any run and found three defects, all fixed:
donor costs were NaN in the gift summary (a pass or fail would have been
meaningless), catch gains were rounded to the grid instead of split between
neighbouring grid points as registered, and the bootstrap ignored the grid
chosen by the numerical check. A targeted re-review found them fixed.

### 1.2 Step 0 and model check (2026-12-11): passed

Step 0 ran at commit d7fbcd87 (`step0.py --workers 16`, seeds 90000-90099,
40 seconds): 78 episodes reached the time limit, 22 ended with the prey extinct.
Raw traces: `data/step0/` (not in git, 72 MB); calibration:
[analysis/results/calibration.json](analysis/results/calibration.json); check:
[analysis/results/check.json](analysis/results/check.json).

**Calibration.** 8.34 million living predator-steps; a catch in 0.48% of them
(λ = 0.00481), 2.34 energy offered per catch step on average; cost m = 0.0108
per step; 3,247 births, none blocked by the population cap or the ID pool;
median interval between births of the same predator 560 steps (1,837
intervals), so **T = 1,120**.

**Model check (the registered kill rule): passed.** Newborns followed for 4,000
steps: 1,573; excluded because their episode ended earlier: 1,674 (52%).

| Reference | Model A | Observed | Bar | Met |
|---|---|---|---|---|
| Share starved within 4,000 steps | 0.741 | 0.742 | within a factor 1.5 | yes |
| Births per newborn within 4,000 steps | 0.89 | 0.78 | within a factor 1.5 | yes |
| Energy quartiles over living steps | 3.65 / 5.55 / 7.60 | 3.41 / 5.25 / 7.33 | within 2 each | yes |
| Births blocked by cap or pool | | 0% | under 10% | yes |

The fallback model is therefore not built. The excluded half of the newborns
(born later than step 4,000 of their episode, or in episodes where the prey died
out) is a limit of the reference, as registered.

### 1.3 Verdict (2026-12-11/12): **not passed**

Run at commit 0eb073af (code unchanged since d7fbcd87), `.conda/bin/python -m
predpreygrass.non_evolutionary.continuous_space.time_limited_births_screen.screen verdict`,
finished 2026-12-12 02:42. Result:
[analysis/results/verdict.json](analysis/results/verdict.json) (log: `analysis/results/verdict.log`).
Written up on 2026-12-12 by another session (the run's own session had left it uncommitted; no job or edit
was pending).

**Numerical check: passed.** b/c in B on the 0.05 and 0.025 grids: 1.682 and 1.673 (within 5%), mean c
within 0.0005 (difference 0.00049); the 0.025
grid is the main result, as fixed in 1.1.

| Criterion (world B, 0.025 grid) | Value | Bar | Met |
|---|---|---|---|
| P1, large enough | b/c = 1.67 (mean b 0.287, mean c 0.171 births per gift) | ≥ 3 | **no** |
| P2, costly | b/c 1.67 ≤ 20; mean c 0.171 | ≤ 20 and c ≥ 0.001 | yes |
| P3, gifts possible | eligible givers 1.3% of living predator-steps; receivers 50%; mean b 0.287 | each ≥ 5%, b ≥ 0.01 | **no** (givers) |
| P4, due to the time limit | B 1.67 against A 0.88 with B's weights (1.91 times) | ≥ 1.5 times | yes |
| P5, robust to calibration | bootstrap b/c 1.62 to 1.77 (2.5% to 97.5%); mean c at the 2.5% point 0.160 | P1 and P2 at both ends | **no** (P1) |

**Reported beside the verdict (not part of it):**

- **b/c in B at least 1.5 (kin route): yes** (1.67). As registered, this is reported as a result between 1.5
  and 3, not a plain failure; the verdict stays not passed, and P3 (givers 1.3%) applies to kin gifts too.
- Unconditional gifts in B (any giver above 2, any receiver): b/c 1.02.
- World A with its own weights: almost no state meets the giver rule (share about 0), so b/c is undefined on
  the 0.025 grid (mean c NaN) and 1.06 on the 0.05 grid.
- Reproduction check: births per newborn within H in world B 0.71 (model A in the check: 0.89); share
  starved within H 0.69.
- Sensitivity grid (P1-P4 each):

| Setting | b/c in B | mean c | Givers | P1 | P2 | P3 | P4 |
|---|---|---|---|---|---|---|---|
| λ × 0.5 | 0.17 | 0.148 | 0.004% | no | yes | no | yes |
| λ × 2 | 155 | 0.002 | 43% | yes | **no** | yes | yes |
| T × 0.5 | 1.09 | 0.305 | 0.3% | no | yes | no | no |
| T × 2 | 3.43 | 0.063 | 3.0% | yes | yes | no | yes |
| H = 2,000 | 2.08 | 0.087 | 0.5% | no | yes | no | yes |
| H = 8,000 | 1.67 | 0.242 | 2.0% | no | yes | no | yes |

  No setting met P1-P3 together. The pattern is the one foreseen in the chance estimate: where food is
  plentiful (λ × 2), givers are common but a gift costs less than the registered minimum (b/c above 20; mean c 0.002 births); where it is scarce, a predator
  rarely holds surplus. A longer wait (T × 2) reached b/c 3.4 with a real cost, but givers were still too rare
  (3%). These are single cells of a reported grid, not tests.

**Reading.** In this one-predator payoff model calibrated on BE-01, limiting births by time raised the value
of a gift relative to its cost (about 0.9 to about 1.7 with the same givers and receivers), which is
consistent with the reason the three earlier sharing screens gave. It did not raise it to the registered 3,
and predators held surplus energy above 18 in only about 1% of their living steps. As registered, this says
that this time-limited design does not make surplus gifts pay; it does not say that insurance cannot pay in
any world.

### Prediction vs outcome

| Prediction (section 1) | Outcome |
| --- | --- |
| Screen passes ~25% | Not passed (P1, P3, P5 missed) |
| Model check fails ~25% of that (inconclusive) | Model check passed |

### Decision

Not passed; the hard stop applies: no new variant of this screen without the user. Nothing is trained, and no
second screen (givers and non-givers by mutation) is proposed from this result. The T × 2 cell (b/c 3.4,
givers 3%) is the closest to a pass and is recorded here only as a reported cell.
