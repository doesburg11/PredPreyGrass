# Could PredPreyGrass keep like with like? A paper check of entry check 11 (2026-12-26)

**Status: paper only, no runs, no code.** Asked for by the user on 2026-12-26, after entry check 11 was added to
PredPreyGrass `CLAUDE.md` section 3 ("like sits next to like while helping is rare": relatedness of neighbours on the
helping trait about 0.3 or more in the IR grid, with a protection that works). **Short answer: not in the measured
continuous base world through the parent-offspring clustering it has now.** In that trained world, relatives stay near each other for about 100 physics steps after a birth,
out of a generation of about 2,500-3,100; under a simple model, reaching 0.3 within a radius of 200 would take
relatives staying together about 11-12 times longer. Placing newborns closer would change almost nothing. Of the
levers considered, only a change in how predators move or live together (home ranges, camps that offspring stay in, or copying of neighbours) could close the gap, and each is a new
line (the user's approval needed; the stop of 2026-12-14 holds) with its own problems, listed below.

## 1. What is known

From `predpreygrass/non_evolutionary/continuous_space/base_environment_continuous` RESULTS.md section 6 (replays of the
trained policies of BE-01 to BE-05, 20 episodes each) and its output files in `analysis/results/neighbour_relatedness/`:

- World 800 × 800 (torus), about 11 predators, newborns placed 32 from the parent, top speed 5 per physics step,
  episodes of 8,000 physics steps that start again from 6 unrelated predators.
- Births: 28-35 predator births per episode, so about 0.0003-0.0004 births per predator per physics step (with 11
  predators; 0.0004 is used below, the upper end). A generation is therefore about 2,500-3,100 physics steps, and an
  episode holds about 3 generations.
- Relatedness of neighbours by lineage (tags every 2,000 steps), relative to the population:

  | Radius R | 50 | 100 | 200 |
  |---|---|---|---|
  | r | 0.14-0.16 | 0.08-0.09 | 0.03-0.04 |
  | Neighbours of a predator that has any | 1.1 | 1.4 | 2.5 |

- The grid of entry check 11: about 2.6 occupied neighbours, relatedness 0.46 with newborns beside the parent;
  helping from none became established in half as many runs as there, or fewer, below about 0.3 (research note
  `why_arising_fails`, section 3g).

## 2. A simple model that fits these numbers

Count, for one predator, the related and unrelated predators within R.
- **Unrelated:** at random positions, about ρπR², with ρ = 11 / 640,000 per unit area: 0.13 within 50, 0.54 within
  100, 2.2 within 200.
- **Related:** mostly the parent-offspring pairs of recent births. Each birth gives two predators one relative each
  for as long as the pair stays within R, a time T_R. So the related count is about K = 2 β T_R, with β ≈ 0.0004 per
  step.
- r ≈ K / (K + unrelated count) when relatives are few. This is the local share of related neighbours; the measured r
  also subtracts the lineage's share of the whole population (about 0.1-0.2 here) and counts more distant kin, so the
  approximation is rough.

Solving for T_R from r = 0.146, 0.083 and 0.037 (values within the runs' ranges) gives about 29 steps within 50, 61
within 100 and 104 within 200 (with 0.035 at R = 200, about 98). T_R grows about in proportion to R: under the model,
parent and newborn draw apart at about 1.7-2 units per step, roughly a third of top speed. The model is fitted to these
three numbers, not tested against others, so it shows only that the measured relatedness is consistent with
fast-separating parent-offspring pairs and no lasting clustering; it does not establish that as the cause.

## 3. What would 0.3 take?

Keep the neighbourhood of the grid (about 2.5 neighbours, so R = 200 at this density). For r = 0.3 the related count
must be K ≈ 0.3 × 2.2 / 0.7 ≈ 0.93, so T_200 ≈ 0.93 / 0.0008 ≈ 1,160 steps, against about 104 now: relatives would have
to stay within 200 of each other for about half a generation, about 11-12 times longer (under this model).

Levers, one at a time (paper estimates under the same model):
- **Newborns placed beside the parent instead of 32 away:** saves about 32 / 1.8 ≈ 17 steps of separation, so T_200 ≈
  121 and r ≈ 0.04. Almost no change.
- **More predators in the same world** (wanted anyway, so that drift does not swamp selection in 11 predators): more
  unrelated neighbours at the same radius, so r falls; to keep 2.5 neighbours the help radius would shrink, and so
  would T_R. No gain on its own.
- **Slower separation of relatives** (slower movement, or policies that stay put): r = 0.3 needs a separation speed
  of about 0.17 units per step instead of 1.8, over half a generation. With chasing prey and searching for grass this
  seems unlikely without a rule that keeps predators near a place.
- **Home ranges or a camp that offspring stay in** (philopatry): relatedness then comes from the make-up of the camp,
  not from pairs drifting apart. In a simple island model at equilibrium (many camps of n predators, asexual, a
  fraction m of each camp replaced by newcomers from other camps per generation), relatedness within a camp relative
  to the population is roughly 1 / (1 + 2nm); 0.3 needs nm ≈ 1.2, for example camps of 10 with a share m ≈ 0.12 of
  newcomers (about one newcomer per generation). An approximation, not exact for a few finite camps. With about 11 predators in all, that is one camp: the world would need many
  more predators.
- **Copying of neighbours** (culture instead of kin): if predators copy the helping trait of those near them, like can
  sit next to like without relatives. Not tried in PredPreyGrass; in the IR grid, imitation (rung 17b) did not meet its
  test.
- **Longer episodes:** an episode holds about 3 generations and starts from unrelated predators. Clustering by descent
  builds up over generations, so any of the levers above also needs runs that do not restart, or start from clustered
  lineages.

## 4. Problems with each route

- **Entry check 8** asks that the control lose cooperation also when newborns start next to their parent. Any design
  that keeps relatives together must show that its protection, not the clustering alone, keeps helping; in the grid
  this held (with standing shuffled, no run had a first rise).
- **Human foragers:** as far as I recall from Hill et al. (2011, Science) and Dyble et al. (2015, Science), not checked
  here, most members of a hunter-gatherer camp are not close kin and relatedness within camps is low. A PredPreyGrass
  design that reached 0.3 by kin camps would then fit humans poorly. If like next to like matters for humans, copying
  of neighbours (cultural clustering) may be the closer analogue; that would need a design of its own.
- **One model:** the bar of 0.3 comes from one grid world with help worth 3 times its cost by assumption; it is not a
  general threshold, and whether PredPreyGrass would need it at all is not shown.

## 5. What this does not show

No PredPreyGrass world was run for this note. The discrete base world (`predpreygrass/non_evolutionary/discrete_space/
base_environment_discrete`, a 25 × 25 grid, 1,000 steps) was measured afterwards (2026-12-27, its RESULTS.md section 1,
six trained runs): 0.24-0.28 among the 8 Moore neighbours (about 1.2) and 0.16-0.19 within 4 cells (about 2.6
neighbours), against 0.03-0.04 at a similar count in the continuous world. Newborns start next to the parent,
predators move at most one cell per step and generations last about 125 steps there, which is consistent with the
levers of section 3; the discrete world is close to, but below, the bar of about 0.3, without any change.
The model in section 2 is fitted to three measured values of one world and uses rough numbers (11 predators, births
counted per episode).

## 6. Chances (estimate tracking)

- **Proposal (2026-12-26):** a clear paper answer ~70%; level 3 from it ~3% (level 3: cooperation rises from a rare
  start, clearly above a control).
- **Outcome:** a clear answer for the continuous base world: not reachable by the simple parameter changes considered
  here; under the model, only a structural change in how long relatives stay together, or in how predators live
  together, could reach the bar. Not shown for other worlds, nor that PredPreyGrass needs the bar at all. Level 3 from it ~3%, unchanged; PredPreyGrass level 1 (cooperation
  starting rare arises and lasts while defectors keep arising) ~0.7%, unchanged.

## Review

- **Codex, wording and arithmetic review** (gpt-reserve, medium, 2026-12-26; `codex_review.txt`). Arithmetic confirmed
  in form. Taken: the island-model m is now defined as the fraction replaced per generation (as a count the example
  would give 0.05, not 0.3); the birth rate is a range with 0.0004 as its upper end, and the generation 2,500-3,100
  steps; the r values used are named and the ratio given as 11-12; the model's fit is "consistent with", not a cause;
  the short answer and outcome are narrowed to the measured continuous world and the levers considered.
