# Eco-Evolutionary Trials

## Goal

Demonstrate a **sustainable Darwin/Baldwin evolutionary loop** in a predator-prey
coevolution simulation: genetic evolution (Darwinian) and within-lifetime RL learning
(Baldwinian) feeding back into each other, not just coexisting side by side.

The modules use two distinct architectures. The shared-policy PPO family evolves
inherited body or other traits; policy weights are shared per species, not inherited.
The ERL family instead gives each agent private genome-initialized networks and
within-lifetime learning; offspring inherit the genome, not the learned changes.
Both combine reproduction, mutation and inheritance with learning, but a functioning
implementation alone does not establish that learning steers genetic evolution.
That requires the controlled comparisons reported below.

**Success requires all three of these together, not just one:**

1. **Sustainability** — populations coexist without frequent mid-episode
   collapse/extinction; most episodes reach full length rather than crashing early.
2. **Coexistence** — stable predator-prey coexistence (neither species chronically
   crashing or eliminating the other).
3. **Darwin/Baldwin loop** — the evolving genome trait shows genuine,
   *selection-driven* drift, not just neutral genetic drift. A directional-looking
   trend on its own is not sufficient evidence — it must be checked against a
   neutral-drift control (mutation active, reproduction decoupled from genome) before
   being trusted as real selection. Ideally also shows the reverse leg (genome drift
   measurably changing the RL fitness landscape, not just RL learning driving genome
   drift).

Population-regulation mechanisms must be biologically realistic / emergent (individual
energy/starvation dynamics, Lotka-Volterra-style), not an artificial top-down
population-census rule — no individual agent can sense a population-wide ratio, so
reproduction caps keyed on one are rejected even when they produce better raw
sustainability numbers.

## Layout

Modules are grouped by the kind of world they run in, as in
[`non_evolutionary/`](../non_evolutionary/README.md):

```text
evolutionary/
├── discrete_space/
│   ├── direct_reciprocity_two_foods/
│   ├── erl_evolving_skill_copying/
│   ├── erl_skill_copying/
│   ├── seasonal_exchange/
│   ├── social_learning_foraging/
│   ├── specialist_exchange/
│   ├── eco_evolutionary_erl_baldwin/
│   ├── eco_evolutionary_erl_coevolution/
│   ├── eco_evolutionary_metabolic_rate_positive_control/
│   ├── stag_hunt_bystander_share/
│   ├── stag_hunt_forward_view_nature_nurture/
│   └── stag_hunt_inherited_defectors/
├── continuous_space/
│   ├── eco_evolutionary_continuous_traits/
│   ├── eco_evolutionary_continuous_fov/
│   └── eco_evolutionary_deer_stag_hunt/
├── legacy_paths.py
├── model_selection.py
├── README.md
└── RESULTS.md
```

Imports and module commands use the full path, e.g.
`predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_baldwin`. The
modules moved here on 2026-10-24; pickles saved before that (ERL checkpoints)
record the old module paths and load through `legacy_paths.load`, which the
checkpoint loaders use.

## Modules

* **[eco_evolutionary](https://github.com/doesburg11/PredPreyGrass-archive/tree/main/eco_evolutionary)**
  *(archived)* — baseline of the family; a `speed` trait that sets a movement-distance
  threshold (1 vs. 2 tiles per move). A real but messy, unconfirmed signal (tentative
  Red Queen-style alternation between predator/prey speed selection, not replicated).
  Its own writeup's recommended follow-up, `eco_evolutionary_cadence`, was rejected
  outright — the entire documented lineage from this module is now archived, and nothing
  still active in the main repo depends on it or clones it directly.
* **Moved to [PredPreyGrass-archive](https://github.com/doesburg11/PredPreyGrass-archive)** —
  `eco_evolutionary_cadence` (Trial 1, rejected — the movement-cadence mechanic itself
  structurally prevents a sustainable predator population), `eco_evolutionary_cooperation`
  (Trial 5, likely null, paused after Pilot 1), `eco_evolutionary_metabolic_code` (Trial 7,
  complete, null and reversed on the headline metric), `eco_evolutionary_metabolic_rate`
  (Trial 3, null after proper 3-seed replication — this is also where the project's
  drift-vs-control replication methodology was built), and
  `eco_evolutionary_investment` (Trial 6, `offspring_investment_fraction` — looked like the
  one real exception after R9's n=3 prey separation hit the statistical ceiling, p=0.050, but
  R10's extension to n=6 reversed it, p=0.120 — a small-sample artifact, not a real effect;
  confirmed null, closing the family with no surviving exception). All five reached a real,
  concluded null result with nothing to build on and were archived to keep this repo
  uncluttered. Full code, tests and commit history preserved there; see that repo's README
  for what each found.
* **Moved to [PredPreyGrass-archive](https://github.com/doesburg11/PredPreyGrass-archive)** —
  `eco_evolutionary_cultural_plasticity` (Trial 8, gene-culture coevolution/dual
  inheritance), `eco_evolutionary_cultural_plasticity_seasonal` (Trial 9, the same
  mechanism with a flipping target dialect), and
  `eco_evolutionary_nuptial_gift` (obligate male provisioning) all reached a real,
  concluded null result and were archived out of this repo to keep it uncluttered.
  Full code, tests and commit history preserved there; see that repo's README for
  what each found. `RESULTS.md` here still has the cross-module trial narrative.

* **[eco_evolutionary_erl_flagship](https://github.com/doesburg11/PredPreyGrass-archive/tree/main/eco_evolutionary_erl_flagship)** — *archived
  2026-10-03; positive on reward design, null on evolution discovering it.*
  A hand-designed cautious reward (`avoider`) beats a reckless one in direct
  competition (9/10) and the sparse fitness reward (27/30, p=0.000008), but
  evolutionary reward weights are indistinguishable from neutral drift.
  Follow-ups exhausted the tested routes to autonomous discovery: a stronger
  pooled learner reached the extreme region in only 3/30 populations, and
  population scaling did not improve that (0/10). The pooled learner also adds
  a cultural learning channel, so it is not a clean Darwinian remedy.
  With no dependable improvement from these follow-ups, the investigation is
  closed and its code, tests, and detailed [README](https://github.com/doesburg11/PredPreyGrass-archive/tree/main/eco_evolutionary_erl_flagship/README.md)
  moved to the archive. The positive reward-design finding is retained; this
  does not rule out a materially different evolutionary design.
* **[eco_evolutionary_erl_baldwin](discrete_space/eco_evolutionary_erl_baldwin)** — *closed comparative
  learner investigation; original learner retained.* Implements private
  genome-initialized lifetime learning in World AL. Five replacement learners
  (Hebbian plasticity, SARSA, actor-critic, Double DQN, and clipped PPO) were
  implemented and subjected to candidate-appropriate staged gates, ranging from
  controlled lifetime assays to held-out learning-off comparisons and independent
  replication. None produced a reproducible learning-specific advantage; the existing
  REINFORCE-style update remains the only validated option. See the consolidated
  [comparison and conclusion](discrete_space/eco_evolutionary_erl_baldwin/README.md#comparative-lifetime-learning-investigation-closed-2026-10-03).
  Failed implementations and raw evidence are preserved in the separate
  [`PredPreyGrass-archive`](https://github.com/doesburg11/PredPreyGrass-archive)
  repository.
* **[eco_evolutionary_erl_coevolution](discrete_space/eco_evolutionary_erl_coevolution)** (Trial 14) —
  *closed, POSITIVE result; stays in this repo, not an archive candidate.* Forks
  `eco_evolutionary_erl_baldwin` step by step toward predator–prey coevolution
  (prey-regulated carnivores, evolving carnivore genomes, ERL carnivores). **Key message:
  it replicates "nature + nurture beats nature alone" robustly** (ERL vs. evolution alone
  with prey-regulated carnivores: 1/20 vs. 10/20 prey extinct, p=0.003). Against learning
  alone the advantage is conditional: prey survival in a harsh world, ecosystem stability
  in an easier one (carnivores die out with L prey, never with ERL prey: 16/229 vs.
  0/230). Also documents a predator-side fitness plateau (persistent search) and a
  heritability → spatial-refuge mechanism. See its
  [RESULTS.md](discrete_space/eco_evolutionary_erl_coevolution/RESULTS.md).
* **[eco_evolutionary_continuous_traits](continuous_space/eco_evolutionary_continuous_traits)** (Trial 15) —
  *positive learning-to-body result, reproduced within one trajectory; stays in this repo.* Heritable top speed,
  view distance and field of view with shared PPO in the continuous world. **Key message:
  learning changes how bodies evolve**: the predator-learning contrast on predator
  speed is +0.18 at iteration 1,500 (95% CI +0.14 to +0.22) and +0.19 at iteration
  2,500 (95% CI +0.09 to +0.28), exact p = 0.005 each, three seeds per arm.
  Both branch points come from CT-05, one training trajectory, not independent
  training replications. Learning is shared per species; no body arms race is shown.
  Mechanism is partly tested; the fall when only predators were frozen remains
  unexplained. See its [RESULTS.md](continuous_space/eco_evolutionary_continuous_traits/RESULTS.md).

* **[eco_evolutionary_continuous_fov](continuous_space/eco_evolutionary_continuous_fov)** —
  species' visual fields diverge, but body coevolution is not demonstrated. Freezing
  late-adapted prey preserves coexistence in 200/200 checks at both branches; the
  mirror follow-up was stopped. See [RESULTS.md §§5–7](continuous_space/eco_evolutionary_continuous_fov/RESULTS.md).
* **[eco_evolutionary_deer_stag_hunt](continuous_space/eco_evolutionary_deer_stag_hunt)** —
  ongoing, with no final comparative verdict recorded. Two pilot designs failed; a
  third, with deer learning alongside hunters, passed. The latest record documents
  interrupted/restarted main runs (2026-11-12). Innate-bias versus learned-strategy
  interpretations remain exploratory. See [RESULTS.md](continuous_space/eco_evolutionary_deer_stag_hunt/RESULTS.md).
* **[restrained_grazing_screen](continuous_space/restrained_grazing_screen)** — closed 2026-12-13, not passed (level 1 and 2 tests invalid; no dilemma: over-grazing costs the over-grazer).
  A CPU-only screen with rule-based gatherers (no learning) on deer_stag_hunt's grazed grass: is a heritable
  grazing restraint maintained against over-grazers, and is there a real dilemma? See
  [PREREG.md](continuous_space/restrained_grazing_screen/PREREG.md).
* **[restrained_grazing_map](continuous_space/restrained_grazing_map)** — closed 2026-12-13: one of 32 layouts qualified; its confirmation is invalid because neutral trials did not resolve, and level 2 is not shown: four of five over-grazers were not kept down; hard stop.
  The same world over 32 grass layouts with a freely evolving stop level: is costly restraint kept in any of them? See
  [RESULTS.md](continuous_space/restrained_grazing_map/RESULTS.md).
* **[stag_hunt_bystander_share](discrete_space/stag_hunt_bystander_share)** — 2026-12-14, closed: with a larger share for
  non-helpers in the hunt of the README GIF, refusing pays from 30% and cheaters that step back when not needed spread from 50%;
  no protection was tested. See [RESULTS.md](discrete_space/stag_hunt_bystander_share/RESULTS.md).
* **[seasonal_exchange](discrete_space/seasonal_exchange)** — registered 2026-12-14, cancelled, then run at the user's request 2026-12-15; NOT PASSED (giving not shown to cost anything), hard stop: specialist_exchange with seasons and a store of fruit for hard times; is a gift worth enough to repay its cost?
* **[erl_evolving_skill_copying](discrete_space/erl_evolving_skill_copying)** — 2027-01-02, passed, line closed: a gene that makes young predators copy what their parent has learned spread from 10% to 39% on average in about 20 generations at the world's own learning speed, and to 82% with ten times faster learning; a gene that does nothing stayed at 10-11%. Copying was from the parent only and free; predators were born nearly unskilled. No cooperation.
* **[erl_skill_copying](discrete_space/erl_skill_copying)** — 2027-01-02, first check passed: skill at getting food built up when newborn predators, born without skill, copied what a surviving elder had learned: after ten generations 1.28 times the food of copying inborn behaviour only at the world's own learning speed (23 of 25 worlds), 1.99 times with ten times faster learning; copying was free and laid down by us; no cooperation, no level. See [RESULTS.md](discrete_space/erl_skill_copying/RESULTS.md).
* **[social_learning_foraging](discrete_space/social_learning_foraging)** — 2027-01-01, first measurement, STOP, line closed: the place where another predator had just caught prey was on average 18% poorer in food on arrival than places equally far away (poorer in all 22 worlds), so no sign that copying where others hunt would pay; no training, no cooperation.
* **[specialist_exchange](discrete_space/specialist_exchange)** — 2026-12-14: not passed, stopped halfway: a gift was worth 2.2 to 2.4 times its cost where everybody gives, better than between equal predators (1.3 to 1.5), but not shown to be repaid often enough; second screen, with a wait between births, not passed 2026-12-15: gifts were repaid by a rough guide, but giving was no longer shown to cost anything, so no dilemma shown; with the same wait, specialists did better than equal predators, among whom giving cost and was not repaid by that guide. Hard stop. The two-food world with born hunters and gatherers; is a gift between the two kinds worth enough to repay its cost?
* **[direct_reciprocity_two_foods](discrete_space/direct_reciprocity_two_foods)** — 2026-12-14: not passed at stage 1 (without giving, numbers swing too low when newborns land on a random cell); second run on a four times larger grid: the world lasts, but a gift was worth only 1.3 to 1.6 times its cost where everybody gives and 2.1 to 2.6 where nobody does (3 needed), and favours were not shown to come back often enough; not passed at stage 2; third run with a call for help heard from afar: more calls were followed by one the other way, but not shown to repay the cost of giving; not passed, hard stop. Predators that
  need both meat and fruit can give either to a lasting partner: is a gift worth three times its cost, and does giving that answers the
  partner's last act hold out against cheaters? See [RESULTS.md](discrete_space/direct_reciprocity_two_foods/RESULTS.md).
* **[rescue_gift_simulation](continuous_space/rescue_gift_simulation)** — 2026-12-13: not passed. Rule-based predators sharing
  a fixed food supply: do rescue gifts keep their value, and does the same food support more predators? Nothing evolves. Result: with all giving the same food supported 0.7 to 1.2% more predators (2% needed); a gift was worth 2.3 to 3.1 times its cost when giving is rare and 4.4 to 5.1 times when common (4 needed in both).
  Second check, givers against non-givers: not passed; single non-givers were kept out when standing is inherited, but giving did not last once non-givers kept arising, nor in a pilot with a repaired standing rule (1 of 28 runs).
  See [RESULTS.md](continuous_space/rescue_gift_simulation/RESULTS.md).

See **[RESULTS.md](RESULTS.md)** for the full cross-module trial log — the sequence of
attempts, why each pivot happened, and the current state of the search.

## Theory: Darwinian vs. Baldwinian evolution

- Baldwin, J. M. (1896). [A New Factor in Evolution](https://www.jstor.org/stable/2453130). *The American Naturalist*, 30(354), 441–451. — the original statement of the effect: learned behavior can steer which genotypes are favored by selection, without the learned behavior itself being inherited.
- Simpson, G. G. (1953). [The Baldwin Effect](https://www.jstor.org/stable/2405746). *Evolution*, 7(2), 110–117. — clarifies the effect against Lamarckian misreadings and gives it its modern name.
- Hinton, G. E., & Nowlan, S. J. (1987). [How Learning Can Guide Evolution](https://doi.org/10.1007/BF01148891). *Complex Systems*, 1, 495–502. — the canonical computational demonstration: individual learning smooths a rugged fitness landscape, making an otherwise unlikely genotype reachable by evolutionary search. See `RESULTS.md`'s theoretical note for why this paper's own stated limitation may explain the null results above.
- Ackley, D., & Littman, M. (1991). [Interactions Between Learning and Evolution](https://www.researchgate.net/publication/2461712_Interactions_Between_Learning_and_Evolution). In *Artificial Life II*, 487–509. — evolving agents that also learn during their lifetime, closest in spirit to this repo's genome-plus-PPO setup.
