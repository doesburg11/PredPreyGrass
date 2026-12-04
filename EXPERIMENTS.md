# Experiments and environments

Full catalogue of environments and experiments referenced from the [README](README.md#start-here).

This repo splits into two structurally different families of experiment, matching the
`predpreygrass/evolutionary/` vs `predpreygrass/non_evolutionary/` directory split:

- **Evolutionary**: agents carry a heritable genome trait, passed parent → offspring
  with mutation. What gets selected is discovered, not designed.
- **Non-evolutionary**: every agent trait is fixed; only the RL policy adapts. What
  emerges is a behavioral equilibrium under a given incentive design, not a change in
  the population's genetics.

## Darwinian/Baldwinian evolutionary environments

These environments layer a genuine evolutionary algorithm — founder genome, mutation, inheritance — on top of shared-policy PPO. Learned behavior (Baldwinian) determines which trait values survive to reproduce, closing a genome → phenotype → learned behavior → fitness → genome-frequency loop across generations. See **[predpreygrass/evolutionary/README.md](predpreygrass/evolutionary)** for the shared goal, success criteria, and cross-module trial log — start there before any individual module below.

* **[Eco-evolutionary](https://github.com/doesburg11/PredPreyGrass-archive/tree/main/eco_evolutionary)** *(archived — the family's baseline, real but unconfirmed signal, its recommended follow-up was rejected)*: evolves a `speed` trait that sets a movement-distance threshold (1 vs. 2 tiles per move).

* **[Eco-evolutionary cadence](https://github.com/doesburg11/PredPreyGrass-archive/tree/main/eco_evolutionary_cadence)** *(archived — rejected)*: evolves the same `speed` trait, expressed as a graded movement cooldown instead of a discrete distance threshold.

* **[Eco-evolutionary cooperation](https://github.com/doesburg11/PredPreyGrass-archive/tree/main/eco_evolutionary_cooperation)** *(archived — likely null, paused)*: evolves a `cooperation_rate` trait — the fraction of an agent's net energy gain donated to nearby same-species agents, relying on spatial viscosity (offspring spawn near parents) for implicit kin selection.

* **[Eco-evolutionary investment](https://github.com/doesburg11/PredPreyGrass-archive/tree/main/eco_evolutionary_investment)** *(archived — null)*: evolves an `offspring_investment_fraction` trait — how much energy a parent hands each offspring at birth. Looked like the one real exception after a population-scaled run (R9) hit the n=3 statistical ceiling for prey (p=0.050); an n=6 extension (R10) reversed it (p=0.120) instead of confirming it — a small-sample artifact, not a real effect.

* **[Eco-evolutionary metabolic rate](https://github.com/doesburg11/PredPreyGrass-archive/tree/main/eco_evolutionary_metabolic_rate)** *(archived — null)*: evolves a `metabolic_rate` trait that symmetrically scales both energy gain and basal energy cost.

* **["Stag hunt" nature + nurture](predpreygrass/evolutionary/discrete_space/stag_hunt_forward_view_nature_nurture)**: a hybrid case — predators carry a heritable cooperation trait (nature) alongside the learned voluntary `join_hunt` action (nurture); team-capture success depends on both.

* **[Eco-evolutionary metabolic code](https://github.com/doesburg11/PredPreyGrass-archive/tree/main/eco_evolutionary_metabolic_code)** *(archived — null, reversed on the headline metric)*: replaces the earlier single continuous-scalar traits with a combinatorial, needle-in-haystack metabolic code, testing whether selection can find a rare high-fitness combination that smooth-scalar traits couldn't drift toward.

* **[Eco-evolutionary metabolic rate — positive control](predpreygrass/evolutionary/discrete_space/eco_evolutionary_metabolic_rate_positive_control)**: a deliberate positive control — clones `eco_evolutionary_metabolic_rate` with a sharpened, super-linear fitness gradient, to check whether the pipeline can detect selection-driven drift at all when the advantage is overwhelming.

* **[Eco-evolutionary cultural plasticity](https://github.com/doesburg11/PredPreyGrass-archive/tree/main/eco_evolutionary_cultural_plasticity)** *(archived — null result)*: gene-culture (dual-inheritance) coevolution — a heritable `plasticity` trait gates how readily an agent adopts a locally-shared, non-genetic `dialect`.

* **[Eco-evolutionary cultural plasticity, seasonal](https://github.com/doesburg11/PredPreyGrass-archive/tree/main/eco_evolutionary_cultural_plasticity_seasonal)** *(archived — null result)*: the cultural-plasticity trait under a dialect that periodically flips target, testing whether an external, time-varying "correct answer" (rather than a self-referential local majority) gives `plasticity` something to win by tracking.

* **[ERL Baldwin](predpreygrass/evolutionary/discrete_space/eco_evolutionary_erl_baldwin)**: a structurally different architecture — each agent gets its own genome-conditioned policy network, rather than a single shared-policy scalar side-channel. The project's strongest confirmed result: ERL (genome + lifetime learning) significantly outperforms evolution alone, learning alone, neither, and random behavior (p < 0.00001 against each, n=100 per condition).

* **[ERL flagship](https://github.com/doesburg11/PredPreyGrass-archive/tree/main/eco_evolutionary_erl_flagship)** *(archived: positive on reward design, null on evolution discovering it)*: ports the ERL architecture to the richer flagship predator–prey–grass ecology to ask whether evolution finds a good innate reward. A hand-designed cautious reward (`avoider`) beats a reckless one in direct competition (9 of 10 runs) and beats the sparse "+10 on reproduction" fitness reward 27 of 30 times (p=0.000008). But the module's own evolution does not reliably discover it: reward weights are statistically indistinguishable from neutral drift.

* **[ERL coevolution](predpreygrass/evolutionary/discrete_space/eco_evolutionary_erl_coevolution)** *(closed, positive result)*: extends ERL Baldwin step by step toward predator–prey coevolution: carnivores regulated by prey, carnivores with evolving genomes, and learning carnivores. Key message: it replicates "nature + nurture beats nature alone" robustly (ERL vs. evolution alone with prey-regulated carnivores: 1/20 vs. 10/20 prey extinct, p=0.003). Against learning alone the advantage is conditional: prey survival in a harsh world, ecosystem stability in an easier one (carnivores die out with learning-only prey but never with ERL prey, 16/229 vs. 0/230).

* **[Nuptial-gift giving](https://github.com/doesburg11/PredPreyGrass-archive/tree/main/eco_evolutionary_nuptial_gift)** *(archived — stopped early, insufficient signal)*: sexed predators with obligate male provisioning — males hunt but never reproduce directly, females can never sustain themselves on grazing alone and depend on a male-to-female energy gift to reproduce.

## Fixed-trait behavioral & game-theoretic environments

These environments hold every agent trait fixed and instead vary the interaction mechanics or reward shaping. Agents are still born, reproduce, and die, but nothing is inherited or mutated — only the RL policy adapts, converging on a behavioral equilibrium (cooperate, defect, share, reciprocate) under a given incentive design.

* **[Base environment](predpreygrass/non_evolutionary/discrete_space/base_environment_discrete)**: the two-policy base environment. Only reproduction rewards. ([results](https://humanbehaviorpatterns.org/learning-selection-interaction/predpreygrass))

* **[Base environment, seasonal](predpreygrass/non_evolutionary/discrete_space/base_environment_seasonal)**: same mechanics as the base environment, plus a seasonal grass-regrowth cycle (a square wave alternating "abundant" and "scarce" phases over the episode) instead of a flat regrowth rate.

* **Reward shaping**: five sibling environments comparing sparse vs. dense reward design — see the [README main findings](README.md#main-findings) for the summary and the one-training-run-per-condition limitation. See **[predpreygrass/non_evolutionary/discrete_space/project_reward_shaping/README.md](predpreygrass/non_evolutionary/discrete_space/project_reward_shaping)** for the shared methodology and full results log — start there before any individual module below.

  * **[Sparse rewards](predpreygrass/non_evolutionary/discrete_space/project_reward_shaping/base_environment_sparse_rewards)**: same sparse, reproduction-only reward as the base environment. The fair baseline for every other variant below.

  * **[Dense rewards](predpreygrass/non_evolutionary/discrete_space/project_reward_shaping/base_environment_dense_rewards)**: replaces the sparse reward with a dense, per-step net energy-delta reward (decay + move + eat + reproduction cost), no reproduction bonus.

  * **[Dense rewards, additive](predpreygrass/non_evolutionary/discrete_space/project_reward_shaping/base_environment_dense_rewards_additive)**: same dense per-step reward, plus the sparse variant's `+10` reproduction bonus layered on top.

  * **[Sparse rewards + eating bonus](predpreygrass/non_evolutionary/discrete_space/project_reward_shaping/base_environment_sparse_rewards_plus_eating)**: still no continuous energy-delta signal — same clean, discrete-event reward style as the sparse baseline, plus a flat reward for the eating event itself (`+1` predator / `+0.1` prey, asymmetric).

  * **[Sparse rewards + kick-back bonus](predpreygrass/non_evolutionary/discrete_space/project_reward_shaping/base_environment_sparse_rewards_plus_kickback)**: keeps the `+10` reproduction reward, adds a second `+10` "kick-back" to a grandparent every time its own child reproduces. Training completed 2026-08-01 (1000/1000 iterations); see that folder's README for results.

* **Cooperation**: ten sibling environments testing how cooperation emerges under a fixed-trait RL policy — joint/team hunting, cooperate/defect dilemmas with free-riding, reputation-conditioned cooperation, reciprocity (direct and spatial/network), and kin-selection altruism. See **[predpreygrass/non_evolutionary/discrete_space/project_cooperation/README.md](predpreygrass/non_evolutionary/discrete_space/project_cooperation)** for the shared framing.

  * **["Stag hunt"](predpreygrass/non_evolutionary/discrete_space/project_cooperation/stag_hunt)**: cooperative and solo hunting with large (mammoths) and small (rabbits) prey. Hunting mammoths usually provides more energy but also needs cooperation of humans and therefore yields a more uncertain outcome.

  * **[Stag hunt with defection](predpreygrass/non_evolutionary/discrete_space/project_cooperation/stag_hunt_defection)**: humans can hunt solo for rabbits but mammoths usually cannot be killed alone, so they have to decide to cooperate at an energy cost or to defect at zero cost, giving opportunities for free-riding.

  * **[Stag hunt forward view](predpreygrass/non_evolutionary/discrete_space/project_cooperation/stag_hunt_forward_view)**: stag hunt defection with forward-shifted predator observations.

  * **[Stag hunt reputation](predpreygrass/non_evolutionary/discrete_space/project_cooperation/stag_hunt_reputation)**: adds a per-predator reputation signal (join/defect history) on top of forward-view stag hunt defection, to test conditional cooperation.

  * **[Mammoth hunting](predpreygrass/non_evolutionary/discrete_space/project_cooperation/mammoths)**: mammoths are only hunted down and eaten by humans in its Moore neighborhood if the cumulative energy of the surrounding humans is *strictly larger* than the mammoth's energy. On failure (if cumulative human energy is too low), humans optionally lose energy proportional to their share of the attacking group's energy (`energy_percentage_loss_per_failed_attacked_prey`). On success, prey energy is split among attackers (proportional by default, optional equal split via `team_capture_equal_split`). Only reproduction rewards.

  * **[Mammoths defection](predpreygrass/non_evolutionary/discrete_space/project_cooperation/mammoths_defection)**: adds a voluntary join/free-ride decision to mammoth hunting.

  * **[Shared prey](predpreygrass/non_evolutionary/discrete_space/project_cooperation/shared_prey)**: this environment is very similar in logic to `mammoth hunting`, but in this case the typical energy level of a prey is smaller than that of a predator. With `mammoth hunting` this is typically the other way around: prey possess more energy than predators. Only reproduction rewards.

  * **[Direct reciprocity](predpreygrass/non_evolutionary/discrete_space/project_cooperation/direct_reciprocity)**: every prey is solo-catchable; predators get a voluntary `share_food` action, testing whether costly food sharing emerges without any coordination necessity.

  * **[Network reciprocity](predpreygrass/non_evolutionary/discrete_space/project_cooperation/network_reciprocity)**: fixed cooperator/defector prey strategies (cooperators donate energy to adjacent prey), testing whether spatial clustering of cooperators lets them persist against defectors (Nowak & May 1992).

  * **[Lineage rewards](predpreygrass/non_evolutionary/discrete_space/project_cooperation/lineage_rewards)**: agents are rewarded for descendants surviving over time, with fertility-age caps that shift agents from reproducing to protecting offspring late in life.

* **[Walls occlusion](predpreygrass/non_evolutionary/discrete_space/walls_occlusion)**: an extension with walls and occluded vision. Only reproduction rewards.

* **[Drive-conditioned environment](predpreygrass/non_evolutionary/discrete_space/drive_conditioned_environment)**: starts as a copy of the base environment, adding biologically-motivated internal-state signals (hunger, reproductive readiness, local threat/opportunity) as extra observation channels — reward and action space stay unchanged, only what the agent can see is enriched. See that folder's README for the full rationale and predicted effects.

* **[Red Queen](predpreygrass/non_evolutionary/discrete_space/red_queen)**: independently configurable competing prey types under a shared, non-mutating predator policy, testing coevolutionary arms-race dynamics between learned policies rather than genomes.

## Continuous-space experiments

These results distinguish learned co-adaptation, evolution of bodies, and cooperative
hunting; none establishes open-ended evolution or continuing novelty.

* **[Continuous base environment](predpreygrass/non_evolutionary/continuous_space/base_environment_continuous)**: five training runs support reciprocal policy improvement against fixed opponents, including two with inherited environment quirks corrected. Bodies are fixed. See [RESULTS.md §§2–3](predpreygrass/non_evolutionary/continuous_space/base_environment_continuous/RESULTS.md).
* **[Continuous heritable traits](predpreygrass/evolutionary/continuous_space/eco_evolutionary_continuous_traits)**: predator learning increases the change in predator-speed genes by +0.18 and +0.19 (exact p = 0.005 each), reproduced at two branch points of one CT-05 trajectory, with three seeds per arm. Shared species learning, no body arms race; the predator-only-frozen speed decline remains unexplained. See [RESULTS.md §§5–8](predpreygrass/evolutionary/continuous_space/eco_evolutionary_continuous_traits/RESULTS.md).
* **[Continuous field of view](predpreygrass/evolutionary/continuous_space/eco_evolutionary_continuous_fov)**: species' visual fields diverge, but the freeze tests do not establish body coevolution. Late-adapted frozen prey coexist in 200/200 checks at both branches; the mirror follow-up was stopped. See [RESULTS.md §§5–7](predpreygrass/evolutionary/continuous_space/eco_evolutionary_continuous_fov/RESULTS.md).
* **[Deer stag hunt](predpreygrass/non_evolutionary/continuous_space/deer_stag_hunt)** *(closed, positive)*: replicated coexistence and above-chance partnering near adults; a payoff control supports a conditional cooperation interpretation. Proximity does not prove partner seeking, and ecological confounds and late declines remain. See [RESULTS.md, closed conclusion](predpreygrass/non_evolutionary/continuous_space/deer_stag_hunt/RESULTS.md#closed-2026-11-10).
* **[Evolutionary deer stag hunt](predpreygrass/evolutionary/continuous_space/eco_evolutionary_deer_stag_hunt)** *(ongoing; no final comparative verdict recorded)*: two pilot designs failed; the learning-deer pilot passed. The latest record (2026-11-12) documents interrupted/restarted main runs. The innate-bias versus learned-strategy interpretation is exploratory. See [RESULTS.md §§1.5, 2.5, 3.6–3.7](predpreygrass/evolutionary/continuous_space/eco_evolutionary_deer_stag_hunt/RESULTS.md).
* **[Kin selection ladder](predpreygrass/evolutionary/continuous_space/eco_evolutionary_kin_selection)** *(rung 0 stop 2026-12-03; follow-up E: kin selection supported 2026-12-04; follow-up G 2026-12-04; line CLOSED 2026-12-04)*: a ladder from the continuous stag hunt world towards kin selection, one mechanism per rung. Rung 0 measured whether relatives stay close on the stag hunt section 3 checkpoints: they do, a little, but the excess neutral-gene relatedness of near pairs was 0.058 (95% interval 0.049 to 0.067), below the pre-registered 0.1. The rung 1 Hamilton's-rule screen agreed: helping would need b / c ≈ 23, far more than a transfer the world can carry. No helping gene was built. A pre-registered follow-up on the same records (helping aimed at a family member anywhere, as in the grid's kin recognition run) passed: family members are related r 0.75 (0.72 to 0.79), so b / c ≈ 1.75 would pay. A second pre-registered follow-up then evolved a helping gene with family recipients on the frozen policies (200 consecutive episodes, global and neutral controls): not supported. Helping fell with family recipients as with global ones (family above neutral in 1 of 6 checkpoints); the recipients' r was only 0.18-0.38, likely because families merge across episodes. A third pre-registered screen on that world found that a parent-and-child label keeps r at 0.58 (0.55 to 0.61), enough for b / c ≈ 2.3; follow-up D (B with that label) was not supported by its gate (family above neutral in 3 of 6 checkpoints, against neutral runs that drifted high), although helping stayed far above the global-recipient arm in 6 of 6 (not gated). Follow-up E repeated D with four replicate seeds per checkpoint and gated on replicate means: **kin selection supported** (family above neutral in 5 of 6, global below neutral in 6 of 6, mean family − neutral 0.16), with frozen policies and an idealised parent-and-child label. A pre-registered screen on E's runs (follow-up F) explained it: the help costs the catcher about no births within 1000 steps (why is not settled) and adds 0.29 births to its family within 1000 steps, nearly all its parent's, so Hamilton's rule holds in births (balance +0.12, 0.08 to 0.16) though not in energy; relatedness on the helping gene (0.27) does not account for it. Follow-up G booked the help cost as a birth debt instead of energy: helping did not fall (6 of 6) and kin selection stayed supported (family above neutral 6 of 6, global below 6 of 6, mean +0.31), but 77% of the family debt was never paid because indebted helpers mostly died first. Line closed after G: care-based kin selection supported with frozen policies, idealised parent-and-child recognition and a nearly free cost; costly kin altruism in a learning setting not established. See [RESULTS.md](predpreygrass/evolutionary/continuous_space/eco_evolutionary_kin_selection/RESULTS.md).
* **[Kin recognition on the grid](predpreygrass/evolutionary/discrete_space/eco_evolutionary_kin_recognition)** *(run 2026-12-03, kin recognition supported)*: the kin ladder's rung 4, moved to the discrete grid. Built on `eco_evolutionary_ir_sharing`'s world (reputations off, b / c = 3 assumed, 30% defectors at step 20,000), recipients drawn from the whole grid from then on. A family label kept helping up (defectors lost in 6 of 6 runs), a shared beard did not (defectors won in 6 of 6), and the local and global controls behaved. So help to nearby relatives worked there through shared descent, not just like types sitting together. Limits: the falsebeard arm was effectively the global arm (nearly everyone wore the beard); recognition is idealised (label-mates found anywhere). See [RESULTS.md](predpreygrass/evolutionary/discrete_space/eco_evolutionary_kin_recognition/RESULTS.md).

## Experiments

* Testing the **Red Queen Hypothesis** in the co-evolutionary setting of (non-mutating) predators and prey ([original implementation](https://github.com/doesburg11/PredPreyGrass/blob/main/predpreygrass/non_evolutionary/discrete_space/red_queen/evaluate_red_queen_freeze_type_1_only.py)). Its single-seed results were retracted as insufficient for rigorous claims. A stronger multi-seed, multi-checkpoint-pair evaluation harness plus a training script (previously missing) were added later — see [`red_queen/README.md`](predpreygrass/non_evolutionary/discrete_space/red_queen) for the current methodology and what's still needed to produce a new result.

* Testing the **Red Queen Hypothesis** in the co-evolutionary setting of mutating predators and prey — this earlier implementation predates the evolutionary/non-evolutionary directory split and isn't in the active source tree; see the [legacy archive](https://github.com/doesburg11/PredPreyGrassLegacy/tree/main/src/predpreygrass/rllib/mutating_agents) for that codebase.
