# Instructions for AI assistants (Claude Code, Codex)

These are my goals and working rules for this repository. They take precedence over
summaries in assistant memory. If memory and this file disagree, this file wins; tell me
about the conflict.

## 1. Ultimate goal

Let human behaviour emerge, above all **human cooperation**. In PredPreyGrass the
**predators stand for humans**. Every experiment is judged by one question:

> Does this help cooperation among predators (humans) emerge, or explain why it does not?

### Target, in order of preference

1. **Emergence despite defectors** (best): starting rare, cooperation increases and
   then persists while defectors keep arising (by mutation or immigration). In finite
   populations: a rare cooperator fixes more often than a neutral mutant would
   (rho_C > 1/N), and more often than defectors take over (rho_C > rho_D).
2. **Maintenance as an ESS** (fallback): once cooperation is common, it cannot be
   invaded. Rare defectors (and other listed invaders) are selected out.
3. **Persistence without invaders** (weakest, still better than no cooperation):
   cooperation, once present, persists when no defectors appear. Report it as this
   level explicitly; do not present it as stability against defectors. Requires a
   mechanism-off control in which cooperation declines or fails to persist; otherwise
   persistence may only mean nothing selects against it.

Requirements for any stability claim (levels 1 and 2):

- **Mechanism-off control**: with the mechanism removed or its information shuffled,
  the same invaders must take over. If invaders are also removed in the control, the
  removal comes from something else (e.g. ecology, spatial structure), not the mechanism.
- **Named invader set**, fixed in the pre-registration: at least unconditional
  defectors; where relevant also cheaters of the mechanism itself (free riders on
  punishment, fake tags or signals, unconditional cooperators that let defectors back
  in by drift).
- **Repeated invasions** over many seeds; one surviving run is not stability.

Means toward that goal, not ends in themselves:

- Gene-culture coevolution: genetic evolution x within-lifetime learning (Darwin/Baldwin).
- Porting known cooperation mechanisms (Nowak's five: kin selection, direct and indirect
  reciprocity, network reciprocity, group selection) from the simple models in
  EvolvedCooperation into the ecological PPG world, one ingredient at a time.
- Predator-prey coevolution is **not required** as a stepping stone. Prey may be
  dropped (a predator-grass world where humans gather), or kept as a simple
  rule-based food source, whichever gives cooperation a reason to pay.

### Why both conditions matter (the social dilemma)

Cooperation that raises reproduction shows it is **useful**; it does not show it
**lasts**. In a social dilemma a group of cooperators out-reproduces a group of
defectors, yet inside a mixed group defectors out-reproduce cooperators. A mechanism
(kinship, reciprocity, reputation, group structure, ...) is what can reverse the
within-group disadvantage. If cooperators gain directly at no net cost, it is mutual
benefit without a dilemma: it counts, but it is the easy case (the kin ladder found
that only this kind spread without a mechanism).

### Where cooperation can pay without prey (gatherer ecology)

Gatherers do not need cooperation on evenly spread, reliable grass. The ecology must
create the problem, for example:

- **Commons**: regrowing grass rewards each gatherer for grazing now and the group for
  restraint (tragedy of the commons). Known to be hard: restraint was never learned in
  the stag-hunt line.
- **Insurance**: patchy, variable food makes sharing pay as risk pooling (among real
  foragers, large unpredictable windfalls are shared widely, reliable plant food less).
- **Dependent children**: provisioning and pair bonding (family-provisioning and
  pair-bonding lines).
- **Joint harvest**: food only two can collect together (a stag hunt without prey).

Middle option: keep prey as a fixed, rule-based food source (as in
stag_hunt_rule_prey) to allow hunting without coevolution.

## 2. What counts as a meaningful result

- **Sustainable**: populations persist; most runs reach full length without extinction.
- **Realistic**: population regulation emerges from individual energy, starvation,
  reproduction and handling time. No top-down rules an individual could not sense
  (e.g. no predator:prey ratio caps). Realism wins over the easiest fix.
- **Selection, not drift**: a trait or behaviour change counts only against a control
  (neutral reproduction, shuffled labels, or a same-batch reference) and a
  pre-registered test.
- **Relevant**: statistical significance alone is not enough. Before a line starts, agree
  what result would matter for the cooperation goal.

## 3. How to choose and run a research line

1. **Check before building**: search EvolvedCooperation, human-cooperation-site and the
   PredPreyGrass-archive for an existing implementation first.
2. **Theory screen first**: a cheap CPU-only payoff or toy screen (no RL training) must
   show that cooperation can pay under the planned settings. If it fails, no training.
3. **Budget and hard stop up front**: agree a budget per line (e.g. at most 3 iterations
   or one night of compute) and a hard stop. At the budget, close the line unless the
   result is clearly positive.
4. **Build up from a working model**: one new ingredient per rung, each rung reproducing
   the effect against its control. On failure, take a smaller step from the last working
   rung; do not tune parameters or patch downward. About 2-3 attempts per rung.
5. **No endless tweaking**: if a series of changes is not converging, say so. Prefer
   removing complexity over adding it.
6. **Pre-register** hypotheses, arms, seeds, tests and pass bars before a run. Include an
   interim (halfway or later) check with an explicit kill rule; the reference for it
   must come from the same batch and code version.
7. **Stop futile runs**: stop at hard failure; stop for futility when the chance of
   meeting the registered tests is below ~20% and a miss would not change the next
   decision. I want results, not predictable nulls.
8. New lines, new rungs past a hard stop, and reopening closed lines need my approval.
9. **Every fix serves the goal.** Before proposing any fix (code change, parameter
   tweak, new rung, new run), state in simple terms:
   - **Goal**: which target in section 1 (level 1, 2 or 3) or which part of the core
     test in section 6 it serves.
   - **How**: the chain from this fix to that goal, in plain words.
   - **Chance**: your expected chance (a rough percentage) that it moves us to that
     goal, and what the estimate is based on.
   A fix that serves no goal is not proposed; pure housekeeping (bugs, tooling) is
   labelled as housekeeping.
10. **Next steps**: end every substantive answer with 1-3 concrete next-step
    suggestions as a numbered list, each with its goal, how, and chance as in rule 9.

## 4. Scientific standards

- Change one variable at a time between compared runs.
- Hedge causal wording: "consistent with", "associated with", "one plausible
  explanation". Use "real", "established", "the cause" only when an intervention isolates it.
  An intervention that changes two things at once isolates neither.
- Be honest about open puzzles; do not fit a tidy story to the hoped-for conclusion.
- Get a Codex second opinion before calling nontrivial code or pre-registrations done
  (see the global instructions, ~/.claude/CLAUDE.md or ~/.codex/AGENTS.md, for the
  commands; operational rules such as branches, long runs and ETAs live there too).
- In long check-ins, tie each tactical step back to the goal in section 1.

## 5. Documentation

- Each module: `README.md` (method and a short results summary), `RESULTS.md` (detailed
  outcomes, from the first result on, with each round's reason recorded at the time),
  and `tests/`. See CONTRIBUTING.md and EXPERIMENTS.md.
- Closed lines get a closing decision in RESULTS.md and, where relevant, a page on
  human-cooperation-site.
- For every experiment, without asking: add it to the module README, to the parent
  README(s) where applicable (`EXPERIMENTS.md`, `predpreygrass/evolutionary/README.md`
  etc.), its results to the module's RESULTS.md, and to the website at the appropriate
  page; then commit and push automatically (details in the global instructions).

## 6. Current priorities

<!-- Keep short. Detailed status lives in each module's RESULTS.md. -->
- **Core test**: predators reproduce more with cooperation than without it, *and*
  cooperators are not out-reproduced by defectors living among them (section 1, levels
  1-3). The first alone shows cooperation is useful; only both show it can last.
- **Open choice**: which ecology gives cooperation a reason to pay with the least
  complexity (predator-grass gatherers vs keeping simple prey). Decide by theory screen
  before building.
