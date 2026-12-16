# Kin selection in a small PPG world

**Closed 2026-12-16 by the user, goal not reached**: the kin line stopped at its hard stop (M1 not reached). See the closing decision in
[GOALS_KIN.md](../eco_evolutionary_kin_selection/GOALS_KIN.md).

Restart of the kin line (2026-12-15, the user's decisions; goals in
[GOALS_KIN.md](../eco_evolutionary_kin_selection/GOALS_KIN.md)): **costly help by fertile predators, given by place only (no kin
recognition), in a smaller PPG world** so that tests of level 1 and level 2 can finish. Uses the keyed discrete world, inherited predator
networks and family trees of [eco_evolutionary_kin_selection](../eco_evolutionary_kin_selection) (imported, not copied).

Milestones (each needs the user's approval; budget agreed: M0 and M1 at most 3 attempts each, the line stops if M1 fails):

- **M0, small world**: predators persist, a growth test of rare families has power within one night, neighbours are related by place (registered in PREREG_M0.md; passed 2026-12-16).
- M1: Hamilton's rule measured for one costly help there.
- M2: level 2 (rare non-helpers selected out). M3: level 1 (rare helpers spread while non-helpers arise).

## Status

**M0 passed** (2026-12-16, attempt 1 of 3; [PREREG_M0.md](PREREG_M0.md), [RESULTS.md](RESULTS.md)): in a 50 x 50 world predators lasted in
40/40 runs; a growth test of rare families over 750 steps (about 5 generations) is estimated to have 80% power (two-sided 5%) for a 20%
difference with about 27 worlds per arm, if later arms vary as much between worlds (about 45 fit in one night); predators born next to their mother live among relatives (0.30), those born on a random cell do not (0.005).
No help of any kind yet; this is the test bed only.

**Paper comparison before M1** (2026-12-16, [PAPER_M1.md](PAPER_M1.md)): approved by the user, but no candidate help (energy to a starving
neighbour, food sharing between equals, feeding a neighbour's young, help in catching prey) is shown on paper to meet r x b clearly above c
(bar b/c about 3.3 without and about 9 with competition between relatives); so M1 is not built. Options for the user: measure the value
of energy to newborns in this world first, change the hunt rules, or stop.

**Newborn-value screen** (user's choice, 2026-12-16, [PREREG_NV.md](PREREG_NV.md)): is 2.5 energy worth at least 8.8 times more (in
descendants after 750 steps) to a newborn neighbour than it costs a fertile adult? Forked copies of M0's world, no help gene. **Stopped at halfway** by its kill rule (2026-12-16 07:42): b/c 2.9 [undefined, 34] after
750 steps (1.45 after 200), below the bare bar 3.3; inconclusive, not passed. Next: helpless infants ([kin_selection_helpless_young](../kin_selection_helpless_young)).
