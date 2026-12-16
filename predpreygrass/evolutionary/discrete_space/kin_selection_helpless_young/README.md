# Kin selection with helpless infants

**Closed 2026-12-16 by the user, goal not reached**: the kin line stopped at its hard stop (M1 not reached). See the closing decision in
[GOALS_KIN.md](../eco_evolutionary_kin_selection/GOALS_KIN.md).

Part of the restarted kin line ([GOALS_KIN.md](../eco_evolutionary_kin_selection/GOALS_KIN.md)). In PPG every energy gift between predators was
worth about 1 to 3 times its cost, also gifts to newborns that hunt for themselves
([kin_selection_small_world](../kin_selection_small_world), newborn-value screen, b/c 2.9 against a bar of about 9). In foragers food is worth
far more to a dependent child than to an adult. The user chose (2026-12-16) to model **infants that cannot feed themselves for a while**: a
change of life history and a departure from the original PPG rules.

**World** (`helpless_world.py`): the keyed discrete world (fast_world, unchanged and imported) with one change. For 60 steps after birth an infant
cannot catch prey, is carried next to its mother, and is fed by her while she has more than 3 energy; otherwise it lives on its own 5 energy
and starves. With no dependency the world is identical to the original (tested). Scale 4 (100 x 100); about a third of infants starve before
weaning, close to foragers (pilots in [PREREG_HI.md](PREREG_HI.md)).

## Status

**Helpless-infant screen** ([PREREG_HI.md](PREREG_HI.md)): is 2.5 energy worth at least 8.8 times more (in descendants after 750 steps) to a
neighbour's dependent infant than it costs a fertile adult? Forked copies, no help gene yet. **Stopped at halfway by its kill rule (2026-12-16, 09:26), not passed**: estimated b/c
1.7 (interval 0.6 to 9.3; bars 3.3 and 8.8); by the registered reading inconclusive, not evidence against. The cost of losing energy was
above 0 at halfway (c 1.7, interval 0.15 to 3.1). Details in [RESULTS.md](RESULTS.md).

**Hungry-infant screen** ([PREREG_HUNGRY.md](PREREG_HUNGRY.md)): the same question, with gifts only to infants below 2.5 energy (15 forks
per world, new seeds). **Stopped at halfway by its kill rule (2026-12-16, 12:01), not passed**: estimated b/c 1.0 (interval 0.6 to 2.9,
bar 8.8); this candidate falls short. As registered, closing the kin line is proposed; the user decides. Details in [RESULTS.md](RESULTS.md) section 2.

**Value of a weaned infant** ([MEASURE_WEANED.md](MEASURE_WEANED.md), described, not a registered test, 2026-12-16): giving hungry infants
enough energy to wean gained about 2.3 descendants (after 750 steps) per extra infant weaned (interval 1.1 to 3.6). Reaching the bar would need
about 15 at the lowest cost measured. This supports closing the tested approach (gifts to infants chosen by place and hunger); the user decides.
Infants that wean on their own have about 5.9. Details in [RESULTS.md](RESULTS.md) section 3.
